# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Differentiable, overlappable collectives for the DFlash draft attention.

Every collective here is exposed as **two** autograd nodes, ``start`` and ``wait``,
instead of one. ``start`` launches the collective and returns its (not yet valid)
output buffer; ``wait`` synchronises it. Whatever compute the caller places between
the two runs concurrently with the transfer::

    h_full, tok = all_gather_start(h_local, group)   # launch
    k_ctx = k_proj(context)                          # runs while the gather flies
    h_full = all_gather_wait(h_full, tok)            # synchronise

The reason for the split is that it makes the *backward* overlap for free, without
the caller writing a second, mirrored schedule. Autograd walks the graph in reverse,
so it visits ``wait`` before ``start``, and the duals are placed accordingly:

* ``wait.backward``  -> launches the dual collective (reduce-scatter for a gather),
* ``start.backward`` -> waits for it and returns the gradient.

The nodes between them in the forward are exactly the nodes between them in the
backward, so the same compute hides the gradient transfer. A single fused autograd
node could not do this: its backward would have to launch and wait in one call.

The ``tok`` (a :class:`_Pending`) is the channel that carries the in-flight handle
from ``start`` to ``wait`` and, in reverse, from ``wait.backward`` to
``start.backward``. It is single-use: allocate a fresh one per call site per layer.
"""

from typing import Optional

import torch
import torch.distributed as dist

__all__ = [
    "all_gather_start",
    "all_gather_wait",
    "reduce_scatter_start",
    "reduce_scatter_wait",
    "all_reduce_start",
    "all_reduce_wait",
    "ring_exchange_start",
    "ring_exchange_wait",
    "all_to_all_v",
    "new_pending",
]


class _Pending:
    """Carries an in-flight collective across the ``start`` / ``wait`` node pair.

    ``work`` / ``buf`` are the forward direction, ``grad_work`` / ``grad_buf`` the
    backward one. Kept as a plain object (not a tensor) so it can ride along as a
    non-differentiable autograd argument.

    Every field is released as soon as its collective is waited on, and that release is
    not merely tidiness. A token is reachable from the ``ctx`` of both its nodes, so
    while it still points at a buffer there is a cycle
    ``tok -> buf -> buf.grad_fn -> ctx -> tok``. Cycles are freed only by the collector,
    whose thresholds count Python objects and are blind to the device memory hanging off
    them, and the ``start`` node in that cycle keeps its ``next_functions`` -- hence the
    whole upstream graph and every activation saved in it -- alive for as long as the
    cycle stands. Dropping the reference keeps the graph on plain reference counting, so
    it dies with the iteration that built it.
    """

    __slots__ = ("work", "buf", "grad_work", "grad_buf", "group", "world_size", "rank")

    def __init__(self, group: Optional[dist.ProcessGroup]):
        self.work = None
        self.buf = None
        self.grad_work = None
        self.grad_buf = None
        self.group = group
        self.world_size = dist.get_world_size(group) if group is not None else 1
        self.rank = dist.get_rank(group) if group is not None else 0


def new_pending(group: Optional[dist.ProcessGroup]) -> _Pending:
    return _Pending(group)


def _wait(work) -> None:
    if work is not None:
        work.wait()


# --------------------------------------------------------------------------- #
# all-gather along dim 0  (dual: reduce-scatter, SUM)                          #
# --------------------------------------------------------------------------- #
#
# The dual of an all-gather is a *summing* reduce-scatter, not a slice: under this
# op every rank consumes every gathered row, so a row's gradient is the sum of the
# contributions of all ranks that read it. (``verl.utils.ulysses.Gather`` slices and
# rescales instead, which implements a different -- and here incorrect -- semantics.)


class _AllGatherStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        ctx.shape = x.shape
        if tok.world_size == 1:
            return x
        x = x.contiguous()
        out = x.new_empty((x.shape[0] * tok.world_size, *x.shape[1:]))
        tok.work = dist.all_gather_into_tensor(out, x, group=tok.group, async_op=True)
        tok.buf = out
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        # The reduce-scatter was launched by _AllGatherWait.backward; the compute in
        # between has been overlapping with it.
        _wait(tok.grad_work)
        grad = tok.grad_buf
        tok.grad_work, tok.grad_buf = None, None
        return grad, None


class _AllGatherWait(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return out
        _wait(tok.work)
        tok.work, tok.buf = None, None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        grad_out = grad_out.contiguous()
        shard = grad_out.new_empty((grad_out.shape[0] // tok.world_size, *grad_out.shape[1:]))
        tok.grad_work = dist.reduce_scatter_tensor(
            shard, grad_out, op=dist.ReduceOp.SUM, group=tok.group, async_op=True
        )
        tok.grad_buf = shard
        # Identity on the graph: the real gradient is delivered by _AllGatherStart.backward.
        return grad_out, None


def all_gather_start(x: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _AllGatherStart.apply(x, tok)


def all_gather_wait(out: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _AllGatherWait.apply(out, tok)


# --------------------------------------------------------------------------- #
# reduce-scatter along dim 0, SUM  (dual: all-gather)                          #
# --------------------------------------------------------------------------- #


class _ReduceScatterStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return x
        x = x.contiguous()
        out = x.new_empty((x.shape[0] // tok.world_size, *x.shape[1:]))
        tok.work = dist.reduce_scatter_tensor(out, x, op=dist.ReduceOp.SUM, group=tok.group, async_op=True)
        tok.buf = out
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        _wait(tok.grad_work)
        grad = tok.grad_buf
        tok.grad_work, tok.grad_buf = None, None
        return grad, None


class _ReduceScatterWait(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return out
        _wait(tok.work)
        tok.work, tok.buf = None, None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        grad_out = grad_out.contiguous()
        full = grad_out.new_empty((grad_out.shape[0] * tok.world_size, *grad_out.shape[1:]))
        tok.grad_work = dist.all_gather_into_tensor(full, grad_out, group=tok.group, async_op=True)
        tok.grad_buf = full
        return grad_out, None


def reduce_scatter_start(x: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _ReduceScatterStart.apply(x, tok)


def reduce_scatter_wait(out: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _ReduceScatterWait.apply(out, tok)


# --------------------------------------------------------------------------- #
# all-reduce SUM  (self-dual)                                                 #
# --------------------------------------------------------------------------- #


class _AllReduceStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return x
        out = x.contiguous().clone()
        tok.work = dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tok.group, async_op=True)
        tok.buf = out
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        _wait(tok.grad_work)
        grad = tok.grad_buf
        tok.grad_work, tok.grad_buf = None, None
        return grad, None


class _AllReduceWait(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return out
        _wait(tok.work)
        tok.work, tok.buf = None, None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        out = grad_out.contiguous().clone()
        tok.grad_work = dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tok.group, async_op=True)
        tok.grad_buf = out
        return grad_out, None


def all_reduce_start(x: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _AllReduceStart.apply(x, tok)


def all_reduce_wait(out: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _AllReduceWait.apply(out, tok)


# --------------------------------------------------------------------------- #
# ring rotation: send to rank+1, receive from rank-1                          #
# --------------------------------------------------------------------------- #
#
# The dual of "shift left" is "shift right": a chunk that travelled r hops forward
# in the forward pass has its gradient travel r hops back. Because the pair is two
# autograd nodes, the gradient hop of ring step i overlaps the partial-attention
# backward of step i, mirroring the forward schedule.


class _RingStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return x
        x = x.contiguous()
        recv = torch.empty_like(x)
        dst = (tok.rank + 1) % tok.world_size
        src = (tok.rank - 1) % tok.world_size
        # batch_isend_irecv keeps the two directions in one NCCL group, which avoids the
        # deadlock a naive send-then-recv ordering would hit on a ring.
        tok.work = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, x, _global_rank(tok, dst), group=tok.group),
                dist.P2POp(dist.irecv, recv, _global_rank(tok, src), group=tok.group),
            ]
        )
        tok.buf = recv
        return recv

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        for w in tok.grad_work or []:
            w.wait()
        grad = tok.grad_buf
        tok.grad_work, tok.grad_buf = None, None
        return grad, None


class _RingWait(torch.autograd.Function):
    @staticmethod
    def forward(ctx, recv: torch.Tensor, tok: _Pending):
        ctx.tok = tok
        if tok.world_size == 1:
            return recv
        for w in tok.work or []:
            w.wait()
        tok.work, tok.buf = None, None
        return recv

    @staticmethod
    def backward(ctx, grad_out):
        tok = ctx.tok
        if tok.world_size == 1:
            return grad_out, None
        grad_out = grad_out.contiguous()
        back = torch.empty_like(grad_out)
        # Mirror of the forward hop: the gradient of what we received goes back to its
        # sender, and we accumulate what our own receiver sends us.
        dst = (tok.rank - 1) % tok.world_size
        src = (tok.rank + 1) % tok.world_size
        tok.grad_work = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, grad_out, _global_rank(tok, dst), group=tok.group),
                dist.P2POp(dist.irecv, back, _global_rank(tok, src), group=tok.group),
            ]
        )
        tok.grad_buf = back
        return grad_out, None


def _global_rank(tok: _Pending, group_rank: int) -> int:
    """P2P ops address global ranks even when they carry a group."""
    if tok.group is None:
        return group_rank
    return dist.get_global_rank(tok.group, group_rank)


def ring_exchange_start(x: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _RingStart.apply(x, tok)


def ring_exchange_wait(recv: torch.Tensor, tok: _Pending) -> torch.Tensor:
    return _RingWait.apply(recv, tok)


class _AllToAllV(torch.autograd.Function):
    """Row-wise all-to-all with per-peer counts.

    Unlike the collectives above this one is not split into ``start`` / ``wait``: its caller
    runs it once per forward rather than once per layer, on a payload small enough that
    there is nothing worth hiding behind. The backward is the same exchange with the two
    split vectors swapped, which sends every row's gradient back where the row came from.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, out_rows: tuple[int, ...], in_rows: tuple[int, ...], group):
        ctx.out_rows, ctx.in_rows, ctx.group = out_rows, in_rows, group
        return _exchange(x, out_rows, in_rows, group)

    @staticmethod
    def backward(ctx, grad_out):
        return _exchange(grad_out, ctx.in_rows, ctx.out_rows, ctx.group), None, None, None


def _exchange(x: torch.Tensor, out_rows, in_rows, group) -> torch.Tensor:
    x = x.contiguous()
    out = x.new_empty((sum(out_rows), *x.shape[1:]))
    dist.all_to_all_single(out, x, list(out_rows), list(in_rows), group=group)
    return out


def all_to_all_v(x: torch.Tensor, out_rows, in_rows, group) -> torch.Tensor:
    """Send ``in_rows[d]`` leading rows of ``x`` to peer ``d``, receive ``out_rows[s]`` from ``s``."""
    return _AllToAllV.apply(x, tuple(out_rows), tuple(in_rows), group)
