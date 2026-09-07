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

"""The split-KV merge epilogue as one pass over the partial attention.

Between the attention kernel and ``o_proj``, ``split_kv`` has to weight its partial by
that partial's share of the group's softmax and hand the result to a GEMM, which wants
``(q, heads * dim)`` while the kernel produced ``(heads, q, dim)``. Written as tensor
ops that is five passes over the largest tensor in the layer -- widen to fp32, multiply,
narrow, then a transposing copy -- plus, in the backward, another eight. At 16k draft
queries and 32 heads the partial is 134 MiB, so the epilogue moves 1.6 GiB forward and
2.9 GiB backward *per draft layer* to do 2 flops per element. It is pure memory traffic
and, unlike everything else in the pattern, it grows with ``Q`` rather than with the
context, which is exactly the term that decides where ``split_kv`` beats Ulysses.

Fused, it is one pass each way. The kernels here are written by hand rather than left to
``torch.compile`` because the draft shapes change every RL step (packed sequences and a
sampled anchor count), and a shape-specialising compile pays for that with a recompile
while a Triton kernel with the sizes as arguments does not.

Numerics are the eager sequence's, not merely close to it: the product is formed in fp32
from an exact widening and rounded to the partial's dtype once, which is what
``(out.float() * share).to(out.dtype)`` does. The forward is therefore bitwise identical
to the implementation it replaces, and so is the backward's gradient with respect to the
partial. The gradient with respect to the share is a sum over the head dimension, and a
Triton reduction does not promise ATen's summation order, so that one agrees to fp32
round-off rather than bit for bit -- see ``test_fused_merge_epilogue_matches_the_eager_one``.
"""

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False


__all__ = ["scale_and_pack", "fused_epilogue_available"]


if _HAS_TRITON:

    @triton.jit
    def _scale_pack_fwd_kernel(
        OUT,
        SHARE,
        DST,
        q_len,
        out_stride_h,
        out_stride_q,
        share_stride_h,
        dst_stride_q,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        """``DST[q, h*D + d] = round(fp32(OUT[h, q, d]) * fp32(SHARE[h, q]))``."""
        pid_q = tl.program_id(0)
        h = tl.program_id(1)
        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        rows = offs_q < q_len
        offs_d = tl.arange(0, HEAD_DIM)

        partial = tl.load(
            OUT + h * out_stride_h + offs_q[:, None] * out_stride_q + offs_d[None, :],
            mask=rows[:, None],
            other=0.0,
        ).to(tl.float32)
        share = tl.load(SHARE + h * share_stride_h + offs_q, mask=rows, other=0.0).to(tl.float32)

        weighted = partial * share[:, None]
        tl.store(
            DST + offs_q[:, None] * dst_stride_q + h * HEAD_DIM + offs_d[None, :],
            weighted.to(DST.dtype.element_ty),
            mask=rows[:, None],
        )

    @triton.jit
    def _scale_pack_bwd_kernel(
        GRAD,
        OUT,
        SHARE,
        GRAD_OUT,
        GRAD_SHARE,
        q_len,
        grad_stride_q,
        out_stride_h,
        out_stride_q,
        share_stride_h,
        dout_stride_h,
        dout_stride_q,
        dshare_stride_h,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        """One pass for both gradients of the scale-and-pack.

        ``GRAD_OUT[h, q, d] = round(fp32(GRAD[q, h*D + d]) * fp32(SHARE[h, q]))`` and
        ``GRAD_SHARE[h, q] = sum_d fp32(GRAD[q, h*D + d]) * fp32(OUT[h, q, d])``: the
        incoming gradient is read once and serves both, which is what the eager chain
        cannot do because each of its steps is a separate kernel.
        """
        pid_q = tl.program_id(0)
        h = tl.program_id(1)
        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        rows = offs_q < q_len
        offs_d = tl.arange(0, HEAD_DIM)

        grad = tl.load(
            GRAD + offs_q[:, None] * grad_stride_q + h * HEAD_DIM + offs_d[None, :],
            mask=rows[:, None],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(
            OUT + h * out_stride_h + offs_q[:, None] * out_stride_q + offs_d[None, :],
            mask=rows[:, None],
            other=0.0,
        ).to(tl.float32)
        share = tl.load(SHARE + h * share_stride_h + offs_q, mask=rows, other=0.0).to(tl.float32)

        tl.store(
            GRAD_OUT + h * dout_stride_h + offs_q[:, None] * dout_stride_q + offs_d[None, :],
            (grad * share[:, None]).to(GRAD_OUT.dtype.element_ty),
            mask=rows[:, None],
        )
        tl.store(
            GRAD_SHARE + h * dshare_stride_h + offs_q,
            tl.sum(grad * partial, axis=1),
            mask=rows,
        )


def _packed_layout(out: torch.Tensor, share: torch.Tensor):
    """``(heads, q_len, head_dim)`` views of the partial and its share, or ``None``.

    Both patterns hand in ``(1, heads, q, dim)`` and ``(1, heads, q)``; the kernels want
    the batch dropped and the head dimension addressable by stride. Anything the kernels
    cannot address -- a non-contiguous head dimension, a head dim that is not a power of
    two (``tl.arange``), a batch, or a CPU tensor -- returns ``None`` and takes the eager
    path instead of failing.
    """
    if not _HAS_TRITON or not out.is_cuda or out.dim() != 4 or out.shape[0] != 1:
        return None
    head_dim = out.shape[-1]
    if out.stride(-1) != 1 or head_dim & (head_dim - 1) or head_dim < 16:
        return None
    if share.dim() != 3 or share.shape != out.shape[:3] or share.stride(-1) != 1:
        return None
    if share.dtype != torch.float32:
        return None
    return out[0], share[0]


def fused_epilogue_available(out: torch.Tensor, share: torch.Tensor) -> bool:
    """Whether :func:`scale_and_pack` will fuse for these tensors (tests, diagnostics)."""
    return _packed_layout(out, share) is not None


def _eager_scale_and_pack(out: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    weighted = (out.float() * share.unsqueeze(-1)).to(out.dtype)
    return weighted.transpose(1, 2).reshape(1, weighted.shape[2], -1)


class _ScaleAndPack(torch.autograd.Function):
    """``(out.float() * share).to(out.dtype)``, transposed and flattened, in one pass.

    Saves the bf16 partial and the fp32 share -- the same two tensors the eager version
    needs, and neither of them a widened copy -- so the fusion costs no extra memory held
    across the backward.
    """

    @staticmethod
    def forward(ctx, out: torch.Tensor, share: torch.Tensor):
        views = _packed_layout(out, share)
        ctx.save_for_backward(out, share)
        if views is None:
            ctx.fused = False
            return _eager_scale_and_pack(out, share)
        ctx.fused = True
        partial, share_v = views
        heads, q_len, head_dim = partial.shape
        dst = torch.empty((1, q_len, heads * head_dim), dtype=out.dtype, device=out.device)
        block_q = 32
        _scale_pack_fwd_kernel[(triton.cdiv(q_len, block_q), heads)](
            partial,
            share_v,
            dst,
            q_len,
            partial.stride(0),
            partial.stride(1),
            share_v.stride(0),
            dst.stride(1),
            HEAD_DIM=head_dim,
            BLOCK_Q=block_q,
            num_warps=4,
        )
        return dst

    @staticmethod
    def backward(ctx, grad):
        out, share = ctx.saved_tensors
        if not ctx.fused:
            grad_full = grad.reshape(1, grad.shape[1], out.shape[1], out.shape[3]).transpose(1, 2)
            grad_f = grad_full.float()
            grad_share = (grad_f * out.float()).sum(-1)
            return (grad_f * share.unsqueeze(-1)).to(out.dtype), grad_share

        partial, share_v = _packed_layout(out, share)
        heads, q_len, head_dim = partial.shape
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        grad_out = torch.empty(partial.shape, dtype=out.dtype, device=out.device)
        grad_share = torch.empty(share_v.shape, dtype=share.dtype, device=share.device)
        block_q = 32
        _scale_pack_bwd_kernel[(triton.cdiv(q_len, block_q), heads)](
            grad,
            partial,
            share_v,
            grad_out,
            grad_share,
            q_len,
            grad.stride(1),
            partial.stride(0),
            partial.stride(1),
            share_v.stride(0),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_share.stride(0),
            HEAD_DIM=head_dim,
            BLOCK_Q=block_q,
            num_warps=4,
        )
        return grad_out.unsqueeze(0), grad_share.unsqueeze(0)


def scale_and_pack(out: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    """Weight a partial attention by its share of the group softmax, laid out for ``o_proj``.

    ``out`` is ``(1, heads, q, dim)`` as the attention kernel produced it and ``share`` is
    ``(1, heads, q)`` in fp32; the result is ``(1, q, heads * dim)`` in ``out``'s dtype,
    ready for ``F.linear``. Equivalent to
    ``(out.float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).reshape(1, q, -1)``
    and bitwise equal to it in the forward.
    """
    return _ScaleAndPack.apply(out, share)
