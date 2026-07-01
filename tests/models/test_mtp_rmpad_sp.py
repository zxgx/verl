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
"""Correctness tests for the rmpad-native + sequence-parallel MTP draft training.

These target the packed (remove-padding) **fully SP-local** (Ulysses) MTP training
path in ``verl/models/transformers/mtp/{online,mtp_model}.py``:

1. ``test_sample_ends_bounds_match_old_geometry`` -- the optimized
   ``_packed_sample_ends`` bounds check is identical to the previous
   ``rel_pos < seg_len - label_off`` formulation (CPU, regression for the
   geometry clean-up).
2. ``test_partition_positions_disjoint_and_complete`` -- the contiguous SP anchor
   partition is disjoint, complete, contiguous (aligned with the base policy's
   ``slice_input_tensor`` SP slice), and falls back to replication for short
   sequences (CPU).
3. ``test_ulysses_attention_equivalence_cpu`` -- the new Ulysses-aware MTP attention
   (``mtp_model._ulysses_attention``, eager CPU core): running it on each rank's
   SP-local q/k/v slice (with the all-to-all gather/scatter) is forward-identical to
   the full-sequence attention, and the gradient w.r.t. each rank's local q/k/v slice
   equals the matching slice of the full-sequence gradient. This is the long-sequence
   optimization -- attention compute / activations scale ~1/sp.
4. ``test_sp_partition_gradient_equivalence_cpu`` -- end-to-end: feeding each rank its
   SP-local ``target_hidden`` slice, ``mean_over_sp(grad(loss_r))`` equals the
   single-rank full-batch MTP gradient and SP-reduced metrics match, over a gloo group.
5. ``test_sp_partition_gradient_equivalence_gpu`` -- the same equivalence with the real
   :class:`Qwen3_5MTPModule` incl. the real flash Ulysses attention (nccl, >= 2 GPUs).
6. ``test_moe_sp_partition_gradient_equivalence_cpu`` -- the MoE head runs its
   expert-parallel block directly on each rank's SP-local token slice; the SP gradient
   (incl. the expert block) matches the single-rank full-batch gradient. This is what
   keeps VeOmni FSDP + SP + EP consistent for the Qwen3.5-MoE MTP head.
7. EP / MoE fail-closed guards.

The SP tests simulate FSDP's mean-reduction over the ``dp_shard x sp`` mesh by
all-reducing the (replicated) draft gradients and dividing by the world size; the
per-rank loss is scaled by ``sp_size`` inside ``mtp_train_forward`` so the mean recovers
the full-batch gradient.
"""

import math
import os
import socket

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from verl.models.transformers.mtp.online import (
    _packed_sample_ends,
    _partition_positions,
    mtp_train_forward,
)
from verl.utils.ulysses import ulysses_pad

HIDDEN = 32
VOCAB = 128


class _StubMTP(nn.Module):
    """Position-wise stand-in honouring the ``Qwen3_5MTPModule.forward`` contract.

    Output depends on both ``next_embedding`` and ``target_hidden`` (so gradients
    chain across depths) and on its own parameters, but it skips attention so it
    runs on CPU without flash-attn -- enough to validate the SP loss partitioning.
    """

    def __init__(self, h=HIDDEN):
        super().__init__()
        self.pre_e = nn.LayerNorm(h)
        self.pre_h = nn.LayerNorm(h)
        self.fc = nn.Linear(2 * h, h, bias=False)
        self.proj = nn.Linear(h, h, bias=False)

    def forward(
        self, next_embedding, target_hidden, cu_seqlens, max_seqlen, position_ids=None,
        sp_size=1, sp_rank=0, sp_group=None,
    ):
        # Dense stand-in: no expert block, so it runs replicated on the full sequence
        # and ignores the SP context (mirrors Qwen3_5MTPModule.forward).
        del sp_size, sp_rank, sp_group
        x = self.fc(torch.cat([self.pre_e(next_embedding), self.pre_h(target_hidden)], dim=-1))
        return self.proj(torch.tanh(x))


def _sp_local_slice(x, world_size, rank, dim=0, bucket=1):
    """This rank's contiguous SP slice of ``x`` (zero-padded to ``parts * world``).

    Mirrors the base policy's Ulysses slice (and ``online._sp_pad_slice``): the new
    contract feeds ``mtp_train_forward`` this rank's local ``target_hidden`` rather than
    the full sequence. ``bucket > 1`` rounds the padded length up to a multiple of
    ``lcm(world_size, bucket)`` -- the same coarse-grained (bucketed) padding the engine
    applies to curb kernel recompilation -- so ``parts`` exceeds ``ceil(total/world)``.
    """
    total = x.size(dim)
    align = math.lcm(world_size, bucket) if bucket and bucket > 1 else world_size
    full = ((total + align - 1) // align) * align
    parts = full // world_size
    if full > total:
        shape = list(x.shape)
        shape[dim] = full - total
        x = torch.cat([x, x.new_zeros(shape)], dim=dim)
    return x.narrow(dim, rank * parts, parts).contiguous()


def _make_inputs(device="cpu", seed=1):
    torch.manual_seed(seed)
    cu_seqlens = torch.tensor([0, 10, 18], dtype=torch.long, device=device)
    total_nnz = 18
    input_ids = torch.randint(0, VOCAB, (total_nnz,), device=device)
    loss_mask = torch.zeros(total_nnz, device=device)
    loss_mask[4:10] = 1.0
    loss_mask[14:18] = 1.0
    target_hidden = torch.randn(total_nnz, HIDDEN, device=device)
    return input_ids, loss_mask, cu_seqlens, target_hidden


def _frozen_embed_and_lm(device="cpu", seed=2):
    torch.manual_seed(seed)
    embed = nn.Embedding(VOCAB, HIDDEN).to(device)
    lm_w = torch.randn(VOCAB, HIDDEN, device=device) * 0.02
    for p in embed.parameters():
        p.requires_grad_(False)

    def embed_fn(ids):
        with torch.no_grad():
            return embed(ids)

    def logits_fn(h):
        return F.linear(h, lm_w.detach().to(h.dtype))

    return embed_fn, logits_fn, lm_w


# --------------------------------------------------------------------------- #
# 1. geometry clean-up regression (CPU)                                       #
# --------------------------------------------------------------------------- #


def test_sample_ends_bounds_match_old_geometry():
    """The new sample-end bounds equal the old rel_pos/seg_len bounds for every depth."""
    device = "cpu"
    cu_seqlens = torch.tensor([0, 10, 18, 23], dtype=torch.long, device=device)
    total_nnz = 23
    arange = torch.arange(total_nnz, device=device)

    # Old (pre-optimization) per-token geometry.
    lens = cu_seqlens.diff()
    seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
    seg_len = torch.repeat_interleave(lens, lens)
    rel_pos = arange - seg_start

    sample_end = _packed_sample_ends(cu_seqlens)
    assert sample_end.shape == (total_nnz,)
    for label_off in range(2, 8):
        old_in_bounds = rel_pos < (seg_len - label_off)
        new_in_bounds = (arange + label_off) < sample_end
        assert torch.equal(old_in_bounds, new_in_bounds), f"bounds differ at label_off={label_off}"


# --------------------------------------------------------------------------- #
# 2. contiguous SP partition (CPU)                                            #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("sp_size", [2, 3, 4])
def test_partition_positions_disjoint_and_complete(sp_size):
    total_nnz = 18
    arange = torch.arange(total_nnz)
    masks = []
    for r in range(sp_size):
        m, partition_mode = _partition_positions(total_nnz, sp_size, r, arange)
        assert partition_mode
        masks.append(m)
    stacked = torch.stack(masks).long()
    # Exactly one rank owns each position (disjoint + complete).
    assert torch.equal(stacked.sum(dim=0), torch.ones(total_nnz, dtype=torch.long))

    # The partition must be *contiguous* and aligned with slice_input_tensor's chunking
    # (parts = ceil(total / sp); chunk r = [r*parts, (r+1)*parts)). This alignment is
    # what keeps the EP-sharded MoE expert gradients correct (the MoE head runs the
    # expert block on the same per-rank SP-local token slice).
    parts = (total_nnz + sp_size - 1) // sp_size
    for r, m in enumerate(masks):
        owned = m.nonzero(as_tuple=True)[0]
        if owned.numel():
            assert owned.min().item() == r * parts
            assert owned.max().item() < (r + 1) * parts
            # contiguous run, no gaps
            assert torch.equal(owned, torch.arange(owned.min(), owned.max() + 1))


def test_partition_positions_replicates_when_too_short():
    arange = torch.arange(3)
    m, partition_mode = _partition_positions(3, 4, 0, arange)  # total_nnz < sp_size
    assert m is None and partition_mode is False
    m, partition_mode = _partition_positions(18, 1, 0, torch.arange(18))  # sp off
    assert m is None and partition_mode is False


@pytest.mark.parametrize("sp_size", [2, 3, 4])
@pytest.mark.parametrize("bucket", [8, 16])
def test_partition_positions_bucketed_uses_slice_length(sp_size, bucket):
    """With bucketed padding the per-rank chunk (``parts``) is the padded slice length,
    not ``ceil(total/sp)``. Anchor ownership must use that coarser ``parts`` so it stays
    aligned with the base slice; the partition stays disjoint, complete and contiguous."""
    total_nnz = 18
    arange = torch.arange(total_nnz)
    align = math.lcm(sp_size, bucket)
    padded = ((total_nnz + align - 1) // align) * align
    parts = padded // sp_size
    assert parts > (total_nnz + sp_size - 1) // sp_size  # coarser than the tight pad

    masks = []
    for r in range(sp_size):
        m, partition_mode = _partition_positions(total_nnz, sp_size, r, arange, parts=parts)
        assert partition_mode
        masks.append(m)
    stacked = torch.stack(masks).long()
    # exactly one rank owns each real position
    assert torch.equal(stacked.sum(dim=0), torch.ones(total_nnz, dtype=torch.long))
    for r, m in enumerate(masks):
        owned = m.nonzero(as_tuple=True)[0]
        if owned.numel():
            assert owned.min().item() == r * parts
            assert owned.max().item() < (r + 1) * parts
            assert torch.equal(owned, torch.arange(owned.min(), owned.max() + 1))


@pytest.mark.parametrize("sp_size", [1, 2, 4])
@pytest.mark.parametrize("bucket", [1, 8, 64])
def test_ulysses_pad_bucketing(sp_size, bucket):
    """``ulysses_pad(pad_to_multiple=bucket)`` rounds the packed length up to a multiple
    of ``lcm(sp_size, bucket)`` (so it's divisible by both sp and the bucket), and is a
    no-op only when the length already lands on that multiple."""
    total_seq_len = 130
    ids = torch.arange(total_seq_len).view(1, total_seq_len)
    padded, _, pad_size = ulysses_pad(ids, None, sp_size=sp_size, pad_to_multiple=bucket)
    align = math.lcm(max(sp_size, 1), bucket) if bucket and bucket > 1 else max(sp_size, 1)
    expected_len = ((total_seq_len + align - 1) // align) * align
    assert padded.shape[-1] == expected_len
    assert pad_size == expected_len - total_seq_len
    assert padded.shape[-1] % align == 0
    # original tokens are preserved; padding is appended
    assert torch.equal(padded[0, :total_seq_len], ids[0])


# --------------------------------------------------------------------------- #
# 3. Ulysses-aware attention                                                   #
#    (a) eager CPU core matches an independent SDPA reference (single process) #
#    (b) SP-local Ulysses attention == full-sequence attention, fwd + bwd      #
#        (nccl, >= 2 GPUs -- gloo has no all-to-all).                          #
# --------------------------------------------------------------------------- #


def test_eager_varlen_core_matches_sdpa_cpu():
    """The CPU eager varlen core (used when flash-attn is unavailable) implements the
    same causal GQA attention as a reference ``scaled_dot_product_attention``."""
    from verl.models.transformers.mtp.mtp_model import _eager_varlen_core

    torch.manual_seed(0)
    cu = torch.tensor([0, 5, 12], dtype=torch.int64)
    total, n_heads, n_kv, head_dim = 12, 4, 2, 8
    q = torch.randn(total, n_heads, head_dim)
    k = torch.randn(total, n_kv, head_dim)
    v = torch.randn(total, n_kv, head_dim)
    scaling = head_dim**-0.5

    out = _eager_varlen_core(q, k, v, cu, total, scaling)

    rep = n_heads // n_kv
    ref = torch.empty_like(q)
    for i in range(len(cu) - 1):
        s, e = int(cu[i]), int(cu[i + 1])
        qi = q[s:e].transpose(0, 1)  # (n_heads, L, hd)
        ki = k[s:e].repeat_interleave(rep, dim=1).transpose(0, 1)
        vi = v[s:e].repeat_interleave(rep, dim=1).transpose(0, 1)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scaling)
        ref[s:e] = oi.transpose(0, 1)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def _ulysses_attn_worker(rank, world_size, port, total_nnz, n_heads, n_kv, head_dim, bucket=1):
    import torch.distributed as dist

    import verl.models.transformers.mtp.mtp_model as mm

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        # Force the fp32 eager core so the all-to-all + gather/scatter + repeat_kv wiring
        # is tested *exactly* (flash only supports fp16/bf16; its noise would mask wiring
        # bugs). The real flash Ulysses path is covered by the bf16 module test below.
        mm._core_varlen_attention = mm._eager_varlen_core
        scaling = head_dim**-0.5
        cu_seqlens = torch.tensor([0, total_nnz * 4 // 10, total_nnz], dtype=torch.int64, device=device)

        def _qkv():
            torch.manual_seed(7)  # identical full q/k/v on every rank
            q = torch.randn(total_nnz, n_heads, head_dim, device=device)
            k = torch.randn(total_nnz, n_kv, head_dim, device=device)
            v = torch.randn(total_nnz, n_kv, head_dim, device=device)
            return q, k, v

        # (a) full-sequence reference attention (sp off).
        qf, kf, vf = (t.detach().requires_grad_(True) for t in _qkv())
        out_full = mm._ulysses_attention(qf, kf, vf, cu_seqlens, total_nnz, scaling, sp_size=1, sp_group=None)
        out_full.sum().backward()

        # (b) SP-local Ulysses attention: feed this rank its contiguous q/k/v slice.
        # bucket > 1 pads to a coarser multiple than world_size (parts > ceil(total/world)),
        # exercising the bucketed round trip in _ulysses_attention.
        q0, k0, v0 = _qkv()
        ql = _sp_local_slice(q0, world_size, rank, bucket=bucket).detach().requires_grad_(True)
        kl = _sp_local_slice(k0, world_size, rank, bucket=bucket).detach().requires_grad_(True)
        vl = _sp_local_slice(v0, world_size, rank, bucket=bucket).detach().requires_grad_(True)
        out_sp = mm._ulysses_attention(
            ql, kl, vl, cu_seqlens, total_nnz, scaling, sp_size=world_size, sp_group=dist.group.WORLD
        )
        # backward is a collective (the all-to-all aggregates per-rank output grads);
        # every rank must call it together.
        out_sp.sum().backward()

        parts = ql.shape[0]
        lo = rank * parts
        valid = max(0, min(parts, total_nnz - lo))  # non-pad local rows for this rank
        if valid == 0:
            return

        # forward: this rank's local output == the matching slice of the full output.
        torch.testing.assert_close(
            out_sp[:valid], out_full[lo : lo + valid], rtol=1e-4, atol=1e-5,
            msg=f"rank {rank}: Ulysses attention forward mismatch",
        )
        # backward: grad on the local q/k/v slice == the matching slice of the full grad
        # (the backward all-to-all reconstructs the full output grad per head subset).
        for name, gl, gf in (("q", ql.grad, qf.grad), ("k", kl.grad, kf.grad), ("v", vl.grad, vf.grad)):
            torch.testing.assert_close(
                gl[:valid], gf[lo : lo + valid], rtol=1e-4, atol=1e-5,
                msg=f"rank {rank}: Ulysses attention grad mismatch for {name}",
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Ulysses attention SP test requires >= 2 GPUs")
@pytest.mark.parametrize(
    "world_size,n_heads,n_kv",
    [
        (2, 4, 2),  # GQA, n_kv >= sp
    ],
)
@pytest.mark.parametrize("bucket", [1, 8])
def test_ulysses_attention_equivalence_gpu(world_size, n_heads, n_kv, bucket):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs >= {world_size} GPUs")
    total_nnz = 17  # not divisible by world -> exercises the SP pad / unpad path
    head_dim = 8
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(
        _ulysses_attn_worker,
        args=(world_size, port, total_nnz, n_heads, n_kv, head_dim, bucket),
        nprocs=world_size,
        join=True,
    )


# --------------------------------------------------------------------------- #
# 4. SP-partition gradient equivalence (CPU, gloo)                            #
# --------------------------------------------------------------------------- #


def _collect_grads(module):
    return {name: p.grad.detach().clone() for name, p in module.named_parameters() if p.grad is not None}


def _build_stub_and_inputs(device, dtype=torch.float32):
    torch.manual_seed(0)
    mtp = _StubMTP().to(device=device, dtype=dtype)
    embed_fn, logits_fn, lm_w = _frozen_embed_and_lm(device=device)
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device=device)
    target_hidden = target_hidden.to(dtype)
    torch.manual_seed(123)
    target_final_hidden = torch.randn(input_ids.shape[0], HIDDEN, device=device, dtype=dtype)
    return mtp, embed_fn, logits_fn, lm_w, input_ids, loss_mask, cu_seqlens, target_hidden, target_final_hidden


def _forward_kwargs(loss_type, num_steps, lm_w, target_final_hidden):
    kwargs = dict(num_steps=num_steps, loss_type=loss_type, loss_backend="chunked", loss_chunk_size=16)
    if loss_type != "ce":
        kwargs.update(lm_head_weight=lm_w.detach(), target_final_hidden=target_final_hidden)
    return kwargs


def _sp_cpu_worker(rank, world_size, port, loss_type, num_steps):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        (mtp, embed_fn, logits_fn, lm_w, input_ids, loss_mask, cu_seqlens, target_hidden, tfh) = (
            _build_stub_and_inputs(device)
        )
        common = dict(
            mtp_module=mtp,
            input_ids=input_ids,
            target_hidden=target_hidden,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            embed_fn=embed_fn,
            logits_fn=logits_fn,
            **_forward_kwargs(loss_type, num_steps, lm_w, tfh),
        )

        # (a) single-rank full-batch reference (identical on every rank).
        mtp.zero_grad(set_to_none=True)
        loss_full, metrics_full = mtp_train_forward(sp_size=1, sp_rank=0, sp_group=None, **common)
        loss_full.backward()
        grads_full = _collect_grads(mtp)

        # (b) anchor-partitioned SP run on this rank. New contract: target_hidden is
        # this rank's SP-local slice (the base captures it sequence-sharded).
        sp_common = dict(common, target_hidden=_sp_local_slice(target_hidden, world_size, rank))
        mtp.zero_grad(set_to_none=True)
        loss_p, metrics_p = mtp_train_forward(
            sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **sp_common
        )
        loss_p.backward()
        grads_p = _collect_grads(mtp)

        # Simulate FSDP mean-reduction over the SP dim: all-reduce(SUM)/world.
        for name in grads_full:
            g = grads_p.get(name, torch.zeros_like(grads_full[name]))
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g = g / world_size
            torch.testing.assert_close(
                g, grads_full[name], rtol=1e-4, atol=1e-5, msg=f"rank {rank}: grad mismatch for {name}"
            )

        # SP-reduced metrics must match the full-batch metrics.
        for key, val in metrics_full.items():
            assert abs(metrics_p[key] - val) < 1e-4, f"rank {rank}: metric {key} {metrics_p[key]} vs {val}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("loss_type", ["ce", "tv", "e2e_tv"])
@pytest.mark.parametrize("num_steps", [1, 3])
def test_sp_partition_gradient_equivalence_cpu(loss_type, num_steps):
    world_size = 3
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(
        _sp_cpu_worker, args=(world_size, port, loss_type, num_steps), nprocs=world_size, join=True
    )


def _sp_cpu_worker_bucketed(rank, world_size, port, loss_type, num_steps, bucket):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        (mtp, embed_fn, logits_fn, lm_w, input_ids, loss_mask, cu_seqlens, target_hidden, tfh) = (
            _build_stub_and_inputs(device)
        )
        common = dict(
            mtp_module=mtp,
            input_ids=input_ids,
            target_hidden=target_hidden,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            embed_fn=embed_fn,
            logits_fn=logits_fn,
            **_forward_kwargs(loss_type, num_steps, lm_w, tfh),
        )

        # single-rank full-batch reference.
        mtp.zero_grad(set_to_none=True)
        loss_full, metrics_full = mtp_train_forward(sp_size=1, sp_rank=0, sp_group=None, **common)
        loss_full.backward()
        grads_full = _collect_grads(mtp)

        # Bucketed SP run: target_hidden is this rank's slice of a sequence padded to a
        # coarser multiple than sp_size, so parts > ceil(total/sp). The fix makes anchor
        # ownership derive parts from this slice length, keeping loss/gradient aligned.
        sp_common = dict(common, target_hidden=_sp_local_slice(target_hidden, world_size, rank, bucket=bucket))
        mtp.zero_grad(set_to_none=True)
        loss_p, metrics_p = mtp_train_forward(
            sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **sp_common
        )
        loss_p.backward()
        grads_p = _collect_grads(mtp)

        for name in grads_full:
            g = grads_p.get(name, torch.zeros_like(grads_full[name]))
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g = g / world_size
            torch.testing.assert_close(
                g, grads_full[name], rtol=1e-4, atol=1e-5, msg=f"rank {rank}: grad mismatch for {name}"
            )
        for key, val in metrics_full.items():
            assert abs(metrics_p[key] - val) < 1e-4, f"rank {rank}: metric {key} {metrics_p[key]} vs {val}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("loss_type", ["ce", "tv", "e2e_tv"])
@pytest.mark.parametrize("bucket", [8, 16])
def test_sp_partition_gradient_equivalence_bucketed_cpu(loss_type, bucket):
    """Bucketed padding (parts > ceil(total/sp)) still reproduces the single-rank
    full-batch MTP gradient -- guards the ``_partition_positions`` slice-length fix."""
    world_size = 3
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(
        _sp_cpu_worker_bucketed, args=(world_size, port, loss_type, 3, bucket), nprocs=world_size, join=True
    )


# --------------------------------------------------------------------------- #
# 4. SP-partition gradient equivalence with the real module (multi-GPU)        #
# --------------------------------------------------------------------------- #


def _real_text_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        hidden_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=256, vocab_size=VOCAB, max_position_embeddings=512, head_dim=64,
        mtp_num_hidden_layers=1, rms_norm_eps=1e-6,
    )


def _sp_gpu_worker(rank, world_size, port, num_steps, bucket=1):
    import torch.distributed as dist

    from verl.models.transformers.mtp.mtp_model import Qwen3_5MTPModule

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        # flash-attn only supports fp16/bf16; the exact fp32 SP aggregation math is
        # covered by the CPU gloo test, so here we check approximate equivalence.
        dtype = torch.bfloat16
        H = 256
        torch.manual_seed(0)
        mtp = Qwen3_5MTPModule(_real_text_config()).to(device, dtype)
        cu = torch.tensor([0, 10, 18], device=device, dtype=torch.int64)
        total = 18
        torch.manual_seed(1)
        input_ids = torch.randint(0, VOCAB, (total,), device=device)
        loss_mask = torch.zeros(total, device=device)
        loss_mask[4:10] = 1.0
        loss_mask[14:18] = 1.0
        target_hidden = torch.randn(total, H, device=device, dtype=dtype)
        pos = torch.cat([torch.arange(10), torch.arange(8)]).to(device).view(1, total).expand(4, total).contiguous()
        W_emb = torch.randn(VOCAB, H, device=device, dtype=dtype) * 0.02
        W_lm = torch.randn(VOCAB, H, device=device, dtype=dtype) * 0.02
        embed_fn = lambda ids: F.embedding(ids, W_emb)  # noqa: E731
        logits_fn = lambda h: h.to(dtype) @ W_lm.t()  # noqa: E731

        common = dict(
            mtp_module=mtp, input_ids=input_ids, target_hidden=target_hidden, loss_mask=loss_mask,
            cu_seqlens=cu, embed_fn=embed_fn, logits_fn=logits_fn, position_ids=pos,
            num_steps=num_steps, loss_type="ce",
        )

        mtp.zero_grad(set_to_none=True)
        loss_full, metrics_full = mtp_train_forward(sp_size=1, sp_rank=0, sp_group=None, **common)
        loss_full.backward()
        grads_full = _collect_grads(mtp)

        # New contract: feed this rank its SP-local target_hidden slice (positions are
        # the full sequence; mtp_train_forward slices them to the local chunk). bucket > 1
        # exercises the coarser (bucketed) SP pad end-to-end through the real module.
        sp_common = dict(common, target_hidden=_sp_local_slice(target_hidden, world_size, rank, bucket=bucket))
        mtp.zero_grad(set_to_none=True)
        loss_p, metrics_p = mtp_train_forward(
            sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **sp_common
        )
        loss_p.backward()
        grads_p = _collect_grads(mtp)

        # Aggregate relative-L2 over all params (bf16 per-element noise makes strict
        # per-tensor comparison flaky; the exact equivalence is proven on CPU/fp32).
        sq_err = torch.zeros((), device=device, dtype=torch.float32)
        sq_ref = torch.zeros((), device=device, dtype=torch.float32)
        for name in sorted(grads_full):
            g = grads_p.get(name, torch.zeros_like(grads_full[name]))
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g = (g / world_size).float()
            ref = grads_full[name].float()
            sq_err += (g - ref).pow(2).sum()
            sq_ref += ref.pow(2).sum()
        rel = (sq_err.sqrt() / (sq_ref.sqrt() + 1e-8)).item()
        assert rel < 3e-2, f"rank {rank}: SP grad rel-L2 {rel:.4f} too large"
        for key, val in metrics_full.items():
            assert abs(metrics_p[key] - val) < 1e-2, f"rank {rank}: metric {key} {metrics_p[key]} vs {val}"
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="MTP SP gradient equivalence test requires >= 2 GPUs")
@pytest.mark.parametrize("num_steps", [1, 3])
@pytest.mark.parametrize("bucket", [1, 8])
def test_sp_partition_gradient_equivalence_gpu(num_steps, bucket):
    world_size = 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(
        _sp_gpu_worker, args=(world_size, port, num_steps, bucket), nprocs=world_size, join=True
    )


# --------------------------------------------------------------------------- #
# 6. MoE head SP-local expert block: grad equivalence (CPU, gloo) -- the MoE   #
#    block runs directly on each rank's SP-local token slice, and the          #
#    contiguous loss partition keeps the expert-parallel MoE MTP head correct. #
# --------------------------------------------------------------------------- #


class _StubMoeMTP(nn.Module):
    """MoE-style stand-in honouring the ``Qwen3_5MoeMTPModule.forward`` contract.

    Same dense ``fc`` / norm structure as :class:`_StubMTP`, plus a per-token "expert"
    MLP. Under the fully SP-local design the whole module (incl. the expert block) runs
    on this rank's SP-local token slice -- exactly mirroring ``Qwen3_5MoeMTPLayer``,
    whose sparse-MoE block now runs directly on the local slice (no slice/gather). A
    plain ``nn.Linear`` is a faithful stand-in because the block is per-token; a
    replicated Linear lets the test assert grad equivalence via FSDP's mean over the SP
    mesh. The ``sp_*`` args are accepted (and ignored) for signature parity, since the
    layer input is already this rank's slice.
    """

    def __init__(self, h=HIDDEN):
        super().__init__()
        self.pre_e = nn.LayerNorm(h)
        self.pre_h = nn.LayerNorm(h)
        self.fc = nn.Linear(2 * h, h, bias=False)
        self.expert = nn.Linear(h, h, bias=False)

    def forward(
        self, next_embedding, target_hidden, cu_seqlens, max_seqlen, position_ids=None,
        sp_size=1, sp_rank=0, sp_group=None,
    ):
        del sp_size, sp_rank, sp_group  # layer input is already the SP-local slice
        x = self.fc(torch.cat([self.pre_e(next_embedding), self.pre_h(target_hidden)], dim=-1))
        return self.expert(torch.tanh(x))


def _moe_sp_cpu_worker(rank, world_size, port, loss_type, num_steps):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        torch.manual_seed(0)
        mtp = _StubMoeMTP().to(device=device, dtype=torch.float32)
        embed_fn, logits_fn, lm_w = _frozen_embed_and_lm(device=device)
        input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device=device)
        torch.manual_seed(123)
        tfh = torch.randn(input_ids.shape[0], HIDDEN, device=device)
        common = dict(
            mtp_module=mtp,
            input_ids=input_ids,
            target_hidden=target_hidden,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            embed_fn=embed_fn,
            logits_fn=logits_fn,
            **_forward_kwargs(loss_type, num_steps, lm_w, tfh),
        )

        # (a) single-rank full-batch reference: expert block runs on the full sequence.
        mtp.zero_grad(set_to_none=True)
        loss_full, metrics_full = mtp_train_forward(sp_size=1, sp_rank=0, sp_group=None, **common)
        loss_full.backward()
        grads_full = _collect_grads(mtp)

        # (b) SP run: the expert block runs directly on this rank's SP-local token slice
        # and the loss supervises the matching contiguous chunk.
        sp_common = dict(common, target_hidden=_sp_local_slice(target_hidden, world_size, rank))
        mtp.zero_grad(set_to_none=True)
        loss_p, metrics_p = mtp_train_forward(
            sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **sp_common
        )
        loss_p.backward()
        grads_p = _collect_grads(mtp)

        # FSDP mean over the SP dim: all-reduce(SUM)/world. Must match full-batch for
        # BOTH the dense params (fc / norms) and the expert block param -- the latter is
        # the property that keeps EP-sharded experts correct under SP.
        assert "expert.weight" in grads_full
        for name in grads_full:
            g = grads_p.get(name, torch.zeros_like(grads_full[name]))
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g = g / world_size
            torch.testing.assert_close(
                g, grads_full[name], rtol=1e-4, atol=1e-5, msg=f"rank {rank}: grad mismatch for {name}"
            )
        for key, val in metrics_full.items():
            assert abs(metrics_p[key] - val) < 1e-4, f"rank {rank}: metric {key} {metrics_p[key]} vs {val}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("loss_type", ["ce", "tv"])
@pytest.mark.parametrize("num_steps", [1, 3])
def test_moe_sp_partition_gradient_equivalence_cpu(loss_type, num_steps):
    """MoE head: SP slice/gather + contiguous loss partition reproduces the
    single-rank full-batch gradient for the expert block AND the dense params."""
    world_size = 3
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(
        _moe_sp_cpu_worker, args=(world_size, port, loss_type, num_steps), nprocs=world_size, join=True
    )


# --------------------------------------------------------------------------- #
# 5. EP / MoE fail-closed guards (CPU)                                        #
# --------------------------------------------------------------------------- #


def test_is_moe_base_detects_moe_and_dense():
    from verl.models.transformers.mtp.builder import is_moe_base

    class _Moe:
        model_type = "qwen3_5_moe_text"
        num_experts = 64

    class _Dense:
        model_type = "qwen3_5_text"
        num_experts = None

    assert is_moe_base(_Moe()) is True
    assert is_moe_base(_Dense()) is False


def test_moe_expert_fuse_unfuse_roundtrip():
    """builder._fuse_moe_expert_state_dict and monkey_patch._unfuse_mtp_experts
    are exact inverses, and the fused layout matches VeOmni's experts kernel
    (``gate_up_proj`` rows ``[0:I]``=gate, ``[I:2I]``=up; ``down_proj`` = (H, I)).
    """
    from verl.models.transformers.mtp.builder import _fuse_moe_expert_state_dict
    from verl.models.transformers.mtp.monkey_patch import _unfuse_mtp_experts

    num_experts, hidden, inter = 4, 8, 6
    torch.manual_seed(0)
    per_expert = {}
    for e in range(num_experts):
        per_expert[f"layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.randn(inter, hidden)
        per_expert[f"layers.0.mlp.experts.{e}.up_proj.weight"] = torch.randn(inter, hidden)
        per_expert[f"layers.0.mlp.experts.{e}.down_proj.weight"] = torch.randn(hidden, inter)
    # a passthrough (non-expert) key must survive the fuse unchanged
    per_expert["layers.0.mlp.gate.weight"] = torch.randn(num_experts, hidden)

    fused = _fuse_moe_expert_state_dict(per_expert, num_experts)
    gu = fused["layers.0.mlp.experts.gate_up_proj"]
    dp = fused["layers.0.mlp.experts.down_proj"]
    assert gu.shape == (num_experts, 2 * inter, hidden)
    assert dp.shape == (num_experts, hidden, inter)
    assert torch.equal(fused["layers.0.mlp.gate.weight"], per_expert["layers.0.mlp.gate.weight"])
    # gate rows are the first half, up rows the second half
    assert torch.equal(gu[1, :inter, :], per_expert["layers.0.mlp.experts.1.gate_proj.weight"])
    assert torch.equal(gu[1, inter:, :], per_expert["layers.0.mlp.experts.1.up_proj.weight"])

    # unfuse both fused tensors and confirm we recover every per-expert weight
    recovered = {}
    for name in ("layers.0.mlp.experts.gate_up_proj", "layers.0.mlp.experts.down_proj"):
        for k, v in _unfuse_mtp_experts(name, fused[name]):
            recovered[k] = v
    assert len(recovered) == num_experts * 3
    for k, v in per_expert.items():
        if ".experts." in k:
            assert torch.equal(recovered[k], v), k


def test_build_mtp_module_requires_moe_block_for_moe_base(monkeypatch, tmp_path):
    """A MoE base config must be routed to the MoE module and demands a block class."""
    from types import SimpleNamespace

    from verl.models.transformers.mtp import builder

    cfg = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        num_experts=8,
        mtp_num_hidden_layers=1,
    )
    mtp_config = SimpleNamespace(init_from_scratch=True)
    with pytest.raises(ValueError, match="moe_block_cls"):
        builder.build_mtp_module(mtp_config, cfg, str(tmp_path), moe_block_cls=None)
