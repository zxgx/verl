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

These target the packed (remove-padding) MTP training path in
``verl/models/transformers/mtp/online.py``:

1. ``test_sample_ends_bounds_match_old_geometry`` -- the optimized
   ``_packed_sample_ends`` bounds check is identical to the previous
   ``rel_pos < seg_len - label_off`` formulation (CPU, regression for the
   geometry clean-up).
2. ``test_partition_positions_disjoint_and_complete`` -- the strided SP anchor
   partition is disjoint, complete, and falls back to replication for short
   sequences (CPU).
3. ``test_sp_partition_gradient_equivalence_cpu`` -- under the anchor-partition
   SP scheme ``mean_over_sp(grad(loss_r))`` equals the single-rank full-batch MTP
   gradient and SP-reduced metrics match the full-batch metrics, exercised with a
   CPU stand-in module over a gloo group (no GPU needed).
4. ``test_sp_partition_gradient_equivalence_gpu`` -- the same equivalence with the
   real :class:`Qwen3_5MTPModule` (flash-attn) over an nccl group (>= 2 GPUs).
5. EP / MoE fail-closed guards.

The SP tests simulate FSDP's mean-reduction over the ``dp_shard x sp`` mesh by
all-reducing the (replicated) draft gradients and dividing by the world size.
"""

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

    def forward(self, next_embedding, target_hidden, cu_seqlens, max_seqlen, position_ids=None):
        x = self.fc(torch.cat([self.pre_e(next_embedding), self.pre_h(target_hidden)], dim=-1))
        return self.proj(torch.tanh(x))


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
# 2. strided SP partition (CPU)                                               #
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


def test_partition_positions_replicates_when_too_short():
    arange = torch.arange(3)
    m, partition_mode = _partition_positions(3, 4, 0, arange)  # total_nnz < sp_size
    assert m is None and partition_mode is False
    m, partition_mode = _partition_positions(18, 1, 0, torch.arange(18))  # sp off
    assert m is None and partition_mode is False


# --------------------------------------------------------------------------- #
# 3. SP-partition gradient equivalence (CPU, gloo)                            #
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

        # (b) anchor-partitioned SP run on this rank.
        mtp.zero_grad(set_to_none=True)
        loss_p, metrics_p = mtp_train_forward(
            sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **common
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


def _sp_gpu_worker(rank, world_size, port, num_steps):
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

        mtp.zero_grad(set_to_none=True)
        loss_p, metrics_p = mtp_train_forward(sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **common)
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
def test_sp_partition_gradient_equivalence_gpu(num_steps):
    world_size = 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_sp_gpu_worker, args=(world_size, port, num_steps), nprocs=world_size, join=True)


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
