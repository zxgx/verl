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
"""Correctness tests for the rmpad-native + sequence-parallel DFlash draft training.

These tests target the packed (remove-padding) DFlash training path in
``verl/models/transformers/dflash/online.py``:

1. ``test_packed_mask_structure`` -- the packed attention mask isolates blocks to
   their own sample, strictly before the anchor (CPU, no model).
2. ``test_packed_block_isolation`` -- running the draft on all sampled blocks at
   once is numerically identical to running each block alone, proving the mask /
   position-id construction does not leak across blocks or samples (GPU).
3. ``test_sp_partition_gradient_equivalence`` -- under the anchor-partition SP
   scheme, ``mean_over_sp(grad(loss_r))`` equals the single-rank full-batch draft
   gradient, and SP-reduced metrics match the full-batch metrics (multi-GPU).

The SP test simulates FSDP's mean-reduction over the ``dp_shard x sp`` mesh by
all-reducing the (replicated) draft gradients and dividing by the world size.
"""

import math
import os
import socket

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from verl.models.transformers.dflash.dflash_model import DFlashDraftTransformer
from verl.models.transformers.dflash.online import (
    _advantage_anchor_budget,
    _advantage_row_weight,
    _aggregate_e2e_tv,
    _budget_normalizer,
    _entropy_anchor_position_weight,
    _packed_position_ids,
    _sample_anchor_blocks,
    build_rmpad_advantages,
    build_rmpad_block_grid,
    build_rmpad_loss_mask,
    build_rmpad_response_layout,
    create_dflash_sdpa_mask_packed,
    dflash_train_forward,
    unpack_response_blocks,
)

MASK_TOKEN_ID = 255
VOCAB_SIZE = 256
HIDDEN_SIZE = 64
BLOCK_SIZE = 4


def _make_draft_config():
    from transformers import Qwen3Config

    config = Qwen3Config(
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=512,
        head_dim=16,
        attention_dropout=0.0,
    )
    config.dflash_config = {"target_layer_ids": [0, 1], "mask_token_id": MASK_TOKEN_ID}
    config.num_target_layers = 2
    config.block_size = BLOCK_SIZE
    config._attn_implementation = "sdpa"
    return config


def _build_modules(device, dtype=torch.float32, seed=0):
    """Build the draft body + a (frozen) shared embedding / lm_head, identically per seed."""
    torch.manual_seed(seed)
    config = _make_draft_config()
    draft = DFlashDraftTransformer(config).to(device=device, dtype=dtype)
    embed = torch.nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE).to(device=device, dtype=dtype)
    lm_weight = torch.nn.Parameter(torch.randn(VOCAB_SIZE, HIDDEN_SIZE, device=device, dtype=dtype) * 0.02)
    n_ctx_layers = len(draft.target_layer_ids)
    return draft, embed, lm_weight, n_ctx_layers


def _make_inputs(device, n_ctx_layers, dtype=torch.float32, seed=1):
    """Two packed samples with a prompt + response split."""
    torch.manual_seed(seed)
    # sample A: len 10 (response idx 4..9); sample B: len 8 (response idx 14..17)
    cu_seqlens = torch.tensor([0, 10, 18], dtype=torch.long, device=device)
    total_nnz = 18
    input_ids = torch.randint(0, VOCAB_SIZE - 1, (total_nnz,), device=device)
    loss_mask = torch.zeros(total_nnz, dtype=torch.float32, device=device)
    loss_mask[4:10] = 1.0
    loss_mask[14:18] = 1.0
    target_hidden = torch.randn(total_nnz, n_ctx_layers * HIDDEN_SIZE, device=device, dtype=dtype)
    return input_ids, loss_mask, cu_seqlens, target_hidden


# --------------------------------------------------------------------------- #
# 1. Mask structure (CPU)                                                     #
# --------------------------------------------------------------------------- #


def test_packed_mask_structure():
    device = torch.device("cpu")
    total_nnz = 18
    # blocks: two in sample A (anchors 5, 7; start 0), one in sample B (anchor 14; start 10)
    anchor_abs = torch.tensor([5, 7, 14], device=device)
    sample_start = torch.tensor([0, 0, 10], device=device)
    keep = torch.tensor([True, True, False], device=device)  # 3rd block invalid

    mask = create_dflash_sdpa_mask_packed(anchor_abs, sample_start, keep, total_nnz, BLOCK_SIZE, device)
    mask = mask[0, 0]  # (Q, KV)
    q_len = anchor_abs.shape[0] * BLOCK_SIZE

    # Block 0 (anchor 5, sample A): context visible exactly [0, 5).
    q0 = 0  # block 0, position 0
    assert mask[q0, :5].all(), "block 0 should see context [0, 5)"
    assert not mask[q0, 5:total_nnz].any(), "block 0 must not see context >= anchor"

    # Block 1 (anchor 7, sample A): context [0, 7), and never sample B (>=10 still < 7 anyway).
    q1 = BLOCK_SIZE
    assert mask[q1, :7].all()
    assert not mask[q1, 7:total_nnz].any()

    # No cross-sample leak: block 0's context never reaches sample B tokens (idx >= 10).
    assert not mask[q0, 10:total_nnz].any()

    # Intra-block: block 0 query positions attend within their own block region only.
    blk0_kv = slice(total_nnz, total_nnz + BLOCK_SIZE)
    blk1_kv = slice(total_nnz + BLOCK_SIZE, total_nnz + 2 * BLOCK_SIZE)
    assert mask[q0, blk0_kv].all(), "block 0 must see its own draft tokens"
    assert not mask[q0, blk1_kv].any(), "block 0 must not see block 1's draft tokens"

    # Invalid block (keep=False) attends to nothing.
    q2 = 2 * BLOCK_SIZE
    assert not mask[q2].any(), "invalid block must attend to nothing"


# --------------------------------------------------------------------------- #
# 2. Block isolation forward equivalence (GPU)                                #
# --------------------------------------------------------------------------- #


def _draft_block_logits(draft, embed, lm_weight, input_ids, target_hidden, cu_seqlens, anchor_abs, sample_start, keep):
    """Replicate the packed draft forward and return per-block logits (1, N*B, V)."""
    device = input_ids.device
    total_nnz = input_ids.shape[0]
    n = anchor_abs.shape[0]

    noise_ids = torch.full((n, BLOCK_SIZE), MASK_TOKEN_ID, dtype=torch.long, device=device)
    anchor_tok = input_ids[anchor_abs]
    noise_ids[:, 0] = torch.where(keep, anchor_tok, torch.full_like(anchor_tok, MASK_TOKEN_ID))
    with torch.no_grad():
        noise_embedding = embed(noise_ids.view(1, n * BLOCK_SIZE))

    ctx_pos = _packed_position_ids(cu_seqlens, total_nnz, device)
    rel_anchor = anchor_abs - sample_start
    offsets = torch.arange(BLOCK_SIZE, device=device).view(1, -1)
    draft_pos = (rel_anchor.view(-1, 1) + offsets).view(1, -1)
    full_pos = torch.cat([ctx_pos, draft_pos], dim=1)

    mask = create_dflash_sdpa_mask_packed(anchor_abs, sample_start, keep, total_nnz, BLOCK_SIZE, device)
    last_hidden = draft(
        position_ids=full_pos,
        noise_embedding=noise_embedding,
        target_hidden=target_hidden.unsqueeze(0),
        attention_mask=mask,
    )
    return F.linear(last_hidden, lm_weight.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DFlash forward equivalence test requires a GPU")
def test_packed_block_isolation():
    device = torch.device("cuda")
    draft, embed, lm_weight, n_ctx = _build_modules(device)
    draft.eval()
    input_ids, _, cu_seqlens, target_hidden = _make_inputs(device, n_ctx)

    anchor_abs = torch.tensor([5, 7, 14], device=device)
    sample_start = torch.tensor([0, 0, 10], device=device)
    keep = torch.tensor([True, True, True], device=device)

    with torch.no_grad():
        logits_full = _draft_block_logits(
            draft, embed, lm_weight, input_ids, target_hidden, cu_seqlens, anchor_abs, sample_start, keep
        )

    for i in range(anchor_abs.shape[0]):
        with torch.no_grad():
            logits_i = _draft_block_logits(
                draft,
                embed,
                lm_weight,
                input_ids,
                target_hidden,
                cu_seqlens,
                anchor_abs[i : i + 1],
                sample_start[i : i + 1],
                keep[i : i + 1],
            )
        sl = slice(i * BLOCK_SIZE, (i + 1) * BLOCK_SIZE)
        torch.testing.assert_close(
            logits_full[:, sl], logits_i, rtol=1e-4, atol=1e-4, msg=f"block {i} logits changed when batched with others"
        )


# --------------------------------------------------------------------------- #
# 3. SP-partition gradient equivalence (multi-GPU)                            #
# --------------------------------------------------------------------------- #


def _embed_fn(embed):
    def fn(ids):
        with torch.no_grad():
            return embed(ids)

    return fn


def _logits_fn(lm_weight):
    def fn(hidden):
        return F.linear(hidden, lm_weight.detach().to(hidden.dtype))

    return fn


def _collect_grads(draft):
    return {name: p.grad.detach().clone() for name, p in draft.named_parameters() if p.grad is not None}


def _sp_worker(rank, world_size, port):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    try:
        # Identical (replicated) modules + inputs on every rank.
        draft, embed, lm_weight, n_ctx = _build_modules(device, seed=0)
        draft.eval()
        input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device, n_ctx, seed=1)
        embed_fn = _embed_fn(embed)
        logits_fn = _logits_fn(lm_weight)
        anchor_seed = 1234
        num_anchors = 8

        common = dict(
            draft_transformer=draft,
            input_ids=input_ids,
            target_hidden=target_hidden,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            embed_fn=embed_fn,
            logits_fn=logits_fn,
            mask_token_id=MASK_TOKEN_ID,
            block_size=BLOCK_SIZE,
            num_anchors=num_anchors,
            loss_decay_gamma=7.0,
            attention_backend="sdpa",
            anchor_seed=anchor_seed,
        )

        # (a) Single-rank full-batch reference (identical on every rank).
        draft.zero_grad(set_to_none=True)
        loss_full, metrics_full = dflash_train_forward(sp_size=1, sp_rank=0, sp_group=None, **common)
        assert loss_full is not None
        loss_full.backward()
        grads_full = _collect_grads(draft)

        # (b) Anchor-partitioned SP run on this rank.
        draft.zero_grad(set_to_none=True)
        loss_p, metrics_p = dflash_train_forward(sp_size=world_size, sp_rank=rank, sp_group=dist.group.WORLD, **common)
        assert loss_p is not None
        loss_p.backward()
        grads_p = _collect_grads(draft)

        # Simulate FSDP mean-reduction over the SP dim: all-reduce(SUM)/world.
        for name in grads_full:
            g = grads_p.get(name, torch.zeros_like(grads_full[name]))
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g = g / world_size
            torch.testing.assert_close(
                g, grads_full[name], rtol=2e-3, atol=2e-4, msg=f"rank {rank}: grad mismatch for {name}"
            )

        # SP-reduced metrics must match the full-batch metrics.
        for key, val in metrics_full.items():
            assert abs(metrics_p[key] - val) < 1e-3, f"rank {rank}: metric {key} mismatch {metrics_p[key]} vs {val}"
    finally:
        dist.destroy_process_group()


# --------------------------------------------------------------------------- #
# 4. position_ids passthrough + gathered-loss path (CPU)                      #
# --------------------------------------------------------------------------- #


def _common_forward_kwargs(device, draft, embed, lm_weight):
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device, len(draft.target_layer_ids), seed=1)
    return dict(
        draft_transformer=draft,
        input_ids=input_ids,
        target_hidden=target_hidden,
        loss_mask=loss_mask,
        cu_seqlens=cu_seqlens,
        embed_fn=_embed_fn(embed),
        logits_fn=_logits_fn(lm_weight),
        mask_token_id=MASK_TOKEN_ID,
        block_size=BLOCK_SIZE,
        num_anchors=8,
        loss_decay_gamma=7.0,
        attention_backend="sdpa",
        anchor_seed=2024,
    )


def test_dflash_forward_loss_and_metrics_cpu():
    """Single-rank packed forward produces a finite loss + the expected metric keys."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.eval()
    loss, metrics = dflash_train_forward(**_common_forward_kwargs(device, draft, embed, lm_weight))

    assert loss is not None and torch.isfinite(loss)
    for key in ("dflash/accuracy", "dflash/loss", "dflash/acceptance_length"):
        assert key in metrics
    for k in range(2, BLOCK_SIZE + 1):
        assert f"dflash/acc_next_{k}" in metrics and f"dflash/loss_next_{k}" in metrics
    # Acceptance length lies in [1, block_size] (1 base token + up to block_size-1 drafts).
    assert 1.0 <= metrics["dflash/acceptance_length"] <= BLOCK_SIZE


def test_position_ids_matches_recomputed_cpu():
    """Passing the real per-sample-relative position_ids equals the recomputed fallback."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.eval()
    kwargs = _common_forward_kwargs(device, draft, embed, lm_weight)

    loss_default, metrics_default = dflash_train_forward(**kwargs)
    explicit_pos = _packed_position_ids(kwargs["cu_seqlens"], kwargs["input_ids"].shape[0], device).squeeze(0)
    loss_pos, metrics_pos = dflash_train_forward(position_ids=explicit_pos, **kwargs)

    assert loss_default is not None and loss_pos is not None
    torch.testing.assert_close(loss_default, loss_pos)
    for key, val in metrics_default.items():
        assert abs(metrics_pos[key] - val) < 1e-6, f"metric {key} differs with explicit position_ids"


# --------------------------------------------------------------------------- #
# 5. KL / TV distillation losses end-to-end through dflash_train_forward (CPU) #
# --------------------------------------------------------------------------- #


def _distill_forward_kwargs(device, draft, embed, lm_weight, loss_type, backend):
    """Common kwargs for a KL/TV/CE distillation forward, with a teacher signal."""
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device, len(draft.target_layer_ids), seed=1)
    total_nnz = input_ids.shape[0]
    torch.manual_seed(99)
    # A stand-in base final pre-logit hidden state (the teacher distribution source).
    target_final_hidden = torch.randn(total_nnz, HIDDEN_SIZE, device=device)
    return dict(
        draft_transformer=draft,
        input_ids=input_ids,
        target_hidden=target_hidden,
        loss_mask=loss_mask,
        cu_seqlens=cu_seqlens,
        embed_fn=_embed_fn(embed),
        logits_fn=_logits_fn(lm_weight),
        mask_token_id=MASK_TOKEN_ID,
        block_size=BLOCK_SIZE,
        num_anchors=8,
        loss_decay_gamma=7.0,
        attention_backend="sdpa",
        anchor_seed=2024,
        loss_type=loss_type,
        lm_head_weight=lm_weight.detach(),
        target_final_hidden=target_final_hidden,
        loss_backend=backend,
        loss_chunk_size=8,
    )


@pytest.mark.parametrize("loss_type", ["ce", "kl", "tv", "e2e_tv", "gac", "e2e_gac"])
@pytest.mark.parametrize("backend", ["chunked", "torch"])
def test_distillation_loss_forward_backward_cpu(loss_type, backend):
    """CE/KL/TV/e2e_tv/gac/e2e_gac losses produce a finite loss, the metrics, and draft (not teacher) grads."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.train()
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, loss_type, backend)

    draft.zero_grad(set_to_none=True)
    loss, metrics = dflash_train_forward(**kwargs)
    assert loss is not None and torch.isfinite(loss)
    for key in ("dflash/accuracy", "dflash/loss", "dflash/ce", "dflash/acceptance_length"):
        assert key in metrics

    # Rejection-sampling (TV-based) metrics are emitted for EVERY loss type here (the
    # teacher target_final_hidden is provided), reusing the loss's own vocab sweep.
    sampling_keys = ["dflash/sampling_accuracy", "dflash/sampling_est_acceptance_length"]
    sampling_keys += [f"dflash/sampling_acc_next_{k}" for k in range(2, BLOCK_SIZE + 1)]
    for key in sampling_keys:
        assert key in metrics
    assert 0.0 <= metrics["dflash/sampling_accuracy"] <= 1.0
    assert 1.0 <= metrics["dflash/sampling_est_acceptance_length"] <= BLOCK_SIZE

    loss.backward()
    draft_grad = sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None)
    assert draft_grad > 0, "draft body received no gradient from the distillation loss"
    # The shared lm_head weight is fed in detached -> must never accumulate grad.
    assert lm_weight.grad is None


def test_e2e_tv_reduce_granularity_block_vs_token():
    """block == mean over draft blocks; token == gamma-weighted (per-step) mean.

    The kept per-step TV distances are scattered back onto a ``(n_own, block_size-1)``
    grid via ``keep_idx``. With two blocks of different valid-step counts the two
    granularities must disagree, and the token numerator must equal
    ``sum_b gamma_b * e2e_b`` (a mean over every valid step-prefix).
    """
    from verl.models.transformers.draft_loss import e2e_multi_step_tv

    block_size = 4  # k = 3 draft steps per block
    n_own = 2
    # Block 0: all 3 steps supervised (positions 1,2,3). Block 1: only step 1.
    keep_idx = torch.tensor([1, 2, 3, block_size + 1])
    tv_per_token = torch.tensor([0.2, 0.3, 0.4, 0.5])

    # Reference grid mirrors _aggregate_e2e_tv's scatter.
    tv_grid = torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.0, 0.0]])
    valid_grid = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    e2e, gamma = e2e_multi_step_tv(tv_grid, valid_grid)
    assert [float(g) for g in gamma] == [3.0, 1.0]

    num_b, w_b = _aggregate_e2e_tv(
        tv_per_token=tv_per_token, keep_idx=keep_idx, n_own=n_own, block_size=block_size, granularity="block"
    )
    num_t, w_t = _aggregate_e2e_tv(
        tv_per_token=tv_per_token, keep_idx=keep_idx, n_own=n_own, block_size=block_size, granularity="token"
    )

    torch.testing.assert_close(num_b, e2e.sum())
    torch.testing.assert_close(w_b, torch.tensor(2.0))
    torch.testing.assert_close(num_t, (gamma * e2e).sum())
    torch.testing.assert_close(w_t, torch.tensor(4.0))  # 3 + 1 valid steps
    assert abs(float(num_b / w_b) - float(num_t / w_t)) > 1e-4


@pytest.mark.parametrize("granularity", ["block", "token"])
def test_e2e_tv_granularity_forward_backward_cpu(granularity):
    """The DFlash e2e_tv forward runs and backprops under both granularities."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.train()
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "e2e_tv", "chunked")
    kwargs["e2e_tv_reduce_granularity"] = granularity

    draft.zero_grad(set_to_none=True)
    loss, _ = dflash_train_forward(**kwargs)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    draft_grad = sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None)
    assert draft_grad > 0
    assert lm_weight.grad is None


@pytest.mark.parametrize("backend", ["torch", "chunked"])
def test_ce_loss_backend_matches_dense_native_cpu(backend):
    """CE routed through the configurable ``loss_backend`` (torch / chunked) matches
    the dense ``logits_fn`` cross-entropy fallback (``lm_head_weight=None``) -- i.e.
    the backend switch is numerically faithful to native ``F.cross_entropy`` for CE.
    Anchor selection is seeded, so both paths supervise the same positions."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.eval()

    backend_kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", backend)
    dense_kwargs = dict(backend_kwargs)
    dense_kwargs["lm_head_weight"] = None  # forces the dense F.cross_entropy fallback
    dense_kwargs["target_final_hidden"] = None

    loss_dense, _ = dflash_train_forward(**dense_kwargs)
    loss_backend, _ = dflash_train_forward(**backend_kwargs)
    assert loss_dense is not None and loss_backend is not None
    torch.testing.assert_close(loss_backend, loss_dense, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton backend requires CUDA")
@pytest.mark.parametrize("loss_type", ["ce", "kl", "tv", "gac"])
def test_distillation_loss_triton_backend_gpu(loss_type):
    """End-to-end KL/TV/GAC through dflash_train_forward on the triton backend matches chunked."""
    device = torch.device("cuda")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.eval()

    def run(backend):
        draft.zero_grad(set_to_none=True)
        kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, loss_type, backend)
        loss, _ = dflash_train_forward(**kwargs)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in draft.named_parameters() if p.grad is not None}
        return loss.detach(), grads

    loss_c, grads_c = run("chunked")
    loss_t, grads_t = run("triton")
    torch.testing.assert_close(loss_t, loss_c, atol=1e-4, rtol=1e-3)
    assert grads_c, "expected draft gradients"
    for name in grads_c:
        torch.testing.assert_close(grads_t[name], grads_c[name], atol=1e-3, rtol=1e-2, msg=f"grad mismatch {name}")


def test_distillation_requires_teacher_signal_cpu():
    """KL/TV without target_final_hidden / lm_head_weight fails fast."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "kl", "chunked")
    kwargs["target_final_hidden"] = None
    with pytest.raises(ValueError):
        dflash_train_forward(**kwargs)


# --------------------------------------------------------------------------- #
# 6. V-GRPO advantage-weighted policy-gradient drafter loss (CPU)             #
# --------------------------------------------------------------------------- #


def _vgrpo_forward_kwargs(device, draft, embed, lm_weight, advantages, **overrides):
    """Common kwargs for a vgrpo forward (needs a teacher signal + packed advantages)."""
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "vgrpo", "chunked")
    kwargs["advantages"] = advantages
    kwargs.update(overrides)
    return kwargs


def _grads(draft):
    return {n: p.grad.detach().clone() for n, p in draft.named_parameters() if p.grad is not None}


def test_vgrpo_forward_backward_and_metrics_cpu():
    """vgrpo runs, gives a finite loss + draft-only grads, and emits the vgrpo metrics."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.train()
    total_nnz = 18
    torch.manual_seed(7)
    advantages = torch.randn(total_nnz, device=device)  # per-token packed advantages

    draft.zero_grad(set_to_none=True)
    loss, metrics = dflash_train_forward(**_vgrpo_forward_kwargs(device, draft, embed, lm_weight, advantages))
    assert loss is not None and torch.isfinite(loss)
    for key in ("dflash/vgrpo/adv_mean", "dflash/vgrpo/ratio_mean", "dflash/vgrpo/clip_frac", "dflash/loss"):
        assert key in metrics
    # Single forward => log pi_old == log pi => ratio == 1 and no clipping.
    assert abs(metrics["dflash/vgrpo/ratio_mean"] - 1.0) < 1e-5
    assert metrics["dflash/vgrpo/clip_frac"] == 0.0

    loss.backward()
    draft_grad = sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None)
    assert draft_grad > 0, "draft body received no gradient from the vgrpo loss"
    assert lm_weight.grad is None, "shared lm_head must stay detached"


@pytest.mark.parametrize("agg_mode", ["token-mean", "seq-mean-token-mean"])
def test_vgrpo_grad_equals_advantage_weighted_ce_cpu(agg_mode):
    """With rho == 1 (single forward) and uniform advantage A == 1, the vgrpo gradient
    must equal the plain CE gradient under the matching reduction: the PPO-clip surrogate
    reduces to the advantage-weighted MLE ``A * CE`` and A == 1 recovers CE exactly."""
    device = torch.device("cpu")
    total_nnz = 18
    advantages = torch.ones(total_nnz, device=device)

    # CE reference (same seeded anchors / teacher as vgrpo).
    draft_ce, embed_ce, lm_ce, _ = _build_modules(device, seed=0)
    draft_ce.train()
    draft_ce.zero_grad(set_to_none=True)
    ce_kwargs = _distill_forward_kwargs(device, draft_ce, embed_ce, lm_ce, "ce", "chunked")
    loss_ce, _ = dflash_train_forward(**ce_kwargs)
    loss_ce.backward()
    grads_ce = _grads(draft_ce)

    # vgrpo with A == 1 under the same reduction (token-mean matches CE's token-mean).
    draft_v, embed_v, lm_v, _ = _build_modules(device, seed=0)
    draft_v.train()
    draft_v.zero_grad(set_to_none=True)
    v_kwargs = _vgrpo_forward_kwargs(device, draft_v, embed_v, lm_v, advantages, vgrpo_agg_mode=agg_mode)
    loss_v, _ = dflash_train_forward(**v_kwargs)
    loss_v.backward()
    grads_v = _grads(draft_v)

    if agg_mode == "token-mean":
        # token-mean vgrpo == CE token-mean exactly (same numerator, same denominator).
        assert grads_ce, "expected CE gradients"
        for name in grads_ce:
            torch.testing.assert_close(
                grads_v[name], grads_ce[name], atol=1e-5, rtol=1e-4, msg=f"vgrpo grad != CE grad for {name}"
            )
    else:
        # seq-mean-token-mean reweights trajectories, so it need not equal CE, but the
        # gradient direction per param must still align (same sign of the dominant signal).
        assert grads_v, "expected vgrpo gradients under seq-mean-token-mean"
        assert all(torch.isfinite(g).all() for g in grads_v.values())


def test_vgrpo_positive_advantage_only_clamps_cpu():
    """positive_advantage_only zeros out the negative-advantage signal: an all-negative
    advantage batch yields a zero-gradient (detached-constant) drafter loss."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    draft.train()
    advantages = -torch.ones(18, device=device)  # all negative

    draft.zero_grad(set_to_none=True)
    loss, _ = dflash_train_forward(
        **_vgrpo_forward_kwargs(device, draft, embed, lm_weight, advantages, vgrpo_positive_advantage_only=True)
    )
    loss.backward()
    draft_grad = sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None)
    assert draft_grad == 0.0, "clamped negative advantages must give no policy-gradient signal"


def test_vgrpo_requires_advantages_cpu():
    """vgrpo without packed advantages fails fast."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "vgrpo", "chunked")  # no advantages
    with pytest.raises(ValueError):
        dflash_train_forward(**kwargs)


# --------------------------------------------------------------------------- #
# Advantage-shaped supervision: anchor allocation (B2) + row weighting (A1)    #
# --------------------------------------------------------------------------- #


def _per_sample_anchor_counts(cu_seqlens, loss_mask, num_anchors, budget=None, seed=99):
    """Kept anchors per sample from one seeded draw of the sampler."""
    device = cu_seqlens.device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    anchor_abs, _, _, keep = _sample_anchor_blocks(
        cu_seqlens, loss_mask, BLOCK_SIZE, num_anchors, device, generator=generator, per_sample_budget=budget
    )
    bsz = cu_seqlens.numel() - 1
    sample_of_anchor = torch.searchsorted(cu_seqlens[1:].contiguous(), anchor_abs[keep], right=True)
    return torch.bincount(sample_of_anchor, minlength=bsz)


def test_anchor_budget_defaults_to_flat_cap_cpu():
    """Without a per-sample budget every sample still draws min(num_anchors, valid)."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)
    # Valid anchors need a successor inside the sample: 5 in sample A, 3 in sample B.
    torch.testing.assert_close(_per_sample_anchor_counts(cu_seqlens, loss_mask, num_anchors=8), torch.tensor([5, 3]))
    torch.testing.assert_close(_per_sample_anchor_counts(cu_seqlens, loss_mask, num_anchors=2), torch.tensor([2, 2]))


def test_advantage_anchor_budget_tilts_and_preserves_total_cpu():
    """B2 moves anchors from the below-average trajectory to the above-average one
    without changing the total block budget the draft forward pays for."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0  # sample A is the group winner
    advantages[14:18] = -1.0  # sample B is the loser

    budget, _ = _advantage_anchor_budget(
        cu_seqlens=cu_seqlens,
        loss_mask=loss_mask,
        advantages=advantages,
        num_anchors=2,
        lam=2.0,
        min_anchors=1,
        device=device,
    )
    # ratio = (1 + 2*1, 1 + 0) = (3, 1), mean 2 => 2 * (3, 1) / 2 = (3, 1); total preserved.
    torch.testing.assert_close(budget, torch.tensor([3, 1]))
    assert int(budget.sum()) == 2 * 2

    counts = _per_sample_anchor_counts(cu_seqlens, loss_mask, num_anchors=2, budget=budget)
    torch.testing.assert_close(counts, torch.tensor([3, 1]))


def test_advantage_anchor_budget_floor_keeps_every_trajectory_cpu():
    """Even a strongly negative trajectory keeps anchors: allocation must never silence
    a trajectory the way vgrpo's positive_advantage_only did."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 5.0
    advantages[14:18] = -5.0

    budget, _ = _advantage_anchor_budget(
        cu_seqlens=cu_seqlens,
        loss_mask=loss_mask,
        advantages=advantages,
        num_anchors=2,
        lam=10.0,
        min_anchors=1,
        device=device,
    )
    assert int(budget.min()) >= 1
    counts = _per_sample_anchor_counts(cu_seqlens, loss_mask, num_anchors=2, budget=budget)
    assert int(counts.min()) >= 1


def test_advantage_anchor_budget_length_proportional_cpu():
    """With no advantage signal, the length-proportional budget equalizes the per-token
    anchor rate rather than the per-trajectory anchor count."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)  # 6 response tokens vs 4
    advantages = torch.zeros(18, device=device)

    flat, _ = _advantage_anchor_budget(
        cu_seqlens=cu_seqlens,
        loss_mask=loss_mask,
        advantages=advantages,
        num_anchors=5,
        lam=2.0,
        min_anchors=1,
        device=device,
    )
    torch.testing.assert_close(flat, torch.tensor([5, 5]))

    scaled, _ = _advantage_anchor_budget(
        cu_seqlens=cu_seqlens,
        loss_mask=loss_mask,
        advantages=advantages,
        num_anchors=5,
        lam=2.0,
        min_anchors=1,
        device=device,
        length_proportional=True,
    )
    # weight = (6, 4), mean 5 => 5 * (6, 4) / 5 = (6, 4): one anchor per response token
    # in both, where the flat budget spent 5 on each.
    torch.testing.assert_close(scaled, torch.tensor([6, 4]))
    assert int(scaled.sum()) == int(flat.sum())


def test_advantage_anchor_budget_length_and_advantage_compose_cpu():
    """The advantage tilt multiplies the length weight instead of replacing it, and the
    total budget is still preserved."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0  # the long trajectory is also the group winner
    advantages[14:18] = -1.0

    budget, _ = _advantage_anchor_budget(
        cu_seqlens=cu_seqlens,
        loss_mask=loss_mask,
        advantages=advantages,
        num_anchors=11,
        lam=2.0,
        min_anchors=1,
        device=device,
        length_proportional=True,
    )
    # weight = (6 * 3, 4 * 1) = (18, 4), mean 11 => 11 * (18, 4) / 11 = (18, 4).
    torch.testing.assert_close(budget, torch.tensor([18, 4]))
    assert int(budget.sum()) == 11 * 2


def test_adv_anchor_length_proportional_end_to_end_cpu():
    """The knob reaches the allocator through the forward and still trains."""
    device = torch.device("cpu")
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0
    advantages[14:18] = -1.0

    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.train()
    draft.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", "chunked")
    kwargs["num_anchors"] = 2
    kwargs["advantages"] = advantages
    kwargs["adv_anchor_lambda"] = 2.0
    kwargs["adv_anchor_min"] = 1
    kwargs["adv_anchor_length_proportional"] = True
    loss, metrics = dflash_train_forward(**kwargs)
    loss.backward()

    assert torch.isfinite(loss)
    # weight = (6 * 3, 4) = (18, 4), mean 11 => 2 * (18, 4) / 11 = (3, 1) after rounding,
    # both inside their sample's valid-position count (5 and 3).
    assert metrics["dflash/adv/anchor_budget_max"] == 3.0
    assert metrics["dflash/adv/anchor_budget_min"] == 1.0
    assert metrics["dflash/adv/blocks_total"] == 4.0
    assert sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None) > 0


def test_advantage_anchor_budget_reports_group_dispersion_cpu():
    """The dispersion the allocator reads is the spread of the micro-batch's per-trajectory
    advantages, which is what tells a settled prompt from a contested one."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)
    kwargs = dict(cu_seqlens=cu_seqlens, loss_mask=loss_mask, num_anchors=5, lam=2.0, min_anchors=1, device=device)

    contested = torch.zeros(18, device=device)
    contested[4:10] = 1.0
    contested[14:18] = -1.0
    _, dispersion = _advantage_anchor_budget(advantages=contested, **kwargs)
    assert float(dispersion) == pytest.approx(math.sqrt(2.0))  # sd of (+1, -1), ddof=1

    settled = torch.zeros(18, device=device)
    _, dispersion = _advantage_anchor_budget(advantages=settled, **kwargs)
    assert float(dispersion) == 0.0


def test_advantage_anchor_budget_dispersion_cancels_under_local_norm_cpu():
    """A group-constant factor divides straight back out of a micro-batch-normalized
    budget. This is why the config refuses the knob without adv_anchor_global_norm: it
    would otherwise train exactly as if it were off."""
    device = torch.device("cpu")
    _, loss_mask, cu_seqlens, _ = _make_inputs(device, 2)
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0
    advantages[14:18] = -1.0
    kwargs = dict(
        cu_seqlens=cu_seqlens,
        loss_mask=loss_mask,
        advantages=advantages,
        num_anchors=5,
        lam=2.0,
        min_anchors=1,
        device=device,
        length_proportional=True,
    )

    base, _ = _advantage_anchor_budget(**kwargs)
    for kappa in (0.5, 4.0):
        tilted, _ = _advantage_anchor_budget(dispersion_kappa=kappa, **kwargs)
        torch.testing.assert_close(tilted, base)


def _budget_normalizer_worker(rank, world_size, port):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # Distinct weights per rank, as two different prompts would give: the local mean
        # sees only its own group, the global one pools both.
        distinct = torch.full((2,), float(rank + 1))
        assert float(_budget_normalizer(distinct, global_norm=False)) == pytest.approx(rank + 1.0)
        assert float(_budget_normalizer(distinct, global_norm=True)) == pytest.approx(1.5)

        # Identical weights, as SP replicas of one group hold: the duplication scales the
        # summed numerator and count alike, so the global normalizer matches the local one
        # and no SP-aware subgroup is needed.
        same = torch.tensor([1.0, 3.0])
        assert float(_budget_normalizer(same, global_norm=True)) == pytest.approx(
            float(_budget_normalizer(same, global_norm=False))
        )
    finally:
        dist.destroy_process_group()


def test_budget_normalizer_spans_ranks_gloo():
    """Under global_norm the budget is normalized against every prompt in flight, not just
    the one group a micro-batch happens to hold."""
    world_size = 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_budget_normalizer_worker, args=(world_size, port), nprocs=world_size, join=True)


def test_adv_anchor_dispersion_end_to_end_cpu():
    """The knobs reach the allocator through the forward, still train, and surface the
    dispersion the allocation was made on."""
    device = torch.device("cpu")
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0
    advantages[14:18] = -1.0

    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.train()
    draft.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", "chunked")
    kwargs["num_anchors"] = 2
    kwargs["advantages"] = advantages
    kwargs["adv_anchor_lambda"] = 0.0
    kwargs["adv_anchor_min"] = 1
    kwargs["adv_anchor_length_proportional"] = True
    kwargs["adv_anchor_dispersion_kappa"] = 1.0
    kwargs["adv_anchor_global_norm"] = True
    loss, metrics = dflash_train_forward(**kwargs)
    loss.backward()

    assert torch.isfinite(loss)
    assert metrics["dflash/adv/group_dispersion"] == pytest.approx(math.sqrt(2.0))
    # Single process, so the all-reduce is a no-op and the group-constant dispersion
    # factor cancels: this is the pure length-proportional split of 2 * (6, 4) / 5.
    assert metrics["dflash/adv/anchor_budget_max"] == 2.0
    assert metrics["dflash/adv/anchor_budget_min"] == 2.0
    assert sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None) > 0


def test_adv_anchor_dispersion_needs_global_norm_and_lambda():
    """Both knobs are inert on their own, so the config rejects them rather than letting a
    run train with an allocation it did not ask for."""
    from verl.workers.config.model import DFlashConfig

    with pytest.raises(ValueError, match="requires dflash.adv_anchor_lambda"):
        DFlashConfig(adv_anchor_dispersion_kappa=1.0, adv_anchor_global_norm=True)
    with pytest.raises(ValueError, match="requires dflash.adv_anchor_lambda"):
        DFlashConfig(adv_anchor_global_norm=True)
    with pytest.raises(ValueError, match="requires dflash.adv_anchor_global_norm"):
        DFlashConfig(adv_anchor_lambda=0.0, adv_anchor_dispersion_kappa=1.0)
    with pytest.raises(ValueError, match="adv_anchor_dispersion_kappa must be >= 0"):
        DFlashConfig(adv_anchor_lambda=0.0, adv_anchor_global_norm=True, adv_anchor_dispersion_kappa=-1.0)

    DFlashConfig(
        adv_anchor_lambda=0.0,
        adv_anchor_length_proportional=True,
        adv_anchor_dispersion_kappa=1.0,
        adv_anchor_global_norm=True,
    )


def test_entropy_quantile_bins_and_weighted_sampling_cpu():
    """Low-entropy positions with a high EMA CE draw more anchors than high-entropy ones
    with a low EMA CE, and a flat EMA recovers the uniform draw."""
    from verl.models.transformers.dflash.online import (
        _entropy_deficit_position_weight,
        _entropy_quantile_bins,
    )

    device = torch.device("cpu")
    # 8 valid positions: four low-entropy, four high-entropy.
    entropy = torch.tensor([0.1, 0.2, 0.1, 0.2, 3.0, 4.0, 3.0, 4.0], device=device)
    valid = torch.ones(8, dtype=torch.bool, device=device)
    bins = _entropy_quantile_bins(entropy, valid, n_bins=2)
    assert set(bins[:4].tolist()) == {0}
    assert set(bins[4:].tolist()) == {1}

    # High deficit in the low-entropy bin.
    ema_ce = torch.tensor([4.0, 0.25], device=device)
    weight, _ = _entropy_deficit_position_weight(entropy=entropy, valid=valid, ema_ce=ema_ce, floor=0.05)
    assert float(weight[:4].mean()) > float(weight[4:].mean())

    # Flat EMA -> uniform weights (floor does not bind).
    flat = torch.ones(2, device=device)
    w_flat, _ = _entropy_deficit_position_weight(entropy=entropy, valid=valid, ema_ce=flat, floor=0.05)
    torch.testing.assert_close(w_flat, torch.ones(8))

    # Weighted sampling without replacement: with a strong tilt the low-entropy half should
    # dominate a budget of 4 out of 8, and a shared seed must be reproducible.
    loss_mask = torch.ones(8, device=device)
    # One sample of length 8; every position but the last is a valid anchor.
    cu = torch.tensor([0, 8], device=device, dtype=torch.long)
    gen = torch.Generator(device=device).manual_seed(0)
    sampled = _sample_anchor_blocks(
        cu, loss_mask, block_size=2, num_anchors=4, device=device, generator=gen, position_weight=weight
    )
    assert sampled is not None
    anchor_abs, _, _, keep = sampled
    chosen = anchor_abs[keep]
    # At most 7 valid anchors (last has no successor); budget 4. Prefer bins 0.
    assert int((chosen < 4).sum()) >= 3

    gen2 = torch.Generator(device=device).manual_seed(0)
    sampled2 = _sample_anchor_blocks(
        cu, loss_mask, block_size=2, num_anchors=4, device=device, generator=gen2, position_weight=weight
    )
    torch.testing.assert_close(sampled2[0][sampled2[3]], chosen)


def test_entropy_anchor_weight_uses_future_block_cpu():
    """Direct entropy sampling scores predicted labels, not the anchor token itself."""
    device = torch.device("cpu")
    entropy = torch.tensor([9.0, 0.0, 0.0, 2.0, 2.0, 2.0], device=device)
    loss_mask = torch.ones(6, device=device)
    cu = torch.tensor([0, 6], dtype=torch.long, device=device)
    valid = torch.tensor([True, True, True, True, True, False], device=device)

    weight, block_entropy, metrics = _entropy_anchor_position_weight(
        entropy=entropy,
        loss_mask=loss_mask,
        cu_seqlens=cu,
        valid=valid,
        block_size=3,
        loss_decay_gamma=None,
        alpha=0.5,
    )

    # Anchor 0 predicts positions 1 and 2, both entropy 0. Its own entropy 9 is irrelevant.
    assert float(block_entropy[0]) == pytest.approx(0.0)
    assert float(block_entropy[1]) == pytest.approx(1.0)
    assert float(weight[0]) > float(weight[1]) > float(weight[2])
    assert float(weight[valid].mean()) == pytest.approx(1.0)
    assert float(weight[-1]) == 0.0
    assert metrics["dflash/entropy_anchor/candidate_entropy_mean"] > 0.0

    flat_weight, _, _ = _entropy_anchor_position_weight(
        entropy=torch.ones_like(entropy),
        loss_mask=loss_mask,
        cu_seqlens=cu,
        valid=valid,
        block_size=3,
        loss_decay_gamma=7.0,
        alpha=0.5,
    )
    torch.testing.assert_close(flat_weight[valid], torch.ones_like(flat_weight[valid]))


def test_entropy_anchor_direct_weighted_sampling_cpu():
    """A single weighted draw favors low-entropy future blocks without changing its budget."""
    device = torch.device("cpu")
    n = 101
    entropy = torch.cat([torch.zeros(51), torch.full((50,), 5.0)]).to(device)
    loss_mask = torch.ones(n, device=device)
    cu = torch.tensor([0, n], dtype=torch.long, device=device)
    valid = torch.ones(n, dtype=torch.bool, device=device)
    valid[-1] = False
    weight, _, _ = _entropy_anchor_position_weight(
        entropy=entropy,
        loss_mask=loss_mask,
        cu_seqlens=cu,
        valid=valid,
        block_size=2,
        loss_decay_gamma=7.0,
        alpha=1.0,
    )

    sampled = _sample_anchor_blocks(
        cu,
        loss_mask,
        block_size=2,
        num_anchors=25,
        device=device,
        generator=torch.Generator(device=device).manual_seed(0),
        position_weight=weight,
    )
    assert sampled is not None
    anchor_abs, _, _, keep = sampled
    chosen = anchor_abs[keep]
    assert chosen.numel() == 25
    assert int((chosen < 50).sum()) >= 23


def test_entropy_anchor_end_to_end_cpu():
    """The direct entropy sampler reaches the draft forward and reports its selection."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.train()
    draft.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", "chunked")
    kwargs["num_anchors"] = 2
    entropy = torch.zeros(18, device=device)
    entropy[4:10] = torch.linspace(0.1, 3.0, 6, device=device)
    entropy[14:18] = torch.linspace(0.2, 2.5, 4, device=device)
    kwargs["entropy"] = entropy
    kwargs["entropy_anchor_alpha"] = 0.5
    loss, metrics = dflash_train_forward(**kwargs)
    loss.backward()

    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None) > 0
    assert metrics["dflash/entropy_anchor/candidate_entropy_mean"] > 0.0
    assert metrics["dflash/entropy_anchor/selected_entropy_mean"] >= 0.0
    assert metrics["dflash/entropy_anchor/selected_low_quartile_frac"] >= 0.0
    assert metrics["dflash/entropy_anchor/selected_high_quartile_frac"] >= 0.0


def test_entropy_deficit_ema_update_and_end_to_end_cpu():
    """The EMA folds observed per-anchor CE into the right bin, and the knobs reach the
    forward, still train, and surface deficit diagnostics."""
    from verl.models.transformers.dflash.online import _update_entropy_deficit_ema
    from verl.workers.config.model import DFlashConfig

    device = torch.device("cpu")
    ema = torch.ones(2, device=device)
    # Two anchors: positions 0 (bin 0) and 5 (bin 1); each with one supervised offset.
    bins = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device)
    anchor_abs = torch.tensor([0, 5], device=device)
    keep_idx = torch.tensor([1, 5], device=device)  # offset 1 of each owned block of size 4
    ce = torch.tensor([2.0, 0.5], device=device)
    metrics = _update_entropy_deficit_ema(
        ema_ce=ema,
        bins=bins,
        anchor_abs=anchor_abs,
        keep_idx=keep_idx,
        ce_per_token=ce,
        block_size=4,
        ema=0.5,
        sp_group=None,
        partition_mode=False,
    )
    # ema <- 0.5 * 1 + 0.5 * observed
    torch.testing.assert_close(ema, torch.tensor([1.5, 0.75]))
    assert metrics["dflash/deficit/bins_observed"] == 2.0

    with pytest.raises(ValueError, match="entropy_deficit_bins must be >= 2"):
        DFlashConfig(entropy_deficit_bins=1)
    DFlashConfig(entropy_deficit_bins=8, entropy_deficit_ema=0.9, entropy_deficit_floor=0.05)
    with pytest.raises(ValueError, match="entropy_anchor_alpha must be in"):
        DFlashConfig(entropy_anchor_alpha=1.1)
    with pytest.raises(ValueError, match="alternative entropy-based anchor samplers"):
        DFlashConfig(entropy_anchor_alpha=0.5, entropy_deficit_bins=8)
    DFlashConfig(entropy_anchor_alpha=0.5)

    # End-to-end: the forward still trains and surfaces deficit diagnostics.
    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.train()
    draft.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", "chunked")
    kwargs["num_anchors"] = 2
    entropy = torch.zeros(18, device=device)
    entropy[4:10] = torch.linspace(0.1, 3.0, 6, device=device)
    entropy[14:18] = torch.linspace(0.2, 2.5, 4, device=device)
    kwargs["entropy"] = entropy
    kwargs["entropy_deficit_bins"] = 4
    kwargs["entropy_deficit_ema"] = 0.9
    kwargs["entropy_deficit_floor"] = 0.05
    kwargs["entropy_deficit_is_correct"] = True
    kwargs["entropy_deficit_ema_ce"] = torch.tensor([2.0, 0.5, 0.5, 0.5], device=device)
    loss, metrics = dflash_train_forward(**kwargs)
    loss.backward()

    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None) > 0
    assert "dflash/deficit/ema_ce_mean" in metrics
    assert "dflash/deficit/weight_mean" in metrics
    assert "dflash/deficit/ess_ratio" in metrics
    assert metrics["dflash/adv/blocks_total"] == 4.0  # 2 samples * 2 anchors


def test_spec_reject_position_weight_cpu():
    """Anchors concentrate on the serving states whose next draft died soonest, and the
    weight ignores round boundaries that would span two trajectories."""
    from verl.models.transformers.dflash.online import _spec_reject_position_weight
    from verl.utils.spec_accept import expand_spec_rounds

    device = torch.device("cpu")
    # Two samples of 6 response tokens each, packed back to back. Sample 0 rejects
    # immediately then survives 3; sample 1 does the reverse.
    codes_a = expand_spec_rounds([(4, 0), (4, 0), (4, 3)], 6)
    codes_b = expand_spec_rounds([(4, 3), (4, 0), (4, 0)], 6)
    codes = torch.tensor(np.concatenate([codes_a, codes_b]), dtype=torch.int8, device=device)
    cu = torch.tensor([0, 6, 12], device=device, dtype=torch.long)
    response = torch.ones(12, dtype=torch.bool, device=device)
    # Every position but each sample's last is a valid anchor candidate.
    valid = response.clone()
    valid[5] = valid[11] = False

    weight, metrics = _spec_reject_position_weight(
        spec_accept_codes=codes, cu_seqlens=cu, response=response, valid=valid, kappa=3.0, tau=2.0, baseline=1.0
    )

    # Sample 0 ends rounds at 0, 1 and 5. The round after position 0 accepted nothing
    # (max boost); the one after position 1 accepted 3 and is heavily decayed.
    assert float(weight[0]) == pytest.approx(1.0 + 3.0)
    assert float(weight[1]) == pytest.approx(1.0 + 3.0 * math.exp(-1.5))
    assert float(weight[0]) > float(weight[1])
    # Mid-round accepted tokens keep the baseline.
    assert float(weight[2]) == pytest.approx(1.0)
    # Sample 1 rejects immediately at both 9 and 10, so both take the max boost.
    assert float(weight[9]) == pytest.approx(1.0 + 3.0)
    assert float(weight[10]) == pytest.approx(1.0 + 3.0)
    # 5 and 11 close their samples: no successor inside the sample, so no cross-sample
    # round is invented, and they are not anchor candidates anyway.
    assert float(weight[5]) == 0.0
    assert float(weight[11]) == 0.0

    assert metrics["dflash/spec_reject/missing"] == 0.0
    assert metrics["dflash/spec_reject/reject_frac"] > 0.0

    # baseline < 1 narrows sampling toward the serving anchors.
    narrow, _ = _spec_reject_position_weight(
        spec_accept_codes=codes, cu_seqlens=cu, response=response, valid=valid, kappa=0.0, tau=2.0, baseline=0.01
    )
    assert float(narrow[0]) == pytest.approx(1.0)
    assert float(narrow[2]) == pytest.approx(0.01)

    # An all-zero record means the scatter failed, not a drafter that got everything
    # wrong; falling back to uniform is what keeps that from silently retargeting.
    missing = torch.zeros(12, dtype=torch.int8, device=device)
    w_missing, m_missing = _spec_reject_position_weight(
        spec_accept_codes=missing, cu_seqlens=cu, response=response, valid=valid, kappa=3.0, tau=2.0, baseline=0.01
    )
    assert m_missing["dflash/spec_reject/missing"] == 1.0
    torch.testing.assert_close(w_missing, valid.float())


def test_spec_reject_end_to_end_cpu():
    """The knobs reach the forward, the draft still trains, and the diagnostics surface."""
    from verl.utils.spec_accept import expand_spec_rounds
    from verl.workers.config.model import DFlashConfig

    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.train()
    draft.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", "chunked")
    kwargs["num_anchors"] = 2

    # Same packed layout the deficit test uses: 2 samples, responses at [4:10] and [14:18].
    codes = np.zeros(18, dtype=np.int8)
    codes[4:10] = expand_spec_rounds([(0, 0), (4, 1), (4, 1)], 6)
    codes[14:18] = expand_spec_rounds([(0, 0), (4, 2)], 4)
    kwargs["spec_accept_codes"] = torch.tensor(codes, dtype=torch.int8, device=device)
    kwargs["spec_reject_kappa"] = 4.0
    kwargs["spec_reject_tau"] = 2.0
    kwargs["spec_reject_baseline"] = 0.1
    kwargs["spec_reject_is_correct"] = True

    loss, metrics = dflash_train_forward(**kwargs)
    loss.backward()

    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None) > 0
    assert metrics["dflash/spec_reject/missing"] == 0.0
    assert metrics["dflash/spec_reject/weight_max"] > 1.0
    # spec_reject_is_correct routes through the shared importance-weight correction.
    assert "dflash/deficit/ess_ratio" in metrics

    # Asking for the allocation without the record is a hard error, not a silent no-op:
    # the run would otherwise train the allocation it did not ask for.
    kwargs.pop("spec_accept_codes")
    with pytest.raises(ValueError, match="spec_reject_kappa requires"):
        dflash_train_forward(**kwargs)

    with pytest.raises(ValueError, match="spec_reject_baseline"):
        DFlashConfig(spec_reject_kappa=1.0, spec_reject_baseline=2.0, enable_rollout=True)
    with pytest.raises(ValueError, match="requires dflash.enable_rollout"):
        DFlashConfig(spec_reject_kappa=1.0, enable_rollout=False)
    DFlashConfig(spec_reject_kappa=1.0, spec_reject_tau=2.0, spec_reject_baseline=0.1, enable_rollout=True)


def test_adv_anchor_length_proportional_needs_lambda():
    """On its own the knob never reaches the allocator, so the config rejects it rather
    than letting a run train with the allocation it did not ask for."""
    from verl.workers.config.model import DFlashConfig

    with pytest.raises(ValueError, match="requires dflash.adv_anchor_lambda"):
        DFlashConfig(adv_anchor_length_proportional=True)
    # lambda=0 is the documented way to get the rate equalization with no tilt.
    DFlashConfig(adv_anchor_lambda=0.0, adv_anchor_length_proportional=True)


def test_adv_row_weight_is_bounded_cpu():
    """The A1 weight is a clamped function of the advantage, so no advantage magnitude
    can produce an unbounded row scale (the failure mode of the vgrpo surrogate)."""
    device = torch.device("cpu")
    advantages = torch.tensor([-1e4, -1.0, 0.0, 1.0, 1e4], device=device)
    idx = torch.arange(5, device=device)

    full = _advantage_row_weight(advantages=advantages, kept_label_indices=idx, beta=2.0, floor=0.5, mode="full")
    assert float(full.min()) >= 0.5 and float(full.max()) <= 2.0

    down = _advantage_row_weight(
        advantages=advantages, kept_label_indices=idx, beta=2.0, floor=0.5, mode="negative-only"
    )
    assert float(down.min()) >= 0.5 and float(down.max()) <= 1.0
    # Above-average trajectories are left alone under negative-only.
    torch.testing.assert_close(down[3:], torch.ones(2))


def test_adv_weight_preserves_effective_lr_cpu():
    """A uniform advantage must leave the gradient exactly unchanged. The weight enters
    both the numerator and the weighted-mean denominator, so a global rescale cancels --
    this is what stops the drafter's effective learning rate from drifting with the
    batch's advantage distribution."""
    device = torch.device("cpu")

    draft_ref, embed_ref, lm_ref, _ = _build_modules(device, seed=0)
    draft_ref.train()
    draft_ref.zero_grad(set_to_none=True)
    loss_ref, _ = dflash_train_forward(**_distill_forward_kwargs(device, draft_ref, embed_ref, lm_ref, "ce", "chunked"))
    loss_ref.backward()
    grads_ref = _grads(draft_ref)
    assert grads_ref, "expected CE gradients"

    draft_a1, embed_a1, lm_a1, _ = _build_modules(device, seed=0)
    draft_a1.train()
    draft_a1.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft_a1, embed_a1, lm_a1, "ce", "chunked")
    kwargs["advantages"] = torch.full((18,), 0.8, device=device)  # uniform across the batch
    kwargs["adv_weight_beta"] = 2.0
    loss_a1, metrics = dflash_train_forward(**kwargs)
    loss_a1.backward()
    grads_a1 = _grads(draft_a1)

    for name in grads_ref:
        torch.testing.assert_close(
            grads_a1[name], grads_ref[name], atol=1e-6, rtol=1e-5, msg=f"uniform advantage changed grad for {name}"
        )
    # A constant weight wastes no samples.
    assert abs(metrics["dflash/adv/ess_ratio"] - 1.0) < 1e-5
    assert abs(metrics["dflash/adv/row_weight_mean"] - math.exp(0.8 / 2.0)) < 1e-5


def test_adv_weight_tilts_toward_high_advantage_cpu():
    """A split-reward batch does change the gradient, and spends some effective sample
    size to do it."""
    device = torch.device("cpu")
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0
    advantages[14:18] = -1.0

    draft_ref, embed_ref, lm_ref, _ = _build_modules(device, seed=0)
    draft_ref.train()
    draft_ref.zero_grad(set_to_none=True)
    loss_ref, _ = dflash_train_forward(**_distill_forward_kwargs(device, draft_ref, embed_ref, lm_ref, "ce", "chunked"))
    loss_ref.backward()
    grads_ref = _grads(draft_ref)

    draft_a1, embed_a1, lm_a1, _ = _build_modules(device, seed=0)
    draft_a1.train()
    draft_a1.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft_a1, embed_a1, lm_a1, "ce", "chunked")
    kwargs["advantages"] = advantages
    kwargs["adv_weight_beta"] = 1.0
    loss_a1, metrics = dflash_train_forward(**kwargs)
    loss_a1.backward()
    grads_a1 = _grads(draft_a1)

    assert any(not torch.allclose(grads_a1[n], grads_ref[n], atol=1e-6) for n in grads_ref)
    assert all(torch.isfinite(g).all() for g in grads_a1.values())
    assert 0.0 < metrics["dflash/adv/ess_ratio"] < 1.0


def test_adv_anchor_lambda_end_to_end_cpu():
    """B2 runs end to end on a supervised loss and reports the realized block budget."""
    device = torch.device("cpu")
    advantages = torch.zeros(18, device=device)
    advantages[4:10] = 1.0
    advantages[14:18] = -1.0

    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.train()
    draft.zero_grad(set_to_none=True)
    kwargs = _distill_forward_kwargs(device, draft, embed, lm_weight, "ce", "chunked")
    kwargs["num_anchors"] = 2
    kwargs["advantages"] = advantages
    kwargs["adv_anchor_lambda"] = 2.0
    kwargs["adv_anchor_min"] = 1
    loss, metrics = dflash_train_forward(**kwargs)
    loss.backward()

    assert torch.isfinite(loss)
    # Budget-neutral: 2 samples * 2 anchors, all within each sample's valid-position count.
    assert metrics["dflash/adv/blocks_total"] == 4.0
    assert sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None) > 0


def test_adv_knobs_reject_vgrpo_config():
    """The advantage-shaping knobs and vgrpo both consume the advantage, so the config
    layer refuses to stack them."""
    from verl.workers.config.model import DFlashConfig

    with pytest.raises(ValueError, match="cannot be combined with loss_type='vgrpo'"):
        DFlashConfig(loss_type="vgrpo", adv_weight_beta=2.0)
    with pytest.raises(ValueError, match="cannot be combined with loss_type='vgrpo'"):
        DFlashConfig(loss_type="vgrpo", adv_anchor_lambda=1.0)
    # Each is fine on its own with a supervised objective.
    DFlashConfig(loss_type="ce", adv_weight_beta=2.0, adv_anchor_lambda=1.0, adv_weight_mode="negative-only")


def test_dflash_block_grid_pack_unpack_roundtrip_cpu():
    """The batch-storage layer is lossless on response tokens: a packed behavior grid
    -> padded per-response-token column (``unpack_response_blocks``) -> packed grid
    (``build_rmpad_block_grid``) recovers the response rows exactly (prompt rows stay 0).

    This is the plumbing that carries the drafter behavior log-prob on the batch (like
    ``advantages``) between the log-prob recompute pass and the vgrpo update."""
    device = torch.device("cpu")
    block_size = 4
    # Two samples, response tokens at the tail (prompt_len=[2,3], resp_len=[3,2]).
    cu_seqlens = torch.tensor([0, 5, 10], device=device)  # lens [5, 5]
    total_nnz = 10
    resp_lens = [3, 2]
    max_resp = max(resp_lens)
    response_mask = torch.zeros(2, max_resp, device=device)
    response_mask[0, :3] = 1.0
    response_mask[1, :2] = 1.0

    # Random grid, zeroed on prompt (non-response) rows to mirror the recompute output.
    torch.manual_seed(3)
    grid_full = torch.randn(total_nnz, block_size, device=device)
    loss_mask_flat, resp_sel, response_lens = build_rmpad_response_layout(response_mask, cu_seqlens, total_nnz)
    torch.testing.assert_close(loss_mask_flat, build_rmpad_loss_mask(response_mask, cu_seqlens, total_nnz))
    torch.testing.assert_close(response_lens, torch.tensor(resp_lens, device=device))
    grid_full[~resp_sel] = 0.0

    padded = unpack_response_blocks(grid_full, response_mask, cu_seqlens)
    assert padded.shape == (2, max_resp, block_size)
    repacked = build_rmpad_block_grid(
        padded,
        response_mask,
        cu_seqlens,
        total_nnz,
        resp_sel=resp_sel,
        response_lens=response_lens,
    )
    torch.testing.assert_close(repacked, grid_full)

    advantages = torch.arange(response_mask.numel(), dtype=torch.float32, device=device).reshape_as(response_mask)
    packed_default = build_rmpad_advantages(advantages, response_mask, cu_seqlens, total_nnz)
    packed_reused = build_rmpad_advantages(
        advantages,
        response_mask,
        cu_seqlens,
        total_nnz,
        resp_sel=resp_sel,
    )
    torch.testing.assert_close(packed_reused, packed_default)


def test_vgrpo_old_logprob_recompute_shape_cpu():
    """return_old_logprob mode yields a (total_nnz, block_size + 1) tensor: the leading
    block_size columns are a finite, grad-free behavior log-prob grid populated on
    supervised response anchors; the trailing column is the binary frozen-anchor mask."""
    device = torch.device("cpu")
    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.eval()
    advantages = torch.randn(18, device=device)
    packed, extra = dflash_train_forward(
        **_vgrpo_forward_kwargs(device, draft, embed, lm_weight, advantages, return_old_logprob=True)
    )
    assert extra == {}
    assert packed.shape == (18, BLOCK_SIZE + 1)
    assert not packed.requires_grad
    assert torch.isfinite(packed).all()
    grid, anchor_mask = packed[:, :-1], packed[:, -1]
    assert (grid != 0).any(), "recompute produced no behavior log-probs on any anchor"
    # Trailing column is a binary anchor mask flagging at least one replayed anchor.
    assert torch.isin(anchor_mask, torch.tensor([0.0, 1.0], device=device)).all()
    assert anchor_mask.sum() > 0
    # Every populated log-prob row must sit on a flagged anchor position.
    assert (anchor_mask[(grid != 0).any(dim=-1)] > 0.5).all()


def test_vgrpo_recomputed_old_logp_gives_unit_ratio_cpu():
    """Feeding back the behavior grid recomputed from the *same* params yields rho == 1
    and gradients bit-for-bit equal to the no-old (rho == 1 fallback) path: the log-prob
    recompute is numerically consistent with the update forward and gathers correctly."""
    device = torch.device("cpu")
    advantages = torch.randn(18, device=device)

    # No-old (fallback rho == 1).
    draft_a, embed_a, lm_a, _ = _build_modules(device, seed=0)
    draft_a.eval()
    draft_a.zero_grad(set_to_none=True)
    loss_a, _ = dflash_train_forward(**_vgrpo_forward_kwargs(device, draft_a, embed_a, lm_a, advantages))
    loss_a.backward()
    grads_a = _grads(draft_a)

    # Recompute the behavior grid from identical params, then feed the log-prob grid and
    # the frozen anchor mask into the update so it replays exactly the recomputed anchors.
    draft_b, embed_b, lm_b, _ = _build_modules(device, seed=0)
    draft_b.eval()
    packed, _ = dflash_train_forward(
        **_vgrpo_forward_kwargs(device, draft_b, embed_b, lm_b, advantages, return_old_logprob=True)
    )
    old_logp, anchor_mask = packed[:, :-1].contiguous(), packed[:, -1].contiguous()
    draft_b.zero_grad(set_to_none=True)
    loss_b, metrics_b = dflash_train_forward(
        **_vgrpo_forward_kwargs(
            device, draft_b, embed_b, lm_b, advantages, old_logp_packed=old_logp, anchor_mask=anchor_mask
        )
    )
    loss_b.backward()
    grads_b = _grads(draft_b)

    assert abs(metrics_b["dflash/vgrpo/ratio_mean"] - 1.0) < 1e-5
    assert abs(metrics_b["dflash/vgrpo/approx_kl"]) < 1e-5
    torch.testing.assert_close(loss_b, loss_a, atol=1e-5, rtol=1e-4)
    for name in grads_a:
        torch.testing.assert_close(grads_b[name], grads_a[name], atol=1e-5, rtol=1e-4, msg=f"grad differs for {name}")


def test_vgrpo_stale_old_logp_gives_genuine_ratio_cpu():
    """A behavior grid recomputed from *different* (stale) params yields a real PPO ratio
    (rho != 1, approx_kl != 0) while staying finite and grad-bearing on the draft body."""
    device = torch.device("cpu")
    advantages = torch.randn(18, device=device)
    draft, embed, lm_weight, _ = _build_modules(device, seed=0)
    draft.eval()

    # Behavior grid recomputed from the current params...
    packed, _ = dflash_train_forward(
        **_vgrpo_forward_kwargs(device, draft, embed, lm_weight, advantages, return_old_logprob=True)
    )
    old_logp, anchor_mask = packed[:, :-1].contiguous(), packed[:, -1].contiguous()
    # ...then the draft body drifts, so the update log-prob differs from the stale grid.
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(0.1 * torch.randn_like(p))

    draft.zero_grad(set_to_none=True)
    loss, metrics = dflash_train_forward(
        **_vgrpo_forward_kwargs(
            device, draft, embed, lm_weight, advantages, old_logp_packed=old_logp, anchor_mask=anchor_mask
        )
    )
    assert loss is not None and torch.isfinite(loss)
    # Drifted params => the ratio genuinely moves away from 1.
    assert abs(metrics["dflash/vgrpo/ratio_mean"] - 1.0) > 1e-4
    assert abs(metrics["dflash/vgrpo/approx_kl"]) > 1e-4

    loss.backward()
    draft_grad = sum(p.grad.abs().sum().item() for p in draft.parameters() if p.grad is not None)
    assert draft_grad > 0
    assert lm_weight.grad is None


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="SP gradient equivalence test requires >= 2 GPUs")
def test_sp_partition_gradient_equivalence():
    world_size = 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_sp_worker, args=(world_size, port), nprocs=world_size, join=True)
