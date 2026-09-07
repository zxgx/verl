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
"""Correctness tests for Ulysses sequence parallelism in the DFlash draft training.

``model.dflash.sp_mode`` picks how the drafter is parallelized inside the Ulysses
group: ``"cfp"`` all-gathers the context and partitions only the blocks (no
collective in the draft fwd/bwd), ``"usp"`` keeps the context sequence-sharded and
switches the shard dimension to attention heads with two all-to-alls. The two are
supposed to be *numerically interchangeable* -- they differ only in where the
communication sits -- so the tests below pin exactly that:

1. ``test_usp_block_partition_*`` -- the block padding / split is a well-formed,
   gap-free cover of the block list at an all-to-all-legal size (CPU).
2. ``test_sp_mode_config_validation`` -- the config knob rejects typos rather
   than silently falling back to CFP (CPU).
3. ``test_usp_matches_single_rank_gradient`` -- with the context fed in sharded,
   ``mean_over_sp(grad(loss_r))`` equals the single-rank full-batch draft
   gradient and the SP-reduced metrics match, i.e. the all-to-alls, the padded
   tail blocks and the loss normalization all line up (multi-GPU).
4. ``test_usp_matches_cfp`` -- USP and CFP produce the same gradient as each
   other on the same batch, which is the property that makes the knob a pure
   performance choice (multi-GPU).

The multi-GPU tests use a block count that is deliberately *not* divisible by the
group size, so the padded tail blocks are exercised rather than skipped.
"""

import os
import socket

import pytest
import torch
import torch.nn.functional as F

from verl.models.transformers.dflash.dflash_model import DFlashDraftTransformer
from verl.models.transformers.dflash.online import dflash_train_forward
from verl.models.transformers.dflash.usp import usp_block_partition

MASK_TOKEN_ID = 255
VOCAB_SIZE = 256
HIDDEN_SIZE = 64
BLOCK_SIZE = 4

# Three packed samples with 5 / 3 / 1 valid anchors: 9 blocks in total, so a
# 2-rank group has to pad to 10 and rank 1's chunk ends on a padded block.
CU_SEQLENS = [0, 10, 18, 26]
TOTAL_NNZ = 26


def _build_modules(device, dtype=torch.float32, seed=0):
    """Draft body + a frozen shared embedding / lm_head, identical for a given seed."""
    from transformers import Qwen3Config

    torch.manual_seed(seed)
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
    draft = DFlashDraftTransformer(config).to(device=device, dtype=dtype)
    embed = torch.nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE).to(device=device, dtype=dtype)
    lm_weight = torch.nn.Parameter(torch.randn(VOCAB_SIZE, HIDDEN_SIZE, device=device, dtype=dtype) * 0.02)
    return draft, embed, lm_weight, len(draft.target_layer_ids)


# --------------------------------------------------------------------------- #
# 1. Block partition arithmetic (CPU)                                         #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n_total", [1, 4, 9, 17, 64])
@pytest.mark.parametrize("sp_size", [2, 4, 8])
def test_usp_block_partition_covers_every_block(n_total, sp_size):
    """The per-rank chunks tile ``[0, n_padded)`` exactly, and cover every real block."""
    chunks = [usp_block_partition(n_total, sp_size, r) for r in range(sp_size)]
    n_padded = chunks[0][0]

    assert n_padded >= n_total
    assert n_padded % sp_size == 0, "the all-to-all needs the block count to divide by the group size"
    assert all(c[0] == n_padded for c in chunks), "ranks must agree on the padded block count"

    sizes = {end - start for _, start, end in chunks}
    assert len(sizes) == 1, f"uneven chunks {sizes} would deadlock the all-to-all"
    assert chunks[0][1] == 0 and chunks[-1][2] == n_padded
    for (_, _, prev_end), (_, start, _) in zip(chunks, chunks[1:], strict=False):
        assert start == prev_end, "chunks must be contiguous and non-overlapping"


@pytest.mark.parametrize("align", [1, 2, 6])
def test_usp_block_partition_respects_extra_alignment(align):
    """``align`` (the FA4 static query bucket) coarsens the padding without breaking
    divisibility by the group size."""
    sp_size = 4
    n_padded, _, _ = usp_block_partition(n_total=9, sp_size=sp_size, sp_rank=0, align=align)
    assert n_padded % sp_size == 0
    assert n_padded % align == 0
    assert n_padded >= 9


def test_sp_mode_config_validation():
    """A misspelled sp_mode must fail at config time, not degrade to CFP at runtime."""
    from verl.workers.config.model import DFlashConfig

    assert DFlashConfig().sp_mode == "cfp"
    DFlashConfig(sp_mode="usp")
    with pytest.raises(ValueError, match="sp_mode"):
        DFlashConfig(sp_mode="ulysses")


# --------------------------------------------------------------------------- #
# 2. Multi-GPU equivalence                                                    #
# --------------------------------------------------------------------------- #


def _make_usp_inputs(device, n_ctx_layers, dtype=torch.float32, seed=1):
    """Three packed samples whose valid-anchor counts sum to an odd number."""
    torch.manual_seed(seed)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.long, device=device)
    input_ids = torch.randint(0, VOCAB_SIZE - 1, (TOTAL_NNZ,), device=device)
    loss_mask = torch.zeros(TOTAL_NNZ, dtype=torch.float32, device=device)
    loss_mask[4:10] = 1.0  # sample A -> 5 valid anchors
    loss_mask[14:18] = 1.0  # sample B -> 3 valid anchors
    loss_mask[24:26] = 1.0  # sample C -> 1 valid anchor
    target_hidden = torch.randn(TOTAL_NNZ, n_ctx_layers * HIDDEN_SIZE, device=device, dtype=dtype)
    return input_ids, loss_mask, cu_seqlens, target_hidden


def _embed_fn(embed):
    def fn(ids):
        with torch.no_grad():
            return embed(ids)

    return fn


def _logits_fn(lm_weight):
    def fn(hidden):
        return F.linear(hidden, lm_weight.detach().to(hidden.dtype))

    return fn


def _grads(draft):
    return {name: p.grad.detach().clone() for name, p in draft.named_parameters() if p.grad is not None}


def _shard_context(target_hidden, sp_size, sp_rank):
    """Hand a rank the context slice the base model would have produced under SP."""
    total_nnz = target_hidden.shape[0]
    pad = (-total_nnz) % sp_size
    if pad:
        target_hidden = F.pad(target_hidden, (0, 0, 0, pad))
    return target_hidden.chunk(sp_size, dim=0)[sp_rank].contiguous()


def _sp_mean_grads(grads, reference, world_size):
    """FSDP mean-reduction over the SP dim, as the engine would apply it."""
    import torch.distributed as dist

    out = {}
    for name, ref in reference.items():
        g = grads.get(name, torch.zeros_like(ref)).clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        out[name] = g / world_size
    return out


def _run_and_grad(draft, **kwargs):
    draft.zero_grad(set_to_none=True)
    loss, metrics = dflash_train_forward(**kwargs)
    assert loss is not None
    loss.backward()
    return metrics, _grads(draft)


def _usp_worker(rank, world_size, port, check_against):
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
        input_ids, loss_mask, cu_seqlens, target_hidden = _make_usp_inputs(device, n_ctx, seed=1)

        common = dict(
            draft_transformer=draft,
            input_ids=input_ids,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            embed_fn=_embed_fn(embed),
            logits_fn=_logits_fn(lm_weight),
            mask_token_id=MASK_TOKEN_ID,
            block_size=BLOCK_SIZE,
            num_anchors=8,
            loss_decay_gamma=7.0,
            attention_backend="sdpa",
            # Same anchor set on every rank and in every mode, so the three runs
            # below supervise identical positions and are directly comparable.
            anchor_seed=1234,
        )

        # USP: the context is handed over sequence-sharded, exactly as the base
        # model's Ulysses forward leaves it.
        metrics_usp, grads_usp = _run_and_grad(
            draft,
            target_hidden=_shard_context(target_hidden, world_size, rank),
            sp_size=world_size,
            sp_rank=rank,
            sp_group=dist.group.WORLD,
            sp_mode="usp",
            **common,
        )
        reduced_usp = None

        if check_against == "single_rank":
            metrics_ref, grads_ref = _run_and_grad(
                draft, target_hidden=target_hidden, sp_size=1, sp_rank=0, sp_group=None, **common
            )
            reduced_usp = _sp_mean_grads(grads_usp, grads_ref, world_size)
        else:
            metrics_ref, grads_cfp = _run_and_grad(
                draft,
                target_hidden=target_hidden,
                sp_size=world_size,
                sp_rank=rank,
                sp_group=dist.group.WORLD,
                sp_mode="cfp",
                **common,
            )
            # Both modes partition the block list differently (CFP splits the real
            # blocks, USP splits a padded list), so only the SP-reduced gradient --
            # what the optimizer actually sees -- is required to agree.
            grads_ref = _sp_mean_grads(grads_cfp, grads_cfp, world_size)
            reduced_usp = _sp_mean_grads(grads_usp, grads_cfp, world_size)

        assert grads_ref, "expected draft gradients"
        for name, ref in grads_ref.items():
            torch.testing.assert_close(
                reduced_usp[name], ref, rtol=2e-3, atol=2e-4, msg=f"rank {rank}: grad mismatch for {name}"
            )
        for key, val in metrics_ref.items():
            assert abs(metrics_usp[key] - val) < 1e-3, (
                f"rank {rank}: metric {key} mismatch {metrics_usp[key]} vs {val}"
            )
    finally:
        dist.destroy_process_group()


def _spawn(check_against, world_size=2):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_usp_worker, args=(world_size, port, check_against), nprocs=world_size, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="USP equivalence test requires >= 2 GPUs")
def test_usp_matches_single_rank_gradient():
    _spawn("single_rank")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="USP equivalence test requires >= 2 GPUs")
def test_usp_matches_cfp():
    _spawn("cfp")


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="USP GQA-replication test requires >= 4 GPUs")
def test_usp_matches_single_rank_gradient_with_kv_head_replication():
    """sp_size=4 against 2 KV heads: the group no longer divides the KV head count, so
    the all-to-all path has to replicate K/V up to the query heads and fall back to MHA.
    It also leaves the last rank with only padded blocks, exercising the empty-chunk
    path (9 blocks over 4 ranks)."""
    _spawn("single_rank", world_size=4)
