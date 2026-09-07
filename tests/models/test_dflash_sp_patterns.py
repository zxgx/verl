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
"""Correctness tests for the ``ring`` and ``split_kv`` draft-attention patterns.

``model.dflash.sp_mode`` selects how the draft attention is spread over the Ulysses
group. ``cfp`` and ``usp`` (covered in ``test_dflash_usp.py``) each run the attention
as one kernel call per rank. The two patterns tested here instead **reconstruct** the
attention from partial softmaxes -- ``ring`` rotates the K/V shards and merges the hops
locally, ``split_kv`` moves the queries and merges across ranks with a log-sum-exp
reduction -- so they need their own correctness floor:

1. ``test_partial_merge_reproduces_monolithic_attention`` -- the merge identity itself,
   against a single fused attention call over the same DFlash mask, including the
   fully-masked-query rows that a key-sharded partial necessarily produces (1 GPU).
2. ``test_sp_mode_config_*`` -- the knob accepts the new modes and rejects the kernel
   backend that cannot support them (CPU).
3. ``test_ring_and_split_kv_match_cfp`` -- on the same batch, all four modes produce the
   same SP-reduced draft gradient and the same supervised-row bookkeeping (2 GPUs).
4. ``test_ring_and_split_kv_converge_like_cfp`` -- over several optimizer steps the loss
   trajectory and the final parameters agree with CFP, which is the property that makes
   the knob a pure performance choice (2 GPUs).
5. ``test_ring_and_split_kv_release_each_step`` -- a step releases everything it
   allocated. Both patterns hand tensors between paired autograd nodes through a token,
   which is exactly the shape that can close a reference cycle through ``ctx`` and keep a
   whole step's graph alive; that regression cost 1.7 GiB per step in profiling while
   every correctness test above still passed (2 GPUs).

On "bitwise": what *is* required to be bitwise identical is asserted as such -- the
anchor set, the block partition, the supervised-row count and the loss normalizer (all
of which decide *what* is trained), plus run-to-run reproducibility of a given mode.
Cross-pattern bitwise equality of the loss value is not asserted because it cannot
hold: summing the same products in a different order is a different floating-point
computation, and these patterns exist precisely to reorder the reduction. The tests
therefore pin the trained *quantity* bitwise and the arithmetic to a tight tolerance,
and 4. checks the two together do not drift over a training run.
"""

import os
import socket
import time
import types

import pytest
import torch
import torch.nn.functional as F

from verl.models.transformers.dflash.dflash_model import DFlashDraftTransformer
from verl.models.transformers.dflash.online import (
    create_dflash_block_mask_packed,
    dflash_train_forward,
)

MASK_TOKEN_ID = 255
VOCAB_SIZE = 256
HIDDEN_SIZE = 64
HEAD_DIM = 32
BLOCK_SIZE = 8

# Three packed samples with 5 / 3 / 1 valid anchors: 9 blocks, so a 2-rank group pads
# to 10 and rank 1's chunk ends on a padded block, and a 4-rank group pads to 12.
CU_SEQLENS = [0, 70, 140, 190]
TOTAL_NNZ = 190


# --------------------------------------------------------------------------- #
# 1. The merge identity (single GPU)                                          #
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention requires CUDA")
@pytest.mark.parametrize("n_chunks", [2, 3])
@pytest.mark.parametrize("n_kv_heads", [4, 2])
def test_partial_merge_reproduces_monolithic_attention(n_chunks, n_kv_heads):
    """Key-sharded partials, merged, equal one fused attention over the whole key set.

    This is the identity both new patterns rest on, tested through the real DFlash mask:
    the reference is :func:`create_dflash_block_mask_packed` over
    ``[full context | draft blocks]``, and each partial uses the chunk mask the patterns
    build, over a slice of the context plus the draft-block diagonal on one chunk only.

    Chunking the *context* means most query rows are fully masked in most chunks (a block
    only ever attends the context before its own anchor), which is the case that produces
    ``lse = -inf``; that it survives the merge and the backward is the point of the test.
    """
    from verl.models.transformers.dflash.sp_patterns import (
        _NOT_CONTEXT,
        _PartialMerge,
        _chunk_block_mask,
        _flex_with_lse,
    )

    torch.manual_seed(0)
    device = "cuda"
    n_blocks, n_heads, ctx = 8, 4, 128
    q_len = n_blocks * BLOCK_SIZE
    scaling = HEAD_DIM**-0.5

    anchor = torch.tensor([16, 30, 44, 58, 72, 86, 100, 114], device=device)
    start = torch.zeros_like(anchor)
    keep = torch.ones(n_blocks, dtype=torch.bool, device=device)

    def rand(seq, heads=n_heads):
        return torch.randn(1, heads, seq, HEAD_DIM, device=device, dtype=torch.float32, requires_grad=True)

    # n_kv_heads < n_heads exercises the grouped-query path of _flex_with_lse.
    gqa = n_kv_heads != n_heads
    q = rand(q_len)
    k_ctx, v_ctx = rand(ctx, n_kv_heads), rand(ctx, n_kv_heads)
    k_dia, v_dia = rand(q_len, n_kv_heads), rand(q_len, n_kv_heads)

    # Reference: one attention over [context | diagonal], the layout the mask is written for.
    ref_mask = create_dflash_block_mask_packed(anchor, start, keep, ctx, BLOCK_SIZE, device)
    ref_out, ref_lse = _flex_with_lse(
        q, torch.cat([k_ctx, k_dia], dim=2), torch.cat([v_ctx, v_dia], dim=2), ref_mask, scaling, gqa
    )

    # Partials: context split into n_chunks, the diagonal attached to the first one.
    bounds = torch.linspace(0, ctx, n_chunks + 1, dtype=torch.long).tolist()
    merge = _PartialMerge()
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:], strict=False)):
        n = hi - lo
        kv_abs = torch.arange(lo, hi, device=device)
        kv_block = torch.full((n,), -1, dtype=torch.long, device=device)
        k_part, v_part = k_ctx[:, :, lo:hi], v_ctx[:, :, lo:hi]
        if i == 0:
            kv_abs = torch.cat([kv_abs, torch.full((q_len,), _NOT_CONTEXT, device=device)])
            kv_block = torch.cat([kv_block, torch.arange(q_len, device=device) // BLOCK_SIZE])
            k_part = torch.cat([k_part, k_dia], dim=2)
            v_part = torch.cat([v_part, v_dia], dim=2)
        mask = _chunk_block_mask(anchor, start, keep, kv_abs, kv_block, 0, q_len, BLOCK_SIZE, device)
        out, lse = _flex_with_lse(q, k_part, v_part, mask, scaling, gqa)
        merge.add(out, lse)

    merged = merge.result()
    assert torch.isfinite(merged).all(), "the merge must not leak the -inf of an empty partial"
    torch.testing.assert_close(merged, ref_out.float(), rtol=1e-5, atol=1e-6)
    # The accumulator's own log-sum-exp must land on the fused one too, since that is
    # what the cross-rank normalisation of split_kv is built out of.
    merged_lse = merge.max + torch.log(merge.den)
    finite = torch.isfinite(ref_lse)
    torch.testing.assert_close(merged_lse[finite], ref_lse[finite], rtol=1e-5, atol=1e-6)

    # And the backward: gradients must flow to every input, without NaN from the
    # fully-masked rows of the later chunks.
    grads = torch.autograd.grad(merged.square().sum(), [q, k_ctx, v_ctx, k_dia, v_dia])
    ref_grads = torch.autograd.grad(ref_out.float().square().sum(), [q, k_ctx, v_ctx, k_dia, v_dia])
    for got, want in zip(grads, ref_grads, strict=True):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused epilogue is a Triton kernel")
@pytest.mark.parametrize("q_len", [640, 1024])
def test_fused_merge_epilogue_matches_the_eager_one(q_len):
    """The hand-written merge epilogue must be the tensor-op version, bit for bit.

    ``split_kv`` weights its partial by that partial's share of the group softmax and lays
    the result out for ``o_proj``. As tensor ops that is five passes over the layer's
    largest tensor forward and eight back; fused it is one each way, which is worth ~7x at
    production shapes. The fusion is only allowed to be an optimization, so the forward and
    the gradient w.r.t. the partial are asserted **equal**, not close: the kernel forms the
    product in fp32 from an exact widening and rounds once, exactly as
    ``(out.float() * share).to(dtype)`` does.

    The gradient w.r.t. the share is a sum over the head dimension. Triton does not promise
    ATen's summation order for a reduction, so that one is pinned to fp32 round-off
    instead -- an ordering difference, not a different quantity. The bound is on the
    tensor's own scale rather than element-wise: these are sums of 128 signed products, so
    entries that cancel to near zero have a large *relative* error at any summation order
    and an element-wise rtol would be measuring the cancellation, not the kernel.
    """
    from verl.models.transformers.dflash.merge_kernels import (
        _eager_scale_and_pack,
        fused_epilogue_available,
        scale_and_pack,
    )

    device, heads, head_dim = "cuda", 8, 128
    torch.manual_seed(0)
    out = torch.randn(1, heads, q_len, head_dim, device=device, dtype=torch.bfloat16)
    # Shares are a softmax over the ranks, so they live in [0, 1] and include the exact
    # zero an all-masked query produces.
    share = torch.rand(1, heads, q_len, device=device)
    share[:, :, ::7] = 0.0
    grad = torch.randn(1, q_len, heads * head_dim, device=device, dtype=torch.bfloat16)
    assert fused_epilogue_available(out, share), "these shapes should take the fused path"

    def run(fn):
        o = out.clone().requires_grad_(True)
        s = share.clone().requires_grad_(True)
        packed = fn(o, s)
        packed.backward(grad)
        return packed, o.grad, s.grad

    want_packed, want_grad_out, want_grad_share = run(_eager_scale_and_pack)
    got_packed, got_grad_out, got_grad_share = run(scale_and_pack)

    assert got_packed.shape == (1, q_len, heads * head_dim)
    assert torch.equal(got_packed, want_packed), "fused forward differs from the eager one"
    assert torch.equal(got_grad_out, want_grad_out), "fused partial gradient differs"
    scale = want_grad_share.abs().max()
    drift = (got_grad_share - want_grad_share).abs().max() / scale
    assert drift < 1e-6, f"share gradient drifts by {drift:.2e} of its scale, more than fp32 ordering"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for a bf16 comparison")
def test_query_rope_is_the_same_in_either_layout():
    """``split_kv`` ropes its queries before the transpose, so both layouts must agree.

    Projecting and RoPE-ing the queries *before* the all-gather is what stops every rank
    from redoing every query's q_proj, but it means the rotation is applied to
    ``(batch, seq, heads, dim)`` rather than ``(batch, heads, seq, dim)``. Only the axis
    the table broadcasts over moves, so the result has to be identical element for element
    -- if it were not, the queries would depend on which rank computed them.
    """
    from verl.models.transformers.dflash.sp_patterns import _apply_rope, _rope_rows

    device, seq, heads, head_dim = "cuda", 96, 8, 128
    torch.manual_seed(0)
    x = torch.randn(1, seq, heads, head_dim, device=device, dtype=torch.bfloat16)
    cos = torch.randn(1, seq, head_dim, device=device, dtype=torch.bfloat16)
    sin = torch.randn(1, seq, head_dim, device=device, dtype=torch.bfloat16)

    head_first = _apply_rope(x.transpose(1, 2), cos, sin)
    seq_first = _rope_rows(x, cos, sin)
    assert torch.equal(seq_first, head_first.transpose(1, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention requires CUDA")
def test_compiling_the_mask_build_yields_the_same_block_mask():
    """``flex_mask_compile`` is a memory and time optimization, not a different mask.

    The eager build evaluates the mask_mod over the whole (query, key) grid before
    reducing it to per-block occupancy, so it costs 9.3 bytes per query-key pair --
    10.6 GiB at 8192 draft queries against a 128k context. Compiled, inductor fuses the
    two and never writes the grid. The BlockMask has to come out identical either way,
    or the flag would quietly change what the drafter attends to.
    """
    device = "cuda"
    block_size = 16
    total_nnz = 512
    anchor_abs = torch.tensor([40, 130, 300, 470], device=device)
    sample_start = torch.tensor([0, 0, 256, 256], device=device)
    keep = torch.tensor([True, True, True, False], device=device)

    args = (anchor_abs, sample_start, keep, total_nnz, block_size, device)
    eager = create_dflash_block_mask_packed(*args)
    compiled = create_dflash_block_mask_packed(*args, compile_build=True)

    checked = 0
    for name in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices"):
        want, got = getattr(eager, name, None), getattr(compiled, name, None)
        assert (want is None) == (got is None), f"{name}: present in one build only"
        if want is not None:
            assert torch.equal(want, got), f"{name}: compiled build differs from eager"
            checked += 1
    assert checked, "compared no BlockMask tensors"
    assert int(eager.kv_num_blocks.sum().item()) > 0, "the mask under test is empty"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention requires CUDA")
@pytest.mark.parametrize("n_ctx_runs", [1, 3])
def test_arithmetic_mask_build_yields_the_same_block_mask(n_ctx_runs):
    """``flex_mask_arith`` must be the same mask too, on every key layout in use.

    It never evaluates the predicate: it intersects each draft block's absolute context
    window with the 128-column tiles arithmetically. That is only equivalent if the block
    boundaries land where the predicate says they do, including for the layouts the sharded
    patterns produce -- a shard whose absolute positions are several out-of-order runs
    (``n_ctx_runs`` > 1, as ``rebalance_split_kv_context`` hands out), a context length that
    is not a multiple of 128, dropped blocks and non-zero window starts.
    """
    from verl.models.transformers.dflash.mask_arith import (
        NOT_CONTEXT,
        build_dflash_block_mask_arith,
    )
    from verl.models.transformers.dflash.sp_patterns import _chunk_block_mask

    device = "cuda"
    block_size, q_len, run_len = 16, 512, 700
    n_blocks = q_len // block_size
    per_tile = 128 // block_size
    gen = torch.Generator(device=device).manual_seed(7)
    ctx_len = run_len * n_ctx_runs
    anchor = torch.randint(1, ctx_len, (n_blocks,), device=device, generator=gen).sort().values
    start = (anchor - torch.randint(1, ctx_len, (n_blocks,), device=device, generator=gen)).clamp_min(0)
    keep = torch.ones(n_blocks, dtype=torch.bool, device=device)
    # The last query tile reads the whole context, so the mask has fully-unmasked blocks as
    # well as partial ones -- the two are tracked separately and only the partial ones are
    # re-evaluated by the kernel, so an equal dense mask is not on its own enough.
    anchor[-per_tile:] = ctx_len
    start[-per_tile:] = 0
    # Dropped blocks, but confined to the tiles that are partial anyway.
    keep[3] = False
    keep[per_tile + 1] = False

    # Whole chunks, handed out in an order no rank chose.
    order = torch.randperm(n_ctx_runs, generator=torch.Generator().manual_seed(3))
    ctx_abs = torch.cat([torch.arange(int(i) * run_len, (int(i) + 1) * run_len, device=device) for i in order])
    kv_abs_pos = torch.cat([ctx_abs, torch.full((q_len,), NOT_CONTEXT, dtype=torch.long, device=device)])
    kv_block_of = torch.cat([
        torch.full((ctx_abs.numel(),), -1, dtype=torch.long, device=device),
        torch.arange(q_len, device=device) // block_size,
    ])

    args = (anchor, start, keep, kv_abs_pos, kv_block_of, 0, q_len, block_size, device)
    eager = _chunk_block_mask(*args)
    arith = build_dflash_block_mask_arith(*args)

    assert torch.equal(eager.to_dense(), arith.to_dense()), "arithmetic build differs from eager"
    for name in ("kv_num_blocks", "full_kv_num_blocks"):
        assert torch.equal(getattr(eager, name), getattr(arith, name)), name
    assert int(eager.kv_num_blocks.sum().item()) > 0, "the mask under test is empty"
    assert int(eager.full_kv_num_blocks.sum().item()) > 0, "no full blocks to check"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention requires CUDA")
def test_arithmetic_mask_build_falls_back_when_the_tail_tile_is_partial():
    """A non-flat anchor budget leaves a block count that does not fill whole 128-tiles.

    ``bsz * num_anchors`` always does, which is why the arith build could assume it, but
    the advantage- and length-proportional allocators land on whatever total the per-sample
    valid-position caps and rounding leave. The build has to stay correct there rather than
    assert, so the packed builder drops to the grid path and must produce the same mask.
    """
    from verl.models.transformers.dflash.online import create_dflash_block_mask_packed

    device = "cuda"
    block_size, total_nnz = 16, 700
    n_blocks = 57  # 57 * 16 = 912, a partial final tile
    assert (n_blocks * block_size) % 128 != 0
    gen = torch.Generator(device=device).manual_seed(11)
    anchor = torch.randint(1, total_nnz, (n_blocks,), device=device, generator=gen).sort().values
    start = (anchor - torch.randint(1, total_nnz, (n_blocks,), device=device, generator=gen)).clamp_min(0)
    keep = torch.ones(n_blocks, dtype=torch.bool, device=device)
    keep[5] = False

    args = (anchor, start, keep, total_nnz, block_size, device)
    grid = create_dflash_block_mask_packed(*args, arith_build=False)
    arith = create_dflash_block_mask_packed(*args, arith_build=True)

    assert torch.equal(grid.to_dense(), arith.to_dense())
    assert int(grid.kv_num_blocks.sum().item()) > 0, "the mask under test is empty"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention requires CUDA")
def test_bucket_padded_keys_are_unreachable():
    """The bucket padding ``split_kv`` adds to its key set must attend to nothing.

    How many context rows a rank holds follows the packed batch, so the key count is
    rounded up to a bucket to keep the number of compiled kernel shapes bounded. That
    is only free if the padded keys are *unreachable* rather than merely uninteresting:
    they carry no absolute position a draft block's window can contain and no block id a
    query can match, and this pins both halves. A padded key that leaked into a softmax
    would change the drafter's distribution while every shape stayed correct.
    """
    from verl.models.transformers.dflash.sp_patterns import _NOT_CONTEXT, _chunk_block_mask

    device = "cuda"
    block_size, q_len, n_ctx = 16, 256, 300
    n_blocks = q_len // block_size
    gen = torch.Generator(device=device).manual_seed(11)
    anchor = torch.randint(1, n_ctx, (n_blocks,), device=device, generator=gen).sort().values
    start = (anchor - torch.randint(1, n_ctx, (n_blocks,), device=device, generator=gen)).clamp_min(0)
    keep = torch.ones(n_blocks, dtype=torch.bool, device=device)

    def descriptors(n_pad):
        kv_abs = torch.cat([
            torch.arange(n_ctx, device=device),
            torch.full((q_len + n_pad,), _NOT_CONTEXT, dtype=torch.long, device=device),
        ])
        kv_block = torch.cat([
            torch.full((n_ctx,), -1, dtype=torch.long, device=device),
            torch.arange(q_len, device=device) // block_size,
            torch.full((n_pad,), -1, dtype=torch.long, device=device),
        ])
        return kv_abs, kv_block

    def build(n_pad):
        return _chunk_block_mask(anchor, start, keep, *descriptors(n_pad), 0, q_len, block_size, device)

    def predicate(mask, kv_len):
        """The mask_mod itself, over every (query, key) pair -- ``to_dense`` is per 128-block."""
        zero = torch.zeros((), dtype=torch.long, device=device)
        q_idx = torch.arange(q_len, device=device).view(-1, 1)
        kv_idx = torch.arange(kv_len, device=device).view(1, -1)
        return mask.mask_mod(zero, zero, q_idx, kv_idx)

    real_kv = n_ctx + q_len
    bare, padded = build(0), build(8192 - real_kv)
    bare_grid, padded_grid = predicate(bare, real_kv), predicate(padded, 8192)

    assert bare_grid.any(), "the mask under test is empty"
    assert not padded_grid[:, real_kv:].any(), "a query can reach a bucket-padded key"
    assert torch.equal(padded_grid[:, :real_kv], bare_grid), "padding changed which real keys are attended"
    # Wholly-masked blocks are skipped by the kernel, so the padding costs no attention.
    assert int(padded.kv_num_blocks.sum()) == int(bare.kv_num_blocks.sum()), "padding added score tiles"


def test_key_count_is_bucketed_so_the_kernel_shape_set_stays_bounded():
    """A step's key count must not decide a kernel shape.

    The draft attention compiles with ``dynamic=False``, so each distinct shape costs a
    recompile and exhausting dynamo's budget drops the frame to eager FlexAttention --
    which materializes the score matrix and OOMs. Unbucketed, the packed context length
    lands somewhere new almost every step, which is what took the 20k-token dapo runs
    down after ~5 steps. Bucketed, a whole run's worth of lengths collapses onto a
    handful of shapes.
    """
    from verl.models.transformers.dflash.flex_compile import SHAPE_BUDGET, bucket_kv_len

    # Per-rank context lengths across a run, at dapo's scale and variability.
    gen = torch.Generator().manual_seed(5)
    lengths = (torch.randint(40_000, 80_000, (150,), generator=gen) + 977).tolist()

    bucketed = {bucket_kv_len(n) for n in lengths}
    assert len(set(lengths)) > SHAPE_BUDGET, "the unbucketed lengths would not have tripped the budget"
    assert len(bucketed) <= SHAPE_BUDGET, f"{len(bucketed)} shapes still outgrow the {SHAPE_BUDGET} budget"
    for n, up in ((n, bucket_kv_len(n)) for n in lengths):
        assert up >= n, f"bucketing {n} to {up} would drop keys"


def test_shape_budget_fails_loudly_rather_than_degrading_to_eager():
    """Outgrowing the budget must raise here, not warn inside dynamo.

    Dynamo's own response to exhausting its recompile budget is to run the frame eagerly
    for the rest of the process, so the run dies of a CUDA OOM inside attention several
    steps after the churn that caused it, with a warning that names neither the shapes
    nor the padding that would have prevented them. Ours names both.
    """
    from verl.models.transformers.dflash.flex_compile import ShapeBudget

    budget = ShapeBudget("test attention", "the test's own padding", budget=4)
    for i in range(4):
        budget.record(i, 8192)
        budget.record(i, 8192)  # a repeat is free
    with pytest.raises(RuntimeError, match="eager FlexAttention"):
        budget.record(99, 8192)


def test_recompile_budget_survives_another_library_restoring_the_limit():
    """The dynamo limit must be re-established per call, not once at setup.

    ``ShapeBudget`` only fires first if dynamo's budget is the larger of the two, and
    that ordering is not something a one-shot raise can hold: the limits are
    process-global, and vLLM's ``_compilation_context`` saves ``cache_size_limit``,
    raises it for its own compile and puts the saved value back afterwards. Under
    verl's hybrid engine that happens in the training process, so a rollout engine
    starting after the drafter's first attention would otherwise hand the next step a
    limit low enough for dynamo to trip first -- and dynamo's way of tripping is the
    silent eager fallback that OOMs.
    """
    from verl.models.transformers.dflash.flex_compile import SHAPE_BUDGET, ensure_recompile_budget

    config = torch._dynamo.config
    saved = (config.recompile_limit, config.accumulated_recompile_limit)
    try:
        ensure_recompile_budget()
        assert config.recompile_limit > SHAPE_BUDGET

        # vLLM's save/raise/restore, with a limit captured before we ever ran.
        original = 8
        config.cache_size_limit = 2048
        config.cache_size_limit = original
        assert config.recompile_limit == original, "cache_size_limit should alias recompile_limit"

        ensure_recompile_budget()
        assert config.recompile_limit > SHAPE_BUDGET, (
            "dynamo would trip before the shape budget and fall back to eager"
        )
    finally:
        config.recompile_limit, config.accumulated_recompile_limit = saved


# --------------------------------------------------------------------------- #
# 2. Config knob (CPU)                                                        #
# --------------------------------------------------------------------------- #


def test_sp_mode_config_accepts_the_new_patterns():
    from verl.models.transformers.dflash.sp_patterns import SP_MODES
    from verl.workers.config.model import DFlashConfig

    for mode in SP_MODES:
        assert DFlashConfig(sp_mode=mode).sp_mode == mode
    with pytest.raises(ValueError, match="sp_mode"):
        DFlashConfig(sp_mode="splitkv")


def test_the_config_layer_and_the_pattern_layer_list_the_same_modes():
    """``model.py`` repeats the mode lists instead of importing them, so pin them equal.

    The config layer is loaded to validate a yaml, long before (and sometimes without) the
    draft model; importing ``sp_patterns`` there would drag torch and the whole draft stack
    into that path. The duplication is deliberate, and this is the check that keeps it
    honest -- a mode added on one side only would either be rejected by a valid config or
    accepted and then fall through to the ``cfp`` path.
    """
    from verl.models.transformers.dflash.sp_patterns import MERGING_SP_MODES, SP_MODES
    from verl.workers.config.model import _MERGING_SP_MODES, _SP_MODES

    assert _SP_MODES == SP_MODES
    assert _MERGING_SP_MODES == MERGING_SP_MODES


# --------------------------------------------------------------------------- #
# 2b. Balance strategies (CPU)                                                #
# --------------------------------------------------------------------------- #


def _dflash_chunk_costs(n_chunks, *, prompt_frac=0.1, n_blocks=64, ctx=8192, block_size=8):
    """Per-chunk attention cost under a realistic DFlash anchor layout.

    One packed sample: anchors are sampled uniformly over the *response* (the last
    ``1 - prompt_frac`` of the context) and each block attends ``[0, anchor)``. That
    produces the cost profile the balancers actually face -- flat across the prompt, since
    every block reads all of it, then falling across the response -- which is the profile
    that defeats mirror pairing. Mirrors the vectorised expression in
    ``rebalance_split_kv_context``.
    """
    prompt = int(ctx * prompt_frac)
    anchors = torch.linspace(prompt, ctx, n_blocks + 1)[:-1].round().long()
    chunk_rows = ctx // n_chunks
    lo = torch.arange(n_chunks) * chunk_rows
    span = torch.minimum(anchors.view(-1, 1), (lo + chunk_rows).view(1, -1)) - lo.view(1, -1)
    return span.clamp_min(0).sum(0).mul(block_size).tolist()


def _imbalance(costs, assign):
    """How far the busiest rank is above the mean, as a ratio (1.0 = perfectly balanced)."""
    loads = [sum(costs[c] for c in bundle) for bundle in assign]
    return max(loads) / (sum(loads) / len(loads))


def _dflash_cost_matrix(n_chunks, *, prompt_frac=0.1, n_blocks=64, ctx=8192, block_size=8):
    """:func:`_dflash_chunk_costs`, un-summed: the cost of each (draft block, chunk) pair.

    The solver wants the pairs rather than their column sums, because a pair with no cost
    is a dependency the mask removed and so contributes no pin to the hypergraph.
    """
    prompt = int(ctx * prompt_frac)
    anchors = torch.linspace(prompt, ctx, n_blocks + 1)[:-1].round().long()
    chunk_rows = ctx // n_chunks
    lo = torch.arange(n_chunks) * chunk_rows
    span = torch.minimum(anchors.view(-1, 1), (lo + chunk_rows).view(1, -1)) - lo.view(1, -1)
    return span.clamp_min(0).mul(block_size)


@pytest.mark.parametrize("sp_size", [4, 8, 16])
@pytest.mark.parametrize("prompt_frac", [0.05, 0.3, 0.5, 0.7])
def test_the_closed_form_deal_matches_dcps_planner(sp_size, prompt_frac):
    """The closed form lands where the solver does, for a fraction of the planning cost.

    The comparison each side runs at its own granularity, because granularity is part of
    what each method *is*: the closed form prices ``chunks_per_rank_of('cost_lpt')`` chunks
    a rank, DCP cuts the sequence into blocks of ``DCP_BLOCK`` rows, which here is the finer
    of the two. Giving the solver the finer decomposition is the generous reading, and it is
    the paper's own premise.

    Two things are pinned. Both deals are near-perfectly balanced and neither materially
    beats the other, which is the ablation's result: on this problem a replicated query set
    leaves each block's cost independent of which rank it lands on, so the connectivity term
    the hypergraph exists to minimise is nearly constant and the objective collapses to
    makespan under a balance constraint -- a problem LPT already solves. And the solver
    costs enough per call to matter, since DCP replans every iteration and this workload
    draws fresh anchors every step, so its plan cannot be prefetched the way the paper's is.
    """
    from verl.models.transformers.dflash.sp_patterns import (
        _deal_chunks,
        _deal_chunks_dcp,
        chunks_per_rank_of,
    )
    from verl.models.transformers.dflash.dcp_planner import DCP_BLOCK, kahypar_available

    if not kahypar_available():
        pytest.skip("DCP's planner needs KaHyPar (pip install kahypar)")

    ctx, block_size = 8192 * sp_size, 8
    k = chunks_per_rank_of("cost_lpt")
    costs = _dflash_chunk_costs(sp_size * k, prompt_frac=prompt_frac, ctx=ctx, block_size=block_size)
    t0 = time.perf_counter()
    ours = _imbalance(costs, _deal_chunks(costs, sp_size, k))
    ours_ms = (time.perf_counter() - t0) * 1e3

    n_dcp = ctx // DCP_BLOCK
    matrix = _dflash_cost_matrix(n_dcp, prompt_frac=prompt_frac, ctx=ctx, block_size=block_size)
    t0 = time.perf_counter()
    assign = _deal_chunks_dcp(matrix, sp_size, block_size)
    dcp_ms = (time.perf_counter() - t0) * 1e3
    dcp = _imbalance(matrix.sum(0).tolist(), assign)

    assert ours < 1.05, f"the closed-form deal leaves {ours:.4f}x imbalance"
    assert dcp < 1.05, f"the solver leaves {dcp:.4f}x imbalance, so it is not the strong baseline"
    assert ours - dcp < 0.03, f"the planner materially beats the closed form: {dcp:.4f} vs {ours:.4f}"
    assert dcp_ms > 5 * ours_ms, (
        f"the solver planned in {dcp_ms:.1f} ms against the closed form's {ours_ms:.2f} ms, so the "
        "planning cost this ablation reports is no longer there to report"
    )


@pytest.mark.parametrize("sp_size", [4, 8, 16])
@pytest.mark.parametrize("prompt_frac", [0.05, 0.3, 0.5, 0.7])
def test_pricing_the_chunks_beats_the_free_permutation_on_the_key_side(sp_size, prompt_frac):
    """The balance-ratio ablation proper: ``none`` vs ``zigzag`` vs ``cost_lpt``.

    This is the comparison that decides whether the cost model earns its keep, because
    zigzag is the strongest balancer that reads no costs at all. It closes most of the gap
    where the profile is near-affine (a short prompt, so nearly every chunk's cost falls
    linearly) and then collapses as the prompt grows: at half prompt it recovers almost
    nothing, and past that it is bit-for-bit the untouched shard, because mirror-pairing a
    *flat* profile is a no-op. The priced deal is within a few points of perfect
    throughout. Asserted as a fraction of the gap each strategy closes, which is the form
    that is comparable across ``prompt_frac``.
    """
    from verl.models.transformers.dflash.sp_patterns import (
        _deal_chunks,
        _deal_chunks_zigzag,
        chunks_per_rank_of,
    )

    # The shipped granularity, so this test tracks what production actually runs.
    k = chunks_per_rank_of("cost_lpt")
    costs = _dflash_chunk_costs(sp_size * k, prompt_frac=prompt_frac)
    none = _imbalance(costs, [list(range(r * k, (r + 1) * k)) for r in range(sp_size)])
    # Zigzag is defined on two chunks a rank; giving it the same total chunk count would
    # be giving it a granularity its own formulation does not have.
    zz_costs = _dflash_chunk_costs(sp_size * 2, prompt_frac=prompt_frac)
    zigzag = _imbalance(zz_costs, _deal_chunks_zigzag(sp_size, 2))
    ours = _imbalance(costs, _deal_chunks(costs, sp_size, k))

    closed = lambda x: (none - x) / (none - 1.0)  # noqa: E731 -- fraction of the gap removed
    assert none > 1.05, f"the profile under test is already balanced ({none:.3f})"
    assert closed(ours) > 0.75, f"the priced deal only closes {closed(ours):.0%} of the gap"
    if prompt_frac >= 0.5:
        # The regime where a free permutation has nothing to work with, and the headline of
        # the ablation, so it is asserted rather than merely observed. The bound loosens
        # with small groups (a 4-rank pairing has fewer, coarser pairs to get wrong) and
        # tightens as the group grows: measured 26% of the gap at 4 ranks, 13% at 8, 6% at
        # 16 -- so the argument gets *stronger* exactly where sequence parallelism is used.
        assert closed(zigzag) < 0.35, (
            f"mirror pairing closed {closed(zigzag):.0%} of the gap at prompt_frac="
            f"{prompt_frac}, so the case for pricing the chunks is weaker than claimed"
        )
        assert closed(ours) > closed(zigzag) + 0.5


@pytest.mark.parametrize("sp_size", [4, 8])
def test_every_deal_is_a_partition_that_preserves_the_row_count(sp_size):
    """Whatever a deal decides, every chunk must go to exactly one rank.

    The all-to-all that moves the rows is laid out from the deal alone -- send counts on
    one side, receive counts on the other -- so a deal that dropped or duplicated a chunk
    would not be caught as a wrong answer but as a mismatched exchange, or silently as a
    context with a hole in it.

    The count per rank is pinned only for the deals that promise it. DCP does not: its
    balance constraint covers memory rather than fixing it, so it hands out uneven counts,
    and it is the executor's job to cope. The looseness is bounded here so that a plan which
    starved or buried a rank shows up as a failure rather than as an out-of-memory later.
    """
    from verl.models.transformers.dflash.sp_patterns import (
        _deal_chunks,
        _deal_chunks_dcp,
        _deal_chunks_zigzag,
    )
    from verl.models.transformers.dflash.dcp_planner import kahypar_available

    k = 4
    equal_count = {
        "cost_lpt": lambda m, t: _deal_chunks(m.sum(0).tolist(), t, k),
        "zigzag": lambda m, t: _deal_chunks_zigzag(t, k),
    }
    for name, deal in equal_count.items():
        for prompt_frac in (0.0, 0.5, 0.95, 1.0):
            matrix = _dflash_cost_matrix(sp_size * k, prompt_frac=prompt_frac)
            assign = deal(matrix, sp_size)
            assert len(assign) == sp_size
            assert all(len(bundle) == k for bundle in assign), f"{name}: uneven bundles"
            _assert_partition(assign, sp_size * k, name)

    if not kahypar_available():
        pytest.skip("DCP's planner needs KaHyPar (pip install kahypar)")
    for prompt_frac in (0.0, 0.5, 0.95, 1.0):
        n = sp_size * 32
        matrix = _dflash_cost_matrix(n, prompt_frac=prompt_frac, ctx=8192 * sp_size, block_size=8)
        assign = _deal_chunks_dcp(matrix, sp_size, 8)
        assert len(assign) == sp_size
        _assert_partition(assign, n, "dcp")
        counts = [len(b) for b in assign]
        assert min(counts) > 0, "dcp: a rank was left with no context at all"
        assert max(counts) <= 6 * (n / sp_size), f"dcp: one rank took {max(counts)} of {n} chunks"


def _assert_partition(assign, n_chunks, name):
    flat = sorted(c for bundle in assign for c in bundle)
    assert flat == list(range(n_chunks)), f"{name}: not a partition"
    assert all(bundle == sorted(bundle) for bundle in assign), (
        f"{name}: chunk ids must come back sorted, the exchange layout assumes it"
    )


@pytest.mark.parametrize("sp_size", [2, 4, 8])
def test_zigzag_is_exact_on_the_query_side_where_the_cost_is_affine(sp_size):
    """``zigzag_ring``'s partition needs no cost model, and this is why.

    A draft block attends ``[sample_start, anchor)``, and the list is sample-major with
    anchors ascending, so a block's cost is affine in its index. Mirror-pairing an affine
    profile equalises it *exactly* -- not approximately -- which is what lets ``ring`` be
    balanced by a static permutation. (The key side is a different profile and a different
    story; see the ablation above.)

    Also pins that each rank's slice of the reordered list really is its mirror pair, since
    everything downstream keeps slicing contiguously and would not notice otherwise.
    """
    from verl.models.transformers.dflash.sp_patterns import zigzag_block_order

    n_blocks = 16 * sp_size
    per_rank = n_blocks // sp_size
    order = zigzag_block_order(n_blocks, sp_size)
    assert sorted(order.tolist()) == list(range(n_blocks)), "not a permutation"

    half = per_rank // 2
    for rank in range(sp_size):
        mine = order[rank * per_rank : (rank + 1) * per_rank].tolist()
        assert mine[:half] == list(range(rank * half, (rank + 1) * half)), f"rank {rank}: head chunk"
        tail = 2 * sp_size - 1 - rank
        assert mine[half:] == list(range(tail * half, (tail + 1) * half)), f"rank {rank}: mirror chunk"

    q_cost = torch.arange(1, n_blocks + 1, dtype=torch.float64)
    zig = q_cost[order].view(sp_size, per_rank).sum(1)
    contig = q_cost.view(sp_size, per_rank).sum(1)
    assert torch.allclose(zig, zig[0].expand_as(zig)), f"zigzag is not exact on an affine cost: {zig}"
    if sp_size > 1:
        assert (contig.max() / contig.mean()).item() > 1.2, "the contiguous partition under test is balanced"


def test_exported_model_file_stays_self_contained():
    """``dflash_model.py`` is copied verbatim into the exported checkpoint.

    ``export_dflash_checkpoint`` ships that one file next to the weights and vLLM loads
    it through ``auto_map`` / ``trust_remote_code``, so it must not import anything from
    ``verl``. The new patterns are reached from it through a duck-typed ``sp_ctx`` object
    for exactly this reason: the strategy code lives on the trainer side, and under vLLM
    ``sp_ctx`` is ``None`` and the local attention path runs unchanged. An import added
    here would break rollout weight loading, not the trainer, so pin it.
    """
    import ast
    import pathlib

    import verl.models.transformers.dflash.dflash_model as exported

    source = pathlib.Path(exported.__file__).read_text()
    offenders = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                offenders.append(f"relative import of {node.module!r}")
            elif node.module and node.module.split(".")[0] == "verl":
                offenders.append(f"from {node.module}")
        elif isinstance(node, ast.Import):
            offenders.extend(f"import {a.name}" for a in node.names if a.name.split(".")[0] == "verl")
    assert not offenders, f"the exported draft model must not depend on verl: {offenders}"


def test_sp_context_contributes_no_state_to_sync():
    """The patterns must not add parameters or buffers to the drafter.

    The colocate weight sync streams ``dflash_draft.state_dict()`` (plus the base embed /
    lm_head) to vLLM, so anything a strategy registered on the module would land in the
    rollout payload and be rejected as an unexpected key. Strategies are therefore plain
    objects, not ``nn.Module``s, and hold only metadata.
    """
    from verl.models.transformers.dflash.sp_patterns import (
        DFlashRingContext,
        DFlashRingX1Context,
        DFlashSplitKVContext,
    )

    meta = dict(
        anchor_all=torch.zeros(4, dtype=torch.long),
        start_all=torch.zeros(4, dtype=torch.long),
        keep_all=torch.ones(4, dtype=torch.bool),
        own_start=0,
        own_end=2,
        block_size=BLOCK_SIZE,
        ctx_abs_pos=torch.arange(8),
        ctx_nnz=16,
    )
    for cls in (DFlashRingContext, DFlashRingX1Context, DFlashSplitKVContext):
        ctx = cls(None, 2, 0, **meta)
        assert not isinstance(ctx, torch.nn.Module)
        assert not any(isinstance(v, torch.nn.Parameter) for v in vars(ctx).values())


def test_sp_mode_config_rejects_the_fa4_kernel_for_merging_patterns():
    """FA4 exposes no differentiable log-sum-exp, so the merge would be silently wrong."""
    from verl.models.transformers.dflash.sp_patterns import MERGING_SP_MODES
    from verl.workers.config.model import DFlashConfig

    DFlashConfig(sp_mode="usp", flex_kernel_backend="flash")
    for mode in MERGING_SP_MODES:
        with pytest.raises(ValueError, match="flex_kernel_backend"):
            DFlashConfig(sp_mode=mode, flex_kernel_backend="flash")


def test_only_cfp_gathers_the_context_across_the_sp_group(monkeypatch):
    """The engine must hand the merging patterns the shard, not the gathered sequence.

    Only ``cfp`` wants the whole sequence on every rank. Ulysses and the merging patterns
    each keep the shard, for different reasons, and a gather is not merely wasteful for
    them: the draft derives its "global" context length from ``local_nnz * sp_size``, so a
    gathered context inflates that by ``sp_size``, stretching the mask, the key RoPE
    positions and the split-KV cost model onto a sequence that does not exist.
    """
    from verl.models.transformers.dflash import monkey_patch as mp
    from verl.models.transformers.dflash.sp_patterns import SP_MODES
    from verl.utils import ulysses

    sp_size, local_nnz = 4, 8
    calls = []

    def fake_gather(hidden, **kwargs):
        calls.append(kwargs)
        return hidden.repeat(sp_size, 1)

    monkeypatch.setattr(ulysses, "gather_outputs_and_unpad", fake_gather)
    model = types.SimpleNamespace(
        _dflash_captured={0: torch.zeros(local_nnz, HIDDEN_SIZE), 1: torch.zeros(local_nnz, HIDDEN_SIZE)},
        _dflash_target_layer_ids=[0, 1],
    )
    inputs = {"sp_size": sp_size, "sp_group": object(), "pad_size": 0}

    for mode, gathers in ((m, m == "cfp") for m in SP_MODES):
        calls.clear()
        out = mp._gather_context_hidden(model, inputs, sp_mode=mode)
        assert bool(calls) is gathers, f"sp_mode={mode!r} should {'' if gathers else 'not '}gather"
        assert out.shape == (local_nnz * sp_size if gathers else local_nnz, 2 * HIDDEN_SIZE)


# --------------------------------------------------------------------------- #
# 3. / 4. Multi-GPU equivalence and convergence                               #
# --------------------------------------------------------------------------- #


def _build_modules(device, dtype=torch.float32, seed=0):
    from transformers import Qwen3Config

    torch.manual_seed(seed)
    config = Qwen3Config(
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        # Deliberately *not* grouped-query: at these tiny sizes the FlexAttention Triton
        # template has no autotune choice for a GQA problem (it raises
        # NoValidChoicesError for e.g. 4 q-heads over 2 kv-heads at q=80/kv=270,
        # independent of dtype and head_dim), which has nothing to do with the patterns
        # under test. The grouped path is covered at controllable shapes by
        # test_partial_merge_reproduces_monolithic_attention[2-*].
        num_key_value_heads=4,
        intermediate_size=128,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=512,
        head_dim=HEAD_DIM,
        attention_dropout=0.0,
    )
    config.dflash_config = {"target_layer_ids": [0, 1], "mask_token_id": MASK_TOKEN_ID}
    config.num_target_layers = 2
    config.block_size = BLOCK_SIZE
    config._attn_implementation = "flex_attention"
    config.flex_kernel_backend = "triton"
    draft = DFlashDraftTransformer(config).to(device=device, dtype=dtype)
    embed = torch.nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE).to(device=device, dtype=dtype)
    lm_weight = torch.nn.Parameter(torch.randn(VOCAB_SIZE, HIDDEN_SIZE, device=device, dtype=dtype) * 0.02)
    return draft, embed, lm_weight, len(draft.target_layer_ids)


def _make_inputs(device, n_ctx_layers, dtype=torch.float32, seed=1):
    torch.manual_seed(seed)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.long, device=device)
    input_ids = torch.randint(0, VOCAB_SIZE - 1, (TOTAL_NNZ,), device=device)
    loss_mask = torch.zeros(TOTAL_NNZ, dtype=torch.float32, device=device)
    loss_mask[30:70] = 1.0  # sample A
    loss_mask[110:140] = 1.0  # sample B
    loss_mask[185:190] = 1.0  # sample C
    target_hidden = torch.randn(TOTAL_NNZ, n_ctx_layers * HIDDEN_SIZE, device=device, dtype=dtype)
    return input_ids, loss_mask, cu_seqlens, target_hidden


def _shard_context(target_hidden, sp_size, sp_rank):
    """The context slice the base model's own SP forward would have left on this rank."""
    pad = (-target_hidden.shape[0]) % sp_size
    if pad:
        target_hidden = F.pad(target_hidden, (0, 0, 0, pad))
    return target_hidden.chunk(sp_size, dim=0)[sp_rank].contiguous()


def _embed_fn(embed):
    def fn(ids):
        with torch.no_grad():
            return embed(ids)

    return fn


def _logits_fn(lm_weight):
    def fn(hidden):
        return F.linear(hidden, lm_weight.detach().to(hidden.dtype))

    return fn


def test_gathered_context_is_rejected_under_the_merging_modes():
    """The wiring checked above is checked again here, where it is consumed.

    A gathered context satisfies every shape the draft asserts -- it is *longer* than the
    packed sequence, not shorter -- so without this the run merely gets slow and wrong
    instead of stopping.
    """
    import torch.distributed as dist

    device = torch.device("cpu")
    draft, embed, lm_weight, n_ctx_layers = _build_modules(device)
    input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device, n_ctx_layers)

    # The check has to happen before the first collective, so a single-rank group standing in
    # for a group of ``sp_size`` is enough to reach it -- and is what keeps this test cheap.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(s.getsockname()[1])
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        with pytest.raises(ValueError, match="gathered context"):
            dflash_train_forward(
                draft_transformer=draft,
                target_hidden=target_hidden,  # the whole sequence, as if it had been gathered
                input_ids=input_ids,
                loss_mask=loss_mask,
                cu_seqlens=cu_seqlens,
                embed_fn=_embed_fn(embed),
                logits_fn=_logits_fn(lm_weight),
                mask_token_id=MASK_TOKEN_ID,
                block_size=BLOCK_SIZE,
                num_anchors=8,
                loss_decay_gamma=7.0,
                sp_size=2,
                sp_rank=0,
                sp_group=dist.group.WORLD,
                sp_mode="split_kv",
                attention_backend="flex_attention",
                anchor_seed=0,
            )
    finally:
        dist.destroy_process_group()


def _sp_mean_grads(draft, world_size):
    """The gradient the optimizer sees: FSDP mean-reduces over the ``dp_shard x sp`` mesh."""
    import torch.distributed as dist

    out = {}
    for name, p in draft.named_parameters():
        g = (p.grad if p.grad is not None else torch.zeros_like(p)).detach().clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        out[name] = g / world_size
    return out


# These two are ratios of *counts* -- correct-token hits and accepted-prefix lengths over
# supervised rows, summed across the group -- so they are integers over integers and do
# not depend on the arithmetic at all, only on which rows were supervised and which
# argmax won. Requiring them to be exactly equal is what pins "every mode trains the
# same thing"; the mean-loss metrics below are arithmetic and get a tolerance instead.
_COUNTING_METRICS = ("dflash/accuracy", "dflash/acceptance_length")

# The modes that pin the K/V and move the queries. They are one arithmetic under different
# deals of the context rows, so they are checked against each other as well as against cfp.
_SPLIT_KV_FAMILY = ("ringx1", "split_kv", "split_kv_nobal", "split_kv_zigzag", "split_kv_dcp")

# ``(mode, n_query_chunks)`` pairs the equivalence phase runs. Every mode is covered, and
# split_kv appears twice: two query groups take a different path through the merge (a
# second flex launch, a second LSE all-reduce) and must land in the same place as one.
_EQUIVALENCE_RUNS = (
    ("usp", 1),
    ("ring", 1),
    ("zigzag_ring", 1),
    ("ringx1", 1),
    ("split_kv", 1),
    ("split_kv", 2),
    ("split_kv_nobal", 1),
    ("split_kv_zigzag", 1),
    ("split_kv_dcp", 1),
)


def _run(draft, world_size, rank, group, mode, target_hidden, sharded, query_chunks=1, **common):
    draft.zero_grad(set_to_none=True)
    loss, metrics = dflash_train_forward(
        draft_transformer=draft,
        target_hidden=sharded if mode != "cfp" else target_hidden,
        sp_size=world_size,
        sp_rank=rank,
        sp_group=group,
        sp_mode=mode,
        sp_n_query_chunks=query_chunks,
        **common,
    )
    assert loss is not None, f"{mode}: no loss"
    loss.backward()
    return loss.detach().clone(), metrics, _sp_mean_grads(draft, world_size)


def _sp_mean(value, world_size):
    """The full-batch quantity behind a per-rank one.

    Per-rank losses are *not* comparable across modes: CFP strides the real block list
    while the other three chunk a padded one, so a rank owns different blocks depending
    on the mode. The normalisation (``sp_size * num_r / W``) is chosen so the mean over
    the group is the single-rank full-batch loss, and that is what has to agree.
    """
    import torch.distributed as dist

    out = value.detach().clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return (out / world_size).item()


def _assert_tokens_release_their_buffers(group, world_size):
    """Every collective must leave its token empty once waited.

    A token is reachable from the ``ctx`` of both of its autograd nodes, so a token that
    still refers to a buffer closes the cycle ``tok -> buf -> buf.grad_fn -> ctx -> tok``.
    That cycle is invisible to reference counting and, because the ``start`` node holds
    its ``next_functions``, it pins the entire upstream graph -- so leaving a buffer
    behind leaks not a message but every activation saved for the step. Asserting the
    fields directly states the invariant that keeps the graph refcount-collectable.
    """
    from verl.models.transformers.dflash.sp_comm import (
        all_gather_start,
        all_gather_wait,
        all_reduce_start,
        all_reduce_wait,
        new_pending,
        reduce_scatter_start,
        reduce_scatter_wait,
        ring_exchange_start,
        ring_exchange_wait,
    )

    pairs = {
        "all_gather": (all_gather_start, all_gather_wait, (4, 3)),
        "reduce_scatter": (reduce_scatter_start, reduce_scatter_wait, (4 * world_size, 3)),
        "all_reduce": (all_reduce_start, all_reduce_wait, (4, 3)),
        "ring_exchange": (ring_exchange_start, ring_exchange_wait, (4, 3)),
    }
    for name, (start, wait, shape) in pairs.items():
        tok = new_pending(group)
        x = torch.randn(*shape, device="cuda", requires_grad=True)
        out = wait(start(x, tok), tok)
        assert tok.work is None and tok.buf is None, f"{name}: forward token still holds {tok.buf is not None}"
        out.square().sum().backward()
        assert tok.grad_work is None and tok.grad_buf is None, f"{name}: backward token still holds a buffer"
        assert x.grad is not None, f"{name}: no gradient reached the input"


def _assert_step_memory_is_flat(run, draft, device, rank, warmup=2, steps=4):
    """A step must hand back everything it took, with the cycle collector switched off.

    ``gc`` is disabled for the measurement on purpose: with it enabled a cycle is merely
    freed *late*, at a moment decided by allocation counts that ignore device memory, and
    the leak shows up on a cluster as an unbounded climb (it was first seen as +1.7 GiB
    per step) while a short test could pass. Disabled, retention is immediate and exact.

    Exact is also why the bound is zero rather than a tolerance: the steps are identical
    in shape, so a correct implementation returns to the same allocated byte count, and
    the leak this pins was only ~600 KiB per step at test size -- it would sit comfortably
    inside any slack loose enough to feel safe.
    """
    import gc

    from verl.models.transformers.dflash.sp_patterns import MERGING_SP_MODES

    for mode in MERGING_SP_MODES:
        for _ in range(warmup):  # first steps also fill the mask cache and autotune buffers
            run(mode)
        draft.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize(device)
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            base = torch.cuda.memory_allocated(device)
            for _ in range(steps):
                run(mode)
                draft.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            growth = torch.cuda.memory_allocated(device) - base
        finally:
            if was_enabled:
                gc.enable()
        assert growth == 0, (
            f"rank {rank}: {mode} retains {growth / 1024:.0f} KiB over {steps} identically "
            f"shaped steps ({growth / steps / 1024:.0f} KiB per step) -- a step's graph is "
            "outliving it, which scales with activation size and will climb without bound "
            "at model scale"
        )


def _worker(rank, world_size, port, phase):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    try:
        draft, embed, lm_weight, n_ctx = _build_modules(device, seed=0)
        draft.eval()
        input_ids, loss_mask, cu_seqlens, target_hidden = _make_inputs(device, n_ctx, seed=1)
        sharded = _shard_context(target_hidden, world_size, rank)
        common = dict(
            input_ids=input_ids,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            embed_fn=_embed_fn(embed),
            logits_fn=_logits_fn(lm_weight),
            mask_token_id=MASK_TOKEN_ID,
            block_size=BLOCK_SIZE,
            num_anchors=8,
            loss_decay_gamma=7.0,
            attention_backend="flex_attention",
            flex_kernel_backend="triton",
            # One anchor set for every mode, so all runs supervise the same positions.
            anchor_seed=1234,
        )
        run = lambda mode, query_chunks=1: _run(  # noqa: E731
            draft, world_size, rank, dist.group.WORLD, mode, target_hidden, sharded, query_chunks, **common
        )

        if phase == "equivalence":
            base_loss, base_metrics, base_grads = run("cfp")
            base_loss = _sp_mean(base_loss, world_size)
            # USP shares the padded contiguous block partition with every mode but
            # zigzag_ring, so unlike CFP it is comparable rank-for-rank and localises a
            # failure to one rank's own blocks.
            usp_local, _, _ = run("usp")
            family = {}
            # split_kv is run twice: once as configured (one query group) and once split into
            # two, which takes a different path through the merge and must land in the same place.
            for mode, chunks in _EQUIVALENCE_RUNS:
                loss, metrics, grads = run(mode, chunks)
                if mode in _SPLIT_KV_FAMILY:
                    family[mode] = (loss, grads)
                for key in _COUNTING_METRICS:
                    assert metrics[key] == base_metrics[key], (
                        f"rank {rank}: {mode} trains a different set of rows than cfp: "
                        f"{key} {metrics[key]} vs {base_metrics[key]}"
                    )
                for key, want in base_metrics.items():
                    assert abs(metrics[key] - want) < 1e-4, f"rank {rank}: {mode} metric {key}"
                assert abs(_sp_mean(loss, world_size) - base_loss) < 2e-4, (
                    f"rank {rank}: {mode} full-batch loss vs cfp: {_sp_mean(loss, world_size)} vs {base_loss}"
                )
                if mode != "zigzag_ring":
                    assert abs(loss.item() - usp_local.item()) < 2e-4, (
                        f"rank {rank}: {mode} owns the same blocks as usp but its loss differs: "
                        f"{loss.item()} vs {usp_local.item()}"
                    )
                for name, ref in base_grads.items():
                    torch.testing.assert_close(
                        grads[name], ref, rtol=2e-3, atol=2e-4, msg=f"rank {rank}: {mode} grad {name}"
                    )
                # Same mode, same inputs, twice: a training run has to be reproducible.
                again_loss, _, again_grads = run(mode, chunks)
                assert again_loss.item() == loss.item(), f"rank {rank}: {mode} forward is not reproducible"
                for name, g in grads.items():
                    assert torch.equal(again_grads[name], g), (
                        f"rank {rank}: {mode} gradient for {name} is not reproducible"
                    )

            # The split-KV family runs one arithmetic under four different deals of the
            # context rows (and, for ringx1, a different reduction width). Which rank holds
            # a row must not change the result at all, so these are held to a tolerance an
            # order of magnitude tighter than the cross-pattern one above -- all that
            # separates them is the order of a sum over ranks.
            ref_mode = "split_kv"
            ref_loss, ref_grads = family[ref_mode]
            for mode, (loss, grads) in family.items():
                assert abs(loss.item() - ref_loss.item()) < 2e-5, (
                    f"rank {rank}: {mode} and {ref_mode} should compute the same attention, "
                    f"got {loss.item()} vs {ref_loss.item()}"
                )
                for name, ref in ref_grads.items():
                    torch.testing.assert_close(
                        grads[name], ref, rtol=2e-4, atol=2e-5, msg=f"rank {rank}: {mode} vs {ref_mode} {name}"
                    )

        elif phase == "no_leak":
            _assert_tokens_release_their_buffers(dist.group.WORLD, world_size)
            _assert_step_memory_is_flat(
                lambda mode: _run(
                    draft, world_size, rank, dist.group.WORLD, mode, target_hidden, sharded, **common
                ),
                draft,
                device,
                rank,
            )

        elif phase == "convergence":
            # Same initial weights, same batch, a few real optimizer steps per mode: the
            # trajectories must stay together rather than merely agreeing at step 0.
            init = {name: p.detach().clone() for name, p in draft.named_parameters()}
            trajectories = {}
            finals = {}
            for mode in ("cfp", "ring", "zigzag_ring", "ringx1", "split_kv", "split_kv_dcp"):
                with torch.no_grad():
                    for name, p in draft.named_parameters():
                        p.copy_(init[name])
                opt = torch.optim.SGD(draft.parameters(), lr=0.05)
                losses = []
                for _ in range(4):
                    opt.zero_grad(set_to_none=True)
                    loss, _, _ = _run(
                        draft, world_size, rank, dist.group.WORLD, mode, target_hidden, sharded, **common
                    )
                    # _run already reduced the grads for inspection; the SP mean is what
                    # FSDP would apply, so mirror it onto the parameters before stepping.
                    for p in draft.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                            p.grad /= world_size
                    opt.step()
                    losses.append(_sp_mean(loss, world_size))
                trajectories[mode] = losses
                # state_dict, not named_parameters: this is literally the payload
                # ``_iter_drafter_weights`` streams to vLLM, so comparing it after a few
                # steps is what shows the pattern cannot change what rollout receives.
                finals[mode] = {name: t.detach().clone() for name, t in draft.state_dict().items()}
            for mode in trajectories:
                if mode == "cfp":
                    continue
                for step, (got, want) in enumerate(
                    zip(trajectories[mode], trajectories["cfp"], strict=True)
                ):
                    assert abs(got - want) < 5e-4, (
                        f"rank {rank}: {mode} diverges from cfp at step {step}: {got} vs {want}"
                    )
                assert finals[mode].keys() == finals["cfp"].keys(), (
                    f"rank {rank}: {mode} changes the drafter's state_dict, which is the vLLM sync payload"
                )
                for name, ref in finals["cfp"].items():
                    torch.testing.assert_close(
                        finals[mode][name], ref, rtol=2e-3, atol=2e-4, msg=f"rank {rank}: {mode} param {name}"
                    )
    finally:
        dist.destroy_process_group()


def _spawn(phase, world_size=2):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(world_size, port, phase), nprocs=world_size, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")
def test_ring_and_split_kv_match_cfp():
    _spawn("equivalence")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")
def test_ring_and_split_kv_converge_like_cfp():
    _spawn("convergence")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")
def test_ring_and_split_kv_release_each_step():
    _spawn("no_leak")


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires >= 4 GPUs")
def test_ring_and_split_kv_match_cfp_at_sp4():
    """sp=4 pads 9 blocks to 12 (so a rank owns only padded blocks) and no longer divides
    the KV head count, which is where the head-replication and empty-chunk paths live."""
    _spawn("equivalence", world_size=4)
