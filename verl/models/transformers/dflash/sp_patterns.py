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

"""Sequence-parallel communication patterns for the DFlash draft attention.

The draft attention couples ``Q`` draft queries to ``S`` context keys, and there are
only three ways to pay for that coupling across ``t`` ranks. Every mode below is
exact -- they differ in what they replicate, what they move, and how they decide which
rank holds what:

``cfp``
    All-gathers the context so every rank re-projects all ``S`` rows and runs no
    collective inside the attention. Replicates ``S``-sized projection compute.
    Implemented in ``online.py`` / ``monkey_patch.py``, not here.

``usp``
    Keeps the context sharded and switches the shard dimension from sequence to head
    with two all-to-alls per layer. Moves ``S``-sized K/V every layer. Implemented in
    ``usp.py``.

``ring``
    Keeps queries sharded by draft block and rotates the K/V shards around the group,
    merging the per-hop partial attentions locally. Moves ``S``-sized K/V ``t-1``
    times per layer -- more traffic than ``usp``, but only point-to-point, and no rank
    ever needs the whole context at once.

``zigzag_ring``
    ``ring`` with the load-balanced query partition of zigzag / striped ring attention:
    the block list is cut into ``2t`` chunks and rank ``r`` takes chunks ``r`` and
    ``2t-1-r``. A block's cost is the length of its context window, which grows with its
    anchor, so mirror-pairing the chunks equalises the ranks *exactly* when that cost is
    affine in the block index -- which it is on the query side. Same transport and same
    traffic as ``ring``; only the partition differs. See :func:`zigzag_block_order`.

``ringx1``
    The query-movement baseline of ringX (Yin et al., SC'25): ``broadcast(q)``,
    ``all_reduce(lse)``, ``reduce(lse, out)``. K/V stay pinned and the queries travel,
    which is the same primitive ``split_kv`` uses -- so it isolates what ``split_kv``
    adds on top of the primitive rather than the primitive itself. It differs in exactly
    three ways, all of them ``split_kv`` optimizations: the merged partial is reduced
    *before* ``o_proj`` (so the reduction is ``n_heads * head_dim`` wide instead of
    ``hidden_size``), the merge epilogue is eager rather than fused, and the context
    shards are left where the base model put them (no cost-based re-deal).

``split_kv``
    Pins the K/V where they were produced and moves the *queries* instead: gather the
    draft hidden states, have every rank attend its own key shard, and merge the
    partials with a log-sum-exp reduction. Traffic is ``O(Q)`` per layer and therefore
    **independent of the context length**, which is what makes it the asymptotically
    cheapest pattern for this drafter: ``Q = b * num_anchors * block_size`` is fixed by
    the sampling budget while ``S`` grows.

``split_kv_nobal`` / ``split_kv_dcp``
    The same transport as ``split_kv`` with the balance strategy swapped, which is what
    makes the balance contribution measurable in isolation: ``nobal`` keeps the base
    model's own contiguous shards, and ``dcp`` replaces the closed-form deal with a
    DCP-style planner (fine-grained blocks, balance-constrained refinement) whose
    planning time is charged to the step. See :func:`rebalance_split_kv_context`.

What makes the last one possible is specific to DFlash: the context is captured
detached (so K/V gradients never leave the rank that owns the keys), each draft block
attends to a contiguous *prefix* of the context (so a partial over a key range is well
defined), blocks are mutually independent, and ``o_proj`` is linear -- which lets each
rank project its own partial before the merge and halves the merge traffic.

Both new patterns rest on the identity that softmax over a union of key sets is an
exponentially-weighted sum of the per-set softmaxes:

    O = sum_r exp(lse_r - lse) * O_r,   lse = log sum_r exp(lse_r)

accumulated here in fp32 (:class:`_PartialMerge`). It requires the attention kernel to
return the log-sum-exp *and* to be differentiable through it, which the FlexAttention
Triton backend is and the FA4 ("flash") backend explicitly is not -- see
:func:`~verl.models.transformers.dflash.dflash_model._flex_flash_forward`. The factory
rejects that combination rather than silently producing wrong gradients.

Overlap is provided by :mod:`.sp_comm`, whose collectives are split into ``start`` and
``wait`` autograd nodes so that compute placed between them hides the transfer in the
forward *and* the gradient transfer in the backward.
"""

import heapq
import math
import time
from collections import Counter
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, rotate_half

from . import dcp_planner
from .dcp_planner import dcp_block_rows, kahypar_available
from .flex_compile import ShapeBudget, bucket_kv_len, ensure_recompile_budget
from .merge_kernels import _eager_scale_and_pack, scale_and_pack
from .sp_comm import (
    all_gather_start,
    all_gather_wait,
    all_reduce_start,
    all_reduce_wait,
    all_to_all_v,
    new_pending,
    reduce_scatter_start,
    reduce_scatter_wait,
    ring_exchange_start,
    ring_exchange_wait,
)

__all__ = [
    "DFlashRingContext",
    "DFlashRingX1Context",
    "DFlashSplitKVContext",
    "balance_strategy_of",
    "block_mask_tiles",
    "block_order_of",
    "build_draft_sp_context",
    "rebalance_split_kv_context",
    "zigzag_block_order",
    "SP_MODES",
    "MERGING_SP_MODES",
    "SPLIT_KV_MODES",
    "RING_MODES",
]

SP_MODES = (
    "cfp",
    "usp",
    "ring",
    "zigzag_ring",
    "ringx1",
    "split_kv",
    "split_kv_nobal",
    "split_kv_zigzag",
    "split_kv_dcp",
)
# The modes implemented here: all reconstruct the attention from partial softmaxes, so
# all of them need the kernel's log-sum-exp and none of them wants a gathered context.
MERGING_SP_MODES = (
    "ring",
    "zigzag_ring",
    "ringx1",
    "split_kv",
    "split_kv_nobal",
    "split_kv_zigzag",
    "split_kv_dcp",
)
# Modes that pin the K/V and move the queries. They share one transport and differ only
# in how the context rows are dealt out (and, for ``ringx1``, in the epilogue).
SPLIT_KV_MODES = ("ringx1", "split_kv", "split_kv_nobal", "split_kv_zigzag", "split_kv_dcp")
# Modes that rotate the K/V and keep the queries. They differ only in the query partition.
RING_MODES = ("ring", "zigzag_ring")

# How each mode decides which context rows a rank holds. Only the query-movement modes
# have a choice: under ``ring`` every rank reads every row anyway, so row placement
# cannot skew anything and the query *order* is the knob instead.
_BALANCE_OF_MODE = {
    "split_kv": "cost_lpt",
    "split_kv_nobal": "none",
    "split_kv_zigzag": "zigzag",
    "split_kv_dcp": "dcp",
    "ringx1": "none",
}

# How each mode orders the global draft-block list before cutting it into equal
# per-rank chunks. Only ``zigzag_ring`` reorders.
_BLOCK_ORDER_OF_MODE = {"zigzag_ring": "zigzag"}


def balance_strategy_of(sp_mode: str) -> str:
    """Which context-row deal ``sp_mode`` uses: ``none`` | ``cost_lpt`` | ``dcp``."""
    return _BALANCE_OF_MODE.get(sp_mode, "none")


# How finely each strategy cuts a rank's context before dealing -- part of what each
# method *is* rather than a tuning knob. Mirror pairing is defined on two chunks a rank
# and has no finer form. DCP is absent because it sizes its own blocks in rows
# (``dcp_planner.DCP_BLOCK``) rather than in chunks per rank, which is finer than anything
# here at every context length in the study.
#
# Eight for the closed form, not four: granularity, not the algorithm, is what actually
# moves the balance here (at equal granularity a solver finds the same deal, which is the
# ablation's result). Four leaves 1.078x imbalance at the worst prompt fraction and eight
# leaves 1.005x, for +12.5 points of rows on the one all-to-all this costs per forward --
# ~0.25 ms against ~7 ms of attention skew at a 128k context. Sixteen buys nothing more.
# ``tests/models/test_dflash_sp_patterns.py`` pins the deal at whatever is set here.
_CHUNKS_PER_RANK = {"cost_lpt": 8, "zigzag": 2}


def chunks_per_rank_of(strategy: str) -> int:
    return _CHUNKS_PER_RANK.get(strategy, 4)


def block_order_of(sp_mode: str) -> str:
    """Which draft-block ordering ``sp_mode`` uses: ``contiguous`` | ``zigzag``."""
    return _BLOCK_ORDER_OF_MODE.get(sp_mode, "contiguous")

# Sentinel absolute position for key slots that are not context (the intra-block draft
# keys, and any padding): larger than any anchor, so the ``kv < anchor`` half of the
# context predicate is false for them without needing a separate range test.
_NOT_CONTEXT = torch.iinfo(torch.int32).max // 2

_COMPILED_FLEX = None

_FLEX_SHAPES = ShapeBudget(
    "split_kv/ring draft attention",
    "the aligned query-block partition and the bucketed local context length",
)


def _flex_with_lse(query, key, value, block_mask, scaling, enable_gqa):
    """FlexAttention returning ``(out, lse)`` with both differentiable.

    Compilation is not optional: eager ``flex_attention`` materialises the full
    ``(q_len, kv_len)`` score matrix, which at packed-training sizes is tens of GB.
    """
    global _COMPILED_FLEX
    if _COMPILED_FLEX is None:
        from torch.nn.attention import flex_attention as _fa

        def _call(q, k, v, block_mask, scale, enable_gqa):
            # ``return_lse`` is deprecated in favour of ``return_aux`` in torch 2.11 and
            # removed in 2.10+dev; accept whichever this build exposes.
            if hasattr(_fa, "AuxRequest"):
                out, aux = _fa.flex_attention(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scale,
                    enable_gqa=enable_gqa,
                    return_aux=_fa.AuxRequest(lse=True),
                )
                return out, aux.lse
            return _fa.flex_attention(
                q, k, v, block_mask=block_mask, scale=scale, enable_gqa=enable_gqa, return_lse=True
            )

        _COMPILED_FLEX = torch.compile(_call, dynamic=False)

    ensure_recompile_budget()
    num_q_heads, num_kv_heads = query.shape[1], key.shape[1]
    if enable_gqa and (num_q_heads & (num_q_heads - 1)) != 0:
        # The flex GQA path wants a power-of-two query-head count; expand instead.
        key = repeat_kv(key, num_q_heads // num_kv_heads)
        value = repeat_kv(value, num_q_heads // num_kv_heads)
        enable_gqa = False
    _FLEX_SHAPES.record(query.shape[2], key.shape[2], num_q_heads, key.shape[1], enable_gqa)
    out, lse = _COMPILED_FLEX(query, key, value, block_mask, scaling, enable_gqa)
    return out, lse.float()


class _PartialMerge:
    """Running log-sum-exp merge of partial attentions, in fp32.

    Accumulates ``sum_i exp(lse_i - m) * O_i`` and ``sum_i exp(lse_i - m)`` against a
    running max ``m``, i.e. the online-softmax update. Order is the caller's insertion
    order, which every rank must follow identically for reproducibility.

    A query whose every partial is fully masked (an invalid / padded draft block) has
    ``lse = -inf`` everywhere; :meth:`result` returns a zero row for it instead of
    ``0/0``, matching what a single fused attention call produces for an all-masked row.
    """

    def __init__(self):
        self.num = None  # (..., d) fp32 accumulated numerator
        self.den = None  # (...)    fp32 accumulated denominator
        self.max = None  # (...)    fp32 running max of the lse

    def add(self, out: torch.Tensor, lse: torch.Tensor) -> None:
        lse = lse.float()
        out = out.float()
        if self.num is None:
            # exp(lse - max) == 1 for the first partial, so it enters as (O_0, 1) --
            # except where it is fully masked, which contributes nothing at all.
            empty = torch.isneginf(lse)
            self.max = lse
            self.num = torch.where(empty.unsqueeze(-1), torch.zeros_like(out), out)
            self.den = torch.where(empty, torch.zeros_like(lse), torch.ones_like(lse))
            return
        new_max = torch.maximum(self.max, lse)
        # Both scales are <= 1, and are 0 where the corresponding lse is -inf.
        scale_old = torch.exp(self.max - new_max)
        scale_new = torch.exp(lse - new_max)
        scale_old = torch.nan_to_num(scale_old, nan=0.0)
        scale_new = torch.nan_to_num(scale_new, nan=0.0)
        self.num = self.num * scale_old.unsqueeze(-1) + out * scale_new.unsqueeze(-1)
        self.den = self.den * scale_old + scale_new
        self.max = new_max

    def result(self) -> torch.Tensor:
        den = torch.where(self.den > 0, self.den, torch.ones_like(self.den))
        return self.num / den.unsqueeze(-1)


def block_mask_tiles(block_mask) -> torch.Tensor:
    """Tiles of the score matrix a FlexAttention call over this mask has to visit.

    The kernel's unit of work is a ``(128 query, 128 key)`` tile: a tile no query in it
    can reach is skipped entirely, a fully-unmasked tile runs without the predicate, and a
    partial one runs with it. Counting both kinds is therefore a hardware-independent
    price for one attention call -- and, unlike a wall clock, it can be compared across
    ranks to say whether a *pattern* handed its ranks equal work.

    Returned as a device scalar so nothing synchronizes at the call site.
    """
    total = block_mask.kv_num_blocks.sum()
    full = getattr(block_mask, "full_kv_num_blocks", None)
    if full is not None:
        total = total + full.sum()
    return total


def _rope_rows(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE for ``x`` of shape ``(b, seq, heads, dim)`` -- the projection's own layout.

    Same arithmetic as :func:`_apply_rope`, element for element; only the axis the
    rotation table broadcasts over moves, because ``rotate_half`` splits the last
    dimension either way. Applying it here lets ``split_kv`` rope its queries before the
    transpose, so what goes on the wire is the finished ``(seq, heads * dim)`` block.
    """
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    return (x * cos) + (rotate_half(x) * sin)


def _select_rope(cos: torch.Tensor, sin: torch.Tensor, index: torch.Tensor):
    """Pick the rotary embedding rows for absolute positions ``index``.

    ``cos`` / ``sin`` are ``(1, full_len, head_dim)`` built over the concatenated
    ``[context | draft]`` position ids, so a key set that is an arbitrary subset of
    those rows (a context shard, possibly permuted) is addressed by gathering.
    """
    return cos.index_select(1, index), sin.index_select(1, index)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding for ``x`` of shape ``(b, heads, seq, dim)`` against matching rows."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def _chunk_block_mask(
    anchor_all: torch.Tensor,
    start_all: torch.Tensor,
    keep_all: torch.Tensor,
    kv_abs_pos: torch.Tensor,
    kv_block_of: torch.Tensor,
    q_block_offset: int,
    q_len: int,
    block_size: int,
    device,
):
    """Block mask for ``q_len`` draft queries against an arbitrary set of keys.

    The DFlash mask is fully described by three per-block integer vectors, so
    restricting it to a subset of keys needs no communication and no dense mask -- only
    two per-key vectors describing what each key *is*:

    * ``kv_abs_pos`` -- the key's absolute packed context index, or ``_NOT_CONTEXT`` for
      an intra-block draft key. Indexing by absolute position is what lets a rank hold a
      permuted or non-contiguous slice of the context.
    * ``kv_block_of`` -- the draft block a key belongs to, or ``-1`` for a context key.

    ``q_block_offset`` maps local query rows onto global block ids (0 when a rank holds
    every query, as under ``split_kv``; its own block range under ``ring``).
    """
    kv_len = kv_abs_pos.shape[0]

    def dflash_chunk_mask(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size + q_block_offset
        anchor_pos = anchor_all[q_block_id]
        start_pos = start_all[q_block_id]

        abs_kv = kv_abs_pos[kv_idx]
        mask_context = (abs_kv >= start_pos) & (abs_kv < anchor_pos)
        mask_draft = kv_block_of[kv_idx] == q_block_id

        return (mask_context | mask_draft) & keep_all[q_block_id]

    return create_block_mask(
        dflash_chunk_mask, B=1, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
    )


_compiled_chunk_block_mask = None


def _get_compiled_chunk_block_mask():
    """``_chunk_block_mask`` under torch.compile: same BlockMask, without the dense
    (query, key) grid the eager build materializes on the way to it. One compile per
    (q_len, kv_len) shape, so only worth it when the shapes are static -- see
    ``DFlashConfig.flex_mask_compile``."""
    global _compiled_chunk_block_mask
    if _compiled_chunk_block_mask is None:
        _compiled_chunk_block_mask = torch.compile(_chunk_block_mask, dynamic=False)
    return _compiled_chunk_block_mask


class _DraftSPContextBase:
    """Shared plumbing for the partial-softmax patterns.

    Carries the block metadata that the mask needs (identical on every rank -- the
    anchor set is drawn from a broadcast seed) plus this rank's context row ids. The
    per-step masks are built once here and reused by all draft layers.
    """

    owns_attention = True

    def __init__(
        self,
        group: Optional[dist.ProcessGroup],
        sp_size: int,
        sp_rank: int,
        *,
        anchor_all: torch.Tensor,
        start_all: torch.Tensor,
        keep_all: torch.Tensor,
        own_start: int,
        own_end: int,
        block_size: int,
        ctx_abs_pos: torch.Tensor,
        ctx_nnz: int,
        mask_compile: bool = False,
        mask_arith: bool = False,
    ):
        self.group = group
        self.sp_size = int(sp_size)
        self.sp_rank = int(sp_rank)
        self.anchor_all = anchor_all
        self.start_all = start_all
        self.keep_all = keep_all
        self.own_start = int(own_start)
        self.own_end = int(own_end)
        self.block_size = int(block_size)
        self.ctx_abs_pos = ctx_abs_pos
        self.ctx_nnz = int(ctx_nnz)
        self.n_blocks_all = int(anchor_all.shape[0])
        self.n_blocks_own = self.own_end - self.own_start
        self.mask_compile = bool(mask_compile)
        self.mask_arith = bool(mask_arith)
        self._masks = {}
        self._rope = {}
        self._const = {}

    # -- per-step invariants, built once and reused by every draft layer -------- #

    def _cached(self, key, build):
        hit = self._const.get(key)
        if hit is None:
            hit = build()
            self._const[key] = hit
        return hit

    def _rope_for(self, key, cos, sin, index):
        """``_select_rope`` memoized over the draft layers.

        The rotation rows a rank needs are decided by the positions it holds, which are
        fixed for the step, while ``cos`` / ``sin`` are built once for the whole drafter.
        The gather is therefore the same on all eight layers and is done once.
        """
        hit = self._rope.get(key)
        if hit is None:
            hit = _select_rope(cos, sin, index)
            self._rope[key] = hit
        return hit

    # -- projections shared by both patterns ------------------------------------ #

    def _project_kv(self, module, hidden, seq_len):
        n_kv = module.config.num_key_value_heads
        k = module.k_proj(hidden).view(1, seq_len, n_kv, module.head_dim)
        v = module.v_proj(hidden).view(1, seq_len, n_kv, module.head_dim)
        return k, v

    def _norm_and_rope_keys(self, module, k, v, cos, sin, abs_pos, rope_key=None):
        """RMSNorm the keys, transpose to ``(b, heads, seq, dim)`` and apply RoPE.

        RoPE is applied here, before any rotation, because it depends only on the key's
        absolute position: a chunk that has been RoPE'd by its owner stays correct
        wherever it travels.
        """
        k = module.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos_k, sin_k = (
            _select_rope(cos, sin, abs_pos) if rope_key is None else self._rope_for(rope_key, cos, sin, abs_pos)
        )
        return _apply_rope(k, cos_k, sin_k), v

    def _query(self, module, hidden, seq_len, cos, sin, abs_pos, rope_key=None):
        q = module.q_proj(hidden).view(1, seq_len, -1, module.head_dim)
        q = module.q_norm(q).transpose(1, 2)
        cos_q, sin_q = (
            _select_rope(cos, sin, abs_pos) if rope_key is None else self._rope_for(rope_key, cos, sin, abs_pos)
        )
        return _apply_rope(q, cos_q, sin_q)

    def _draft_positions(self, block_lo: int, block_hi: int, device):
        """Absolute rows of ``cos``/``sin`` for the draft tokens of blocks ``[lo, hi)``."""
        lo = self.ctx_nnz + block_lo * self.block_size
        hi = self.ctx_nnz + block_hi * self.block_size
        return self._cached(("pos", block_lo, block_hi), lambda: torch.arange(lo, hi, device=device))

    def _mask(self, key, build):
        mask = self._masks.get(key)
        if mask is None:
            mask = build()
            self._masks[key] = mask
        return mask

    def _chunk_mask(self, kv_abs_pos, kv_block_of, q_block_offset, q_len, device):
        if self.mask_arith:
            from .mask_arith import build_dflash_block_mask_arith as build
        elif self.mask_compile:
            build = _get_compiled_chunk_block_mask()
        else:
            build = _chunk_block_mask
        return build(
            self.anchor_all,
            self.start_all,
            self.keep_all,
            kv_abs_pos,
            kv_block_of,
            q_block_offset,
            q_len,
            self.block_size,
            device,
        )

    def _attend(self, module, q, k, v, block_mask):
        enable_gqa = q.shape[1] != k.shape[1]
        return _flex_with_lse(q, k, v, block_mask, module.scaling, enable_gqa)

    # -- work accounting -------------------------------------------------------- #

    def attention_tiles(self) -> Optional[torch.Tensor]:
        """Score tiles one draft layer visits on this rank, over all its attention calls.

        Both patterns shard the *keys*, so this is the quantity they can get wrong: a rank
        holding the prompt is read by every draft block while a rank holding the tail of a
        response is read by almost none, and the group waits for the former. Every mask
        this context built is used exactly once per layer, so summing them prices the
        layer. ``None`` before the first layer has run.
        """
        if not self._masks:
            return None
        total = None
        for mask in self._masks.values():
            tiles = block_mask_tiles(mask)
            total = tiles if total is None else total + tiles
        return total


class DFlashRingContext(_DraftSPContextBase):
    """Ring: queries stay sharded by draft block, the K/V shards rotate.

    Each rank keeps its own blocks' queries for the whole attention and sees the entire
    context by receiving, hop by hop, every peer's key shard. Every merge is therefore
    local -- no output or log-sum-exp collective -- and the only traffic is the rotation
    itself, ``t-1`` hops of ``(S/t) * (k + v)`` per layer.

    The hop for step ``i+1`` is launched before the partial attention of step ``i`` is
    computed, so the transfer hides behind the attention; because the exchange is split
    into ``start`` / ``wait`` autograd nodes, the gradient hops hide the same way.
    """

    mode = "ring"

    def attend(self, module, hidden_states, target_hidden, position_embeddings):
        cos, sin = position_embeddings
        device = hidden_states.device
        n_ctx_local = target_hidden.shape[1]
        q_len = hidden_states.shape[1]

        q_pos = self._draft_positions(self.own_start, self.own_end, device)
        q = self._query(module, hidden_states, q_len, cos, sin, q_pos, "own")

        # Local shard's keys, RoPE'd once with their own absolute positions.
        k_ctx, v_ctx = self._project_kv(module, target_hidden, n_ctx_local)
        k_ctx, v_ctx = self._norm_and_rope_keys(module, k_ctx, v_ctx, cos, sin, self.ctx_abs_pos, "ctx")
        # This rank's blocks' own draft keys: never rotated, they belong to these queries.
        k_noise, v_noise = self._project_kv(module, hidden_states, q_len)
        k_noise, v_noise = self._norm_and_rope_keys(module, k_noise, v_noise, cos, sin, q_pos, "own")

        merge = _PartialMerge()

        # Partial 1: the intra-block diagonal, kept out of the rotation so every hop
        # carries an identically shaped payload.
        out, lse = self._attend(module, q, k_noise, v_noise, self._diag_mask(q_len, device))
        merge.add(out, lse)

        # Partials 2..t+1: one per context shard, in ring order.
        payload = torch.cat([k_ctx, v_ctx], dim=1)  # (1, 2*n_kv, n_ctx_local, d)
        n_kv = k_ctx.shape[1]
        for hop in range(self.sp_size):
            tok = None
            if hop + 1 < self.sp_size:
                tok = new_pending(self.group)
                next_payload = ring_exchange_start(payload, tok)
            owner = (self.sp_rank - hop) % self.sp_size
            k_hop, v_hop = payload[:, :n_kv], payload[:, n_kv:]
            out, lse = self._attend(module, q, k_hop, v_hop, self._ctx_mask(owner, n_ctx_local, q_len, device))
            merge.add(out, lse)
            if tok is not None:
                payload = ring_exchange_wait(next_payload, tok)

        attn = merge.result().to(q.dtype)
        attn = attn.transpose(1, 2).reshape(1, q_len, -1)
        return module.o_proj(module.attn_output_dropout(attn))

    def _diag_mask(self, q_len, device):
        def build():
            kv_abs = torch.full((q_len,), _NOT_CONTEXT, dtype=torch.long, device=device)
            kv_block = (
                torch.arange(q_len, device=device) // self.block_size + self.own_start
            )
            return self._chunk_mask(kv_abs, kv_block, self.own_start, q_len, device)

        return self._mask(("diag", q_len), build)

    def _ctx_mask(self, owner, n_ctx_local, q_len, device):
        def build():
            # Peer shards are contiguous in the padded packed sequence, so the owner's
            # absolute row ids follow from its rank alone -- nothing is communicated.
            kv_abs = torch.arange(
                owner * n_ctx_local, (owner + 1) * n_ctx_local, device=device
            )
            kv_block = torch.full((n_ctx_local,), -1, dtype=torch.long, device=device)
            return self._chunk_mask(kv_abs, kv_block, self.own_start, q_len, device)

        return self._mask(("ctx", owner, n_ctx_local, q_len), build)


class DFlashSplitKVContext(_DraftSPContextBase):
    """Split-KV: the K/V stay put and the queries travel.

    Per layer: all-gather the draft queries so every rank holds all ``Q`` of them, attend
    them against this rank's key shard only, then merge the partials across ranks with a
    log-sum-exp reduction and reduce-scatter the result back to each block's owner.
    Traffic is ``O(Q)`` and independent of the context length.

    Everything the pattern costs beyond that is proportional to ``Q``, because a rank
    touches all ``Q`` queries while owning ``Q / sp`` of them, so that is where the work
    is kept down:

    * The queries are **projected before they are gathered**. q_proj, q_norm and RoPE
      then run once per query in the group rather than once per query per rank, which is
      what Ulysses gets for free by sharding queries; the gather carries
      ``n_heads * head_dim`` instead of ``hidden_size``, and is overlapped either way.
    * The merge epilogue -- weight the partial by its share of the group softmax and lay
      it out for the GEMM -- is a single fused pass in each direction
      (:mod:`.merge_kernels`) instead of five and eight passes over the layer's largest
      tensor.
    * ``o_proj`` is applied to each rank's own weighted partial *before* the
      reduce-scatter. It is linear, so summing the projected partials equals projecting
      the summed partials, and the reduction then moves ``h`` per token instead of
      ``n_heads * dim`` -- a 2x saving for this config. Any ``o_proj`` bias is added
      once, after the merge, on the owner.
    * The masks, the RoPE row gathers and the key descriptors are per-step constants and
      are built once for all draft layers.

    The query gather is launched before the context K/V projections (the layer's largest
    GEMMs) and awaited after them, so it flies behind them; being a ``start`` / ``wait``
    autograd pair, its gradient hides behind the same GEMMs in the backward.

    ``n_query_chunks`` splits the queries so that one group's merge collectives can fly
    while the next group's attention computes, but that overlap does not pay for itself:
    each extra group repeats the whole per-group sequence -- a flex launch, an LSE
    all-reduce, a reduce-scatter -- and the launch cost exceeds what there is to hide.
    Measured on 8 ranks: 55.8 ms per step at one group against 68.4 at two and 98.0 at
    four with a 32k context, and 104.8 / 114.4 / 142.4 at 128k. It defaults to one group
    for that reason; more groups trade time for a smaller live partial (2.70 GiB against
    2.61 at 32k), which is only worth it if memory is the binding constraint.
    """

    mode = "split_kv"

    #: Apply ``o_proj`` to each rank's weighted partial *before* the reduce-scatter, so
    #: the reduction carries ``hidden_size`` per token instead of ``n_heads * head_dim``.
    #: ``ringx1`` sets this False, which is one of the three things separating the two.
    project_before_reduce = True
    #: Use the fused Triton merge epilogue rather than the tensor-op chain it replaces.
    fused_epilogue = True

    def __init__(self, *args, n_query_chunks: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_query_chunks = max(1, int(n_query_chunks))

    def attend(self, module, hidden_states, target_hidden, position_embeddings):
        if module.attention_dropout > 0:
            raise ValueError(
                "DFlash split_kv: attention dropout must be 0. Each rank would draw its own "
                "mask for the same query and the partials would no longer merge to the "
                "single-rank result."
            )
        cos, sin = position_embeddings
        device = hidden_states.device
        n_ctx_local = target_hidden.shape[1]
        q_own = hidden_states.shape[1]
        own_pos = self._draft_positions(self.own_start, self.own_end, device)

        # Project this rank's *own* queries, then gather the finished queries rather than
        # the hidden states they came from. Every rank attends every query either way, but
        # only the owner has to run q_proj / q_norm / RoPE for a query: gathering after the
        # projection turns work that was replicated ``sp`` times into work done once, at
        # the price of ``heads * head_dim`` bytes on the wire instead of ``hidden_size``.
        # The gather is launched here and awaited after the K/V projections, so it still
        # flies behind the layer's largest GEMMs -- and so does its gradient
        # reduce-scatter, the pair being ``start`` / ``wait`` autograd nodes.
        q_rows = self._query_rows(module, hidden_states, q_own, cos, sin, own_pos)
        tok = new_pending(self.group)
        gathered = all_gather_start(q_rows, tok)

        k_ctx, v_ctx = self._project_kv(module, target_hidden, n_ctx_local)
        k_ctx, v_ctx = self._norm_and_rope_keys(module, k_ctx, v_ctx, cos, sin, self.ctx_abs_pos, "ctx")
        k_noise, v_noise = self._project_kv(module, hidden_states, q_own)
        k_noise, v_noise = self._norm_and_rope_keys(module, k_noise, v_noise, cos, sin, own_pos, "own")

        gathered = all_gather_wait(gathered, tok)
        q_all = gathered.shape[0]
        # (Q, heads * dim) -> (1, heads, Q, dim) by re-striding: the attention wants heads
        # outermost, the collective wants queries outermost, and neither needs a copy.
        q_full = gathered.view(1, q_all, -1, module.head_dim).transpose(1, 2)

        # One key set: this rank's context shard plus its own blocks' draft keys. The
        # mask lets only this rank's own queries reach the latter, so the intra-block
        # diagonal is counted exactly once across the group.
        k = torch.cat([k_ctx, k_noise], dim=2)
        v = torch.cat([v_ctx, v_noise], dim=2)
        # How many context rows a rank holds follows the packed batch, so left alone the
        # key count would take a new value nearly every step and compile a new kernel
        # each time (the attention and the mask build are both dynamic=False). Round it
        # up to a bucket instead. The padding is keys, not queries: it adds masked rows
        # that FlexAttention skips a whole block at a time, and every output row is still
        # a real query, so nothing downstream has to be sliced back.
        kv_pad = bucket_kv_len(n_ctx_local + q_own) - (n_ctx_local + q_own)
        if kv_pad:
            k = F.pad(k, (0, 0, 0, kv_pad))
            v = F.pad(v, (0, 0, 0, kv_pad))
        kv_abs, kv_block = self._kv_descriptors(n_ctx_local, q_own, kv_pad, device)

        chunks = self._query_chunks(q_all)
        outs = []
        pending = []
        for lo, hi in chunks:
            q = q_full[:, :, lo:hi]
            mask = self._mask(
                ("splitkv", lo, hi, n_ctx_local, q_own),
                lambda lo=lo, hi=hi: self._chunk_mask(kv_abs, kv_block, lo // self.block_size, hi - lo, device),
            )
            out, lse = self._attend(module, q, k, v, mask)
            # Cross-rank log-sum-exp, as a MAX then a shifted SUM. The MAX carries no
            # gradient: the merge weights are a softmax over the partials and a softmax
            # is invariant to its shift, so the group max is a constant here. Launched
            # now so the next chunk's attention overlaps it.
            group_max = lse.detach().clone()
            work = dist.all_reduce(group_max, op=dist.ReduceOp.MAX, group=self.group, async_op=True)
            pending.append((out, lse, group_max, work))
            if len(pending) > 1:
                outs.append(self._finish(module, *pending.pop(0)))
        while pending:
            outs.append(self._finish(module, *pending.pop(0)))

        # One group is the default, and ``cat`` copies even a single tensor.
        merged = (outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)).squeeze(0)
        rs_tok = new_pending(self.group)
        own = reduce_scatter_start(merged, rs_tok)
        own = reduce_scatter_wait(own, rs_tok).unsqueeze(0)
        if self.project_before_reduce:
            # ``o_proj``'s weight was applied per rank in ``_finish``; its bias is not
            # linear in the partials, so it is added once here, on the owner.
            if module.o_proj.bias is not None:
                own = own + module.o_proj.bias
            return own
        return module.o_proj(own)

    def _query_rows(self, module, hidden, seq_len, cos, sin, abs_pos):
        """Projected, normed and RoPE'd queries as ``(seq, heads * dim)``, ready to gather."""
        q = module.q_proj(hidden).view(1, seq_len, -1, module.head_dim)
        q = module.q_norm(q)
        cos_q, sin_q = self._rope_for("own", cos, sin, abs_pos)
        return _rope_rows(q, cos_q, sin_q).reshape(seq_len, -1)

    def _finish(self, module, out, lse, group_max, work):
        """Normalise one query chunk against the group and project it with ``o_proj``."""
        work.wait()
        # An all-masked query is -inf on every rank, so both the shift and the weight are
        # -inf/nan there; it is zeroed here and again through the zero denominator below.
        weight = torch.exp(lse - torch.nan_to_num(group_max, neginf=0.0))
        weight = torch.nan_to_num(weight, nan=0.0)
        sum_tok = new_pending(self.group)
        denom = all_reduce_start(weight, sum_tok)
        denom = all_reduce_wait(denom, sum_tok)
        share = weight / torch.where(denom > 0, denom, torch.ones_like(denom))
        # Weighted per (query, head), then flattened: o_proj mixes heads, so the weight
        # has to be applied before the projection -- which linearity still allows. Both
        # steps are one pass over the partial, which is the layer's largest tensor.
        attn = (scale_and_pack if self.fused_epilogue else _eager_scale_and_pack)(out, share)
        if not self.project_before_reduce:
            return attn
        return F.linear(attn, module.o_proj.weight)

    def _kv_descriptors(self, n_ctx_local, q_own, kv_pad, device):
        """Describe each key: its absolute context position, and the draft block it belongs to.

        The ``kv_pad`` bucket-padding rows carry ``_NOT_CONTEXT`` (above every anchor, so
        the context test fails) and block ``-1`` (no query's block id, so the draft test
        fails), which is what makes them unreachable rather than merely unused.
        """

        def build():
            kv_abs = torch.cat(
                [
                    self.ctx_abs_pos,
                    torch.full((q_own + kv_pad,), _NOT_CONTEXT, dtype=torch.long, device=device),
                ]
            )
            kv_block = torch.cat(
                [
                    torch.full((n_ctx_local,), -1, dtype=torch.long, device=device),
                    torch.arange(q_own, device=device) // self.block_size + self.own_start,
                    torch.full((kv_pad,), -1, dtype=torch.long, device=device),
                ]
            )
            return kv_abs, kv_block

        return self._cached(("kv_desc", n_ctx_local, q_own, kv_pad), build)

    def _query_chunks(self, q_all):
        """Split the gathered queries on block boundaries into pipeline stages."""
        n_blocks = q_all // self.block_size
        per = max(1, math.ceil(n_blocks / self.n_query_chunks))
        bounds = []
        for lo in range(0, n_blocks, per):
            hi = min(lo + per, n_blocks)
            bounds.append((lo * self.block_size, hi * self.block_size))
        return bounds


class DFlashRingX1Context(DFlashSplitKVContext):
    """ringX1: the query-movement baseline, without any of ``split_kv``'s epilogue work.

    ringX (Yin et al., SC'25; ``github.com/jqyin/ringX-attention``) proposes four
    parallel-attention schedules for HPC interconnects. X1 is the bi-directional one that
    pins the K/V and moves the queries: per step it broadcasts one rank's query chunk,
    every rank attends it against its own K/V, an all-reduce takes the group max of the
    log-sum-exp, and two reduces return the weighted output and the denominator to the
    chunk's owner, which divides. That is the same primitive ``split_kv`` is built on,
    which is why it belongs here: it separates the primitive, which is not ours, from what
    we added to it. X1 also carries no load balancer -- X3 and X4 are the balanced members
    of the family -- so the context rows stay where the base model's shard put them.

    Three differences from the reference implementation, all measured rather than assumed.

    *The broadcast loop is realised as one all-gather, and the per-owner reduces as one
    reduce-scatter.* Broadcasting each rank's ``Q/t`` queries in turn puts the same bytes
    on the wire as gathering all ``Q`` once, and reducing step ``s``'s output to rank ``s``
    for every ``s`` **is** a reduce-scatter of the concatenation. The collective form is
    used because it is what NCCL can pipeline, and the paper lists X1 as being without
    pipelining, so this is the strongest reading of the baseline rather than the weakest.

    *The denominator is all-reduced rather than reduced to the owner*, because the division
    happens before the output reduction here and after it in the reference. It is the same
    quantity either way and the difference is one extra pass of ``Q * n_heads`` floats --
    1 MiB a layer at the study's largest arm, against 134 MiB for the output it rides
    alongside -- so it is left alone rather than special-cased.

    *The backward is the autograd transpose of the forward, not the reference's second
    loop.* ringX1 recomputes the backward by broadcasting **K/V** and reducing dK/dV,
    which moves ``O(S)`` per layer; differentiating through the forward's collectives
    instead moves ``O(Q)``, and at 256k context over 8 ranks that is 75 MiB a layer against
    roughly 1.9 GiB. This is the one place the implementation is *better* than the
    published method rather than equal to it, and it is deliberate: the baseline should not
    lose on a cost the same idea can be implemented without.

    What is then left differing from ``split_kv`` is only the three things ``split_kv``
    adds, which is the point of the arm: the reduction happens before ``o_proj`` and so
    carries ``n_heads * head_dim`` per query instead of ``hidden_size`` (2x here), the
    merge epilogue is the eager tensor-op chain instead of one fused pass, and the context
    rows are left unbalanced.
    """

    mode = "ringx1"
    project_before_reduce = False
    fused_epilogue = False


def zigzag_block_order(n_padded: int, sp_size: int, device=None) -> torch.Tensor:
    """The zigzag / striped-ring query permutation of ``n_padded`` draft blocks.

    Cut the block list into ``2t`` equal chunks and give rank ``r`` chunks ``r`` and
    ``2t-1-r``, laid out so that each rank's pair is *contiguous* in the returned order
    -- which is what lets the rest of the pipeline keep slicing the (reordered) list into
    equal contiguous per-rank chunks and stay oblivious to the reordering.

    Why this is the right balancing move for the query side, and only there: a draft
    block attends ``[sample_start, anchor)``, and the list is sample-major with anchors
    ascending inside a sample, so a block's cost is affine in its index. Mirror-pairing
    equalises any affine profile exactly, which is the same reason it works for a causal
    mask. It does **not** transfer to the key side (``split_kv``), where the per-row cost
    is flat across the prompt and only falls across the response: not affine, so pairing
    leaves a residual of ``1/(1 - prompt_fraction^2)``. That asymmetry is why ``ring``
    can be balanced by a static permutation and ``split_kv`` cannot.

    Requires ``2 * sp_size`` to divide ``n_padded`` (the caller aligns the block count).
    """
    chunk = n_padded // (2 * sp_size)
    order = torch.empty(n_padded, dtype=torch.long, device=device)
    for rank in range(sp_size):
        lo = rank * 2 * chunk
        head, tail = rank, 2 * sp_size - 1 - rank
        order[lo : lo + chunk] = torch.arange(head * chunk, (head + 1) * chunk, device=device)
        order[lo + chunk : lo + 2 * chunk] = torch.arange(tail * chunk, (tail + 1) * chunk, device=device)
    return order


def build_draft_sp_context(
    sp_mode: str,
    group: Optional[dist.ProcessGroup],
    sp_size: int,
    sp_rank: int,
    *,
    anchor_all: torch.Tensor,
    start_all: torch.Tensor,
    keep_all: torch.Tensor,
    own_start: int,
    own_end: int,
    block_size: int,
    ctx_abs_pos: torch.Tensor,
    ctx_nnz: int,
    flex_kernel_backend: str = "triton",
    n_query_chunks: int = 1,
    mask_compile: bool = False,
    mask_arith: bool = False,
):
    """Build the merging-pattern attention context (``None`` for ``cfp`` / ``usp``)."""
    if sp_mode not in MERGING_SP_MODES or sp_size <= 1 or group is None:
        return None
    if flex_kernel_backend == "flash":
        raise ValueError(
            f"DFlash sp_mode={sp_mode!r} needs the log-sum-exp of the partial attention and its "
            "gradient, which the FA4 flex kernel does not provide (dLSE unsupported). Use "
            "dflash.flex_kernel_backend='triton'."
        )
    kwargs = dict(
        anchor_all=anchor_all,
        start_all=start_all,
        keep_all=keep_all,
        own_start=own_start,
        own_end=own_end,
        block_size=block_size,
        ctx_abs_pos=ctx_abs_pos,
        ctx_nnz=ctx_nnz,
        mask_compile=mask_compile,
        mask_arith=mask_arith,
    )
    if sp_mode in RING_MODES:
        # ``zigzag_ring`` differs from ``ring`` only in the block order it was handed, so
        # the transport is literally the same object.
        return DFlashRingContext(group, sp_size, sp_rank, **kwargs)
    cls = DFlashRingX1Context if sp_mode == "ringx1" else DFlashSplitKVContext
    return cls(group, sp_size, sp_rank, n_query_chunks=n_query_chunks, **kwargs)


def rebalance_split_kv_context(
    target_hidden: torch.Tensor,
    *,
    anchor_all: torch.Tensor,
    start_all: torch.Tensor,
    keep_all: torch.Tensor,
    block_size: int,
    group: Optional[dist.ProcessGroup],
    sp_size: int,
    sp_rank: int,
    chunks_per_rank: Optional[int] = None,
    strategy: str = "cost_lpt",
):
    """Redeal the context shards by attention cost. Returns ``(rows, abs_pos, plan_ms)``.

    ``strategy`` selects the deal, which is the axis the balance ablation moves:

    ``none``
        Keep the base model's own contiguous sequence shard. This is what every prior
        key-sharding pattern does, and it is the skewed baseline.
    ``zigzag``
        Mirror-pairing, the balance strategy of zigzag / striped ring attention, applied
        to the key side (:func:`_deal_chunks_zigzag`). It needs no cost model at all, and
        on the query side it is exact -- so it is the strongest *free* balancer and the one
        the closed form has to beat to justify pricing anything.
    ``cost_lpt``
        The closed-form deal described below: price the chunks from the anchor tensors
        with one vectorised expression, then hand them out longest-first.
    ``dcp``
        DCP's planner (:mod:`.dcp_planner`): its own fine-grained blocks, its hypergraph,
        its connectivity objective under an epsilon-balance constraint, solved by KaHyPar.
        It shares no code with the closed form, and it cuts the context on its own block
        size rather than on ``chunks_per_rank``. Its planning time is returned in
        ``plan_ms`` and charged to the step, since DCP replans every iteration.

    Under ``split_kv`` a rank attends *every* draft query against the context rows it holds,
    so its cost is the number of (query, row) pairs the mask lets through -- and the slice the
    base model leaves it decides that cost. Anchors only sit on response tokens, which follow
    the prompt, so a rank holding prompt is read by every query while a rank holding the tail
    of the response is read by almost none: 144 ms against 21 ms of attention across 8 ranks
    at 128k (``bench_draft_sp.py --profile``). A step ends when its slowest rank ends, so the
    skew is pure loss, and it is the whole of this pattern's remaining gap to Ulysses.

    Balancing it needs the real cost profile rather than an assumed one. Mirroring rank ``r``
    with ``sp - 1 - r`` -- which is what balances a *causal* shard, where cost falls linearly --
    leaves the middle pairs holding 271 units against the outer pairs' 165, because cost here
    is flat across the prompt and only falls across the response. So instead: cut the context
    into ``chunks_per_rank`` chunks per rank, price each chunk from the anchors, and hand the
    chunks out longest-first to whichever rank is currently cheapest. Every rank derives the
    same prices from the same global anchor tensors, so the deal needs no agreement round, and
    each rank still ends up with the same number of rows as it started with.

    The redeal costs one all-to-all of the drafter's input per forward -- not per layer, since
    it moves the context before any projection touches it -- against a saving that repeats for
    every layer and every backward. The attention itself needs nothing but the absolute
    position of each row, which it already takes as data, so the rows may arrive in any order.
    """
    local_nnz = target_hidden.shape[0]
    device = target_hidden.device

    def identity():
        return (
            target_hidden,
            torch.arange(sp_rank * local_nnz, (sp_rank + 1) * local_nnz, device=device),
            0.0,
        )

    if strategy == "dcp":
        # DCP cuts the sequence on its own block size, not on a per-rank chunk count, and
        # it is under no obligation to hand every rank the same number of blocks -- its
        # balance constraint covers memory, so the counts come out close but not equal.
        k = dcp_block_rows(local_nnz)
        if k:
            k = local_nnz // k
    elif chunks_per_rank is None:
        chunks_per_rank = chunks_per_rank_of(strategy)
        # The chunks have to be equal-sized for the exchange to be laid out from the deal
        # alone, so fall back to the coarsest divisor at or below the requested count.
        k = next((c for c in range(int(chunks_per_rank), 1, -1) if local_nnz % c == 0), 1)
    else:
        k = next((c for c in range(int(chunks_per_rank), 1, -1) if local_nnz % c == 0), 1)
    if strategy == "none" or k <= 1 or sp_size <= 1 or group is None:
        return identity()

    plan_start = time.perf_counter()
    chunk_rows = local_nnz // k
    n_chunks = sp_size * k
    if strategy == "zigzag":
        # No cost model: mirror-pairing is a function of the chunk *indices* only, which is
        # exactly what makes it free and what limits it.
        assign = _deal_chunks_zigzag(sp_size, k)
    else:
        lo = torch.arange(n_chunks, device=device) * chunk_rows
        # A block's context window is [start, anchor), so its share of a chunk is the
        # overlap of the two intervals, times the block's query count.
        span = torch.minimum(anchor_all.view(-1, 1), (lo + chunk_rows).view(1, -1)) - torch.maximum(
            start_all.view(-1, 1), lo.view(1, -1)
        )
        per_block = (span.clamp_min(0) * keep_all.view(-1, 1)).mul(block_size)
        if strategy == "dcp":
            assign = _deal_chunks_dcp(per_block, sp_size, block_size)
        else:
            assign = _deal_chunks(per_block.sum(0).tolist(), sp_size, k)
    plan_ms = (time.perf_counter() - plan_start) * 1e3

    if all(assign[r] == list(range(r * k, (r + 1) * k)) for r in range(sp_size)):
        rows, abs_pos, _ = identity()
        return rows, abs_pos, plan_ms

    # A chunk starts out on rank ``c // k``, so both sides of the exchange can be laid out
    # from the deal alone: rows leave grouped by destination and arrive grouped by source.
    send, in_rows = [], []
    for dst in range(sp_size):
        wanted = [c for c in assign[dst] if c // k == sp_rank]
        in_rows.append(len(wanted) * chunk_rows)
        for c in wanted:
            off = (c - sp_rank * k) * chunk_rows
            send.append(target_hidden[off : off + chunk_rows])
    out_rows, incoming = [], []
    for src in range(sp_size):
        got = [c for c in assign[sp_rank] if c // k == src]
        out_rows.append(len(got) * chunk_rows)
        incoming.extend(got)

    rows = all_to_all_v(torch.cat(send, dim=0), out_rows, in_rows, group)
    abs_pos = torch.cat([torch.arange(c * chunk_rows, (c + 1) * chunk_rows, device=device) for c in incoming])
    return rows, abs_pos, plan_ms


def _lpt_bundles(costs: list[int], sp_size: int, k: int) -> tuple[list[list[int]], list[int]]:
    """Longest-processing-time greedy: hand each chunk, dearest first, to the idlest rank.

    ``O(n log sp)`` for ``n = sp*k`` chunks, via a heap over ``(load, rank)``. A rank that
    has taken its ``k`` chunks is dropped rather than skipped, so the cardinality constraint
    costs nothing to maintain. The heap order reproduces the tie-break a linear scan would
    give (least loaded, then lowest rank), so the deal is a function of the costs alone --
    which is what lets every rank reach it without talking.

    Shared by both planners so that the measured difference between them is the refinement
    DCP adds on top, not the quality of a shared first pass.
    """
    bundles: list[list[int]] = [[] for _ in range(sp_size)]
    loads = [0] * sp_size
    heap = [(0, r) for r in range(sp_size)]
    heapq.heapify(heap)
    for c in sorted(range(len(costs)), key=lambda c: (-costs[c], c)):
        load, b = heapq.heappop(heap)
        bundles[b].append(c)
        loads[b] = load + costs[c]
        if len(bundles[b]) < k:
            heapq.heappush(heap, (loads[b], b))
    return bundles, loads


def _deal_chunks(costs: list[int], sp_size: int, k: int) -> list[list[int]]:
    """Longest-processing-time deal of priced chunks, ``k`` to a rank, then placed for locality.

    Every rank runs this on identical inputs, so all of them reach the same deal without
    talking. The bundles are interchangeable, so the second pass hands each bundle to the rank
    that already holds the most of it, which keeps rows off the wire for free.
    """
    bundles, _ = _lpt_bundles(costs, sp_size, k)
    return _place_for_locality(bundles, sp_size, k)


def _place_for_locality(bundles: list[list[int]], sp_size: int, k: int) -> list[list[int]]:
    """Hand each finished bundle to the rank that already holds the most of it.

    The bundles are interchangeable -- which rank runs which one does not change any
    rank's load -- so this is a free reduction in the rows that have to move. Shared by
    both planners, so the locality heuristic is not a difference between them.

    Only a rank that already holds one of the bundle's chunks can score above zero, and
    there are at most ``k`` of those, so the search per bundle is over the bundle rather
    than over the group: ``O(sp*k)`` overall instead of ``O(sp^2*k)``. When no such rank is
    still free the tie-break picks the lowest free index, which is what scoring every rank
    by ``(0, -r)`` would have picked.
    """
    assign: list[Optional[list[int]]] = [None] * sp_size
    free = sorted(range(sp_size), reverse=True)  # pop() yields the lowest free index
    for bundle in sorted(bundles, key=min):
        held = Counter(c // k for c in bundle)
        home = None
        best = (0, 0)
        for r, n in sorted(held.items()):
            if assign[r] is None and (n, -r) > best:
                home, best = r, (n, -r)
        if home is None:
            while assign[free[-1]] is not None:
                free.pop()
            home = free[-1]
        assign[home] = sorted(bundle)
    return assign


def _deal_chunks_zigzag(sp_size: int, k: int) -> list[list[int]]:
    """Mirror-pairing deal: rank ``r`` takes chunk ``r`` and its mirror from the far end.

    The key-side form of :func:`zigzag_block_order`, generalised from two chunks a rank to
    ``k``: the chunk list is walked in ``k/2`` front-to-back pairs, and in each pair rank
    ``r`` takes the ``r``-th chunk from the front and the ``r``-th from the back. At
    ``k = 2`` this is exactly the classic zigzag assignment.

    It reads no costs, which is the point of including it: if a free permutation balanced
    the key side, pricing the chunks would not be worth doing. It does not, and the way it
    fails is specific -- it is *exact* on an affine cost profile and degrades as the
    profile flattens, so its quality is set by how much of the context is prompt. At the
    half-and-half point it recovers almost nothing over the untouched shard.
    """
    per_pair = max(k // 2, 1)
    bundles: list[list[int]] = [[] for _ in range(sp_size)]
    for j in range(per_pair):
        for r in range(sp_size):
            bundles[r].append(j * sp_size + r)
            if k > 1:
                bundles[r].append((2 * per_pair - j) * sp_size - 1 - r)
    # Placement is by index here, not by locality: mirror-pairing's whole claim is that it
    # needs no information, and letting it also pick homes would be reading the same cost
    # structure back in through the side door.
    return [sorted(b) for b in bundles]


def _deal_chunks_dcp(per_block: torch.Tensor, sp_size: int, block_size: int) -> list[list[int]]:
    """Hand the context blocks to DCP's planner. See :mod:`.dcp_planner`.

    ``per_block`` is the (draft block, context chunk) cost matrix the caller already priced.
    DCP works on its own coarser query blocks -- one per ``dcp_planner.DCP_BLOCK`` query
    rows -- so the draft blocks are summed into those first, which is also what keeps the
    hypergraph's net count independent of the anchor budget. A pair with zero cost is a
    dependency the mask removed, so it contributes no pin, which is DCP's rule for when a
    computation block exists.

    Nothing here is shared with :func:`_deal_chunks`: the point of the baseline is that a
    solver gets to answer the same question independently.
    """
    if not kahypar_available():
        raise ValueError(
            "DFlash sp_mode='split_kv_dcp' runs DCP's planner, which needs KaHyPar -- the "
            "solver the paper uses. Install it with `pip install kahypar`, or choose "
            "another balance strategy."
        )
    per_query_block = max(1, dcp_planner.DCP_BLOCK // max(block_size, 1))
    n_draft, n_chunks = per_block.shape
    pad = (-n_draft) % per_query_block
    if pad:
        per_block = F.pad(per_block, (0, 0, 0, pad))
    grouped = per_block.view(-1, per_query_block, n_chunks).sum(1)
    return dcp_planner.plan_context_placement(
        grouped.tolist(),
        sp_size,
        query_block_rows=per_query_block * block_size,
    )
