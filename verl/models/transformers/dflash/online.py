# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Online DFlash training step for the RL loop (remove-padding / packed native).

Given the base policy's (detached) multi-layer hidden states and the *packed*
token sequence (``input_ids`` of shape ``(total_nnz,)`` with ``cu_seqlens``
sample boundaries), this module samples parallel draft blocks per sample, builds
the non-causal DFlash attention mask directly in packed space (context is bounded
to each block's own sample, strictly before the anchor), runs the draft forward,
and computes the decay-weighted cross-entropy loss plus per-position metrics.

The implementation never materializes the (B, S) padded batch: the heavy context
(``target_hidden``) and the draft queries are kept in packed form, and the whole
draft attention runs with a single "batch" of one long context plus all sampled
blocks as queries, masked per block to its own sample.

Sequence parallelism (Ulysses) is supported via an anchor *partition* scheme:
the sampled anchor set is synchronized across the SP group (shared RNG seed) and
the blocks are split disjointly across SP ranks. Each rank runs the draft only on
its own blocks but against the full (gathered) context. The loss is normalized so
that, after FSDP mean-reduction over the ``dp_shard x sp`` mesh, the resulting
draft gradient is identical to a single-rank full-batch computation. See
:func:`dflash_train_forward` for the exact normalization.

This is a training-time utility (not exported into checkpoints). It is written
generically (the draft body, the noise embedding, and the logit projection are
all injected as arguments) so the block construction / loss can be reused for
other speculative-decoding heads in the future.
"""

from contextlib import nullcontext
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask

    _FLEX_AVAILABLE = True
except ImportError:  # pragma: no cover
    create_block_mask = None
    _FLEX_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Packed (remove-padding) helpers                                             #
# --------------------------------------------------------------------------- #


def build_rmpad_response_layout(
    response_mask: torch.Tensor, cu_seqlens: torch.Tensor, total_nnz: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the packed response mask, selector, and per-sample response lengths."""
    device = cu_seqlens.device
    total_lens = cu_seqlens.diff()
    response_lens = response_mask.sum(dim=-1).to(total_lens.dtype)
    prompt_lens = (total_lens - response_lens).clamp(min=0)
    bsz = total_lens.size(0)
    values = torch.tensor([0.0, 1.0], device=device).repeat(bsz)
    counts = torch.stack([prompt_lens, response_lens], dim=1).flatten()
    loss_mask_flat = torch.repeat_interleave(values, counts)
    if loss_mask_flat.numel() != total_nnz:
        loss_mask_flat = torch.ones(total_nnz, dtype=torch.float32, device=device)
        response_lens = total_lens
    else:
        loss_mask_flat = loss_mask_flat.float()
        # Keep the existing defensive bound until the RL input pipeline explicitly
        # asserts that every response length is no larger than its packed sequence.
        response_lens = torch.minimum(response_lens, total_lens)
    return loss_mask_flat, loss_mask_flat > 0.5, response_lens


def build_rmpad_loss_mask(response_mask: torch.Tensor, cu_seqlens: torch.Tensor, total_nnz: int) -> torch.Tensor:
    """Convert a padded ``(B, resp_len)`` response mask into a packed ``(total_nnz,)`` mask.

    Each sample contributes ``prompt_len`` zeros followed by ``response_len`` ones,
    matching the packed (remove-padding) ``input_ids`` layout. Falls back to an
    all-response mask if the lengths disagree (defensive).
    """
    loss_mask_flat, _, _ = build_rmpad_response_layout(response_mask, cu_seqlens, total_nnz)
    return loss_mask_flat


def build_rmpad_advantages(
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    total_nnz: int,
    *,
    resp_sel: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scatter a padded/nested ``(B, resp_len)`` advantage tensor into packed ``(total_nnz,)``.

    Mirrors :func:`build_rmpad_loss_mask` but carries the per-response-token advantage
    *value* (0 on prompt tokens). Used by the ``vgrpo`` draft loss to weight each
    supervised draft token by the group-relative advantage of the trajectory it belongs
    to. The response tokens occupy the tail of each sample in the packed layout, so the
    flattened per-token advantages (in ``(sample, position)`` order) line up with the
    response positions selected by the loss-mask. Falls back to all-zero advantages
    (i.e. no policy-gradient signal) when the shapes cannot be reconciled.
    """
    device = cu_seqlens.device
    if resp_sel is None:
        _, resp_sel, _ = build_rmpad_response_layout(response_mask, cu_seqlens, total_nnz)
    if getattr(advantages, "is_nested", False):
        adv_vals = advantages.values().reshape(-1).float()
    else:
        rm = response_mask
        if getattr(rm, "is_nested", False):
            rm = rm.to_padded_tensor(0.0)
        adv_vals = advantages[rm.to(torch.bool)].reshape(-1).float()
    packed_adv = torch.zeros(total_nnz, dtype=torch.float32, device=device)
    if int(resp_sel.sum().item()) == adv_vals.numel():
        packed_adv[resp_sel] = adv_vals.to(device)
    return packed_adv


def unpack_response_blocks(
    grid_full: torch.Tensor,
    response_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Extract the response rows of a packed ``(total_nnz, block_size)`` grid into a
    padded ``(B, max_resp_len, block_size)`` tensor (response tokens in packed order).

    Inverse of :func:`build_rmpad_block_grid`. Mirrors how ``advantages`` are carried on
    the batch (per-response-token, no shift), so the drafter behavior log-prob grid can be
    stored as an ordinary per-token batch column that survives repartitioning. Response
    tokens occupy the tail of each sample in the packed layout.
    """
    device = grid_full.device
    block_size = grid_full.shape[-1]
    total_nnz = grid_full.shape[0]
    _, resp_sel, response_lens = build_rmpad_response_layout(response_mask, cu_seqlens, total_nnz)
    max_resp = int(response_lens.max().item()) if response_lens.numel() else 0
    bsz = response_lens.numel()
    padded = torch.zeros(bsz, max_resp, block_size, dtype=grid_full.dtype, device=device)
    resp_rows = grid_full[resp_sel]  # (num_resp_tokens, block_size), sample-major order
    response_cols = torch.arange(max_resp, device=device).view(1, -1).expand(bsz, -1)
    valid_response = response_cols < response_lens.view(-1, 1)
    write_row = torch.arange(bsz, device=device).view(-1, 1).expand(-1, max_resp)[valid_response]
    write_col = response_cols[valid_response]
    padded[write_row, write_col] = resp_rows
    return padded


def build_rmpad_block_grid(
    padded_grid: torch.Tensor,
    response_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    total_nnz: int,
    *,
    resp_sel: Optional[torch.Tensor] = None,
    response_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scatter a padded ``(B, max_resp_len, block_size)`` grid into packed ``(total_nnz, block_size)``.

    Inverse of :func:`unpack_response_blocks`; the ``(·, block_size)`` analogue of
    :func:`build_rmpad_advantages`. Places each sample's response-token block rows at the
    response tail of the packed layout (prompt rows stay zero). Used by the vgrpo update to
    reconstruct the behavior log-prob grid, gathered by absolute anchor position.
    """
    device = cu_seqlens.device
    block_size = padded_grid.shape[-1]
    if resp_sel is None or response_lens is None:
        _, resp_sel, response_lens = build_rmpad_response_layout(response_mask, cu_seqlens, total_nnz)
    bsz = response_lens.numel()
    max_resp = padded_grid.shape[1]
    response_cols = torch.arange(max_resp, device=device).view(1, -1).expand(bsz, -1)
    valid_response = response_cols < response_lens.view(-1, 1)
    read_row = torch.arange(bsz, device=device).view(-1, 1).expand(-1, max_resp)[valid_response]
    read_col = response_cols[valid_response]
    grid = torch.zeros(total_nnz, block_size, dtype=torch.float32, device=device)
    grid[resp_sel] = padded_grid.to(device, torch.float32)[read_row, read_col]
    return grid


def _packed_position_ids(cu_seqlens: torch.Tensor, total_nnz: int, device) -> torch.Tensor:
    """Per-sample-relative position ids for the packed context, shape ``(1, total_nnz)``.

    Positions restart at 0 at each sample boundary, matching the base model's
    rmpad ``position_ids``. RoPE is relative, so id collisions across samples are
    harmless because the attention mask blocks cross-sample attention.
    """
    lens = cu_seqlens.diff()
    seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
    pos = torch.arange(total_nnz, device=device) - seg_start
    return pos.unsqueeze(0)


def _broadcast_seed(sp_group: Optional[dist.ProcessGroup], device) -> Optional[int]:
    """Broadcast a single RNG seed from the SP group's rank 0 so anchor sampling matches.

    Returns ``None`` when there is no SP group (caller uses the global RNG).
    """
    if sp_group is None:
        return None
    seed = torch.randint(0, 2**31 - 1, (1,), device=device)
    src = dist.get_global_rank(sp_group, 0)
    dist.broadcast(seed, src=src, group=sp_group)
    return int(seed.item())


def _sample_anchor_blocks(cu_seqlens, loss_mask, block_size, num_anchors, device, generator=None):
    """Sample anchor positions per sample, returned as flat block descriptors.

    Returns ``(anchor_abs, sample_start, sample_end, keep)`` each of shape
    ``(N_total,)`` where ``N_total = bsz * max_n``, or ``None`` if no sample has a
    valid anchor. ``anchor_abs`` are absolute indices into the packed buffer.

    Fully vectorized (no per-sample Python loop / host syncs). Sampling without
    replacement is realized as a per-sample random-key top-k: every valid
    candidate gets a uniform random key and the highest ``max_n`` keys per sample
    are kept. This consumes the passed ``generator`` so that, under SP, every rank
    sharing a seed selects an identical anchor set.
    """
    bsz = cu_seqlens.numel() - 1
    total_nnz = loss_mask.shape[0]

    lens = cu_seqlens.diff()  # (bsz,)
    sample_id = torch.repeat_interleave(torch.arange(bsz, device=device), lens)  # (total_nnz,)
    seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
    rel_pos = torch.arange(total_nnz, device=device) - seg_start
    seg_len = torch.repeat_interleave(lens, lens)

    # Valid anchor: response token with at least one in-sample future token (a + 1 < e).
    valid = (loss_mask > 0.5) & (rel_pos < seg_len - 1)  # (total_nnz,)

    counts = torch.bincount(sample_id[valid], minlength=bsz)  # (bsz,)
    max_count = int(counts.max().item()) if counts.numel() else 0
    max_n = min(num_anchors, max_count)
    if max_n <= 0:
        return None

    # Random key per candidate; invalid tokens get -1 so they sort last per sample.
    rand = torch.rand(total_nnz, device=device, generator=generator)
    score = torch.where(valid, rand, -1.0)

    # Group by sample (ascending) then by score (descending) in one sort. The
    # +4 spacing per sample id keeps groups disjoint since score in [-1, 1).
    composite = sample_id * 4.0 - score
    order = torch.argsort(composite)  # (total_nnz,)

    # Within-sample rank in sorted order: all tokens of a sample are contiguous,
    # so the sample's first slot is at cu_seqlens[sample].
    pos_in_sorted = torch.arange(total_nnz, device=device)
    rank = pos_in_sorted - cu_seqlens[sample_id[order]]
    chosen = (rank < max_n) & valid[order]  # top-max_n valid candidates per sample

    anchor_abs = torch.zeros((bsz, max_n), dtype=torch.long, device=device)
    keep = torch.zeros((bsz, max_n), dtype=torch.bool, device=device)
    sel_sample = sample_id[order][chosen]
    sel_rank = rank[chosen]
    anchor_abs[sel_sample, sel_rank] = order[chosen]
    keep[sel_sample, sel_rank] = True

    # Match the legacy ordering: anchors sorted ascending within each sample.
    # keep=False slots hold 0 and are irrelevant downstream (masked everywhere).
    anchor_abs, perm = anchor_abs.sort(dim=1)
    keep = torch.gather(keep, 1, perm)

    sample_start = cu_seqlens[:-1].view(bsz, 1).expand(bsz, max_n).contiguous()
    sample_end = cu_seqlens[1:].view(bsz, 1).expand(bsz, max_n).contiguous()

    return (
        anchor_abs.reshape(-1),    # (bsz * num_anchor,)
        sample_start.reshape(-1),  # (bsz * num_anchor,)
        sample_end.reshape(-1),    # (bsz * num_anchor,)
        keep.reshape(-1),          # (bsz * num_anchor,)
    )


def _anchor_blocks_from_mask(cu_seqlens, anchor_mask, device):
    """Build flat block descriptors from a frozen ``(total_nnz,)`` anchor mask.

    The replay counterpart of :func:`_sample_anchor_blocks`: instead of drawing a random
    anchor set, take exactly the positions flagged in ``anchor_mask`` (produced by the
    behavior-log-prob recompute pass and carried on the batch). ``torch.nonzero`` returns
    ascending indices, which are sample-major in the packed layout, matching the sampler's
    within-sample ascending ordering. Returns ``None`` when no anchor is flagged.
    """
    anchor_abs = torch.nonzero(anchor_mask > 0.5, as_tuple=False).flatten().to(device)
    if anchor_abs.numel() == 0:
        return None
    bsz = cu_seqlens.numel() - 1
    lens = cu_seqlens.diff()
    sample_id = torch.repeat_interleave(torch.arange(bsz, device=device), lens)  # (total_nnz,)
    anchor_sample = sample_id[anchor_abs]
    sample_start = cu_seqlens[:-1][anchor_sample]
    sample_end = cu_seqlens[1:][anchor_sample]
    keep = torch.ones_like(anchor_abs, dtype=torch.bool)
    return anchor_abs, sample_start, sample_end, keep


def _partition_blocks(n_total: int, sp_size: int, sp_rank: int):
    """Split ``n_total`` blocks across the SP group.

    Returns ``(own_index, partition_mode)``. When ``n_total >= sp_size`` every rank
    gets a contiguous, disjoint, non-empty chunk (``partition_mode=True``).
    Otherwise we fall back to replication (every rank owns all blocks,
    ``partition_mode=False``) so no rank is left without a backward op.
    """
    if sp_size <= 1 or n_total < sp_size:
        return torch.arange(n_total), False
    base = n_total // sp_size
    rem = n_total % sp_size
    counts = [base + (1 if r < rem else 0) for r in range(sp_size)]
    start = sum(counts[:sp_rank])
    end = start + counts[sp_rank]
    return torch.arange(start, end), True


# --------------------------------------------------------------------------- #
# Packed DFlash attention masks                                               #
# --------------------------------------------------------------------------- #


def create_dflash_sdpa_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device):
    """Dense ``(1, 1, Q_LEN, KV_LEN)`` boolean mask for SDPA / eager attention.

    KV layout: ``[Context (total_nnz) | Block_0 | ... | Block_{N-1}]``.
    Q layout:  ``[Block_0 | ... | Block_{N-1}]``.

    Each block (anchor ``a`` in sample starting at ``s``) attends to context
    tokens ``j`` with ``s <= j < a`` (strictly before, same sample) plus its own
    intra-block tokens. Invalid blocks (``keep=False``) attend to nothing.
    """
    n = anchor_abs.shape[0]
    q_len = n * block_size
    kv_len = total_nnz + q_len

    q_block = (torch.arange(q_len, device=device) // block_size)  # (Q,)
    anchor_q = anchor_abs[q_block].view(q_len, 1)
    start_q = sample_start[q_block].view(q_len, 1)
    keep_q = keep[q_block].view(q_len, 1)

    kv = torch.arange(kv_len, device=device).view(1, kv_len)
    is_ctx = kv < total_nnz
    mask_ctx = is_ctx & (kv >= start_q) & (kv < anchor_q)

    is_draft = kv >= total_nnz
    kv_block = (kv - total_nnz) // block_size
    mask_draft = is_draft & (kv_block == q_block.view(q_len, 1))

    mask = (mask_ctx | mask_draft) & keep_q
    return mask.view(1, 1, q_len, kv_len)


# Static-shape buckets for the FA4 ("flash") flex kernel. The FLASH lowering
# cannot compile symbolic shapes: automatic dynamic shapes fail to lower
# (InductorError), and per-shape static compilation of packed (no_padding)
# batches recompiles every step until dynamo's recompile limit trips and flex
# falls back to the unfused eager path -- which materializes the full
# (q_len, kv_len) score matrix and OOMs. Instead, pad the attention problem to
# a bounded set of shapes so each bucket compiles once and is reused.
_FA4_Q_BUCKET_BLOCKS = 64  # anchor-block count rounded up to a multiple of this
_FA4_KV_BUCKET = 8192  # packed context length rounded up to a multiple of this


def _pad_to_fa4_buckets(anchor_abs, sample_start, keep, total_nnz):
    """Pad the anchor-block set / context length to FA4 static-shape buckets.

    Padded blocks get ``anchor=0, start=0, keep=True``: their context window
    ``[0, 0)`` is empty, so they attend only to their own intra-block draft
    tokens (an all-masked query row is NaN-prone), and their outputs are sliced
    off before the loss. Padded context positions can never be attended because
    every real block's context window ends at its anchor, which lies before the
    real ``total_nnz``.

    Returns ``(anchor_pad, start_pad, keep_pad, nnz_pad)`` for the attention
    inputs only -- label / loss tensors must keep using the real (unpadded)
    anchors.
    """
    n = anchor_abs.shape[0]
    n_pad = -(-n // _FA4_Q_BUCKET_BLOCKS) * _FA4_Q_BUCKET_BLOCKS
    nnz_pad = -(-total_nnz // _FA4_KV_BUCKET) * _FA4_KV_BUCKET
    if n_pad > n:
        pad = n_pad - n
        anchor_abs = torch.cat([anchor_abs, anchor_abs.new_zeros(pad)])
        sample_start = torch.cat([sample_start, sample_start.new_zeros(pad)])
        keep = torch.cat([keep, keep.new_ones(pad)])
    return anchor_abs, sample_start, keep, nnz_pad


def create_dflash_block_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device):
    """FlexAttention BlockMask variant of :func:`create_dflash_sdpa_mask_packed`.

    The ``mask_mod`` avoids ``clamp`` / ``min`` / ``max``: the FA4
    ``BACKEND="FLASH"`` CuTeDSL codegen does not implement ``minimum`` / ``maximum``
    for the mask subgraph. Instead of clamping an out-of-range ``q_block_id`` (which
    FlexAttention can evaluate in the query region rounded up to its 128-block size),
    we pad the per-block index tensors so every ``q_idx`` maps to a valid block; the
    padded blocks carry ``keep=False`` and contribute nothing. This is numerically
    identical to the clamped / SDPA mask on the real query rows and works on both the
    Triton and FA4 flex backends.
    """
    n = anchor_abs.shape[0]
    q_len = n * block_size
    kv_len = total_nnz + q_len

    # Pad the index tensors to cover FlexAttention's 128-rounded query length so
    # ``q_idx // block_size`` is always in range without a clamp.
    q_pad = ((q_len + 127) // 128) * 128
    n_pad = (q_pad + block_size - 1) // block_size
    pad = n_pad - n
    if pad > 0:
        anchor_abs = torch.cat([anchor_abs, anchor_abs.new_zeros(pad)])
        sample_start = torch.cat([sample_start, sample_start.new_zeros(pad)])
        keep = torch.cat([keep, keep.new_zeros(pad, dtype=torch.bool)])

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        anchor_pos = anchor_abs[q_block_id]
        start_pos = sample_start[q_block_id]

        is_context = kv_idx < total_nnz
        mask_context = is_context & (kv_idx >= start_pos) & (kv_idx < anchor_pos)

        is_draft = kv_idx >= total_nnz
        kv_block_id = (kv_idx - total_nnz) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)

        is_valid = keep[q_block_id]
        return (mask_context | mask_draft) & is_valid

    return create_block_mask(dflash_mask_mod, B=1, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device)


def _create_noise_embed(embed_fn, mask_token_id, input_ids, anchor_abs, keep, block_size):
    """Build the packed noise embedding ``(1, N*block_size, H)`` for the owned blocks.

    Position 0 of each block carries the (real) anchor token id; the remaining
    positions are the ``[MASK]`` token. ``embed_fn`` should be gradient-isolated
    from the base policy.
    """
    n = anchor_abs.shape[0]
    device = input_ids.device
    noise_ids = torch.full((n, block_size), mask_token_id, dtype=torch.long, device=device)
    anchor_tok = input_ids[anchor_abs]
    noise_ids[:, 0] = torch.where(keep, anchor_tok, mask_token_id)
    return embed_fn(noise_ids.view(1, n * block_size))


def dflash_train_forward(
    draft_transformer,
    input_ids: torch.Tensor,
    target_hidden: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    mask_token_id: int,
    block_size: int,
    num_anchors: int,
    loss_decay_gamma: Optional[float],
    attention_backend: str = "sdpa",
    flex_kernel_backend: str = "triton",
    sp_group: Optional[dist.ProcessGroup] = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    anchor_seed: Optional[int] = None,
    position_ids: Optional[torch.Tensor] = None,
    loss_type: str = "ce",
    lm_head_weight: Optional[torch.Tensor] = None,
    target_final_hidden: Optional[torch.Tensor] = None,
    kl_direction: str = "forward",
    e2e_tv_reduce_granularity: str = "block",
    loss_temperature: float = 1.0,
    loss_teacher_temperature: float = 1.0,
    loss_backend: str = "chunked",
    loss_chunk_size: int = 1024,
    advantages: Optional[torch.Tensor] = None,
    vgrpo_agg_mode: str = "token-mean",
    vgrpo_clip_low: float = 0.2,
    vgrpo_clip_high: float = 0.2,
    vgrpo_positive_advantage_only: bool = False,
    old_logp_packed: Optional[torch.Tensor] = None,
    anchor_mask: Optional[torch.Tensor] = None,
    return_old_logprob: bool = False,
):
    """Run one parallel-block DFlash training forward on packed (rmpad) inputs.

    Args:
        draft_transformer: a draft body mapping
            ``(position_ids, noise_embedding, target_hidden, attention_mask)`` to
            the final draft hidden states.
        input_ids: ``(total_nnz,)`` packed token ids.
        target_hidden: ``(total_nnz, L*H)`` detached concat of base hidden states
            (already gathered to the full sequence under SP).
        loss_mask: ``(total_nnz,)`` float mask, 1 on trainable (response) tokens.
        cu_seqlens: ``(bsz + 1,)`` packed sample boundaries.
        embed_fn: maps ``(1, T)`` ids to ``(1, T, H)`` noise embeddings.
            Gradient-isolated from the base policy (base embed under ``no_grad``).
        logits_fn: maps draft hidden ``(1, T, H)`` to logits ``(1, T, V)``.
            Propagates gradient to the hidden states only (detached base lm_head).
        mask_token_id: the ``[MASK]`` token id used to fill draft block positions.
        block_size: speculative block length.
        num_anchors: max parallel draft blocks per sample.
        loss_decay_gamma: exponential position decay (None disables).
        attention_backend: ``"flex_attention"`` or ``"sdpa"``/``"eager"``.
        flex_kernel_backend: flex kernel selector (``"triton"`` default or
            ``"flash"`` for FA4). ``"flash"`` additionally pads the attention
            problem to static shape buckets (see :func:`_pad_to_fa4_buckets`)
            because the FA4 lowering cannot compile symbolic shapes.
        sp_group / sp_size / sp_rank: Ulysses sequence-parallel context. ``sp_size``
            ``> 1`` enables anchor partitioning across the SP group.
        anchor_seed: optional explicit RNG seed for anchor sampling. When given,
            every rank must pass the same value and the SP seed broadcast is
            skipped (used for reproducibility / tests). When ``None`` under SP, a
            seed is broadcast from the SP group's rank 0 so anchors stay synced.
        position_ids: optional ``(total_nnz,)`` / ``(1, total_nnz)`` packed RoPE
            positions from the base model's input (the full, pre-SP-slice
            sequence). When ``None`` we recompute per-sample-relative positions
            from ``cu_seqlens`` (identical for the standard rmpad layout). Draft
            block positions are derived as ``pos[anchor] + [0..block_size)`` so a
            block stays RoPE-contiguous even when it runs past the sample end.
        loss_type: draft-supervision objective -- ``"ce"`` (default hard-label
            cross-entropy), ``"kl"`` / ``"tv"`` (distill the base policy's
            next-token distribution), ``"e2e_tv"`` (end-to-end multi-step TV
            loss, Eq. 13: per-step TV composed into the per-block acceptance
            length), or ``"vgrpo"`` (advantage-weighted PPO-clip policy gradient
            on the drafter's per-token log-prob ``-CE``; requires ``advantages``);
            see ``draft_loss.py``.
        advantages: ``(total_nnz,)`` packed per-token group-relative advantage
            (0 on prompt tokens), required for ``loss_type="vgrpo"``. Each
            supervised draft token predicting the token at absolute position ``p``
            is weighted by ``advantages[p]`` (constant per trajectory for GRPO).
        vgrpo_agg_mode: ``"token-mean"`` (pool all supervised draft tokens) or
            ``"seq-mean-token-mean"`` (per-trajectory token-mean then mean over
            trajectories); mirrors ``actor.loss_agg_mode``. Only for ``vgrpo``.
        vgrpo_clip_low / vgrpo_clip_high: PPO ratio clip range ``(1 - low, 1 + high)``.
        vgrpo_positive_advantage_only: clamp advantages to ``>= 0`` before weighting.
        old_logp_packed: optional ``(total_nnz, block_size)`` sequence-aligned behavior
            log-prob of the drafter, indexed by ``[anchor_position, offset]``. Produced
            once by the trainer's log-prob recompute pass (``return_old_logprob=True``,
            the same path that recomputes the base ``old_log_prob`` / ref log-prob) and
            carried on the batch, so the ``vgrpo`` update forms the genuine PPO ratio
            ``rho = exp(log pi - log pi_old)`` by gathering, for each supervised draft
            row, ``old_logp_packed[anchor_abs, offset]``. It is computed over *all*
            response anchors so any anchor the update samples is covered (no cross-pass
            seed coordination). When ``None`` the ratio degenerates to ``1``.
        anchor_mask: optional ``(total_nnz,)`` binary mask marking the *frozen* anchor
            positions to replay (instead of sampling a fresh set). The behavior-log-prob
            recompute pass samples a bounded anchor set and returns this mask; the update
            replays exactly those anchors so ``old_logp_packed`` aligns row-for-row.
        return_old_logprob: log-prob recompute mode. Runs the draft body under
            ``no_grad`` on the (bounded) sampled anchor set and returns a packed
            ``(total_nnz, block_size + 1)`` tensor -- the first ``block_size`` columns are
            the behavior log-prob grid (SP-reduced), the last column is the frozen anchor
            mask -- instead of a loss. The drafter analogue of recomputing old log-prob.
        lm_head_weight: ``(V, H)`` detached shared output projection. Required for
            the ``kl`` / ``tv`` / ``e2e_tv`` distillation losses (used for both the
            student and teacher logits). When ``None`` the legacy ``logits_fn``
            cross-entropy path is used (``loss_type`` must then be ``"ce"``).
        target_final_hidden: ``(total_nnz, H)`` detached base final pre-logit
            hidden states (already SP-gathered). The teacher next-token
            distribution for predicting position ``p`` is
            ``softmax(target_final_hidden[p-1] @ lm_head_weight.T)``. Required for
            ``kl`` / ``tv`` / ``e2e_tv``.
        kl_direction / loss_temperature / loss_teacher_temperature / loss_backend /
            loss_chunk_size: distillation-loss hyper-parameters forwarded to
            ``compute_token_loss``.
        e2e_tv_reduce_granularity: ``"block"`` (default) or ``"token"`` outer
            normalization for ``loss_type="e2e_tv"`` (see ``_aggregate_e2e_tv``);
            ignored by the per-token ``ce`` / ``kl`` / ``tv`` losses.

    Returns:
        ``(loss, metrics)``. ``loss`` is a scalar tensor; ``metrics`` is a dict of
        python floats. Returns ``(None, {})`` if no valid anchor could be sampled.
        When ``return_old_logprob=True`` instead returns ``(old_logp_grid, {})`` where
        ``old_logp_grid`` is a ``(total_nnz, block_size)`` behavior log-prob tensor.

    Loss normalization (SP correctness):
        Let ``W`` be the global sum of position weights over *all* sampled blocks
        and ``num_r`` the weighted CE numerator over rank ``r``'s owned blocks.
        In partition mode we return ``sp_size * num_r / W``; FSDP mean-reduces
        draft gradients over the ``dp_shard x sp`` mesh, so the ``sp_size`` factor
        cancels the mean-over-SP and the effective gradient equals the single-rank
        full-batch ``grad(num_full / W)``. In replicate / non-SP mode we return
        ``num / W`` directly (identical across ranks, so the mean is a no-op).
    """
    device = input_ids.device
    total_nnz = input_ids.shape[0]
    assert mask_token_id is not None, "DFlash draft config must define a mask_token_id"
    if loss_type == "vgrpo" and advantages is None and not return_old_logprob:
        raise ValueError(
            "DFlash loss_type='vgrpo' requires per-token advantages, but none were provided. "
            "The base RL rollout must populate 'advantages' in the actor micro-batch."
        )

    # Anchor set. Either replay a frozen set carried on the batch (``anchor_mask``, so
    # the behavior-log-prob recompute pass and the update evaluate the *same* anchors
    # despite independent micro-batch packing) or sample a fresh synchronized set.
    if anchor_mask is not None:
        sampled = _anchor_blocks_from_mask(cu_seqlens, anchor_mask, device)
    else:
        # Synchronized anchor sampling so every SP rank shares one anchor set.
        generator = None
        if anchor_seed is not None:
            seed = anchor_seed
        elif sp_size > 1:
            seed = _broadcast_seed(sp_group, device)
        else:
            seed = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        sampled = _sample_anchor_blocks(cu_seqlens, loss_mask, block_size, num_anchors, device, generator=generator)
    if sampled is None:
        # No valid anchors in this micro-batch (e.g. the supervised region was
        # truncated away, or a DP group drew only short / answer-less samples).
        # Fabricate a single dummy block so the draft forward still runs and the
        # no-supervised-row path below returns a grad-bearing zero (draft output * 0).
        # Returning ``None`` here instead leaves the FROZEN-base total loss with no
        # grad_fn and crashes ``loss.backward()``. The block is kept (so it attends to
        # its own tokens -> no all-masked-softmax NaN) but ``sample_end=0`` makes every
        # label invalid, so ``eval_mask`` is empty and no real loss is computed. All SP
        # ranks share the anchor RNG, so they take this branch together (no desync); a
        # DP group taking it just contributes a zero draft gradient that step.
        anchor_abs_all = torch.zeros(1, dtype=torch.long, device=device)
        sample_start_all = torch.zeros(1, dtype=torch.long, device=device)
        sample_end_all = torch.zeros(1, dtype=torch.long, device=device)
        keep_all = torch.ones(1, dtype=torch.bool, device=device)
    else:
        anchor_abs_all, sample_start_all, sample_end_all, keep_all = sampled
    n_total = anchor_abs_all.shape[0]

    def _old_logprob_return(grid: torch.Tensor) -> torch.Tensor:
        # Append the frozen anchor mask (last column) so the update can replay exactly
        # this (bounded) anchor set; the full pre-partition set is identical across SP
        # ranks. Returns the packed ``(total_nnz, block_size + 1)`` behavior tensor.
        mask_col = torch.zeros(total_nnz, 1, dtype=grid.dtype, device=device)
        real_anchors = anchor_abs_all[keep_all]
        if real_anchors.numel() > 0:
            mask_col[real_anchors, 0] = 1.0
        return torch.cat([grid, mask_col], dim=1)

    own_idx, partition_mode = _partition_blocks(n_total, sp_size, sp_rank)
    own_idx = own_idx.to(device)
    anchor_abs = anchor_abs_all[own_idx]
    sample_start = sample_start_all[own_idx]
    sample_end = sample_end_all[own_idx]
    keep = keep_all[own_idx]

    # --- draft inputs (packed) ---
    # FA4 static-shape bucketing: pad the *attention* inputs (anchors, context)
    # to a bounded set of shapes. Label / loss tensors below keep using the real
    # (unpadded) anchor_abs / sample_start / keep.
    use_flex = attention_backend == "flex_attention" and _FLEX_AVAILABLE
    n_own = anchor_abs.shape[0]
    if use_flex and flex_kernel_backend == "flash":
        anchor_attn, start_attn, keep_attn, ctx_nnz = _pad_to_fa4_buckets(anchor_abs, sample_start, keep, total_nnz)
    else:
        anchor_attn, start_attn, keep_attn, ctx_nnz = anchor_abs, sample_start, keep, total_nnz

    noise_embedding = _create_noise_embed(embed_fn, mask_token_id, input_ids, anchor_attn, keep_attn, block_size)

    # Context RoPE positions: real ones from the base input when provided, else
    # per-sample-relative arange. Draft block k is anchored at pos[anchor]+k so it
    # stays RoPE-contiguous even past the sample end (out-of-bounds labels masked).
    if position_ids is None:
        context_position_ids = _packed_position_ids(cu_seqlens, total_nnz, device)
    else:
        context_position_ids = position_ids.reshape(1, total_nnz).to(device)
    target_hidden_b = target_hidden.unsqueeze(0)
    if ctx_nnz != total_nnz:
        # Bucket-pad the context tail (zero features, position 0). Unreachable by
        # construction: every real block's context window ends at its anchor.
        context_position_ids = F.pad(context_position_ids, (0, ctx_nnz - total_nnz))
        target_hidden_b = F.pad(target_hidden_b, (0, 0, 0, ctx_nnz - total_nnz))
    offsets = torch.arange(block_size, device=device).view(1, -1)
    draft_position_ids = (context_position_ids[0, anchor_attn].view(-1, 1) + offsets).view(1, -1)
    full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

    if use_flex:
        attn_mask = create_dflash_block_mask_packed(anchor_attn, start_attn, keep_attn, ctx_nnz, block_size, device)
    else:
        attn_mask = create_dflash_sdpa_mask_packed(anchor_attn, start_attn, keep_attn, ctx_nnz, block_size, device)

    # Behavior-logprob recompute is grad-free: skip the autograd graph (covers all
    # anchors, so the activations would be large) -- we only read out -CE.
    _draft_fwd_ctx = torch.no_grad() if return_old_logprob else nullcontext()
    with _draft_fwd_ctx:
        last_hidden = draft_transformer(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden=target_hidden_b,
            attention_mask=attn_mask,
        )
    # Drop bucket-padded draft blocks before the loss (no-op when unpadded).
    last_hidden = last_hidden[:, : n_own * block_size]
    flat_hidden = last_hidden.reshape(-1, last_hidden.size(-1))  # (N_own*block_size, H)

    # --- labels: block position k predicts input_ids[anchor + k] ---
    label_indices = anchor_abs.view(-1, 1) + offsets  # (N_own, block_size) absolute
    valid_label = label_indices < sample_end.view(-1, 1)
    safe_label_indices = label_indices.clamp(max=total_nnz - 1)
    target_ids = input_ids[safe_label_indices]  # (N_own, block_size)

    # Supervised rows: valid block * in-bounds * exclude anchor (k=0) * response token.
    eval_mask = keep.view(-1, 1) & valid_label & (offsets > 0) & (loss_mask[safe_label_indices] > 0.5)
    weight = eval_mask.float()
    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        weight = weight * torch.exp(-(offsets - 1).clamp(min=0).float() / loss_decay_gamma)

    # Run the loss only on supervised rows: at large vocab the anchor row, padded
    # blocks and non-response tokens are a large fraction we should never matmul.
    keep_idx = torch.nonzero(eval_mask.reshape(-1), as_tuple=False).flatten()
    flat_targets = target_ids.reshape(-1)
    flat_weight = weight.reshape(-1)
    flat_label_indices = safe_label_indices.reshape(-1)
    # ``vgrpo`` builds its policy gradient on the drafter's per-token log-prob of the
    # realized token, which is exactly the hard-label CE (``log pi = -CE``); reuse the
    # CE machinery for the grad-bearing loss and let the vgrpo wrapper reweight it.
    token_loss_type = "ce" if loss_type == "vgrpo" else loss_type
    vgrpo_prenormalized = False  # seq-mean-token-mean folds normalization into weights
    vgrpo_extra: dict = {}
    if keep_idx.numel() > 0:
        kept_hidden = flat_hidden.index_select(0, keep_idx)  # (M, H) gradient-bearing
        kept_targets = flat_targets.index_select(0, keep_idx)
        kept_weight = flat_weight.index_select(0, keep_idx)
        kept_label_indices = flat_label_indices.index_select(0, keep_idx)
        loss_per_token, pred_correct, ce_per_token, tv_per_token = _compute_token_loss(
            loss_type=token_loss_type,
            kept_hidden=kept_hidden,
            kept_targets=kept_targets,
            kept_label_indices=kept_label_indices,
            logits_fn=logits_fn,
            lm_head_weight=lm_head_weight,
            target_final_hidden=target_final_hidden,
            kl_direction=kl_direction,
            loss_temperature=loss_temperature,
            loss_teacher_temperature=loss_teacher_temperature,
            loss_backend=loss_backend,
            loss_chunk_size=loss_chunk_size,
            # The behavior-log-prob recompute only consumes ``ce_per_token`` (the ``-CE``
            # log-prob grid, below); its loss / argmax / TV outputs are discarded. So skip
            # the TV rejection-sampling metric there -- it costs a full extra teacher
            # ``lm_head`` projection (``h @ w.T`` over the vocab) that would be thrown away.
            # During training we keep it so every loss type logs aligned ``sampling_*``
            # metrics each step.
            compute_sampling_tv=not return_old_logprob,
        )
        if return_old_logprob:
            # Behavior-logprob recompute: scatter the per-row drafter log-prob
            # ``-CE`` into a ``(total_nnz, block_size)`` grid keyed by
            # ``[anchor_position, offset]`` so the (separately packed) update forward
            # can gather it by absolute anchor position (see ``old_logp_packed``).
            grid = _scatter_old_logprob(
                logp_per_row=(-ce_per_token).detach(),
                keep_idx=keep_idx,
                anchor_abs=anchor_abs,
                block_size=block_size,
                total_nnz=total_nnz,
                sp_group=sp_group,
                sp_size=sp_size,
                partition_mode=partition_mode,
                device=device,
            )
            return _old_logprob_return(grid), {}
        if loss_type in ("e2e_tv", "e2e_gac"):
            # End-to-end multi-step composition: fold the per-step distance
            # (``e2e_tv`` -> d_TV, ``e2e_gac`` -> 1 - A_tau) into the per-block
            # acceptance-length objective (Eq. 13), ``alpha = 1 - distance``. The fixed
            # position decay is intentionally bypassed -- the chain carries its own
            # dynamic weighting.
            numerator, weight_sum = _aggregate_e2e_tv(
                tv_per_token=loss_per_token,
                keep_idx=keep_idx,
                n_own=anchor_abs.shape[0],
                block_size=block_size,
                granularity=e2e_tv_reduce_granularity,
            )
        elif loss_type == "vgrpo":
            # Advantage-weighted PPO-clip policy gradient on the drafter log-prob.
            # ``loss_per_token`` here is the grad-bearing CE == -log pi(y | h).
            # Genuine old log-prob: gather the behavior drafter's stored per-row
            # log-prob at each supervised row's ``[anchor_position, offset]`` from the
            # sequence-aligned grid recomputed by the trainer's log-prob pass. When it
            # is absent the ratio degenerates to 1 (log pi_old = (log pi).detach()).
            old_log_prob = None
            if old_logp_packed is not None:
                kept_anchor_pos = anchor_abs[keep_idx // block_size]
                kept_offset = keep_idx % block_size
                old_log_prob = old_logp_packed[kept_anchor_pos, kept_offset].detach()
            loss_per_token, numerator, weight_sum, vgrpo_prenormalized, vgrpo_extra = _aggregate_vgrpo(
                ce_per_token=loss_per_token,
                kept_weight=kept_weight,
                kept_label_indices=kept_label_indices,
                keep_idx=keep_idx,
                anchor_abs=anchor_abs,
                cu_seqlens=cu_seqlens,
                block_size=block_size,
                advantages=advantages,
                agg_mode=vgrpo_agg_mode,
                clip_low=vgrpo_clip_low,
                clip_high=vgrpo_clip_high,
                positive_advantage_only=vgrpo_positive_advantage_only,
                sp_group=sp_group,
                partition_mode=partition_mode,
                old_log_prob=old_log_prob,
            )
        else:
            numerator = (loss_per_token * kept_weight).sum()
            weight_sum = kept_weight.sum()
    elif return_old_logprob:
        # No supervised rows this micro-batch: return an all-zero behavior grid (rho == 1
        # on replay) but still carry the frozen anchor mask for a consistent replay set.
        grid = _scatter_old_logprob(
            logp_per_row=flat_hidden.new_zeros(0),
            keep_idx=keep_idx,
            anchor_abs=anchor_abs,
            block_size=block_size,
            total_nnz=total_nnz,
            sp_group=sp_group,
            sp_size=sp_size,
            partition_mode=partition_mode,
            device=device,
        )
        return _old_logprob_return(grid), {}
    else:
        # Degenerate micro-batch (every block padded out): zero loss kept on-graph.
        numerator = flat_hidden.sum() * 0.0
        weight_sum = flat_hidden.new_zeros(())
        loss_per_token = flat_hidden.new_zeros(0)
        ce_per_token = flat_hidden.new_zeros(0)
        pred_correct = torch.zeros(0, dtype=torch.bool, device=device)
        tv_per_token = flat_hidden.new_zeros(0)

    if vgrpo_prenormalized:
        # seq-mean-token-mean already folded the (SP-reduced) per-trajectory denominator
        # and trajectory count into the per-token weights, so ``numerator`` is the final
        # (own-rank) loss sum. Under SP partition the ``sp_size`` factor cancels FSDP's
        # mean-over-SP, exactly like the token-mean path below.
        scale = float(sp_size) if (partition_mode and sp_group is not None) else 1.0
        loss = scale * numerator
    else:
        # Global denominator (sum of weights over ALL blocks) for SP correctness.
        if partition_mode and sp_group is not None:
            global_weight_sum = weight_sum.clone()
            dist.all_reduce(global_weight_sum, op=dist.ReduceOp.SUM, group=sp_group)
            scale = float(sp_size)
        else:
            global_weight_sum = weight_sum
            scale = 1.0
        loss = scale * numerator / (global_weight_sum + 1e-6)

    metrics = _compute_metrics(
        keep_idx=keep_idx,
        pred_correct=pred_correct,
        loss_per_token=loss_per_token,
        ce_per_token=ce_per_token,
        tv_per_token=tv_per_token,
        n_own=anchor_abs.shape[0],
        keep=keep,
        block_size=block_size,
        sp_group=sp_group,
        partition_mode=partition_mode,
        has_sampling=(lm_head_weight is not None and target_final_hidden is not None),
    )
    metrics.update(vgrpo_extra)
    return loss, metrics


def _scatter_old_logprob(
    *,
    logp_per_row: torch.Tensor,
    keep_idx: torch.Tensor,
    anchor_abs: torch.Tensor,
    block_size: int,
    total_nnz: int,
    sp_group,
    sp_size: int,
    partition_mode: bool,
    device,
):
    """Scatter per-supervised-row drafter log-probs into a ``(total_nnz, block_size)`` grid.

    Row ``keep_idx[i]`` belongs to owned anchor ``keep_idx[i] // block_size`` at offset
    ``keep_idx[i] % block_size``; its absolute anchor position is
    ``anchor_abs[keep_idx[i] // block_size]``. We place ``logp_per_row[i]`` at
    ``grid[anchor_pos, offset]``. Under SP each rank owns a disjoint anchor slice, so a
    SUM all-reduce over the SP group reassembles the full grid on every rank (the update
    forward gathers from it by absolute position). Returns the ``(total_nnz, block_size)``
    grid.
    """
    grid = torch.zeros(total_nnz, block_size, dtype=torch.float32, device=device)
    if keep_idx.numel() > 0:
        anchor_pos = anchor_abs[keep_idx // block_size]
        offset = keep_idx % block_size
        grid[anchor_pos, offset] = logp_per_row.to(grid.dtype)
    if partition_mode and sp_group is not None:
        dist.all_reduce(grid, op=dist.ReduceOp.SUM, group=sp_group)
    return grid


def _aggregate_vgrpo(
    *,
    ce_per_token: torch.Tensor,
    kept_weight: torch.Tensor,
    kept_label_indices: torch.Tensor,
    keep_idx: torch.Tensor,
    anchor_abs: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
    advantages: torch.Tensor,
    agg_mode: str,
    clip_low: float,
    clip_high: float,
    positive_advantage_only: bool,
    sp_group,
    partition_mode: bool,
    old_log_prob: Optional[torch.Tensor] = None,
):
    r"""Advantage-weighted PPO-clip policy-gradient loss on the drafter log-prob.

    ``ce_per_token`` is the grad-bearing hard-label cross-entropy on the supervised
    (kept) rows, i.e. the drafter's negative log-prob of the realized next token
    ``-log pi_phi(y | h)``. The V-GRPO per-token objective is the standard PPO-clip
    surrogate::

        rho    = exp(log pi - log pi_old)          # log pi_old = (log pi).detach()
        pg     = -min(rho * A, clip(rho, 1-lo, 1+hi) * A)

    In a single training forward ``log pi_old == log pi`` so ``rho == 1`` numerically
    (but grad-bearing), the clip is inactive, and the loss reduces to the
    advantage-weighted MLE ``A * CE`` -- the honest ``ppo_epochs=1`` policy gradient
    that reuses the CE the loss already computed (no extra forward / log-prob pass).
    The clip range activates unchanged if a genuine stale ``log pi_old`` is supplied.

    Returns ``(pg_per_token, numerator, weight_sum, prenormalized, extra_metrics)``:
    ``pg_per_token`` replaces ``loss_per_token`` for logging; ``numerator`` /
    ``weight_sum`` feed the SP/FSDP normalization. For ``agg_mode="token-mean"`` the
    reduction is the pooled weighted token-mean (``prenormalized=False``). For
    ``seq-mean-token-mean`` the per-trajectory denominator (SP-reduced, grad-free) and
    trajectory count are folded into per-token weights so every trajectory is weighted
    equally like the group-relative advantage, and ``numerator`` is the final loss sum
    (``prenormalized=True``).
    """
    adv = advantages.index_select(0, kept_label_indices).detach()
    if positive_advantage_only:
        adv = adv.clamp(min=0.0)

    log_prob = -ce_per_token
    # Genuine behavior log-prob when supplied (from the pre-update / MIS v1 draft body),
    # else the single-forward degenerate case log pi_old == log pi (rho == 1).
    if old_log_prob is None:
        old_log_prob = log_prob.detach()
    ratio = torch.exp(log_prob - old_log_prob)
    pg1 = ratio * adv
    pg2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
    pg_per_token = -torch.min(pg1, pg2)

    if agg_mode == "seq-mean-token-mean":
        bsz = cu_seqlens.numel() - 1
        # Map each kept token to its trajectory (sample) index.
        block_sample = torch.searchsorted(cu_seqlens[1:].contiguous(), anchor_abs, right=True)
        token_sample = block_sample.repeat_interleave(block_size)
        token_sample_kept = token_sample.index_select(0, keep_idx).clamp(0, bsz - 1)
        # Per-trajectory weight sum (grad-free) over ALL blocks; SP-reduce so every rank
        # shares the same per-trajectory denominator and trajectory count.
        w_seq = torch.zeros(bsz, device=ce_per_token.device, dtype=torch.float32)
        w_seq.scatter_add_(0, token_sample_kept, kept_weight.detach().float())
        if partition_mode and sp_group is not None:
            dist.all_reduce(w_seq, op=dist.ReduceOp.SUM, group=sp_group)
        n_seq = (w_seq > 0).sum().clamp(min=1).float()
        denom = (n_seq * w_seq.index_select(0, token_sample_kept)).clamp(min=1e-6)
        w_prime = kept_weight / denom
        numerator = (pg_per_token * w_prime).sum()
        weight_sum = numerator.new_zeros(())  # unused (prenormalized path)
        prenormalized = True
    else:  # token-mean
        numerator = (pg_per_token * kept_weight).sum()
        weight_sum = kept_weight.sum()
        prenormalized = False

    with torch.no_grad():
        clipped = (pg2 < pg1).float().mean() if pg_per_token.numel() > 0 else pg_per_token.new_zeros(())
        approx_kl = (old_log_prob - log_prob).mean() if log_prob.numel() > 0 else log_prob.new_zeros(())
        extra = {
            "dflash/vgrpo/adv_mean": adv.mean().item() if adv.numel() > 0 else 0.0,
            "dflash/vgrpo/adv_abs_mean": adv.abs().mean().item() if adv.numel() > 0 else 0.0,
            "dflash/vgrpo/ratio_mean": ratio.mean().item() if ratio.numel() > 0 else 1.0,
            "dflash/vgrpo/clip_frac": clipped.item(),
            "dflash/vgrpo/approx_kl": approx_kl.item(),
        }
    return pg_per_token, numerator, weight_sum, prenormalized, extra


def _aggregate_e2e_tv(*, tv_per_token, keep_idx, n_own, block_size, granularity="block"):
    """Compose per-step TV distances into the per-block e2e multi-step TV loss.

    Scatters the kept (supervised) per-step TV distances back onto a dense
    ``(n_own, block_size - 1)`` block grid (step ``k`` -> column ``k - 1``; the
    anchor ``k == 0`` is excluded), marks the supervised slots valid, and applies
    Eq. 13 per block via :func:`draft_loss.e2e_multi_step_tv`. Returns the
    ``(numerator, weight_sum)`` pair consumed by the existing SP / FSDP
    normalization (``loss = scale * numerator / global_weight_sum``).

    ``granularity`` controls that normalization:

    * ``"block"`` (default): ``numerator`` sums the per-block e2e loss and
      ``weight_sum`` is the count of blocks with >= 1 valid step, so the loss is a
      mean over draft blocks (every block weighted equally).
    * ``"token"``: each block is weighted by its contiguous valid-step count
      ``gamma`` (a no-grad constant). Since ``gamma * L_block = sum_j (1 -
      prod_{i<=j} alpha_i)``, this is exactly a mean over every valid step-prefix,
      matching the per-token reduction of the ``ce`` / ``kl`` / ``tv`` losses.
    """
    from ..draft_loss import e2e_multi_step_tv

    k = block_size - 1
    if k <= 0 or tv_per_token.numel() == 0:
        return tv_per_token.sum() * 0.0, tv_per_token.new_zeros(())
    pos = keep_idx % block_size  # 1..block_size-1 (anchor excluded upstream)
    blk = keep_idx // block_size
    slot = blk * k + (pos - 1)
    tv_grid = tv_per_token.new_zeros(n_own * k).index_put((slot,), tv_per_token).view(n_own, k)
    valid_grid = (
        tv_per_token.new_zeros(n_own * k).index_put((slot,), torch.ones_like(tv_per_token)).view(n_own, k)
    )
    e2e, gamma = e2e_multi_step_tv(tv_grid, valid_grid)
    block_has = (gamma > 0).to(e2e.dtype)
    if granularity == "token":
        # Weight each block by its valid-step count (detached: gamma is a count,
        # not a differentiable quantity). gamma * e2e = gamma - acc_len, so the
        # gradient reduces to -d(acc_len) and the reduction is a per-step mean.
        weight = gamma.detach() * block_has
    else:
        weight = block_has
    return (e2e * weight).sum(), weight.sum()


def _compute_token_loss(
    *,
    loss_type: str,
    kept_hidden: torch.Tensor,
    kept_targets: torch.Tensor,
    kept_label_indices: torch.Tensor,
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    lm_head_weight: Optional[torch.Tensor],
    target_final_hidden: Optional[torch.Tensor],
    kl_direction: str,
    loss_temperature: float,
    loss_teacher_temperature: float,
    loss_backend: str,
    loss_chunk_size: int,
    compute_sampling_tv: bool = True,
):
    """Per-token draft loss + (argmax-correct, hard-CE, TV) metrics on supervised rows.

    ``loss_type="ce"`` keeps the legacy ``logits_fn`` cross-entropy path bit-for-bit
    when ``lm_head_weight`` is not supplied (so existing callers / tests are
    unchanged). Otherwise the unified ``compute_token_loss`` is used; for
    ``kl`` / ``tv`` the teacher next-token distribution at predicted position ``p``
    is read from ``target_final_hidden[p - 1]`` (the base final hidden that the
    shared ``lm_head`` turns into the teacher logits).

    Returns ``(loss_per_token, pred_correct, ce_per_token, tv_per_token)``. The last
    entry is the (detached) per-token total-variation distance ``d_TV(p, q)`` between
    the base (teacher ``p``) and draft (student ``q``) next-token distributions -- the
    quantity that gives the rejection-sampling per-step acceptance rate
    ``alpha = 1 - d_TV`` (Bebop, arXiv:2606.12370). It is emitted for every loss type
    (``ce`` / ``kl`` / ``tv`` / ``e2e_tv``) reusing the loss's own vocab sweep, and is
    ``None`` only on the legacy ``logits_fn`` CE path (no shared ``lm_head``), when no
    teacher (``target_final_hidden``) is available, or when ``compute_sampling_tv`` is
    ``False``.

    ``compute_sampling_tv`` gates the rejection-sampling TV metric. For ``ce`` (and the
    ``vgrpo`` CE) the teacher distribution is otherwise unused, so the TV metric costs a
    full extra teacher ``lm_head`` projection over the vocab. The behavior-log-prob
    recompute (``return_old_logprob``) only needs ``ce_per_token`` and discards the TV, so
    it passes ``False`` to skip that projection; training keeps it ``True`` so the
    ``sampling_*`` metrics stay aligned across loss types every step.
    """
    from ..draft_loss import compute_token_loss_with_metrics

    # Legacy CE path: reuse one (M, V) projection for loss + metrics.
    if loss_type == "ce" and lm_head_weight is None:
        kept_logits = logits_fn(kept_hidden)
        loss_per_token = F.cross_entropy(kept_logits, kept_targets, reduction="none")
        with torch.no_grad():
            pred_correct = kept_logits.argmax(dim=-1) == kept_targets
            ce_per_token = loss_per_token.detach()
        return loss_per_token, pred_correct, ce_per_token, None

    if lm_head_weight is None:
        raise ValueError(f"DFlash loss_type={loss_type!r} requires lm_head_weight to be provided.")

    # Teacher next-token distribution (base final hidden at position p-1). Needed by
    # kl / tv / e2e_tv for the loss, and by the rejection-sampling TV metric for EVERY
    # loss type (incl. ce), so build it whenever the base final hidden is available.
    teacher_hidden = None
    if target_final_hidden is not None:
        teacher_idx = (kept_label_indices - 1).clamp(min=0)
        teacher_hidden = target_final_hidden.index_select(0, teacher_idx).detach()
    if loss_type in ("kl", "tv", "e2e_tv", "gac", "e2e_gac") and teacher_hidden is None:
        raise ValueError(f"DFlash loss_type={loss_type!r} requires target_final_hidden (base final hidden states).")

    # e2e_tv / e2e_gac supervise a per-step distance; the multi-step block composition
    # (Eq. 13) is applied by the caller. Here we just produce the per-position distance:
    # ``tv`` -> d_TV, ``gac`` -> 1 - A_tau (both feed the acceptance chain as ``1 - alpha``).
    if loss_type == "e2e_tv":
        per_token_loss_type = "tv"
    elif loss_type == "e2e_gac":
        per_token_loss_type = "gac"
    else:
        per_token_loss_type = loss_type
    # Fused loss + (argmax-correct, hard-CE, TV) metrics: for the triton backend the
    # metrics ride along the loss kernel's vocab sweep instead of a second lm_head
    # projection (the old separate ``student_argmax_and_ce`` pass). ``compute_tv`` emits
    # the per-token TV distance d_TV(p, q) reusing that sweep -- for tv / e2e_tv it *is*
    # the loss, for kl it reuses the teacher probs, for ce it adds only a teacher load.
    loss_per_token, pred_correct, ce_per_token, tv_per_token = compute_token_loss_with_metrics(
        per_token_loss_type,
        kept_hidden,
        lm_head_weight,
        target_ids=kept_targets,
        teacher_hidden=teacher_hidden,
        teacher_weight=lm_head_weight,
        temperature=loss_temperature,
        teacher_temperature=loss_teacher_temperature,
        kl_direction=kl_direction,
        chunk_size=loss_chunk_size,
        backend=loss_backend,
        compute_tv=compute_sampling_tv,
    )
    return loss_per_token, pred_correct, ce_per_token, tv_per_token


def _compute_metrics(
    *,
    keep_idx,
    pred_correct,
    loss_per_token,
    ce_per_token,
    tv_per_token,
    n_own,
    keep,
    block_size,
    sp_group,
    partition_mode,
    has_sampling,
):
    """Prediction metrics over the supervised (kept) rows, SP-reduced once.

    ``keep_idx`` indexes the flattened ``(n_own, block_size)`` grid; per-block
    position is ``keep_idx % block_size``. We scatter the kept correctness / loss /
    hard-CE into per-position vectors and rebuild a dense correctness grid for the
    acceptance length, then sum-reduce everything in a single all-reduce + host
    transfer. ``loss_per_token`` is the actual training objective (CE / KL / TV);
    ``ce_per_token`` is the hard-label cross-entropy logged as ``dflash/ce`` so the
    different loss types stay comparable.

    When ``has_sampling`` (a teacher distribution is available, i.e. any loss type with
    the shared ``lm_head`` + base final hidden), ``tv_per_token`` carries the per-token
    TV distance computed alongside the loss. The rejection-sampling per-step acceptance
    rate is ``alpha = 1 - d_TV(p, q)`` (Bebop, arXiv:2606.12370),
    so we log its argmax-free analogues alongside the greedy metrics: ``sampling_*``
    replaces the hard ``argmax == target`` indicator with the expected acceptance
    ``alpha``. The estimated acceptance length uses the same cumulative-product chain
    as the greedy one, giving ``E[L] = 1 + sum_j prod_{i<=j} alpha_i``. All of this is
    no-grad and rides the single existing all-reduce (``has_sampling`` depends only on
    the run config -- shared lm_head + teacher availability -- hence identical across SP
    ranks, so the packed vector stays aligned).
    """
    device = keep.device
    with torch.no_grad():
        pos = keep_idx % block_size
        correct_f = pred_correct.float()
        pos_correct = torch.zeros(block_size, device=device).scatter_add_(0, pos, correct_f)
        pos_loss = torch.zeros(block_size, device=device).scatter_add_(0, pos, loss_per_token.float())
        pos_ce = torch.zeros(block_size, device=device).scatter_add_(0, pos, ce_per_token.float())
        pos_eval = torch.zeros(block_size, device=device).scatter_add_(0, pos, torch.ones_like(correct_f))

        # Acceptance length: 1 (base token) + leading run of correct draft tokens.
        dense_correct = torch.zeros(n_own * block_size, device=device).index_copy_(0, keep_idx, correct_f)
        dense_correct = dense_correct.view(n_own, block_size)
        accepted = torch.cumprod(dense_correct[:, 1:], dim=-1).sum(dim=-1)
        block_valid = keep.float()
        acc = torch.stack([((1.0 + accepted) * block_valid).sum(), block_valid.sum()])

        parts = [pos_correct, pos_loss, pos_ce, pos_eval, acc]
        if has_sampling:
            # Rejection-sampling per-step acceptance alpha = 1 - d_TV(p, q), reusing
            # the TV distances the tv / e2e_tv loss already produced (no extra sweep).
            if tv_per_token is None or tv_per_token.numel() != correct_f.numel():
                alpha = torch.zeros_like(correct_f)
            else:
                alpha = (1.0 - tv_per_token.float()).clamp_(0.0, 1.0)
            pos_alpha = torch.zeros(block_size, device=device).scatter_add_(0, pos, alpha)
            dense_alpha = torch.zeros(n_own * block_size, device=device).index_copy_(0, keep_idx, alpha)
            dense_alpha = dense_alpha.view(n_own, block_size)
            s_accepted = torch.cumprod(dense_alpha[:, 1:], dim=-1).sum(dim=-1)
            s_acc = ((1.0 + s_accepted) * block_valid).sum().reshape(1)
            parts.extend([pos_alpha, s_acc])

        stats = torch.cat(parts)
        if partition_mode and sp_group is not None:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=sp_group)
        stats = stats.tolist()

    pc = stats[:block_size]
    pl = stats[block_size : 2 * block_size]
    pce = stats[2 * block_size : 3 * block_size]
    pe = stats[3 * block_size : 4 * block_size]
    acc_num, acc_den = stats[4 * block_size], stats[4 * block_size + 1]
    total_eval = sum(pe) or 1.0
    metrics = {
        "dflash/accuracy": sum(pc) / total_eval,
        "dflash/loss": sum(pl) / total_eval,
        "dflash/ce": sum(pce) / total_eval,
        "dflash/acceptance_length": acc_num / (acc_den or 1.0),
    }
    # Draft position k (1..block_size-1) predicts next_{k+1}.
    for k in range(1, block_size):
        dk = pe[k] or 1.0
        metrics[f"dflash/acc_next_{k + 1}"] = pc[k] / dk
        metrics[f"dflash/loss_next_{k + 1}"] = pl[k] / dk

    if has_sampling:
        base = 4 * block_size + 2
        pa = stats[base : base + block_size]
        s_acc_num = stats[base + block_size]
        metrics["dflash/sampling_accuracy"] = sum(pa) / total_eval
        metrics["dflash/sampling_est_acceptance_length"] = s_acc_num / (acc_den or 1.0)
        for k in range(1, block_size):
            dk = pe[k] or 1.0
            metrics[f"dflash/sampling_acc_next_{k + 1}"] = pa[k] / dk
    return metrics
