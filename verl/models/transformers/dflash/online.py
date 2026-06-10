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


def build_rmpad_loss_mask(response_mask: torch.Tensor, cu_seqlens: torch.Tensor, total_nnz: int) -> torch.Tensor:
    """Convert a padded ``(B, resp_len)`` response mask into a packed ``(total_nnz,)`` mask.

    Each sample contributes ``prompt_len`` zeros followed by ``response_len`` ones,
    matching the packed (remove-padding) ``input_ids`` layout. Falls back to an
    all-response mask if the lengths disagree (defensive).
    """
    device = cu_seqlens.device
    total_lens = cu_seqlens.diff()
    response_lens = response_mask.sum(dim=-1).to(total_lens.dtype)
    prompt_lens = (total_lens - response_lens).clamp(min=0)
    bsz = total_lens.size(0)
    values = torch.tensor([0.0, 1.0], device=device).repeat(bsz)
    counts = torch.stack([prompt_lens, response_lens], dim=1).flatten()
    loss_mask_flat = torch.repeat_interleave(values, counts)
    if loss_mask_flat.numel() != total_nnz:
        return torch.ones(total_nnz, dtype=torch.float32, device=device)
    return loss_mask_flat.float()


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
    """
    bsz = cu_seqlens.numel() - 1
    valid_lists = []
    counts = []
    for i in range(bsz):
        s = int(cu_seqlens[i].item())
        e = int(cu_seqlens[i + 1].item())
        lm = loss_mask[s:e] > 0.5
        cand = torch.nonzero(lm, as_tuple=False).squeeze(-1) + s  # absolute indices
        # Need at least one in-sample future token to predict (a + 1 < e).
        cand = cand[cand < e - 1]
        valid_lists.append(cand)
        counts.append(cand.numel())

    max_count = max(counts) if counts else 0
    max_n = min(num_anchors, max_count)
    if max_n <= 0:
        return None

    anchor_abs = torch.zeros((bsz, max_n), dtype=torch.long, device=device)
    keep = torch.zeros((bsz, max_n), dtype=torch.bool, device=device)
    for i, cand in enumerate(valid_lists):
        c = counts[i]
        if c == 0:
            continue
        k = min(c, max_n)
        perm = torch.randperm(c, generator=generator, device=device)[:k]
        sel = cand[perm].sort().values
        anchor_abs[i, :k] = sel
        keep[i, :k] = True

    sample_start = cu_seqlens[:-1].view(bsz, 1).expand(bsz, max_n).contiguous()
    sample_end = cu_seqlens[1:].view(bsz, 1).expand(bsz, max_n).contiguous()

    return (
        anchor_abs.reshape(-1),
        sample_start.reshape(-1),
        sample_end.reshape(-1),
        keep.reshape(-1),
    )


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


def create_dflash_block_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device):
    """FlexAttention BlockMask variant of :func:`create_dflash_sdpa_mask_packed`."""
    n = anchor_abs.shape[0]
    q_len = n * block_size
    kv_len = total_nnz + q_len

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        safe = q_block_id.clamp(max=n - 1)
        anchor_pos = anchor_abs[safe]
        start_pos = sample_start[safe]

        is_context = kv_idx < total_nnz
        mask_context = is_context & (kv_idx >= start_pos) & (kv_idx < anchor_pos)

        is_draft = kv_idx >= total_nnz
        kv_block_id = (kv_idx - total_nnz) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)

        is_valid = keep[safe]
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
    noise_ids[:, 0] = torch.where(keep, anchor_tok, torch.full_like(anchor_tok, mask_token_id))
    return embed_fn(noise_ids.view(1, n * block_size))


def _reduce_pair(num: torch.Tensor, den: torch.Tensor, sp_group, partition_mode: bool):
    """Sum-reduce a (numerator, denominator) metric pair across the SP group.

    Only reduces in partition mode (blocks are disjoint across SP ranks). In
    replicate / non-SP mode the local values already cover the full anchor set.
    """
    if partition_mode and sp_group is not None:
        stacked = torch.stack([num, den])
        dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=sp_group)
        num, den = stacked[0], stacked[1]
    return num, den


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
    sp_group: Optional[dist.ProcessGroup] = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    anchor_seed: Optional[int] = None,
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
        sp_group / sp_size / sp_rank: Ulysses sequence-parallel context. ``sp_size``
            ``> 1`` enables anchor partitioning across the SP group.
        anchor_seed: optional explicit RNG seed for anchor sampling. When given,
            every rank must pass the same value and the SP seed broadcast is
            skipped (used for reproducibility / tests). When ``None`` under SP, a
            seed is broadcast from the SP group's rank 0 so anchors stay synced.

    Returns:
        ``(loss, metrics)``. ``loss`` is a scalar tensor; ``metrics`` is a dict of
        python floats. Returns ``(None, {})`` if no valid anchor could be sampled.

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
        return None, {}
    anchor_abs_all, sample_start_all, sample_end_all, keep_all = sampled
    n_total = anchor_abs_all.shape[0]

    own_idx, partition_mode = _partition_blocks(n_total, sp_size, sp_rank)
    own_idx = own_idx.to(device)
    anchor_abs = anchor_abs_all[own_idx]
    sample_start = sample_start_all[own_idx]
    sample_end = sample_end_all[own_idx]
    keep = keep_all[own_idx]
    n_own = anchor_abs.shape[0]

    # --- draft inputs (packed) ---
    noise_embedding = _create_noise_embed(embed_fn, mask_token_id, input_ids, anchor_abs, keep, block_size)

    context_position_ids = _packed_position_ids(cu_seqlens, total_nnz, device)
    rel_anchor = anchor_abs - sample_start
    offsets = torch.arange(block_size, device=device).view(1, -1)
    draft_position_ids = (rel_anchor.view(-1, 1) + offsets).view(1, -1)
    full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

    if attention_backend == "flex_attention" and _FLEX_AVAILABLE:
        attn_mask = create_dflash_block_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device)
    else:
        attn_mask = create_dflash_sdpa_mask_packed(anchor_abs, sample_start, keep, total_nnz, block_size, device)

    last_hidden = draft_transformer(
        position_ids=full_position_ids,
        noise_embedding=noise_embedding,
        target_hidden=target_hidden.unsqueeze(0),
        attention_mask=attn_mask,
    )
    logits = logits_fn(last_hidden)  # (1, N_own*block_size, V)

    # --- labels: block position k predicts input_ids[anchor + k] ---
    label_offsets = torch.arange(block_size, device=device).view(1, -1)
    label_indices = anchor_abs.view(-1, 1) + label_offsets  # (N_own, block_size) absolute
    valid_label = label_indices < sample_end.view(-1, 1)
    safe_label_indices = label_indices.clamp(max=total_nnz - 1)
    target_ids = input_ids[safe_label_indices]  # (N_own, block_size)

    # --- eval mask (binary): valid block * in-bounds * exclude anchor (k=0) * response token ---
    pos_in_block = torch.arange(block_size, device=device).view(1, -1)
    eval_mask = keep.view(-1, 1).float()
    eval_mask = eval_mask * valid_label.float()
    eval_mask = eval_mask * (pos_in_block > 0).float()
    eval_mask = eval_mask * loss_mask[safe_label_indices]  # (N_own, block_size)

    weight_mask = eval_mask.clone()
    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        k = torch.arange(block_size, device=device).view(1, -1)
        decay = torch.exp(-(k - 1).clamp(min=0).float() / loss_decay_gamma)
        weight_mask = weight_mask * decay

    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = target_ids.reshape(-1)
    flat_weights = weight_mask.reshape(-1)

    loss_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    numerator = (loss_per_token * flat_weights).sum()
    weight_sum = flat_weights.sum()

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
        flat_logits=flat_logits,
        target_ids=target_ids,
        eval_mask=eval_mask,
        valid_label=valid_label,
        keep=keep,
        loss_per_token=loss_per_token,
        block_size=block_size,
        sp_group=sp_group,
        partition_mode=partition_mode,
    )
    return loss, metrics


def _compute_metrics(
    *,
    flat_logits,
    target_ids,
    eval_mask,
    valid_label,
    keep,
    loss_per_token,
    block_size,
    sp_group,
    partition_mode,
):
    """Compute decay-free prediction metrics, SP-reduced to global values.

    All metrics are formed from (numerator, denominator) pairs that are sum-reduced
    across the SP group in partition mode, so the reported value reflects the full
    anchor set and is identical on every SP rank.
    """
    n_own = target_ids.shape[0]
    metrics: dict[str, float] = {}
    with torch.no_grad():
        pred_ids = torch.argmax(flat_logits, dim=-1).view(n_own, block_size)
        loss_per_token_2d = loss_per_token.view(n_own, block_size)
        correct = (pred_ids == target_ids) & (eval_mask > 0.5)

        overall = torch.stack(
            [correct.sum().float(), (loss_per_token_2d * eval_mask).sum(), eval_mask.sum()]
        )
        if partition_mode and sp_group is not None:
            dist.all_reduce(overall, op=dist.ReduceOp.SUM, group=sp_group)
        denom = overall[2].clamp(min=1.0)
        metrics["dflash/accuracy"] = (overall[0] / denom).item()
        metrics["dflash/loss"] = (overall[1] / denom).item()

        # Per next_N metrics. Draft position k (1..block_size-1) -> next_{k+1}.
        for k in range(1, block_size):
            mk = eval_mask[:, k]
            num_k = ((pred_ids[:, k] == target_ids[:, k]) & (mk > 0.5)).sum().float()
            den_k = mk.sum()
            loss_num_k = (loss_per_token_2d[:, k] * mk).sum()
            stacked = torch.stack([num_k, loss_num_k, den_k])
            if partition_mode and sp_group is not None:
                dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=sp_group)
            dk = stacked[2].clamp(min=1.0)
            metrics[f"dflash/acc_next_{k + 1}"] = (stacked[0] / dk).item()
            metrics[f"dflash/loss_next_{k + 1}"] = (stacked[1] / dk).item()

        # Acceptance length: 1 (base token) + consecutive matched draft tokens.
        match = ((pred_ids == target_ids) & valid_label)[:, 1:].float()  # (N_own, block_size-1)
        accepted = match.cumprod(dim=-1).sum(dim=-1)  # (N_own,)
        block_valid = keep.float()
        acc_num = ((1.0 + accepted) * block_valid).sum()
        acc_den = block_valid.sum()
        acc_num, acc_den = _reduce_pair(acc_num, acc_den, sp_group, partition_mode)
        metrics["dflash/acceptance_length"] = (acc_num / acc_den.clamp(min=1.0)).item()

    return metrics
