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

Sequence parallelism has two interchangeable implementations, selected by
``sp_mode``:

* ``"cfp"`` (default, *communication-free parallelism*): the sampled anchor set
  is synchronized across the SP group (shared RNG seed) and the blocks are split
  disjointly across SP ranks. Each rank runs the draft only on its own blocks but
  against the full (all-gathered) context, so no collective runs inside the draft
  forward/backward -- at the cost of re-projecting the whole context K/V on every
  rank.
* ``"usp"`` (*Ulysses sequence parallelism*): the context stays sequence-sharded
  exactly as the base model produced it and the blocks are sharded the same way,
  so every per-token op runs on ``1 / sp_size`` of the tokens; two all-to-alls
  inside the draft attention switch the shard dimension between sequence and
  attention head so the local attention still sees the full sequence. See
  ``verl/models/transformers/dflash/usp.py``.

Both modes leave each rank owning a disjoint contiguous slice of the draft
blocks, so the loss / label / metric path is shared. The loss is normalized so
that, after FSDP mean-reduction over the ``dp_shard x sp`` mesh, the resulting
draft gradient is identical to a single-rank full-batch computation. See
:func:`dflash_train_forward` for the exact normalization.

This is a training-time utility (not exported into checkpoints). It is written
generically (the draft body, the noise embedding, and the logit projection are
all injected as arguments) so the block construction / loss can be reused for
other speculative-decoding heads in the future.
"""

import math
from contextlib import nullcontext
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from verl.utils.spec_accept import SPEC_TOKEN_ACCEPTED, SPEC_TOKEN_REJECTED

from .sp_patterns import (
    MERGING_SP_MODES,
    RING_MODES,
    SPLIT_KV_MODES,
    balance_strategy_of,
    block_mask_tiles,
    block_order_of,
    build_draft_sp_context,
    rebalance_split_kv_context,
    zigzag_block_order,
)
from .usp import DFlashUlyssesContext, usp_block_partition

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


def dflash_needs_advantages(cfg) -> bool:
    """Whether the configured draft loss consumes the rollout advantage.

    True for ``loss_type="vgrpo"`` (the advantage enters the loss value) and for the
    advantage-shaped supervision knobs ``adv_weight_beta`` / ``adv_anchor_lambda``
    (the advantage reshapes the per-row weight / the anchor allocation instead).
    The engines use this to decide whether to pack per-token advantages for the
    draft branch, which is otherwise wasted work.
    """
    if cfg is None:
        return False
    return (
        getattr(cfg, "loss_type", "ce") == "vgrpo"
        or getattr(cfg, "adv_weight_beta", None) is not None
        or getattr(cfg, "adv_anchor_lambda", None) is not None
    )


def dflash_needs_entropy(cfg) -> bool:
    """Whether the configured draft loss consumes the base policy's per-token entropy.

    Direct entropy sampling and entropy-deficit sampling both reuse the entropy produced
    by the old-log-prob pass. The engines use this predicate to keep ``entropys`` on the
    batch after logging ``actor/entropy`` and pack it for the draft branch.
    """
    if cfg is None:
        return False
    return (
        getattr(cfg, "entropy_anchor_alpha", None) is not None or getattr(cfg, "entropy_deficit_bins", None) is not None
    )


def dflash_needs_spec_accept(cfg) -> bool:
    """Whether the allocator consumes the rollout's per-token acceptance record.

    True when ``spec_reject_kappa`` is set: anchors are then drawn toward the states the
    drafter drafted from at serving time, weighted by how soon that draft was rejected
    (see :func:`_spec_reject_position_weight`). The engines use this to decide whether to
    pack ``spec_accept_codes`` for the draft branch.
    """
    if cfg is None:
        return False
    return getattr(cfg, "spec_reject_kappa", None) is not None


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


def _packed_segment_sum(values: torch.Tensor, cu_seqlens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample sums over the packed axis, with a summation order that does not vary.

    ``scatter_add_`` on CUDA is an atomicAdd, so the order it accumulates a sample's rows in
    -- and therefore the last bits of the result -- changes from call to call. That is
    normally beneath notice, but every allocator here feeds its per-sample reduction into an
    anchor *sampling key*, and the anchor set has to come out bit-identical on every SP rank:
    the block list is compacted independently per rank (see the note above the compaction in
    :func:`dflash_train_forward`), and under ``sp_mode="split_kv"`` it also prices the context
    re-deal in :func:`~verl.models.transformers.dflash.sp_patterns.rebalance_split_kv_context`,
    whose ``all_to_all_v`` sizes are derived locally with no agreement round. One rank
    disagreeing about one block deadlocks the group, so these reductions cannot be atomic.

    A prefix sum over the packed axis has a fixed order, and differencing it at the sample
    boundaries recovers the per-sample sums. It accumulates in float64 so the longer
    dependency chain does not cost accuracy against the atomics it replaces.
    """
    zero = torch.zeros((), dtype=torch.float64, device=values.device)
    masked = torch.where(mask, values.double(), zero)
    prefix = torch.cat([masked.new_zeros(1), masked.cumsum(0)])
    return (prefix[cu_seqlens[1:]] - prefix[cu_seqlens[:-1]]).to(torch.float32)


def _budget_normalizer(weight: torch.Tensor, *, global_norm: bool) -> torch.Tensor:
    r"""Mean weight that :func:`_advantage_anchor_budget` normalizes against.

    The micro-batch mean is the natural choice and is what the flat and
    length-proportional allocations use, but it makes the allocation relative to a
    micro-batch's own peers. Here a micro-batch *is* one GRPO group -- ``rollout.n`` and
    ``ppo_micro_batch_size_per_gpu`` are both 8, and neither shuffling nor dynamic
    batching reorders them -- which has two consequences. Any factor constant within a
    group divides straight back out, so a group-level signal allocates nothing. And
    length-proportional equalizes the per-token rate only *within* a prompt, since every
    group is independently rescaled to ``num_anchors`` on average and a group of short
    responses still draws a higher rate than a group of long ones.

    ``global_norm`` all-reduces the weight sum and count over the whole world instead, so
    the normalizer spans every prompt in flight and both of those go away. SP ranks hold
    identical weights and so contribute the same values ``sp_size`` times to numerator and
    denominator alike, which cancels -- no SP-aware subgroup is needed, and every rank
    still derives the same normalizer, which is what keeps the anchor sets synchronized.

    Assumes every rank reaches this collective equally often, which the fixed
    ``ppo_micro_batch_size_per_gpu`` split gives and which the surrounding anchor path
    already relies on for its SP seed broadcast.
    """
    if not global_norm or not dist.is_available() or not dist.is_initialized():
        return weight.mean()
    count = torch.tensor(float(weight.numel()), device=weight.device, dtype=weight.dtype)
    stats = torch.stack([weight.sum(), count])
    dist.all_reduce(stats)
    return stats[0] / stats[1].clamp(min=1.0)


def _advantage_anchor_budget(
    *,
    cu_seqlens: torch.Tensor,
    loss_mask: torch.Tensor,
    advantages: torch.Tensor,
    num_anchors: int,
    lam: float,
    min_anchors: int,
    device,
    length_proportional: bool = False,
    dispersion_kappa: Optional[float] = None,
    global_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Per-sample anchor budget tilted by the trajectory's rollout advantage.

    The group-relative advantage is constant along a trajectory, so how much a
    trajectory contributes to the drafter is decided entirely by how many anchor
    blocks it is given. Allocate ``a_t \propto 1 + lam * relu(A_t)`` while holding
    the total budget at ``bsz * num_anchors``: better-than-average trajectories are
    supervised at more positions and everything else at proportionally fewer.

    Unlike reweighting, reallocation is free in gradient variance -- at a fixed row
    budget the variance ratio is ``sum_t p_t a_t u_t^2 / (sum_t p_t a_t u_t)^2``,
    which is identically 1 for any allocation when the per-row weight ``u_t`` is
    constant. ``min_anchors`` floors every trajectory so below-average ones keep
    contributing real supervised rows instead of being silenced.

    ``length_proportional`` scales the allocation by the trajectory's supervised
    length as well, ``a_t \propto L_t * (1 + lam * relu(A_t))``. The flat base
    budget hands a 500-token trajectory and a 5000-token one the same anchor count,
    so the short one is sampled at ten times the per-token rate; the drafter is then
    fitted to a position distribution that serving-time acceptance -- which is
    token-weighted, so a long generation dominates it -- does not have. Scaling by
    ``L_t`` makes the base per-token rate uniform and leaves the advantage tilt to
    act on top of it. ``lam = 0`` gives that rate equalization on its own. Note the
    floor is in anchors, not in rate, so it re-introduces the very bias this removes
    on trajectories short enough to hit it; keep ``min_anchors`` well below
    ``num_anchors * min_t L_t / mean_t L_t`` unless the floor is what you want.

    ``dispersion_kappa`` scales the allocation by the *group's* reward spread,
    ``a_t \propto (1 + kappa * sd(A_group)) * L_t * (1 + lam * relu(A_t))``. It is a
    different statistic of the same reward signal than ``lam``: ``lam`` picks winners
    *within* a group, while this moves budget *between* prompts. The motivation is that a
    group with no spread is one the policy has already settled -- its responses are
    templated and the drafter drafts them near ceiling, so anchors spent there buy little
    -- whereas a group still in dispute is where acceptance is actually being lost. Note
    that GRPO standardizes advantages within the group, so ``sd(A_group)`` is 1 for any
    contested group and 0 for a degenerate one: this is effectively a binary boost of
    unsettled prompts, and ``kappa`` is how much extra rate they draw. Because the factor
    is constant across a group it needs ``global_norm``, or the normalizer cancels it (see
    :func:`_budget_normalizer`).

    Returns ``((bsz,) long budget, scalar group dispersion)``. Every SP rank derives both
    from the same packed advantages / loss mask -- and, under ``global_norm``, from the
    same all-reduced normalizer -- so the anchor set stays synchronized.
    """
    bsz = cu_seqlens.numel() - 1
    lens = cu_seqlens.diff()
    sample_id = torch.repeat_interleave(torch.arange(bsz, device=device), lens)  # (total_nnz,)
    resp = loss_mask > 0.5
    adv_sum = _packed_segment_sum(advantages.float(), cu_seqlens, resp)
    resp_count = torch.bincount(sample_id[resp], minlength=bsz).clamp(min=1).float()
    adv_per_sample = adv_sum / resp_count  # (bsz,) == A_t, up to packing noise

    # Unbiased sd, to match the ddof=1 GRPO uses when it standardizes the group.
    dispersion = (
        adv_per_sample.std(unbiased=True) if bsz > 1 else torch.zeros((), device=device, dtype=adv_per_sample.dtype)
    )

    weight = 1.0 + lam * adv_per_sample.clamp(min=0.0)  # (bsz,)
    if length_proportional:
        weight = weight * resp_count
    if dispersion_kappa is not None:
        weight = weight * (1.0 + dispersion_kappa * dispersion)
    norm = _budget_normalizer(weight, global_norm=global_norm)
    budget = num_anchors * weight / norm.clamp(min=1e-6)  # total preserved
    return budget.round().long().clamp(min=min_anchors), dispersion


def _advantage_row_weight(
    *,
    advantages: torch.Tensor,
    kept_label_indices: torch.Tensor,
    beta: float,
    floor: float,
    mode: str,
) -> torch.Tensor:
    """Bounded exponential advantage tilt on the per-row supervision weight.

    ``u_t = clamp(exp(A_t / beta), floor, 1 / floor)``, multiplied onto the position
    decay. The complement of :func:`_advantage_anchor_budget`: reweighting works
    identically on short and long trajectories, so it reaches the ones already
    saturated at ``a_t = V_t`` where reallocation has no headroom left, at the cost
    of some gradient variance (``1 / ESS``).

    Two properties make this safe where the vgrpo surrogate was not. ``u_t`` is a
    clamped function of a bounded advantage, so the worst-case row scale is
    ``1 / floor`` by construction -- there is no importance ratio that can blow up.
    And because the loss reduces as a *weighted mean*, the weight appears in both
    the numerator and the denominator: any global rescale of ``u_t`` cancels, so
    the drafter's effective learning rate is unchanged no matter how the batch's
    advantages are distributed. That self-normalization is exactly what the vgrpo
    path lacked, where the advantage multiplied the loss value but not the
    denominator and silently scaled the effective learning rate with ``mean|A|``.

    ``mode="negative-only"`` restricts the tilt to ``A_t < 0`` (weights in
    ``[floor, 1]``), which is how it is meant to be combined with the allocation
    lever: allocation promotes the winners for free, weighting demotes the losers
    gently, and neither trajectory is counted twice.

    Scope note: that same self-normalization makes the tilt *stratified* rather than
    global. The engine averages each micro-batch's already-normalized loss over the
    accumulation steps, so a rescale shared by every row of one micro-batch cancels
    and the realized emphasis is relative to a trajectory's micro-batch peers, not to
    the whole batch. With a mixed micro-batch that recovers most of the intended
    tilt; a micro-batch whose trajectories all share one advantage contributes no
    tilt at all, which the logged ``dflash/adv/ess_ratio`` makes visible (it sits at
    exactly 1.0 in that case).
    """
    adv = advantages.index_select(0, kept_label_indices).detach()
    if mode == "negative-only":
        adv = adv.clamp(max=0.0)
    return torch.exp(adv / beta).clamp_(floor, 1.0 / floor)


def _advantage_weight_metrics(row_weight: torch.Tensor) -> dict:
    """Diagnostics for the A1 row weight, over this rank's supervised rows.

    ``ess_ratio`` is the effective sample size ``(sum u)^2 / (n * sum u^2)``, i.e. the
    fraction of the batch the weighted estimator is effectively using. It is the
    variance cost of the tilt in one number: 1.0 means free, and the vgrpo
    ``max(A, 0)`` weighting sat near 0.15.
    """
    with torch.no_grad():
        n = row_weight.numel()
        s1 = row_weight.sum()
        s2 = (row_weight * row_weight).sum()
        mean_w, ess = torch.stack([s1 / max(n, 1), s1 * s1 / (max(n, 1) * s2.clamp(min=1e-12))]).tolist()
    return {"dflash/adv/row_weight_mean": mean_w, "dflash/adv/ess_ratio": ess}


def _entropy_quantile_bins(entropy: torch.Tensor, valid: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Assign every packed position to an entropy quantile bin over the valid set.

    Edges are the empirical quantiles of ``entropy[valid]`` on this micro-batch, so SP
    ranks that share the packed tensors derive identical bins without a collective.
    Positions outside ``valid`` land in bin 0 (unused by the sampler). Degenerate batches
    where every valid entropy is identical put everything in one bin, which recovers
    uniform sampling.
    """
    bins = torch.zeros(entropy.shape[0], dtype=torch.long, device=entropy.device)
    if not bool(valid.any()) or n_bins <= 1:
        return bins
    vals = entropy[valid].float()
    # ``n_bins + 1`` edges spanning [0, 1]; drop the endpoints and bucketize on the rest.
    qs = torch.linspace(0.0, 1.0, n_bins + 1, device=entropy.device, dtype=vals.dtype)[1:-1]
    edges = torch.quantile(vals, qs)
    # Guard against flat entropy: quantile can repeat, and bucketize needs strictly
    # ascending boundaries. Nudge duplicates just enough to keep a total order.
    if edges.numel() > 0:
        for i in range(1, edges.numel()):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-6
        bins[valid] = torch.bucketize(vals, edges)
    return bins


def _entropy_anchor_position_weight(
    *,
    entropy: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    valid: torch.Tensor,
    block_size: int,
    loss_decay_gamma: Optional[float],
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Build direct anchor weights from base confidence over each predicted block.

    An anchor at ``a`` supervises labels ``a + 1 .. a + block_size - 1``, so its
    score must use those future positions rather than entropy at ``a``. Entropies
    are averaged with the same decay used by the CE rows. ``exp(-H)`` is then mixed
    with uniform sampling after per-sample mean normalization:

    ``w_a = (1 - alpha) + alpha * exp(-H_a) / mean_t(exp(-H_t))``.

    The fixed per-sample anchor count is unchanged. A flat entropy field recovers
    uniform weights exactly, and ``alpha < 1`` preserves a nonzero exploration floor.
    """
    total_nnz = entropy.numel()
    device = entropy.device
    lens = cu_seqlens.diff()
    sample_id = torch.repeat_interleave(torch.arange(lens.numel(), device=device), lens)
    seg_end = torch.repeat_interleave(cu_seqlens[1:], lens)

    offsets = torch.arange(1, block_size, device=device)
    if offsets.numel() == 0:
        weight = torch.where(valid, torch.ones(total_nnz, device=device), torch.zeros(total_nnz, device=device))
        return weight, torch.zeros(total_nnz, device=device), {}

    label_indices = torch.arange(total_nnz, device=device).view(-1, 1) + offsets
    in_sample = label_indices < seg_end.view(-1, 1)
    safe_indices = label_indices.clamp(max=max(total_nnz - 1, 0))
    supervised = in_sample & (loss_mask[safe_indices] > 0.5)

    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        decay = torch.exp(-(offsets - 1).float() / loss_decay_gamma)
    else:
        decay = torch.ones_like(offsets, dtype=torch.float32)
    row_weight = supervised.float() * decay.view(1, -1)
    denom = row_weight.sum(dim=1).clamp(min=1e-6)
    block_entropy = (entropy.float()[safe_indices] * row_weight).sum(dim=1) / denom
    confidence = torch.exp(-block_entropy.clamp(min=0.0))

    confidence_sum = _packed_segment_sum(confidence, cu_seqlens, valid)
    candidate_count = torch.bincount(sample_id[valid], minlength=lens.numel()).to(torch.float32)
    mean_confidence = confidence_sum / candidate_count.clamp(min=1.0)
    normalized_confidence = confidence / mean_confidence[sample_id].clamp(min=1e-6)
    weight = (1.0 - float(alpha)) + float(alpha) * normalized_confidence
    weight = torch.where(valid, weight, torch.zeros_like(weight))

    with torch.no_grad():
        valid_entropy = block_entropy[valid]
        valid_weight = weight[valid]
        metrics = {
            "dflash/entropy_anchor/candidate_entropy_mean": (
                float(valid_entropy.mean().item()) if valid_entropy.numel() else 0.0
            ),
            "dflash/entropy_anchor/weight_min": float(valid_weight.min().item()) if valid_weight.numel() else 0.0,
            "dflash/entropy_anchor/weight_max": float(valid_weight.max().item()) if valid_weight.numel() else 0.0,
        }
        if valid_entropy.numel():
            q25, q75 = torch.quantile(valid_entropy, torch.tensor([0.25, 0.75], device=device)).tolist()
            metrics["dflash/entropy_anchor/candidate_entropy_q25"] = q25
            metrics["dflash/entropy_anchor/candidate_entropy_q75"] = q75
    return weight, block_entropy, metrics


def _entropy_deficit_position_weight(
    *,
    entropy: torch.Tensor,
    valid: torch.Tensor,
    ema_ce: torch.Tensor,
    floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position sampling weight = EMA drafter CE of the position's entropy bin.

    ``ema_ce`` is length ``n_bins`` and lives on the module across steps; it is what turns
    a feature observable everywhere (base entropy) into a deficit estimate learned only on
    the positions we actually train. The floor keeps a bin that has never been observed --
    or whose EMA has decayed to ~0 -- from being silenced entirely.
    """
    n_bins = int(ema_ce.numel())
    bins = _entropy_quantile_bins(entropy, valid, n_bins)
    weight = ema_ce[bins].clamp(min=floor).to(dtype=torch.float32)
    weight = torch.where(valid, weight, torch.zeros_like(weight))
    return weight, bins


def _update_entropy_deficit_ema(
    *,
    ema_ce: torch.Tensor,
    bins: torch.Tensor,
    anchor_abs: torch.Tensor,
    keep_idx: torch.Tensor,
    ce_per_token: torch.Tensor,
    block_size: int,
    ema: float,
    sp_group,
    partition_mode: bool,
) -> dict:
    """Fold this micro-batch's per-anchor mean CE into the running per-bin EMA.

    Each supervised row belongs to an owned anchor; we average CE over the offsets of that
    anchor and attribute the mean to the anchor position's entropy bin. Bin sums and counts
    are all-reduced over the world (and over the SP group under partition, where each rank
    only saw its own anchors) so every rank applies the identical EMA step -- the next
    sampling pass therefore stays synchronized under SP.
    """
    n_bins = int(ema_ce.numel())
    device = ema_ce.device
    bin_sum = torch.zeros(n_bins, device=device, dtype=torch.float32)
    bin_cnt = torch.zeros(n_bins, device=device, dtype=torch.float32)
    if keep_idx.numel() > 0 and ce_per_token.numel() > 0:
        # One mean-CE observation per owned supervised anchor, not per offset: the EMA is
        # a property of the anchor position (where we decided to sample), and averaging
        # offsets keeps a long block from counting as ``block_size`` independent draws.
        anchor_of_row = keep_idx // block_size  # into the owned-anchor list
        # Unique owned anchors that produced at least one supervised row.
        uniq, inv = torch.unique(anchor_of_row, return_inverse=True)
        ce_sum = torch.zeros(uniq.numel(), device=device, dtype=torch.float32)
        ce_cnt = torch.zeros(uniq.numel(), device=device, dtype=torch.float32)
        ce_sum.scatter_add_(0, inv, ce_per_token.detach().float())
        ce_cnt.scatter_add_(0, inv, torch.ones_like(ce_per_token, dtype=torch.float32))
        ce_mean = ce_sum / ce_cnt.clamp(min=1.0)
        abs_pos = anchor_abs[uniq]
        abs_bins = bins[abs_pos].clamp(0, n_bins - 1)
        bin_sum.scatter_add_(0, abs_bins, ce_mean)
        bin_cnt.scatter_add_(0, abs_bins, torch.ones_like(ce_mean))

    # Under SP partition each rank only owns a slice of anchors; sum within the SP group
    # first so a group's contribution is counted once before the world reduce. Without
    # partition every SP rank already holds the full set and would over-count, so skip.
    if partition_mode and sp_group is not None:
        dist.all_reduce(bin_sum, op=dist.ReduceOp.SUM, group=sp_group)
        dist.all_reduce(bin_cnt, op=dist.ReduceOp.SUM, group=sp_group)

    if dist.is_available() and dist.is_initialized():
        # World reduce: the EMA is a cross-prompt statistic, and every rank must apply the
        # same update so the next sampling pass stays byte-identical under SP.
        stats = torch.stack([bin_sum, bin_cnt], dim=0)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        bin_sum, bin_cnt = stats[0], stats[1]

    observed = bin_cnt > 0
    if bool(observed.any()):
        sample_mean = bin_sum / bin_cnt.clamp(min=1.0)
        ema_ce[observed] = ema * ema_ce[observed] + (1.0 - ema) * sample_mean[observed]

    with torch.no_grad():
        return {
            "dflash/deficit/ema_ce_mean": float(ema_ce.mean().item()),
            "dflash/deficit/ema_ce_min": float(ema_ce.min().item()),
            "dflash/deficit/ema_ce_max": float(ema_ce.max().item()),
            "dflash/deficit/bins_observed": float(observed.sum().item()),
        }


def _spec_reject_position_weight(
    *,
    spec_accept_codes: torch.Tensor,
    cu_seqlens: torch.Tensor,
    response: torch.Tensor,
    valid: torch.Tensor,
    kappa: float,
    tau: float,
    baseline: float,
) -> tuple[torch.Tensor, dict]:
    """Per-position sampling weight from what the drafter actually did at serving time.

    Every rollout decode round ends with a token the target model produced, so a response
    position whose code is not ``SPEC_TOKEN_ACCEPTED`` is exactly the state the *next* round
    drafted from -- the serving analogue of a training anchor. Those positions get weight
    ``1 + kappa * exp(-a / tau)``, where ``a`` is how many tokens that next round went on to
    have accepted; everything else gets ``baseline``. So budget concentrates on the states
    where the drafter, conditioned on its own output, failed soonest.

    ``response`` marks the response tokens (round boundaries are read over all of them),
    while ``valid`` is the narrower set the sampler may actually anchor on.

    This is the one allocation signal that is measured rather than inferred: advantage,
    length and base entropy are all proxies for where the drafter might be weak, while the
    codes record where it *was* weak, under serving conditioning.

    ``baseline`` below 1 narrows sampling toward serving anchors (at ``0`` in the limit,
    only they are drawn); at ``1`` every position stays eligible and the weights only tilt.

    Returns the ``(total_nnz,)`` weight and a metrics dict. Derived purely from tensors
    that are identical on every SP rank, so the anchor set stays synchronized.
    """
    device = spec_accept_codes.device
    total_nnz = spec_accept_codes.shape[0]

    # Round ends, over the response rather than the anchor-candidate set: prompt tokens
    # carry code 0 too and would otherwise all read as ends, while ``valid`` additionally
    # drops each sample's last token, which is a boundary the round before it needs.
    is_end = (spec_accept_codes != SPEC_TOKEN_ACCEPTED) & response
    if not bool((spec_accept_codes == SPEC_TOKEN_ACCEPTED).any()):
        # No accepted token anywhere means the record never arrived (the scatter falls
        # back to zeros on a shape mismatch) rather than a drafter that got everything
        # wrong. Reading it would mark every position a round end; fall back to uniform.
        weight = torch.where(valid, torch.ones(total_nnz, device=device), torch.zeros(total_nnz, device=device))
        return weight, {"dflash/spec_reject/missing": 1.0}

    weight = torch.full((total_nnz,), float(baseline), device=device, dtype=torch.float32)

    # Accepted length of the round that starts after each end. Ends are ascending in the
    # packed layout, so consecutive ends bound one round; the gap minus the end token
    # itself is what the next round had accepted.
    end_idx = torch.nonzero(is_end, as_tuple=False).flatten()
    if end_idx.numel() > 1:
        lens = cu_seqlens.diff()
        sample_id = torch.repeat_interleave(torch.arange(lens.numel(), device=device), lens)
        # The last end of a sample has no successor inside that sample; pairing it with
        # the next sample's first end would invent a round that spans two trajectories.
        same_sample = sample_id[end_idx[:-1]] == sample_id[end_idx[1:]]
        accepted = (end_idx[1:] - end_idx[:-1] - 1).to(torch.float32)
        boost = 1.0 + float(kappa) * torch.exp(-accepted / max(float(tau), 1e-6))
        weight[end_idx[:-1][same_sample]] = boost[same_sample]

    weight = torch.where(valid, weight, torch.zeros_like(weight))
    with torch.no_grad():
        n_resp = response.sum().clamp(min=1)
        metrics = {
            "dflash/spec_reject/end_frac": float((is_end.sum() / n_resp).item()),
            "dflash/spec_reject/reject_frac": float(
                (((spec_accept_codes == SPEC_TOKEN_REJECTED) & response).sum() / n_resp).item()
            ),
            "dflash/spec_reject/weight_mean": float(weight[valid].mean().item()) if bool(valid.any()) else 0.0,
            "dflash/spec_reject/weight_max": float(weight.max().item()),
            "dflash/spec_reject/missing": 0.0,
        }
    return weight, metrics


def _sample_anchor_blocks(
    cu_seqlens,
    loss_mask,
    block_size,
    num_anchors,
    device,
    generator=None,
    per_sample_budget=None,
    position_weight=None,
):
    """Sample anchor positions per sample, returned as flat block descriptors.

    Returns ``(anchor_abs, sample_start, sample_end, keep)`` each of shape
    ``(N_total,)`` where ``N_total = bsz * max_n``, or ``None`` if no sample has a
    valid anchor. ``anchor_abs`` are absolute indices into the packed buffer.

    Fully vectorized (no per-sample Python loop / host syncs). Sampling without
    replacement is realized as a per-sample random-key top-k: every valid
    candidate gets a uniform random key and the highest ``budget`` keys per sample
    are kept. This consumes the passed ``generator`` so that, under SP, every rank
    sharing a seed selects an identical anchor set.

    ``per_sample_budget`` optionally replaces the flat ``num_anchors`` cap with a
    ``(bsz,)`` per-sample budget (see :func:`_advantage_anchor_budget`); it is
    capped per sample at the number of valid candidates either way.

    ``position_weight`` optionally replaces the uniform key with an
    Efraimidis-Spirakis key ``u^(1/w)`` so candidates are drawn without replacement
    proportional to a per-position weight (see :func:`_entropy_deficit_position_weight`).
    Invalid positions still sort last. Weights must be identical on every SP rank.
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
    if per_sample_budget is None:
        budget = torch.full((bsz,), int(num_anchors), dtype=torch.long, device=device)
    else:
        budget = per_sample_budget.to(device=device, dtype=torch.long)
    budget = torch.minimum(budget, counts)  # (bsz,) can never exceed what the sample offers
    max_n = int(budget.max().item()) if budget.numel() else 0
    if max_n <= 0:
        return None

    # Random key per candidate; invalid tokens get -1 so they sort last per sample.
    rand = torch.rand(total_nnz, device=device, generator=generator)
    if position_weight is None:
        score = torch.where(valid, rand, -1.0)
    else:
        # Efraimidis-Spirakis: key = u^(1/w) in (0, 1], larger keys preferred. Stays in
        # the same (-1, 1] range the uniform path uses, so the +4 sample spacing below
        # still keeps groups contiguous -- a log-space key can exceed any fixed spacing
        # and interleave samples, which then breaks the within-sample rank arithmetic.
        w = position_weight.to(device=device, dtype=torch.float32).clamp(min=1e-6)
        key = torch.exp(torch.log(rand.clamp(min=1e-12)) / w)
        score = torch.where(valid, key, torch.full_like(key, -1.0))
    # Group by sample (ascending) then by score (descending) in one sort. The
    # +4 spacing per sample id keeps groups disjoint since score in [-1, 1].
    composite = sample_id.to(dtype=torch.float32) * 4.0 - score
    order = torch.argsort(composite)  # (total_nnz,)

    # Within-sample rank in sorted order: all tokens of a sample are contiguous,
    # so the sample's first slot is at cu_seqlens[sample].
    pos_in_sorted = torch.arange(total_nnz, device=device)
    rank = pos_in_sorted - cu_seqlens[sample_id[order]]
    chosen = (rank < budget[sample_id[order]]) & valid[order]  # each sample's top-``budget``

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
        anchor_abs.reshape(-1),  # (bsz * num_anchor,)
        sample_start.reshape(-1),  # (bsz * num_anchor,)
        sample_end.reshape(-1),  # (bsz * num_anchor,)
        keep.reshape(-1),  # (bsz * num_anchor,)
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
    """Split ``n_total`` blocks across the SP group (the CFP draft partition).

    Returns ``(own_index, partition_mode)``. When ``n_total >= sp_size`` every rank
    gets a strided, disjoint, non-empty chunk (``partition_mode=True``). Otherwise we
    fall back to replication (every rank owns all blocks, ``partition_mode=False``) so
    no rank is left without a backward op.

    The stride is what keeps the ranks balanced, and it matters more than it looks. The
    block list is sorted by ascending anchor and every block attends to
    ``[sample_start, anchor)``, so block cost grows with position in that list: a
    contiguous split hands the last rank nearly the whole context and the first rank
    almost none. Measured over the sweep shapes that is 1.85x the mean at sp8 (a 12x
    spread between the busiest and idlest rank), 1.73x at sp4 and 1.48x at sp2. Since the
    draft forward finishes when its slowest rank does, that imbalance alone made CFP
    slower end to end than Ulysses -- which computes the same total work but spreads it
    evenly, every rank holding all the queries and ``1/sp`` of the heads -- despite CFP
    running no collectives at all in the draft forward/backward. Striding over the sorted
    list equalises the ranks to within 1% and costs nothing: each rank keeps exactly the
    block count a contiguous split would have given it.
    """
    if sp_size <= 1 or n_total < sp_size:
        return torch.arange(n_total), False
    return torch.arange(sp_rank, n_total, sp_size), True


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

    q_block = torch.arange(q_len, device=device) // block_size  # (Q,)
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


def _dflash_block_mask_from_indices(anchor_abs, sample_start, keep, total_nnz, block_size, q_len, kv_len, device):
    """Build the draft BlockMask. The mask_mod closes over this frame so that compiling
    this function traces a single stable code object, rather than a fresh closure per call
    that dynamo would guard on (and recompile for) every step."""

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


_compiled_block_mask_builder = None


def _get_compiled_block_mask_builder():
    global _compiled_block_mask_builder
    if _compiled_block_mask_builder is None:
        # dynamic=False so each (q_len, kv_len) shape gets its own specialized kernel:
        # the shapes are static within a profiling point, and a dynamic build would keep
        # the grid-sized intermediates that compiling is meant to remove.
        _compiled_block_mask_builder = torch.compile(_dflash_block_mask_from_indices, dynamic=False)
    return _compiled_block_mask_builder


def _draft_comm_bytes(
    sp_mode: str,
    sp_size: int,
    *,
    n_layers: int,
    ctx_local: int,
    ctx_full: int,
    q_full: int,
    q_own: int,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    hidden: int,
    ctx_width: int,
    dtype_bytes: int = 2,
) -> float:
    """Bytes each rank puts on the wire for the draft attention in one step (analytic).

    Derived from the shapes rather than measured, so it is exact about *volume* and says
    nothing about bandwidth or overlap -- which is the point: the volume is what separates
    the patterns, and it separates them by orders of magnitude. Sends are counted with the
    usual ring-collective model: an all-gather or reduce-scatter of ``N`` total bytes puts
    ``(t-1)/t * N`` on the wire per rank, an all-reduce twice that, an all-to-all
    ``(t-1)/t`` of the local tensor, and a ring hop the whole payload.

    The three sharded patterns differ in what they move and, more importantly, in what the
    volume is proportional to:

    ``usp``
        Five all-to-alls in and one out **per layer**, all proportional to the context. The
        K/V are replicated from ``n_kv`` up to ``n_heads`` before the switch, so they
        travel at the query-head count -- 8x this config's K/V width -- and the whole cost
        grows with the sequence.
    ``ring`` / ``zigzag_ring``
        ``t-1`` hops of the K/V shard per layer: also context-proportional, and the largest
        volume of the three, but point-to-point and perfectly overlappable. The zigzag
        variant permutes the query partition and moves exactly the same bytes.
    ``split_kv`` (and its balance variants)
        A query all-gather, two small log-sum-exp all-reduces and a reduce-scatter of the
        projected output per layer. **Independent of the context length**, which is the
        whole argument for the pattern.
    ``ringx1``
        The same three collectives, but the output is reduced *before* ``o_proj``, so the
        reduce-scatter carries ``n_heads * head_dim`` per query instead of ``hidden``.
    ``cfp``
        One context all-gather per step and nothing per layer, at the price of re-projecting
        the full context on every rank.
    """
    if sp_size <= 1:
        return 0.0
    frac = (sp_size - 1) / sp_size
    if sp_mode == "cfp":
        return frac * ctx_full * ctx_width * dtype_bytes
    if sp_mode == "usp":
        # q in, k/v for context and draft, and the output back: six switches, each of a
        # tensor that is ``n_heads`` wide however few K/V heads the model has.
        elems = (2 * ctx_local + 4 * (q_full // sp_size)) * n_heads * head_dim
        return n_layers * frac * elems * dtype_bytes
    if sp_mode in RING_MODES:
        payload = 2 * n_kv * ctx_local * head_dim * dtype_bytes
        return n_layers * (sp_size - 1) * payload
    if sp_mode in SPLIT_KV_MODES:
        gather = frac * q_full * n_heads * head_dim * dtype_bytes
        lse = 2 * (2 * frac * q_full * n_heads * 4)  # MAX then shifted SUM, fp32
        # ``ringx1`` reduces the unprojected partial, which is wider than the projected one
        # whenever the head count times the head dim exceeds the hidden size.
        out_width = hidden if sp_mode != "ringx1" else n_heads * head_dim
        scatter = frac * q_full * out_width * dtype_bytes
        return n_layers * (gather + lse + scatter)
    return 0.0


def _record_draft_work(sp_mode, sp_ctx, attn_mask, config, *, sp_size, n_layers, **sizes) -> None:
    """Price this rank's share of the draft attention, for the perf profiler.

    Three counters, all per rank per step, which together say whether a pattern is slow
    because it does more work, because it moves more data, or because it gave one rank
    more than the others:

    ``draft_attn_tiles_m``
        ``(128 x 128)`` score tiles the attention kernel visits, times the heads this rank
        holds. Comparable across patterns -- they all reconstruct the same attention -- so
        near-equal values mean the kernels are doing the same job and the difference in
        step time lives outside them. Reported with an imbalance figure, because the two
        key-sharding patterns are the ones that can hand a rank more tiles than its peers.
    ``draft_kv_elem_rows_m``
        ``(row x head)`` units of key/value the rank normalizes, RoPEs and hands the
        kernel. Ulysses switches heads *before* the key norm and RoPE, so it pays these on
        the whole sequence rather than on a shard: ``sp`` times ``split_kv`` at the same
        config, on the same head count.
    ``draft_comm_mb``
        Analytic wire volume (see :func:`_draft_comm_bytes`).
    """
    from verl.utils import perf_profiler

    if not perf_profiler.is_active():
        return
    n_heads = int(config.num_attention_heads)
    n_kv = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", config.hidden_size // n_heads))
    ctx_local, ctx_full = sizes["ctx_local"], sizes["ctx_full"]
    q_full, q_own = sizes["q_full"], sizes["q_own"]

    tiles = None
    if sp_ctx is not None and getattr(sp_ctx, "owns_attention", False):
        tiles_per_layer = sp_ctx.attention_tiles()
        if tiles_per_layer is not None:
            tiles = tiles_per_layer * n_heads
    elif attn_mask is not None and hasattr(attn_mask, "kv_num_blocks"):
        # Ulysses holds every query row but only ``n_heads / sp`` heads; CFP holds all the
        # heads but only its own blocks' rows, which its mask already reflects.
        heads_here = n_heads // sp_size if sp_mode == "usp" and sp_size > 1 else n_heads
        tiles = block_mask_tiles(attn_mask) * heads_here
    if tiles is not None:
        perf_profiler.record_work("draft_attn_tiles_m", tiles * n_layers / 1e6, imbalance=True)

    if sp_mode == "usp" and sp_size > 1:
        kv_rows = (ctx_full + q_full) * (n_heads // sp_size)
    elif sp_mode in MERGING_SP_MODES and sp_size > 1:
        kv_rows = (ctx_local + q_own) * n_kv
    else:
        kv_rows = (ctx_full + q_own) * n_kv
    perf_profiler.record_work("draft_kv_elem_rows_m", kv_rows * n_layers / 1e6)

    comm = _draft_comm_bytes(
        sp_mode,
        sp_size,
        n_layers=n_layers,
        ctx_local=ctx_local,
        ctx_full=ctx_full,
        q_full=q_full,
        q_own=q_own,
        n_heads=n_heads,
        n_kv=n_kv,
        head_dim=head_dim,
        hidden=int(config.hidden_size),
        ctx_width=sizes["ctx_width"],
    )
    perf_profiler.record_work("draft_comm_mb", comm / 2**20)


def create_dflash_block_mask_packed(
    anchor_abs,
    sample_start,
    keep,
    total_nnz,
    block_size,
    device,
    compile_build: bool = False,
    arith_build: bool = False,
):
    """FlexAttention BlockMask variant of :func:`create_dflash_sdpa_mask_packed`.

    The ``mask_mod`` avoids ``clamp`` / ``min`` / ``max``: the FA4
    ``BACKEND="FLASH"`` CuTeDSL codegen does not implement ``minimum`` / ``maximum``
    for the mask subgraph. Instead of clamping an out-of-range ``q_block_id`` (which
    FlexAttention can evaluate in the query region rounded up to its 128-block size),
    we pad the per-block index tensors so every ``q_idx`` maps to a valid block; the
    padded blocks carry ``keep=False`` and contribute nothing. This is numerically
    identical to the clamped / SDPA mask on the real query rows and works on both the
    Triton and FA4 flex backends.

    ``compile_build`` builds the same mask under ``torch.compile``. See
    ``DFlashConfig.flex_mask_compile`` for why that is off by default. ``arith_build``
    builds it from interval arithmetic instead, with no grid and no compile; see
    ``DFlashConfig.flex_mask_arith``. Both produce a bitwise-identical BlockMask.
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

    # The arith builder indexes whole 128-wide tiles and asserts the query length fills
    # them. A flat budget always does (bsz * num_anchors blocks, partitioned evenly), but
    # an advantage- or length-allocated one lands on whatever total the per-sample caps and
    # rounding leave, so the tail tile is usually partial. Fall back to the grid builder
    # there: it produces the same BlockMask and is only slower, whereas skipping the check
    # would index past the block descriptors.
    if arith_build and q_len % 128 != 0:
        arith_build = False

    if arith_build:
        from .mask_arith import NOT_CONTEXT, build_dflash_block_mask_arith

        # The packed layout is [context | draft], so it is describable in the same terms the
        # sharded patterns use: a context key carries its own absolute index and no draft
        # block, a draft key carries the sentinel and its block id.
        kv_abs = torch.cat(
            [
                torch.arange(total_nnz, device=device),
                torch.full((q_len,), NOT_CONTEXT, dtype=torch.long, device=device),
            ]
        )
        kv_block = torch.cat(
            [
                torch.full((total_nnz,), -1, dtype=torch.long, device=device),
                torch.arange(q_len, device=device) // block_size,
            ]
        )
        return build_dflash_block_mask_arith(
            anchor_abs, sample_start, keep, kv_abs, kv_block, 0, q_len, block_size, device
        )

    build = _get_compiled_block_mask_builder() if compile_build else _dflash_block_mask_from_indices
    return build(anchor_abs, sample_start, keep, total_nnz, block_size, q_len, kv_len, device)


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
    flex_mask_compile: bool = False,
    flex_mask_arith: bool = False,
    sp_group: Optional[dist.ProcessGroup] = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    sp_mode: str = "cfp",
    sp_n_query_chunks: int = 1,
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
    adv_anchor_lambda: Optional[float] = None,
    adv_anchor_min: int = 32,
    adv_anchor_length_proportional: bool = False,
    adv_anchor_dispersion_kappa: Optional[float] = None,
    adv_anchor_global_norm: bool = False,
    adv_weight_beta: Optional[float] = None,
    adv_weight_floor: float = 0.5,
    adv_weight_mode: str = "full",
    entropy: Optional[torch.Tensor] = None,
    entropy_anchor_alpha: Optional[float] = None,
    entropy_deficit_bins: Optional[int] = None,
    entropy_deficit_ema: float = 0.9,
    entropy_deficit_floor: float = 0.05,
    entropy_deficit_is_correct: bool = True,
    entropy_deficit_ema_ce: Optional[torch.Tensor] = None,
    spec_accept_codes: Optional[torch.Tensor] = None,
    spec_reject_kappa: Optional[float] = None,
    spec_reject_tau: float = 2.0,
    spec_reject_baseline: float = 1.0,
    spec_reject_is_correct: bool = False,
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
        target_hidden: detached concat of base hidden states. ``(total_nnz, L*H)``
            under ``sp_mode="cfp"`` (already gathered to the full sequence); this
            rank's ``((total_nnz + pad) / sp_size, L*H)`` sequence shard under
            ``sp_mode="usp"`` (no gather -- the draft attention's all-to-all
            reassembles it).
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
        flex_mask_compile: build the flex BlockMask under ``torch.compile``, which
            removes the dense (query, key) grid the eager build materializes at the
            cost of one compile per shape. Off by default; see
            ``DFlashConfig.flex_mask_compile``.
        sp_group / sp_size / sp_rank: sequence-parallel context. ``sp_size > 1``
            enables block partitioning across the SP group.
        sp_mode: how the draft attention is parallelized when ``sp_size > 1``.
            ``"cfp"`` (default) replicates the full context on every rank so the
            draft forward/backward is communication-free; ``"usp"`` keeps the
            context sequence-sharded and switches the shard dimension to attention
            heads with two all-to-alls inside the attention (see
            ``verl/models/transformers/dflash/usp.py``). Both partition the draft
            blocks identically, so the loss / metrics are unchanged.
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
        adv_anchor_lambda: enables advantage-prioritized anchor allocation -- anchor
            blocks are handed out as ``a_t ~ 1 + adv_anchor_lambda * relu(A_t)`` at a
            fixed total budget (see :func:`_advantage_anchor_budget`). ``None``
            disables it and every sample gets the flat ``num_anchors`` cap.
        adv_anchor_min: floor on the per-sample anchor budget, so no trajectory is
            ever allocated away entirely.
        adv_anchor_length_proportional: scale that allocation by the trajectory's
            supervised length too, so the base per-token anchor rate is uniform
            instead of the per-trajectory anchor count. Matches the drafter's
            training distribution to the token-weighted acceptance it is served at.
        adv_anchor_dispersion_kappa: scale that allocation by the group's reward
            spread as well, moving budget from prompts the policy has already settled
            to ones still in dispute. Requires ``adv_anchor_global_norm``, since the
            factor is constant within a group. ``None`` disables it.
        adv_anchor_global_norm: normalize the allocation against an all-reduced mean
            weight rather than the micro-batch's own, so it is relative to every prompt
            in flight instead of to one GRPO group (see :func:`_budget_normalizer`).
        adv_weight_beta: enables the bounded exponential advantage tilt on the
            per-row supervision weight (see :func:`_advantage_row_weight`). Larger is
            gentler; ``None`` disables it. Applies on top of whatever ``loss_type``
            is configured, so it reweights rather than replaces the objective.
        adv_weight_floor: clamp bound for that weight -- weights live in
            ``[floor, 1 / floor]``, or ``[floor, 1]`` under ``"negative-only"``.
        adv_weight_mode: ``"full"`` (tilt both signs) or ``"negative-only"`` (demote
            below-average trajectories only, leaving promotion to ``adv_anchor_lambda``).
        entropy: optional ``(total_nnz,)`` packed base-policy entropy (0 on prompt
            tokens), produced by the actor log-prob pass and packed like ``advantages``.
            Required when ``entropy_anchor_alpha`` or ``entropy_deficit_bins`` is set.
        entropy_anchor_alpha: directly bias the anchor draw toward low-entropy future
            blocks. For each anchor, base entropy over its predicted labels is averaged
            with the CE loss decay, converted to confidence ``exp(-H)``, normalized
            within the trajectory, and mixed with uniform weight by ``alpha``. ``None``
            disables it; ``0`` is uniform and ``1`` is fully confidence-proportional.
        entropy_deficit_bins: when set, sample anchors weighted by an EMA of the
            drafter's CE in each base-entropy quantile bin (see
            :func:`_entropy_deficit_position_weight`). Allocates toward positions where
            the base is confident but the drafter is wrong -- the only place extra
            supervision converts into acceptance -- without a second draft forward.
            ``None`` disables it.
        entropy_deficit_ema: EMA decay for the per-bin CE estimate.
        entropy_deficit_floor: floor on the per-bin sampling weight so a bin that has
            never been observed (or whose EMA has decayed to ~0) is never silenced.
        entropy_deficit_is_correct: inverse-weight the loss by the sampling weight so
            the estimator stays unbiased for the uniform (serving-matched) objective;
            without it the tilt is a deliberate bias like ``adv_anchor_lambda``.
        entropy_deficit_ema_ce: ``(n_bins,)`` module-owned buffer of the running per-bin
            CE EMA, updated in-place. Required when ``entropy_deficit_bins`` is set.
        spec_accept_codes: optional ``(total_nnz,)`` packed per-token record of what the
            target model did with each of the drafter's proposals during rollout (see
            :mod:`verl.utils.spec_accept`), packed like ``advantages``. Required when
            ``spec_reject_kappa`` is set.
        spec_reject_kappa: when set, sample anchors toward the states the drafter drafted
            from at serving time, boosted by how soon that draft was rejected (see
            :func:`_spec_reject_position_weight`). Unlike the advantage and entropy knobs
            this targets measured failures rather than a proxy for them. ``None``
            disables it. Composes multiplicatively with ``entropy_deficit_bins``.
        spec_reject_tau: decay scale, in accepted tokens, of that boost. Small values
            concentrate on rounds that died almost immediately.
        spec_reject_baseline: weight for positions that were not serving anchors. Below
            ``1`` this narrows sampling toward the serving anchor set; at ``1`` all
            positions stay eligible and only the tilt applies.
        spec_reject_is_correct: inverse-weight the loss by the sampling weight. Off by
            default, unlike ``entropy_deficit_is_correct``: there the tilt is variance
            reduction on top of a uniform objective, here the tilt *is* the objective.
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
    per_sample_budget = None
    group_dispersion = None
    position_weight = None
    entropy_anchor_block_entropy = None
    entropy_bins = None
    deficit_extra: dict = {}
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

        # B2: tilt the per-sample anchor budget by the trajectory advantage. Derived
        # from tensors that are identical on every SP rank, so the anchor set stays
        # synchronized exactly like the flat-budget path.
        if adv_anchor_lambda is not None and advantages is not None:
            per_sample_budget, group_dispersion = _advantage_anchor_budget(
                cu_seqlens=cu_seqlens,
                loss_mask=loss_mask,
                advantages=advantages,
                num_anchors=num_anchors,
                lam=adv_anchor_lambda,
                min_anchors=adv_anchor_min,
                device=device,
                length_proportional=adv_anchor_length_proportional,
                dispersion_kappa=adv_anchor_dispersion_kappa,
                global_norm=adv_anchor_global_norm,
            )

        # Tier-1 deficit allocation: weight candidates by the EMA drafter CE of their
        # base-entropy bin. Entropy and the EMA buffer are identical across SP ranks, so
        # the derived weights stay synchronized with the shared seed.
        if entropy_anchor_alpha is not None or entropy_deficit_bins is not None or spec_reject_kappa is not None:
            lens = cu_seqlens.diff()
            seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
            rel_pos = torch.arange(total_nnz, device=device) - seg_start
            seg_len = torch.repeat_interleave(lens, lens)
            valid = (loss_mask > 0.5) & (rel_pos < seg_len - 1)

        if entropy_anchor_alpha is not None:
            if entropy is None:
                raise ValueError("DFlash entropy_anchor_alpha requires packed base entropy, but it is missing.")
            position_weight, entropy_anchor_block_entropy, entropy_metrics = _entropy_anchor_position_weight(
                entropy=entropy,
                loss_mask=loss_mask,
                cu_seqlens=cu_seqlens,
                valid=valid,
                block_size=block_size,
                loss_decay_gamma=loss_decay_gamma,
                alpha=entropy_anchor_alpha,
            )
            deficit_extra.update(entropy_metrics)

        if entropy_deficit_bins is not None:
            if entropy is None or entropy_deficit_ema_ce is None:
                raise ValueError(
                    "DFlash entropy_deficit_bins requires packed base entropy and the "
                    "module-owned EMA buffer, but one of them is missing."
                )
            position_weight, entropy_bins = _entropy_deficit_position_weight(
                entropy=entropy,
                valid=valid,
                ema_ce=entropy_deficit_ema_ce,
                floor=entropy_deficit_floor,
            )
            with torch.no_grad():
                vw = position_weight[valid]
                deficit_extra["dflash/deficit/weight_mean"] = float(vw.mean().item()) if vw.numel() else 0.0
                deficit_extra["dflash/deficit/weight_max"] = float(vw.max().item()) if vw.numel() else 0.0
                # Fraction of valid mass in the lower half of entropy bins -- the "base
                # confident" half the allocator is meant to prefer when those bins also
                # carry high CE.
                half = max(int(entropy_deficit_bins) // 2, 1)
                low = (entropy_bins[valid] < half).float()
                deficit_extra["dflash/deficit/low_entropy_frac"] = float(low.mean().item()) if low.numel() else 0.0

        # Idea B: allocate on the drafter's own serving record. Composes with the deficit
        # weight by multiplication -- one says which states look hard a priori, the other
        # says which ones actually were.
        if spec_reject_kappa is not None:
            if spec_accept_codes is None:
                raise ValueError(
                    "DFlash spec_reject_kappa requires the packed rollout acceptance codes, "
                    "but 'spec_accept_codes' is missing. The rollout engine must run the "
                    "vllm-spec-rounds-per-request patch."
                )
            spec_weight, spec_metrics = _spec_reject_position_weight(
                spec_accept_codes=spec_accept_codes,
                cu_seqlens=cu_seqlens,
                response=loss_mask > 0.5,
                valid=valid,
                kappa=spec_reject_kappa,
                tau=spec_reject_tau,
                baseline=spec_reject_baseline,
            )
            position_weight = spec_weight if position_weight is None else position_weight * spec_weight
            deficit_extra.update(spec_metrics)

        sampled = _sample_anchor_blocks(
            cu_seqlens,
            loss_mask,
            block_size,
            num_anchors,
            device,
            generator=generator,
            per_sample_budget=per_sample_budget,
            position_weight=position_weight,
        )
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
        # The sampler lays blocks out as a dense ``(bsz, max_n)`` grid, so a sample
        # that drew fewer anchors than the widest one carries ``keep=False`` padding.
        # Those slots are masked out of the loss but NOT out of the draft forward --
        # ``n_total`` is taken from the padded shape below and every block in it is
        # embedded, attended and projected. Drop them here so compute tracks the
        # blocks that actually produce supervised rows: a free speedup for the flat
        # budget (short samples no longer pay for the longest one) and the reason a
        # non-uniform ``per_sample_budget`` costs nothing -- ``max_n`` may grow, but
        # ``sum_t a_t`` is what we pay for and B2 holds that fixed. Every SP rank
        # shares the anchor RNG, so all ranks compact to the identical block list.
        anchor_abs_all = anchor_abs_all[keep_all]
        sample_start_all = sample_start_all[keep_all]
        sample_end_all = sample_end_all[keep_all]
        keep_all = torch.ones(anchor_abs_all.shape[0], dtype=torch.bool, device=device)
    n_total = anchor_abs_all.shape[0]
    if entropy_anchor_block_entropy is not None and n_total > 0:
        selected_entropy = entropy_anchor_block_entropy[anchor_abs_all]
        deficit_extra["dflash/entropy_anchor/selected_entropy_mean"] = float(selected_entropy.mean().item())
        candidate_entropy = entropy_anchor_block_entropy[valid]
        if candidate_entropy.numel():
            q25, q75 = torch.quantile(candidate_entropy, torch.tensor([0.25, 0.75], device=device))
            deficit_extra["dflash/entropy_anchor/selected_low_quartile_frac"] = float(
                (selected_entropy <= q25).float().mean().item()
            )
            deficit_extra["dflash/entropy_anchor/selected_high_quartile_frac"] = float(
                (selected_entropy >= q75).float().mean().item()
            )

    def _old_logprob_return(grid: torch.Tensor) -> torch.Tensor:
        # Append the frozen anchor mask (last column) so the update can replay exactly
        # this (bounded) anchor set; the full pre-partition set is identical across SP
        # ranks. Returns the packed ``(total_nnz, block_size + 1)`` behavior tensor.
        mask_col = torch.zeros(total_nnz, 1, dtype=grid.dtype, device=device)
        real_anchors = anchor_abs_all[keep_all]
        if real_anchors.numel() > 0:
            mask_col[real_anchors, 0] = 1.0
        return torch.cat([grid, mask_col], dim=1)

    use_flex = attention_backend == "flex_attention" and _FLEX_AVAILABLE
    # Every SP mode but ``cfp`` leaves the context sequence-sharded and reassembles the
    # attention inside the draft layers; they share this whole setup (padded block
    # partition, global mask metadata, un-padded sharded context) and differ only in what
    # the attention does with it, in how the block list is *ordered* before it is cut into
    # equal per-rank chunks, and in how the context rows are dealt out.
    sharded_ctx = sp_mode in ("usp", *MERGING_SP_MODES) and sp_size > 1 and sp_group is not None
    use_usp = sp_mode == "usp" and sharded_ctx
    if sp_mode in MERGING_SP_MODES and sharded_ctx and not use_flex:
        raise ValueError(
            f"DFlash sp_mode={sp_mode!r} reconstructs the attention from partial softmaxes and needs "
            "the kernel's log-sum-exp, so it requires attention_backend='flex_attention' (got "
            f"{attention_backend!r})."
        )

    # --- block partition (equal contiguous slices of a possibly reordered block list) ---
    block_order = block_order_of(sp_mode)
    if sharded_ctx:
        # Ulysses needs the block count to divide by the group size, so pad it (and,
        # on the FA4 flex kernel, round further up to its static query bucket). The
        # zigzag partition needs twice that, since it deals in half-chunks. Every rank
        # sees the same padded block list and owns one contiguous chunk of it.
        block_align = _FA4_Q_BUCKET_BLOCKS if (use_flex and flex_kernel_backend == "flash") else 1
        if block_order == "zigzag":
            block_align = math.lcm(block_align, 2 * sp_size)
        n_pad_blocks, own_start, own_end = usp_block_partition(n_total, sp_size, sp_rank, align=block_align)
        partition_mode = True
        n_block_pad = n_pad_blocks - n_total
        if n_block_pad > 0:
            # Pad blocks get ``anchor=0, start=0, keep=True``: an empty context window
            # ``[0, 0)`` means they attend only to their own draft tokens (an
            # all-masked query row is NaN-prone) and they are dropped before the loss.
            anchor_attn_all = torch.cat([anchor_abs_all, anchor_abs_all.new_zeros(n_block_pad)])
            start_attn_all = torch.cat([sample_start_all, sample_start_all.new_zeros(n_block_pad)])
            keep_attn_all = torch.cat([keep_all, keep_all.new_ones(n_block_pad)])
        else:
            anchor_attn_all, start_attn_all, keep_attn_all = anchor_abs_all, sample_start_all, keep_all
        # The order in which the (padded) blocks are laid out before being cut into equal
        # per-rank chunks. Reordering is how ``zigzag_ring`` balances: everything
        # downstream keeps slicing contiguously and never learns that it happened, at the
        # cost of the block list no longer being sorted -- so which of a rank's queries are
        # real is a mask, not a prefix length.
        if block_order == "zigzag":
            order = zigzag_block_order(n_pad_blocks, sp_size, device=device)
            anchor_attn_all = anchor_attn_all[order]
            start_attn_all = start_attn_all[order]
            keep_attn_all = keep_attn_all[order]
        else:
            order = torch.arange(n_pad_blocks, device=device)
        own_blocks = order[own_start:own_end]
        own_real = own_blocks < n_total
        own_idx = own_blocks[own_real]
    else:
        own_idx, partition_mode = _partition_blocks(n_total, sp_size, sp_rank)
        own_idx = own_idx.to(device)
        own_real = None
    anchor_abs = anchor_abs_all[own_idx]
    sample_start = sample_start_all[own_idx]
    sample_end = sample_end_all[own_idx]
    keep = keep_all[own_idx]
    n_own = anchor_abs.shape[0]

    # --- draft inputs (packed) ---
    sp_ctx = None
    if sharded_ctx:
        # The context is left sequence-sharded; the draft attention reassembles it (an
        # all-to-all under ``usp``, a rotation under ``ring``, a partial-softmax merge
        # under ``split_kv``), so the mask and the RoPE positions are built over the
        # *global* padded length.
        local_nnz = target_hidden.shape[0]
        ctx_nnz = local_nnz * sp_size
        if ctx_nnz < total_nnz:
            raise ValueError(
                f"DFlash sp_mode={sp_mode!r}: the sharded context ({local_nnz} x {sp_size} = {ctx_nnz} "
                f"tokens) is shorter than the packed sequence ({total_nnz} tokens). The draft must be fed "
                f"the base model's SP shard (un-gathered) under sp_mode={sp_mode!r}."
            )
        if ctx_nnz >= 2 * total_nnz:
            # The shard may exceed its share only by SP padding, so a whole extra copy of the
            # sequence means the caller gathered the context. That degrades quietly rather than
            # failing -- the mask, the RoPE positions and the cost model all stretch to the
            # phantom length -- so it has to be caught here.
            raise ValueError(
                f"DFlash sp_mode={sp_mode!r}: the context ({local_nnz} rows x {sp_size} ranks = "
                f"{ctx_nnz} tokens) is at least twice the packed sequence ({total_nnz} tokens), so "
                f"every rank was handed the gathered context. Pass the base model's SP shard instead."
            )
        # Queries: only this rank's chunk of the (padded) block list.
        anchor_attn = anchor_attn_all[own_start:own_end]
        keep_attn = keep_attn_all[own_start:own_end]
        # Mask / draft RoPE positions: the whole block list, on every rank.
        anchor_mask_arg, start_mask_arg, keep_mask_arg = anchor_attn_all, start_attn_all, keep_attn_all
        if sp_mode in SPLIT_KV_MODES:
            # Which rows a rank holds decides how much of the attention it does, and the slice
            # the base model leaves it is badly priced, so re-deal the rows before any layer
            # projects them. ``balance_strategy_of`` is the axis the ablation moves: the
            # ``none`` strategy returns the slice untouched, which is what every prior
            # key-sharding pattern (including ringX1) does.
            target_hidden, ctx_abs_pos, plan_ms = rebalance_split_kv_context(
                target_hidden,
                anchor_all=anchor_attn_all,
                start_all=start_attn_all,
                keep_all=keep_attn_all,
                block_size=block_size,
                group=sp_group,
                sp_size=sp_size,
                sp_rank=sp_rank,
                strategy=balance_strategy_of(sp_mode),
            )
        else:
            ctx_abs_pos = torch.arange(sp_rank * local_nnz, (sp_rank + 1) * local_nnz, device=device)
            plan_ms = 0.0
        # Recorded for every sharded mode, zero included: the counter's presence must
        # depend only on ``sp_mode`` (which is group-uniform) and not on a measured value,
        # or the ranks would pack different-length vectors for the reduce and hang.
        from verl.utils import perf_profiler

        perf_profiler.record_work("draft_plan_ms", plan_ms, accumulate=True)
        if use_usp:
            sp_ctx = DFlashUlyssesContext(sp_group, sp_size, sp_rank)
        else:
            sp_ctx = build_draft_sp_context(
                sp_mode,
                sp_group,
                sp_size,
                sp_rank,
                anchor_all=anchor_attn_all,
                start_all=start_attn_all,
                keep_all=keep_attn_all,
                own_start=own_start,
                own_end=own_end,
                block_size=block_size,
                # This rank's context rows, by absolute position in the padded packed
                # sequence. The merging patterns index the mask and the key RoPE by it,
                # which is what lets a rank hold any subset of the context.
                ctx_abs_pos=ctx_abs_pos,
                ctx_nnz=ctx_nnz,
                flex_kernel_backend=flex_kernel_backend,
                n_query_chunks=sp_n_query_chunks,
                mask_compile=flex_mask_compile,
                mask_arith=flex_mask_arith,
            )
    else:
        # FA4 static-shape bucketing: pad the *attention* inputs (anchors, context)
        # to a bounded set of shapes. Label / loss tensors below keep using the real
        # (unpadded) anchor_abs / sample_start / keep.
        if use_flex and flex_kernel_backend == "flash":
            anchor_attn, start_attn, keep_attn, ctx_nnz = _pad_to_fa4_buckets(anchor_abs, sample_start, keep, total_nnz)
        else:
            anchor_attn, start_attn, keep_attn, ctx_nnz = anchor_abs, sample_start, keep, total_nnz
        anchor_mask_arg, start_mask_arg, keep_mask_arg = anchor_attn, start_attn, keep_attn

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
        # Pad the context tail (position 0, and under CFP zero features too).
        # Unreachable by construction: every real block's context window ends at its
        # anchor, which lies inside the real sequence.
        context_position_ids = F.pad(context_position_ids, (0, ctx_nnz - total_nnz))
        if not sharded_ctx:
            target_hidden_b = F.pad(target_hidden_b, (0, 0, 0, ctx_nnz - total_nnz))
    offsets = torch.arange(block_size, device=device).view(1, -1)
    draft_position_ids = (context_position_ids[0, anchor_mask_arg].view(-1, 1) + offsets).view(1, -1)
    full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

    if sp_ctx is not None and getattr(sp_ctx, "owns_attention", False):
        # ``ring`` / ``split_kv`` build their own per-key-set masks (one per rotation hop
        # or query chunk, cached across layers); the monolithic
        # ``[full context | all draft]`` mask is never evaluated, so skip building it.
        attn_mask = None
    elif use_flex:
        attn_mask = create_dflash_block_mask_packed(
            anchor_mask_arg,
            start_mask_arg,
            keep_mask_arg,
            ctx_nnz,
            block_size,
            device,
            compile_build=flex_mask_compile,
            arith_build=flex_mask_arith,
        )
    else:
        attn_mask = create_dflash_sdpa_mask_packed(
            anchor_mask_arg, start_mask_arg, keep_mask_arg, ctx_nnz, block_size, device
        )

    # Behavior-logprob recompute is grad-free: skip the autograd graph (covers all
    # anchors, so the activations would be large) -- we only read out -CE.
    _draft_fwd_ctx = torch.no_grad() if return_old_logprob else nullcontext()
    with _draft_fwd_ctx:
        last_hidden = draft_transformer(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden=target_hidden_b,
            attention_mask=attn_mask,
            sp_ctx=sp_ctx,
        )
    _record_draft_work(
        sp_mode,
        sp_ctx,
        attn_mask,
        draft_transformer.config,
        sp_size=sp_size,
        n_layers=len(getattr(draft_transformer, "layers", ())) or 1,
        ctx_local=target_hidden_b.shape[1],
        ctx_full=ctx_nnz,
        # The attention runs on the padded block partition, so price that rather than the
        # real-block count the loss ends up using.
        q_full=(n_pad_blocks if sharded_ctx else n_total) * block_size,
        q_own=(own_end - own_start if sharded_ctx else n_own) * block_size,
        ctx_width=target_hidden_b.shape[-1],
    )
    # Drop padded draft blocks before the loss (no-op when unpadded). Under a contiguous
    # partition the pads are a suffix of the rank's chunk and this is a slice; a reordered
    # block list can scatter them through the chunk, so gather the real blocks' rows.
    if own_real is not None and n_own != own_end - own_start:
        keep_rows = own_real.nonzero().view(-1, 1) * block_size + offsets
        last_hidden = last_hidden[:, keep_rows.reshape(-1)]
    else:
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
    adv_extra: dict = {}
    if keep_idx.numel() > 0:
        kept_hidden = flat_hidden.index_select(0, keep_idx)  # (M, H) gradient-bearing
        kept_targets = flat_targets.index_select(0, keep_idx)
        kept_weight = flat_weight.index_select(0, keep_idx)
        kept_label_indices = flat_label_indices.index_select(0, keep_idx)
        # A1: bounded advantage tilt folded into the row weight, so it rides the
        # weighted-mean normalization below instead of scaling the loss value.
        if adv_weight_beta is not None and advantages is not None:
            row_weight = _advantage_row_weight(
                advantages=advantages,
                kept_label_indices=kept_label_indices,
                beta=adv_weight_beta,
                floor=adv_weight_floor,
                mode=adv_weight_mode,
            )
            kept_weight = kept_weight * row_weight
            adv_extra = _advantage_weight_metrics(row_weight)
        # Tier-1 IS correction: sampling tilted by ``position_weight``; inverse-weight so
        # the estimator stays unbiased for the uniform (serving-matched) objective. The
        # mean of valid candidate weights cancels in the weighted-mean loss, leaving only
        # the relative 1/w_i tilt -- same self-normalization property as A1.
        # Whichever knob produced the tilt owns the decision to correct for it; when both
        # are on, either asking for correction corrects the combined weight.
        position_weight_is_correct = (entropy_deficit_bins is not None and entropy_deficit_is_correct) or (
            spec_reject_kappa is not None and spec_reject_is_correct
        )
        if position_weight_is_correct and position_weight is not None and not return_old_logprob:
            anchor_of_row = keep_idx // block_size
            row_w = position_weight[anchor_abs[anchor_of_row]].clamp(min=entropy_deficit_floor)
            # Mean over this micro-batch's valid candidates (not just the sampled ones),
            # so a bin that dominates sampling still gets the right down-weight.
            mean_w = position_weight[position_weight > 0].mean().clamp(min=entropy_deficit_floor)
            is_w = (mean_w / row_w).detach()
            kept_weight = kept_weight * is_w
            deficit_extra.update(_advantage_weight_metrics(is_w))
            # Re-key the ESS metric so it does not collide with A1's.
            if "dflash/adv/ess_ratio" in deficit_extra:
                deficit_extra["dflash/deficit/ess_ratio"] = deficit_extra.pop("dflash/adv/ess_ratio")
                deficit_extra.pop("dflash/adv/row_weight_mean", None)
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
    metrics.update(adv_extra)
    metrics.update(deficit_extra)
    if (
        entropy_deficit_bins is not None
        and entropy_bins is not None
        and entropy_deficit_ema_ce is not None
        and not return_old_logprob
        and keep_idx.numel() > 0
        and ce_per_token.numel() > 0
    ):
        metrics.update(
            _update_entropy_deficit_ema(
                ema_ce=entropy_deficit_ema_ce,
                bins=entropy_bins,
                anchor_abs=anchor_abs,
                keep_idx=keep_idx,
                ce_per_token=ce_per_token,
                block_size=block_size,
                ema=entropy_deficit_ema,
                sp_group=sp_group,
                partition_mode=partition_mode,
            )
        )
        metrics["dflash/adv/blocks_total"] = float(n_total)
    if adv_anchor_lambda is not None:
        # Blocks actually forwarded this micro-batch. Under B2 this is the realized
        # ``sum_t a_t``; compare it against ``bsz * num_anchors`` to confirm the
        # allocation stayed budget-neutral rather than quietly buying more compute.
        metrics["dflash/adv/blocks_total"] = float(n_total)
        if per_sample_budget is not None:
            # Requested spread before the per-sample valid-position cap. Flat at
            # num_anchors means the batch had no advantage signal to allocate on;
            # a max pinned near the cap means the tilt is saturating.
            lo, hi, avg, disp = (
                torch.stack(
                    [
                        per_sample_budget.min().float(),
                        per_sample_budget.max().float(),
                        per_sample_budget.float().mean(),
                        group_dispersion.float(),
                    ]
                )
                .cpu()
                .tolist()
            )
            metrics["dflash/adv/anchor_budget_min"] = lo
            metrics["dflash/adv/anchor_budget_max"] = hi
            metrics["dflash/adv/anchor_budget_mean"] = avg
            # sd of the micro-batch's per-trajectory advantages. GRPO standardizes within
            # the group, so this reads ~1 on a contested prompt and 0 on a settled one:
            # averaged over a step it is the fraction of prompts still in dispute, which
            # is both what dispersion_kappa allocates on and how much of the batch the
            # adv_anchor_lambda tilt has any signal to act on at all.
            metrics["dflash/adv/group_dispersion"] = disp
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
    valid_grid = tv_per_token.new_zeros(n_own * k).index_put((slot,), torch.ones_like(tv_per_token)).view(n_own, k)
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
