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

"""Online MTP training step for the RL loop (remove-padding / packed native).

Given the base policy's (detached) post-final-norm hidden states and the *packed*
token sequence (``input_ids`` of shape ``(total_nnz,)`` with ``cu_seqlens`` sample
boundaries), the MTP head is unrolled for ``num_steps`` speculative depths.

Single step (``num_steps == 1``): at every base position ``t`` the head predicts
the token **two** positions ahead (``input_ids[t + 2]``) from the base hidden
``h_t`` plus the base embedding of the next token ``input_ids[t + 1]``. This is
the classic Multi-Token-Prediction objective and matches how vLLM drives the MTP
drafter at inference (``hidden = h_t``, ``embed(next_token)`` -> ``predict t+2``).

Multi step (``num_steps == K > 1``): the single MTP layer is chained
autoregressively, exactly mirroring vLLM's drafter loop
(``llm_base_proposer.propose``) and the DeepSeek/EAGLE MTP training-time-test
(TTT) scheme. At depth ``d`` (``0 <= d < K``) for anchor ``t``:

    prev_hidden^d = target_hidden                if d == 0 else mtp_hidden^{d-1}
    mtp_hidden^d  = MTP(embed(input_ids[t+1+d]), prev_hidden^d, causal-attn)
    predict        input_ids[t + 2 + d]

i.e. depth ``d`` consumes the previous depth's (post-norm) hidden output plus the
teacher-forced embedding of the next token and predicts one token further. The
attention stays causal over the *original* packed positions: vLLM advances the
RoPE position by one per draft step, but a uniform shift is a no-op for relative
RoPE, so the per-depth positions are reused. Gradients flow through the whole
recurrence (deep supervision), and per-depth losses are combined with an optional
exponential decay (``loss_decay_gamma``). The per-anchor greedy acceptance length
``1 + sum_j prod_{d<=j} correct_d`` is logged, and ``loss_type='e2e_tv'`` composes
the per-depth TV distances into the multi-step acceptance objective (Eq. 13).

The supervision / loss helpers are shared with DFlash
(``verl/models/transformers/draft_loss.py``) so ``loss_type`` ``ce`` / ``kl`` /
``tv`` behave identically across the two speculative heads.

Sequence parallel (Ulysses) + expert parallel (EP):

The MTP head is fully sequence-parallel, mirroring the base policy so it scales to
long (e.g. 64k+) sequences:

* ``target_hidden`` is the base's **SP-local** slice ``(parts, H)`` (the engine no
  longer gathers it). Next-token embeddings and (m)RoPE positions are sliced to the
  same contiguous chunk, so the whole module -- ``fc`` / norms / attention / MLP --
  runs on ``parts = ceil(total_nnz / sp)`` tokens per rank. The full ``(total_nnz, H)``
  student activation is never materialized.
* The attention is **Ulysses-aware** (``mtp_model._ulysses_attention``): rotary is
  applied to the local slice, then an all-to-all gathers the full sequence and scatters
  the head dim so each rank runs causal flash-varlen over the full context with a
  ``n_heads / sp`` head subset, then an inverse all-to-all returns the local slice.
  This is the same pattern the base policy uses, so attention compute / activation
  memory scale ~``1/sp``.
* For a **MoE base** the sparse-MoE block runs directly on the SP-local tokens, so its
  expert-parallel all-to-all sees exactly the base policy's per-rank token distribution
  (no ``sp_size``-fold redundant expert compute / gradient). EP is wired by the engine's
  MoE shard fn (``_mtp_moe_shard_fn``); the dense head simply has no expert block.
* The per-token vocab loss (vocab projection + CE/KL/TV) is computed only on this rank's
  contiguous anchor chunk (``_partition_positions``); the global supervised-token count
  is all-reduced and the per-rank loss is scaled by ``sp_size`` so FSDP's mean over the
  ``dp_shard x sp`` mesh recovers the single-rank full-batch gradient (for both dense and
  EP-sharded params, since each rank contributes its disjoint token slice exactly once).
* For ``kl`` / ``tv`` / ``e2e_tv`` the (detached) teacher hidden is gathered to the full
  sequence by the caller, because a supervised anchor's teacher position can fall in a
  neighbouring rank's slice; this is a grad-free buffer so it does not affect scaling.
  A micro-batch shorter than the SP group falls back to gathering + replicated compute.
"""

from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _packed_sample_ends(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Per-token absolute end index of the sample it belongs to (``(total_nnz,)``).

    This is all the per-token geometry the depth bounds check needs: a label at
    absolute index ``t + label_off`` is in-sample iff ``t + label_off < sample_end``
    (equivalent to the per-sample ``rel_pos < seg_len - label_off`` test, but with a
    single ``repeat_interleave`` instead of three, and without depending on the
    optional / possibly-mRoPE ``position_ids``).
    """
    lens = cu_seqlens.diff()
    return torch.repeat_interleave(cu_seqlens[1:], lens)


def _partition_positions(
    total_nnz: int, sp_size: int, sp_rank: int, arange: torch.Tensor, parts: Optional[int] = None
):
    """Contiguous split of anchor positions across the SP group.

    Returns ``(own_mask, partition_mode)``. ``own_mask`` is a ``(total_nnz,)``
    boolean selecting this rank's anchors -- the contiguous chunk
    ``[sp_rank * parts, (sp_rank + 1) * parts)``; it is ``None`` when partitioning
    is disabled. We fall back to replication (``partition_mode=False``) when SP is
    off or the sequence is shorter than the SP group.

    ``parts`` is the per-rank chunk length. When ``None`` it defaults to
    ``ceil(total_nnz / sp_size)`` (the tight ulysses pad). Callers pass the actual
    SP-local slice length instead so the split stays aligned with the base policy's
    Ulysses slice even when the packed length was bucketed (padded to a coarser
    multiple than ``sp_size`` to curb kernel recompilation): the base pads to
    ``padded_total`` and slices ``[sp_rank * parts, (sp_rank + 1) * parts)`` with
    ``parts = padded_total / sp_size``, so anchor ownership must use the same
    ``parts``.

    The chunking is **contiguous** (not strided) so it matches the base policy's
    Ulysses slice (:func:`verl.utils.ulysses.slice_input_tensor`) and therefore the
    SP-local ``target_hidden`` / MoE tokens the MTP module runs on. This alignment is
    what keeps the EP-sharded MoE expert gradients correct: a supervised token's loss
    must land on the *same* rank that ran the expert-parallel MoE block for that token,
    so each token's expert gradient is contributed exactly once across the SP group.
    The last rank may own a shorter (or, for very short sequences, empty) chunk; the
    empty-slice path in :func:`mtp_train_forward` keeps the SP collectives balanced.
    """
    if sp_size <= 1 or total_nnz < sp_size:
        return None, False
    if parts is None:
        parts = (total_nnz + sp_size - 1) // sp_size
    return (arange // parts) == sp_rank, True


def _shift_ids(input_ids: torch.Tensor, offset: int) -> torch.Tensor:
    """``out[t] = input_ids[t + offset]`` with the tail clamped (masked out later)."""
    if offset <= 0:
        return input_ids
    shifted = torch.empty_like(input_ids)
    if offset < input_ids.shape[0]:
        shifted[:-offset] = input_ids[offset:]
        shifted[-offset:] = input_ids[-1]
    else:
        shifted[:] = input_ids[-1]
    return shifted


def _sp_pad_slice(x: torch.Tensor, seq_dim: int, parts: int, sp_size: int, sp_rank: int, pad_value=0) -> torch.Tensor:
    """Pad ``x`` along ``seq_dim`` to ``parts * sp_size`` then return this rank's chunk.

    Matches the base policy's contiguous Ulysses slice (``ulysses_pad_and_slice_inputs``
    / ``slice_input_tensor``) so the per-token quantities the MTP head needs
    (next-token ids, positions) line up with the SP-local ``target_hidden`` the base
    captured. ``pad_value`` only fills the trailing positions of the last rank, which
    are never supervised (and are dropped by the attention all-to-all), so its value is
    immaterial; ``0`` is a safe token id / position.
    """
    total = x.size(seq_dim)
    full = parts * sp_size
    if full > total:
        shape = list(x.shape)
        shape[seq_dim] = full - total
        x = torch.cat([x, x.new_full(shape, pad_value)], dim=seq_dim)
    return x.narrow(seq_dim, sp_rank * parts, parts).contiguous()


def _sp_local_positions(position_ids, total_nnz: int, parts: int, sp_size: int, sp_rank: int, device):
    """This rank's SP-local (m)RoPE positions (the true global positions of its slice)."""
    if position_ids is None:
        g = torch.arange(total_nnz, device=device)
        return _sp_pad_slice(g, 0, parts, sp_size, sp_rank)
    seq_dim = 0 if position_ids.dim() == 1 else position_ids.dim() - 1
    return _sp_pad_slice(position_ids, seq_dim, parts, sp_size, sp_rank)


def mtp_train_forward(
    mtp_module,
    input_ids: torch.Tensor,
    target_hidden: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    position_ids: Optional[torch.Tensor] = None,
    num_steps: int = 1,
    loss_decay_gamma: Optional[float] = None,
    loss_type: str = "ce",
    lm_head_weight: Optional[torch.Tensor] = None,
    target_final_hidden: Optional[torch.Tensor] = None,
    kl_direction: str = "forward",
    e2e_tv_reduce_granularity: str = "block",
    loss_temperature: float = 1.0,
    loss_teacher_temperature: float = 1.0,
    loss_backend: str = "chunked",
    loss_chunk_size: int = 1024,
    sp_group: Optional[dist.ProcessGroup] = None,
    sp_size: int = 1,
    sp_rank: int = 0,
):
    """Run one packed MTP training forward + loss, unrolled over ``num_steps`` depths.

    Args:
        mtp_module: the trainable :class:`Qwen3_5MTPModule`.
        input_ids: ``(total_nnz,)`` packed token ids (full / global sequence).
        target_hidden: detached base post-final-norm hidden. Under Ulysses SP this is
            this rank's **SP-local** slice ``(parts, H)`` (``parts = ceil(total_nnz /
            sp_size)``); otherwise the full ``(total_nnz, H)``.
        loss_mask: ``(total_nnz,)`` float mask, 1 on response tokens (global).
        cu_seqlens: ``(bsz + 1,)`` packed sample boundaries (global).
        embed_fn / logits_fn: gradient-isolated base embedding / lm_head projections.
        position_ids: optional packed (m)RoPE positions used for the MTP attention.
        num_steps: number of speculative depths to unroll (== the rollout draft
            length ``num_speculative_tokens``). Depth ``d`` predicts ``input_ids[t+2+d]``.
        loss_decay_gamma: optional exponential per-depth decay; depth ``d`` is
            weighted by ``exp(-d / gamma)``. ``None`` / ``<= 0`` -> uniform.
        loss_type / lm_head_weight / target_final_hidden / ...: shared with the
            DFlash draft losses (``draft_loss.py``). For ``kl`` / ``tv`` / ``e2e_tv``
            the teacher distribution for predicting absolute position ``p`` is read
            from ``target_final_hidden[p - 1]`` (the base hidden that produced it).
        e2e_tv_reduce_granularity: ``"block"`` (default) or ``"token"`` outer
            normalization for ``loss_type="e2e_tv"`` (see ``_aggregate_e2e_tv``);
            ignored by the per-token ``ce`` / ``kl`` / ``tv`` losses.
        sp_group / sp_size / sp_rank: Ulysses sequence-parallel context. The module runs
            on this rank's SP-local slice (``target_hidden`` and the sliced next-token
            embeddings / positions); its Ulysses-aware attention reconstructs the full
            sequence for the causal attention and the MoE block fires its EP all-to-all
            on the local tokens. The per-token loss is computed only on this rank's
            contiguous anchor chunk, the global weight-sum is all-reduced, and the loss
            is scaled by ``sp_size`` so FSDP's mean over the ``dp_shard x sp`` mesh
            recovers the single-rank full-batch gradient (dense and EP-sharded params
            alike). ``sp_*`` is forwarded to ``mtp_module``.

    Returns:
        ``(loss, metrics)``; a zeroed loss + default metrics when no position is
        supervised at any depth (and, under SP partitioning, across the group).
    """
    device = input_ids.device
    total_nnz = input_ids.shape[0]
    max_seqlen = int(cu_seqlens.diff().max().item()) if cu_seqlens.numel() > 1 else total_nnz
    num_steps = max(int(num_steps), 1)
    arange = torch.arange(total_nnz, device=device)
    sample_end = _packed_sample_ends(cu_seqlens)

    # Router load-balancing aux loss (HF/veomni-consistent): capture the MoE MTP head's
    # per-layer router logits across all unrolled depths so we can add
    # ``router_aux_loss_coef * load_balancing_loss_func(...)`` to the drafter loss. Only
    # the MoE MTP head exposes these hooks (the dense head has no router / no-op here).
    _mtp_router_aux = getattr(mtp_module, "_router_aux_enabled", False)
    if _mtp_router_aux:
        mtp_module.reset_router_logits()
        mtp_module.collect_router_logits(True)

    # Partition the supervised anchors across the SP group into contiguous chunks (so
    # they line up with the SP-local ``target_hidden`` slice the base captured).
    # ``partition_mode`` is False when SP is off or the sequence is too short to split.
    # Use the captured slice length as the chunk size (not ceil(total_nnz/sp)) so anchor
    # ownership stays aligned with the base slice even when the packed length was
    # bucketed to a coarser multiple than ``sp_size``.
    own_mask, partition_mode = _partition_positions(
        total_nnz, sp_size, sp_rank, arange, parts=target_hidden.shape[0]
    )
    do_sp = partition_mode and sp_group is not None

    # --- Ulysses SP geometry ---------------------------------------------------
    # Normal SP path: ``target_hidden`` (and next-token embeddings / positions) are this
    # rank's contiguous SP-local slice ``(parts, H)``; the MTP module's Ulysses-aware
    # attention reconstructs the full sequence internally, so the full ``(total_nnz, H)``
    # student activations are never materialized. Loss bookkeeping (anchors / labels /
    # masks) stays on the cheap global index space; only the H-dim activation
    # ``mtp_hidden`` is local, reindexed via ``- local_offset``.
    sp_local = do_sp
    if sp_size > 1 and sp_group is not None and not partition_mode:
        # Degenerate micro-batch shorter than the SP group: gather the local hidden back
        # to the full sequence and fall back to the replicated (non-SP) path.
        from verl.utils.ulysses import gather_outputs_and_unpad

        parts0 = target_hidden.shape[0]
        target_hidden = gather_outputs_and_unpad(
            target_hidden, gather_dim=0, unpad_dim=0, padding_size=max(parts0 * sp_size - total_nnz, 0), group=sp_group
        )
    if sp_local:
        parts = target_hidden.shape[0]
        local_offset = sp_rank * parts
        module_sp_size, module_sp_rank, module_sp_group = sp_size, sp_rank, sp_group
        pos_local = _sp_local_positions(position_ids, total_nnz, parts, sp_size, sp_rank, device)
    else:
        parts = target_hidden.shape[0]
        local_offset = 0
        module_sp_size, module_sp_rank, module_sp_group = 1, 0, None
        pos_local = position_ids

    is_e2e = loss_type in ("e2e_tv", "e2e_gac")
    # The rejection-sampling acceptance metrics (alpha = 1 - d_TV) need a teacher
    # distribution, available for every loss type (incl. ce) when the shared lm_head and
    # base final hidden are provided. It rides the loss's own vocab sweep (see
    # ``_compute_token_loss``), so only ce adds a teacher load. Config-determined, hence
    # identical across SP ranks (keeps the metrics all-reduce aligned).
    has_sampling = lm_head_weight is not None and target_final_hidden is not None
    # Per-depth metric grids (no-grad); per-depth differentiable TV grid for e2e.
    correct_grid = torch.zeros(total_nnz, num_steps, device=device)
    valid_grid = torch.zeros(total_nnz, num_steps, device=device)
    # Per-depth expected acceptance rate alpha = 1 - d_TV(p, q) (no-grad, sampling).
    alpha_grid = torch.zeros(total_nnz, num_steps, device=device) if has_sampling else None
    tv_cols: list[torch.Tensor] = []

    numerator = target_hidden.new_zeros(())
    weight_sum = target_hidden.new_zeros(())
    # Per-depth diagnostics: [loss_sum, ce_sum, correct_sum, count].
    step_stats = torch.zeros(num_steps, 4, device=device)

    prev_hidden = target_hidden
    any_supervised = False
    for d in range(num_steps):
        next_ids = _shift_ids(input_ids, d + 1)
        if sp_local:
            # Next-token ids cross the SP slice boundary, but the full packed ids are
            # cheap (int, no grad) and replicated on every rank, so slice the shifted
            # ids to this rank's chunk and embed only the local slice.
            next_ids = _sp_pad_slice(next_ids, 0, parts, sp_size, sp_rank)
        next_embedding = embed_fn(next_ids)
        mtp_hidden = mtp_module(
            next_embedding=next_embedding,
            target_hidden=prev_hidden,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            position_ids=pos_local,
            # SP context: under Ulysses the module runs on this rank's SP-local slice and
            # its attention all-to-alls reconstruct the full sequence; the MoE block fires
            # its expert-parallel all-to-all on the local tokens (matching the base policy).
            sp_size=module_sp_size,
            sp_rank=module_sp_rank,
            sp_group=module_sp_group,
        )

        label_off = d + 2
        abs_label = arange + label_off
        in_bounds = abs_label < sample_end
        label_indices = abs_label.clamp(max=total_nnz - 1)
        valid_d = in_bounds & (loss_mask[label_indices] > 0.5)
        if own_mask is not None:
            valid_d = valid_d & own_mask
        target_ids_d = input_ids[label_indices]

        keep_idx = torch.nonzero(valid_d, as_tuple=False).flatten()
        decay = 1.0
        if loss_decay_gamma is not None and loss_decay_gamma > 0:
            decay = float(torch.exp(torch.tensor(-d / loss_decay_gamma)))

        if keep_idx.numel() > 0:
            any_supervised = True
            # ``mtp_hidden`` is this rank's SP-local slice; map the global anchor indices
            # into local row indices (``local_offset == 0`` when not SP-local).
            kept_hidden = mtp_hidden.index_select(0, keep_idx - local_offset)
            kept_targets = target_ids_d.index_select(0, keep_idx)
            kept_label_indices = label_indices.index_select(0, keep_idx)
            loss_per_token, pred_correct, ce_per_token, tv_per_token = _compute_token_loss(
                loss_type=loss_type,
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
            )
            if not is_e2e:
                numerator = numerator + decay * loss_per_token.sum()
                weight_sum = weight_sum + decay * loss_per_token.numel()
            with torch.no_grad():
                correct_grid[keep_idx, d] = pred_correct.float()
                valid_grid[keep_idx, d] = 1.0
                step_stats[d, 0] = loss_per_token.detach().float().sum()
                step_stats[d, 1] = ce_per_token.float().sum()
                step_stats[d, 2] = pred_correct.float().sum()
                step_stats[d, 3] = float(loss_per_token.numel())
                if alpha_grid is not None and tv_per_token is not None:
                    # Per-step rejection-sampling acceptance rate alpha = 1 - d_TV(p, q).
                    alpha_grid[keep_idx, d] = (1.0 - tv_per_token.float()).clamp_(0.0, 1.0)
            if is_e2e:
                col = mtp_hidden.new_zeros(total_nnz).index_put((keep_idx,), loss_per_token)
                tv_cols.append(col)
        elif is_e2e:
            tv_cols.append(mtp_hidden.new_zeros(total_nnz))

        # Chain: the next depth consumes this depth's (post-norm) hidden output.
        prev_hidden = mtp_hidden

    # Finalize the router load-balancing aux loss captured across the unrolled depths
    # (kept on-graph so its gradient reaches the MTP router gate).
    router_aux = None
    if _mtp_router_aux:
        router_aux = mtp_module.compute_router_aux_loss()
        mtp_module.collect_router_logits(False)
        mtp_module.reset_router_logits()

    # Non-SP (or replicated) empty micro-batch: safe to early-out with no collective.
    if not any_supervised and not do_sp:
        zero = prev_hidden.sum() * 0.0
        metrics = {"mtp/loss": 0.0, "mtp/ce": 0.0, "mtp/accuracy": 0.0, "mtp/acceptance_length": 1.0}
        if has_sampling:
            metrics["mtp/sampling_accuracy"] = 0.0
            metrics["mtp/sampling_est_acceptance_length"] = 1.0
        if router_aux is not None:
            zero = zero + router_aux
            metrics["mtp/router_aux_loss"] = float(router_aux.detach())
        return zero, metrics

    if is_e2e:
        numerator, weight_sum = _aggregate_e2e_tv(tv_cols, valid_grid, granularity=e2e_tv_reduce_granularity)
    if not any_supervised:
        # This rank's SP slice is empty, but peers may have anchors: keep an
        # on-graph zero numerator (and zero weight) so backward has an op and the
        # all-reduce below stays collective-balanced across the SP group.
        numerator = prev_hidden.sum() * 0.0
        weight_sum = prev_hidden.new_zeros(())

    # Combine over the SP group: the numerator stays local (on-graph); only the
    # weight-sum (no grad) is all-reduced, and the per-rank loss is scaled by
    # sp_size so FSDP's mean over the SP mesh recovers the full-batch gradient.
    if do_sp:
        global_weight_sum = weight_sum.detach().clone()
        dist.all_reduce(global_weight_sum, op=dist.ReduceOp.SUM, group=sp_group)
        loss = float(sp_size) * numerator / (global_weight_sum + 1e-6)
    else:
        loss = numerator / (weight_sum + 1e-6)

    metrics = _build_metrics(
        step_stats, correct_grid, valid_grid, num_steps, sp_group if do_sp else None, alpha_grid=alpha_grid
    )
    if router_aux is not None:
        loss = loss + router_aux
        metrics["mtp/router_aux_loss"] = float(router_aux.detach())
    return loss, metrics


def _aggregate_e2e_tv(tv_cols: list[torch.Tensor], valid_grid: torch.Tensor, granularity: str = "block"):
    """Compose the per-depth TV distances into the multi-step e2e TV loss (Eq. 13).

    ``tv_cols`` holds one ``(total_nnz,)`` differentiable TV vector per depth (zero
    on unsupervised rows); the acceptance chain is anchored at every position whose
    depth-0 step is supervised so the composition matches the rollout draft chain.
    Returns ``(numerator, weight_sum)`` (the numerator on-graph) so the caller can
    apply the same SP all-reduce / scaling path as the per-token losses.

    ``granularity`` mirrors :func:`dflash.online._aggregate_e2e_tv`: ``"block"``
    (default) reduces to a mean over anchor blocks, while ``"token"`` weights each
    anchor block by its contiguous valid-step count ``gamma`` (a no-grad constant),
    yielding a per-step mean that matches the per-token ``ce`` / ``kl`` / ``tv``
    reduction.
    """
    from ..draft_loss import e2e_multi_step_tv

    tv_grid = torch.stack(tv_cols, dim=1)  # (total_nnz, K)
    anchor_mask = valid_grid[:, 0] > 0.5
    if anchor_mask.sum() == 0:
        return tv_grid.sum() * 0.0, tv_grid.new_zeros(())
    tv_anchor = tv_grid[anchor_mask]
    valid_anchor = valid_grid[anchor_mask]
    e2e, gamma = e2e_multi_step_tv(tv_anchor, valid_anchor)
    block_has = (gamma > 0).to(e2e.dtype)
    if granularity == "token":
        weight = gamma.detach() * block_has
    else:
        weight = block_has
    return (e2e * weight).sum(), weight.sum()


def _build_metrics(step_stats, correct_grid, valid_grid, num_steps, sp_group=None, alpha_grid=None):
    """Per-depth accuracy / loss + greedy acceptance length, reduced in one host sync.

    Under SP partitioning each rank only filled its own anchor slice, so the packed
    stat vector is all-reduced (SUM) across ``sp_group`` to report full-batch metrics.

    When ``alpha_grid`` is provided (a teacher distribution is available, i.e. any loss
    type with the shared lm_head + base final hidden) it holds the per-depth
    rejection-sampling acceptance rate ``alpha = 1 - d_TV(p, q)`` (Bebop,
    arXiv:2606.12370). We log the ``sampling_*`` analogues of the greedy metrics: the
    per-depth mean acceptance and an estimated acceptance length that runs the same
    cumulative-product chain on ``alpha`` instead of the hard argmax indicator, i.e.
    ``E[L] = 1 + sum_j prod_{i<=j} alpha_i``. These extra sums ride the same all-reduce;
    ``alpha_grid`` presence is a function of ``loss_type`` so it is identical across SP
    ranks and the packed vector stays aligned.
    """
    has_sampling = alpha_grid is not None
    with torch.no_grad():
        # Greedy acceptance length over anchors whose depth-0 step is supervised.
        accept_terms = torch.cumprod(correct_grid * valid_grid, dim=1)  # (T, K)
        accept_len = 1.0 + accept_terms.sum(dim=1)
        anchor_mask = valid_grid[:, 0]
        acc_num = (accept_len * anchor_mask).sum()
        acc_den = anchor_mask.sum()
        tail = [step_stats.reshape(-1), torch.stack([acc_num, acc_den])]
        if has_sampling:
            # Expected acceptance length under rejection sampling: replace the hard
            # correctness indicator with alpha in the same cumulative-product chain.
            sampling_terms = torch.cumprod(alpha_grid * valid_grid, dim=1)  # (T, K)
            sampling_len = 1.0 + sampling_terms.sum(dim=1)
            s_acc_num = (sampling_len * anchor_mask).sum()
            alpha_sums = (alpha_grid * valid_grid).sum(dim=0)  # (K,) per-depth sum of alpha
            tail.append(torch.cat([alpha_sums, s_acc_num.reshape(1)]))
        packed_t = torch.cat(tail)
        if sp_group is not None:
            dist.all_reduce(packed_t, op=dist.ReduceOp.SUM, group=sp_group)
        packed = packed_t.tolist()

    stats = packed[: num_steps * 4]
    acc_num, acc_den = packed[num_steps * 4], packed[num_steps * 4 + 1]
    total_loss = sum(stats[d * 4 + 0] for d in range(num_steps))
    total_ce = sum(stats[d * 4 + 1] for d in range(num_steps))
    total_cnt = sum(stats[d * 4 + 3] for d in range(num_steps)) or 1.0
    cnt0 = stats[3] or 1.0
    metrics = {
        "mtp/loss": total_loss / total_cnt,
        "mtp/ce": total_ce / total_cnt,
        # Depth-0 accuracy (the next-2 token), comparable to the single-step head.
        "mtp/accuracy": stats[2] / cnt0,
        "mtp/acceptance_length": acc_num / (acc_den or 1.0),
    }
    # Depth d predicts the token (d + 2) ahead.
    for d in range(num_steps):
        cnt = stats[d * 4 + 3] or 1.0
        metrics[f"mtp/acc_next_{d + 2}"] = stats[d * 4 + 2] / cnt
        metrics[f"mtp/loss_next_{d + 2}"] = stats[d * 4 + 0] / cnt

    if has_sampling:
        base = num_steps * 4 + 2
        alpha_sums = packed[base : base + num_steps]
        s_acc_num = packed[base + num_steps]
        # Depth-0 mean acceptance, mirroring ``mtp/accuracy``.
        metrics["mtp/sampling_accuracy"] = alpha_sums[0] / cnt0
        metrics["mtp/sampling_est_acceptance_length"] = s_acc_num / (acc_den or 1.0)
        for d in range(num_steps):
            cnt = stats[d * 4 + 3] or 1.0
            metrics[f"mtp/sampling_acc_next_{d + 2}"] = alpha_sums[d] / cnt
    return metrics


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
):
    """Per-token MTP loss + (argmax-correct, hard-CE, TV) metrics on supervised rows.

    Mirrors the DFlash helper: ``ce`` (without an explicit ``lm_head_weight``)
    keeps the simple ``logits_fn`` cross-entropy path; ``kl`` / ``tv`` distill the
    base next-token distribution read from ``target_final_hidden``.

    Returns ``(loss_per_token, pred_correct, ce_per_token, tv_per_token)``. The last
    entry is the (detached) per-token total-variation distance ``d_TV(p, q)`` between
    the base (teacher ``p``) and draft (student ``q``) next-token distributions, whose
    complement ``1 - d_TV`` is the rejection-sampling per-step acceptance rate (Bebop,
    arXiv:2606.12370). It is emitted for every loss type (``ce`` / ``kl`` / ``tv`` /
    ``e2e_tv``) reusing the loss's own vocab sweep, and is ``None`` only on the legacy
    ``logits_fn`` CE path or when no teacher (``target_final_hidden``) is available.
    """
    from ..draft_loss import compute_token_loss_with_metrics

    if loss_type == "ce" and lm_head_weight is None:
        kept_logits = logits_fn(kept_hidden)
        loss_per_token = F.cross_entropy(kept_logits, kept_targets, reduction="none")
        with torch.no_grad():
            pred_correct = kept_logits.argmax(dim=-1) == kept_targets
            ce_per_token = loss_per_token.detach()
        return loss_per_token, pred_correct, ce_per_token, None

    if lm_head_weight is None:
        raise ValueError(f"mtp loss_type={loss_type!r} requires lm_head_weight to be provided.")

    # Teacher next-token distribution (base final hidden at position p-1). Needed by
    # kl / tv / e2e_tv for the loss, and by the rejection-sampling TV metric for EVERY
    # loss type (incl. ce), so build it whenever the base final hidden is available.
    teacher_hidden = None
    if target_final_hidden is not None:
        teacher_idx = (kept_label_indices - 1).clamp(min=0)
        teacher_hidden = target_final_hidden.index_select(0, teacher_idx).detach()
    if loss_type in ("kl", "tv", "e2e_tv", "gac", "e2e_gac") and teacher_hidden is None:
        raise ValueError(f"mtp loss_type={loss_type!r} requires target_final_hidden (base hidden states).")

    # ``e2e_tv`` -> per-step d_TV, ``e2e_gac`` -> per-step 1 - A_tau; both feed the
    # acceptance chain (Eq. 13) as ``1 - alpha`` via :func:`e2e_multi_step_tv`.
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
        compute_tv=True,
    )
    return loss_per_token, pred_correct, ce_per_token, tv_per_token
