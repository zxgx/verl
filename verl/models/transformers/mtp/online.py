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
``tv`` behave identically across the two speculative heads. Under Ulysses SP the
caller gathers the base hidden states to the full sequence, so the MTP forward is
run replicated on every SP rank (it is a single small layer); the scalar loss is
identical across the SP group, so FSDP's mean reduction over the
``dp_shard x sp`` mesh recovers the single-rank gradient.
"""

from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _packed_sample_geometry(cu_seqlens: torch.Tensor, total_nnz: int, device):
    """Per-token (relative position, sample length, absolute sample end)."""
    lens = cu_seqlens.diff()
    seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
    seg_len = torch.repeat_interleave(lens, lens)
    sample_end = torch.repeat_interleave(cu_seqlens[1:], lens)
    rel_pos = torch.arange(total_nnz, device=device) - seg_start
    return rel_pos, seg_len, sample_end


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
    loss_temperature: float = 1.0,
    loss_teacher_temperature: float = 1.0,
    loss_backend: str = "chunked",
    loss_chunk_size: int = 1024,
    sp_group: Optional[dist.ProcessGroup] = None,
):
    """Run one packed MTP training forward + loss, unrolled over ``num_steps`` depths.

    Args:
        mtp_module: the trainable :class:`Qwen3_5MTPModule`.
        input_ids: ``(total_nnz,)`` packed token ids (full sequence).
        target_hidden: ``(total_nnz, H)`` detached base post-final-norm hidden.
        loss_mask: ``(total_nnz,)`` float mask, 1 on response tokens.
        cu_seqlens: ``(bsz + 1,)`` packed sample boundaries.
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
        sp_group: unused for the loss math (kept for symmetry / future use); the
            forward is replicated across the SP group.

    Returns:
        ``(loss, metrics)``; a zeroed loss + default metrics when no position is
        supervised at any depth.
    """
    device = input_ids.device
    total_nnz = input_ids.shape[0]
    max_seqlen = int(cu_seqlens.diff().max().item()) if cu_seqlens.numel() > 1 else total_nnz
    num_steps = max(int(num_steps), 1)
    arange = torch.arange(total_nnz, device=device)
    rel_pos, seg_len, _sample_end = _packed_sample_geometry(cu_seqlens, total_nnz, device)

    is_e2e = loss_type == "e2e_tv"
    # Per-depth metric grids (no-grad); per-depth differentiable TV grid for e2e.
    correct_grid = torch.zeros(total_nnz, num_steps, device=device)
    valid_grid = torch.zeros(total_nnz, num_steps, device=device)
    tv_cols: list[torch.Tensor] = []

    numerator = target_hidden.new_zeros(())
    weight_sum = target_hidden.new_zeros(())
    # Per-depth diagnostics: [loss_sum, ce_sum, correct_sum, count].
    step_stats = torch.zeros(num_steps, 4, device=device)

    prev_hidden = target_hidden
    any_supervised = False
    for d in range(num_steps):
        next_ids = _shift_ids(input_ids, d + 1)
        next_embedding = embed_fn(next_ids)
        mtp_hidden = mtp_module(
            next_embedding=next_embedding,
            target_hidden=prev_hidden,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            position_ids=position_ids,
        )

        label_off = d + 2
        label_indices = (arange + label_off).clamp(max=total_nnz - 1)
        in_bounds = rel_pos < (seg_len - label_off)
        valid_d = in_bounds & (loss_mask[label_indices] > 0.5)
        target_ids_d = input_ids[label_indices]

        keep_idx = torch.nonzero(valid_d, as_tuple=False).flatten()
        decay = 1.0
        if loss_decay_gamma is not None and loss_decay_gamma > 0:
            decay = float(torch.exp(torch.tensor(-d / loss_decay_gamma)))

        if keep_idx.numel() > 0:
            any_supervised = True
            kept_hidden = mtp_hidden.index_select(0, keep_idx)
            kept_targets = target_ids_d.index_select(0, keep_idx)
            kept_label_indices = label_indices.index_select(0, keep_idx)
            loss_per_token, pred_correct, ce_per_token = _compute_token_loss(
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
            if is_e2e:
                col = mtp_hidden.new_zeros(total_nnz).index_put((keep_idx,), loss_per_token)
                tv_cols.append(col)
        elif is_e2e:
            tv_cols.append(mtp_hidden.new_zeros(total_nnz))

        # Chain: the next depth consumes this depth's (post-norm) hidden output.
        prev_hidden = mtp_hidden

    if not any_supervised:
        zero = prev_hidden.sum() * 0.0
        return zero, {"mtp/loss": 0.0, "mtp/ce": 0.0, "mtp/accuracy": 0.0, "mtp/acceptance_length": 1.0}

    if is_e2e:
        loss = _aggregate_e2e_tv(tv_cols, valid_grid)
    else:
        loss = numerator / (weight_sum + 1e-6)

    metrics = _build_metrics(step_stats, correct_grid, valid_grid, num_steps)
    return loss, metrics


def _aggregate_e2e_tv(tv_cols: list[torch.Tensor], valid_grid: torch.Tensor) -> torch.Tensor:
    """Compose the per-depth TV distances into the multi-step e2e TV loss (Eq. 13).

    ``tv_cols`` holds one ``(total_nnz,)`` differentiable TV vector per depth (zero
    on unsupervised rows); the acceptance chain is anchored at every position whose
    depth-0 step is supervised so the composition matches the rollout draft chain.
    """
    from ..draft_loss import e2e_multi_step_tv

    tv_grid = torch.stack(tv_cols, dim=1)  # (total_nnz, K)
    anchor_mask = valid_grid[:, 0] > 0.5
    if anchor_mask.sum() == 0:
        return tv_grid.sum() * 0.0
    tv_anchor = tv_grid[anchor_mask]
    valid_anchor = valid_grid[anchor_mask]
    e2e, gamma = e2e_multi_step_tv(tv_anchor, valid_anchor)
    block_has = (gamma > 0).to(e2e.dtype)
    return (e2e * block_has).sum() / (block_has.sum() + 1e-6)


def _build_metrics(step_stats, correct_grid, valid_grid, num_steps):
    """Per-depth accuracy / loss + greedy acceptance length, reduced in one host sync."""
    with torch.no_grad():
        # Greedy acceptance length over anchors whose depth-0 step is supervised.
        accept_terms = torch.cumprod(correct_grid * valid_grid, dim=1)  # (T, K)
        accept_len = 1.0 + accept_terms.sum(dim=1)
        anchor_mask = valid_grid[:, 0]
        acc_num = (accept_len * anchor_mask).sum()
        acc_den = anchor_mask.sum()
        packed = torch.cat([step_stats.reshape(-1), torch.stack([acc_num, acc_den])]).tolist()

    stats = packed[: num_steps * 4]
    acc_num, acc_den = packed[-2], packed[-1]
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
    """Per-token MTP loss + (argmax-correct, hard-CE) metrics on supervised rows.

    Mirrors the DFlash helper: ``ce`` (without an explicit ``lm_head_weight``)
    keeps the simple ``logits_fn`` cross-entropy path; ``kl`` / ``tv`` distill the
    base next-token distribution read from ``target_final_hidden``.
    """
    from ..draft_loss import compute_token_loss, student_argmax_and_ce

    if loss_type == "ce" and lm_head_weight is None:
        kept_logits = logits_fn(kept_hidden)
        loss_per_token = F.cross_entropy(kept_logits, kept_targets, reduction="none")
        with torch.no_grad():
            pred_correct = kept_logits.argmax(dim=-1) == kept_targets
            ce_per_token = loss_per_token.detach()
        return loss_per_token, pred_correct, ce_per_token

    if lm_head_weight is None:
        raise ValueError(f"mtp loss_type={loss_type!r} requires lm_head_weight to be provided.")

    teacher_hidden = None
    if loss_type in ("kl", "tv", "e2e_tv"):
        if target_final_hidden is None:
            raise ValueError(f"mtp loss_type={loss_type!r} requires target_final_hidden (base hidden states).")
        teacher_idx = (kept_label_indices - 1).clamp(min=0)
        teacher_hidden = target_final_hidden.index_select(0, teacher_idx).detach()

    per_token_loss_type = "tv" if loss_type == "e2e_tv" else loss_type
    loss_per_token = compute_token_loss(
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
    )
    pred_correct, ce_per_token = student_argmax_and_ce(kept_hidden, lm_head_weight, kept_targets, loss_chunk_size)
    return loss_per_token, pred_correct, ce_per_token
