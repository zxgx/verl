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

"""Online DFlash training step for the RL loop.

Given the base policy's (detached) multi-layer hidden states and the token
sequence, this module samples parallel draft blocks, builds the non-causal
DFlash attention mask, runs the draft forward, and computes the decay-weighted
cross-entropy loss plus rich per-position metrics (accuracy / loss at each
``next_N`` position and the estimated acceptance length).

This is a training-time utility (not exported into checkpoints). It is written
generically (the draft body, the noise embedding, and the logit projection are
all injected as arguments) so the block construction / loss can be reused for
other speculative-decoding heads in the future.
"""

from typing import Callable, Optional

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask

    _FLEX_AVAILABLE = True
except ImportError:  # pragma: no cover
    create_block_mask = None
    _FLEX_AVAILABLE = False


def create_dflash_sdpa_mask(anchor_positions, block_keep_mask, S, block_size, device):
    """Dense (B, 1, Q_LEN, KV_LEN) boolean mask for SDPA/eager attention.

    KV layout: [Context (S) | Block_0 | ... | Block_{N-1}].
    Q layout:  [Block_0 | ... | Block_{N-1}].
    """
    B, N = anchor_positions.shape
    Q_LEN = N * block_size
    KV_LEN = S + N * block_size

    q_block_ids = (torch.arange(Q_LEN, device=device) // block_size).view(1, 1, -1, 1)
    kv_indices = torch.arange(KV_LEN, device=device).view(1, 1, 1, -1)

    anchor_expanded = anchor_positions.view(B, 1, N, 1).repeat_interleave(block_size, dim=2)
    mask_context = (kv_indices < S) & (kv_indices < anchor_expanded)

    is_draft = kv_indices >= S
    kv_block_ids = (kv_indices - S) // block_size
    mask_draft = is_draft & (q_block_ids == kv_block_ids)

    valid_block = block_keep_mask.view(B, 1, N, 1).repeat_interleave(block_size, dim=2)
    return (mask_context | mask_draft) & valid_block


def create_dflash_block_mask(anchor_positions, block_keep_mask, S, block_size, device):
    """FlexAttention BlockMask variant (avoids materializing the dense mask)."""
    B, N = anchor_positions.shape
    Q_LEN = N * block_size
    KV_LEN = S + N * block_size

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        safe_q_block_id = q_block_id.clamp(max=N - 1)
        anchor_pos = anchor_positions[b, safe_q_block_id]

        is_context = kv_idx < S
        mask_context = is_context & (kv_idx < anchor_pos)

        is_draft = kv_idx >= S
        kv_block_id = (kv_idx - S) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)

        is_valid_block = block_keep_mask[b, safe_q_block_id]
        in_bounds = q_block_id < N
        return (mask_context | mask_draft) & is_valid_block & in_bounds

    return create_block_mask(dflash_mask_mod, B=B, H=None, Q_LEN=Q_LEN, KV_LEN=KV_LEN, device=device)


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


def _sample_anchor_positions(seq_len, loss_mask, block_size, num_anchors, device):
    """Randomly sample anchor positions per sample; returns (anchors, keep_mask)."""
    bsz = loss_mask.shape[0]
    max_anchor = max(seq_len - block_size, 0)

    valid = loss_mask[:, : max_anchor + 1] > 0.5
    valid_counts = valid.sum(dim=1)
    max_n = min(num_anchors, int(valid_counts.max().item()))
    if max_n <= 0:
        return None, None

    indices = torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
    masked_indices = torch.where(valid, indices, torch.tensor(seq_len + 1, device=device))

    random_vals = torch.rand(bsz, max_anchor + 1, device=device)
    random_vals = torch.where(valid, random_vals, torch.tensor(2.0, device=device))

    _, sorted_idx = random_vals.sort(dim=1)
    gathered = torch.gather(masked_indices, 1, sorted_idx)
    anchors = gathered[:, :max_n].sort(dim=1).values

    keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < valid_counts.unsqueeze(1).clamp(max=max_n)
    anchors = torch.where(keep_mask, anchors, torch.tensor(0, dtype=torch.long, device=device))
    return anchors, keep_mask


def _create_noise_embed(embed_fn, mask_token_id, input_ids, anchor_positions, block_keep_mask, block_size):
    bsz, seq_len = input_ids.shape
    n = anchor_positions.shape[1]
    device = input_ids.device

    noise_ids = torch.full((bsz, n * block_size), mask_token_id, dtype=torch.long, device=device)
    block_starts = (torch.arange(n, device=device) * block_size).unsqueeze(0).expand(bsz, -1)

    valid_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
    anchor_tokens = torch.gather(input_ids, 1, valid_anchor_positions)
    flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n)
    noise_ids[flat_batch_idx, block_starts] = torch.where(
        block_keep_mask, anchor_tokens, torch.tensor(mask_token_id, dtype=torch.long, device=device)
    )
    return embed_fn(noise_ids)


def dflash_train_forward(
    draft_transformer,
    input_ids: torch.Tensor,
    target_hidden: torch.Tensor,
    loss_mask: torch.Tensor,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    mask_token_id: int,
    block_size: int,
    num_anchors: int,
    loss_decay_gamma: Optional[float],
    attention_backend: str = "sdpa",
):
    """Run one parallel-block DFlash training forward.

    Args:
        draft_transformer: a :class:`DFlashDraftTransformer` mapping
            ``(position_ids, noise_embedding, target_hidden, attention_mask)`` to
            the final draft hidden states.
        input_ids: ``(B, S)`` padded token ids.
        target_hidden: ``(B, S, L*H)`` detached concat of base hidden states.
        loss_mask: ``(B, S)`` float mask, 1 on trainable (response) tokens.
        embed_fn: maps ``(B, T)`` ids to ``(B, T, H)`` noise embeddings. Should be
            gradient-isolated from the base policy (e.g. base embed under no_grad).
        logits_fn: maps draft hidden ``(B, T, H)`` to logits ``(B, T, V)``. Should
            propagate gradient to the hidden states only (e.g. base lm_head weight
            detached), keeping the base policy isolated.
        mask_token_id: the [MASK] token id used to fill draft block positions.
        block_size: speculative block length ``B_blk``.
        num_anchors: max parallel draft blocks per sample.
        loss_decay_gamma: exponential position decay (None disables).
        attention_backend: "flex_attention" or "sdpa"/"eager".

    Returns:
        ``(loss, metrics)``. ``loss`` is a scalar tensor (mean decay-weighted CE);
        ``metrics`` is a dict of python floats. Returns ``(None, {})`` if no valid
        anchor could be sampled for this micro-batch.
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    assert mask_token_id is not None, "DFlash draft config must define dflash_config.mask_token_id"

    anchor_positions, block_keep_mask = _sample_anchor_positions(
        seq_len, loss_mask, block_size, num_anchors, device
    )
    if anchor_positions is None:
        return None, {}

    noise_embedding = _create_noise_embed(
        embed_fn, mask_token_id, input_ids, anchor_positions, block_keep_mask, block_size
    )

    context_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
    offsets = torch.arange(block_size, device=device).view(1, 1, -1)
    draft_position_ids = (anchor_positions.unsqueeze(-1) + offsets).view(bsz, -1)
    full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

    if attention_backend == "flex_attention" and _FLEX_AVAILABLE:
        attn_mask = create_dflash_block_mask(anchor_positions, block_keep_mask, seq_len, block_size, device)
    else:
        attn_mask = create_dflash_sdpa_mask(anchor_positions, block_keep_mask, seq_len, block_size, device)

    last_hidden = draft_transformer(
        position_ids=full_position_ids,
        noise_embedding=noise_embedding,
        target_hidden=target_hidden,
        attention_mask=attn_mask,
    )
    logits = logits_fn(last_hidden)  # (B, N*block_size, V)
    n_blocks = anchor_positions.shape[1]

    # Labels: block position k predicts input_ids[anchor + k].
    label_offsets = torch.arange(0, block_size, device=device).view(1, 1, -1)
    label_indices = anchor_positions.unsqueeze(-1) + label_offsets  # (B, N, block_size)
    valid_label_mask = label_indices < seq_len
    safe_label_indices = label_indices.clamp(max=seq_len - 1)
    target_ids = torch.gather(
        input_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
    )  # (B, N, block_size)

    # Eval mask (binary, no decay): block valid * in-bounds * exclude anchor (k=0) * response token.
    pos_in_block = torch.arange(block_size, device=device).view(1, 1, -1)
    eval_mask = block_keep_mask.unsqueeze(-1).expand(-1, -1, block_size).float()
    eval_mask = eval_mask * valid_label_mask.float()
    eval_mask = eval_mask * (pos_in_block > 0).float()
    gathered_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
    )
    eval_mask = eval_mask * gathered_loss_mask  # (B, N, block_size)

    weight_mask = eval_mask.clone()
    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        k = torch.arange(block_size, device=device).view(1, 1, -1)
        decay = torch.exp(-(k - 1).clamp(min=0).float() / loss_decay_gamma)
        weight_mask = weight_mask * decay

    logits_3d = logits.view(bsz, n_blocks, block_size, -1)
    flat_logits = logits_3d.reshape(-1, logits_3d.size(-1))
    flat_targets = target_ids.reshape(-1)
    flat_weights = weight_mask.reshape(-1)

    loss_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    loss = (loss_per_token * flat_weights).sum() / (flat_weights.sum() + 1e-6)

    metrics: dict[str, float] = {}
    with torch.no_grad():
        pred_ids = torch.argmax(flat_logits, dim=-1).view(bsz, n_blocks, block_size)
        loss_per_token_3d = loss_per_token.view(bsz, n_blocks, block_size)
        correct = (pred_ids == target_ids) & (eval_mask > 0.5)

        # Overall (matches the SpecForge-reported metrics).
        denom = eval_mask.sum().clamp(min=1.0)
        metrics["dflash/accuracy"] = (correct.sum().float() / denom).item()
        metrics["dflash/loss"] = ((loss_per_token_3d * eval_mask).sum() / denom).item()

        # Per next_N metrics. Draft position k (1..block_size-1) -> next_{k+1}.
        for k in range(1, block_size):
            mk = eval_mask[:, :, k]
            dk = mk.sum().clamp(min=1.0)
            metrics[f"dflash/acc_next_{k + 1}"] = (
                ((pred_ids[:, :, k] == target_ids[:, :, k]) & (mk > 0.5)).sum().float() / dk
            ).item()
            metrics[f"dflash/loss_next_{k + 1}"] = ((loss_per_token_3d[:, :, k] * mk).sum() / dk).item()

        # Acceptance length: 1 bonus (base token) + consecutive matched draft tokens.
        # match_k requires the position to be a valid label; invalid breaks the chain.
        match = ((pred_ids == target_ids) & valid_label_mask)[:, :, 1:].float()  # (B, N, block_size-1)
        accepted = match.cumprod(dim=-1).sum(dim=-1)  # (B, N)
        block_valid = block_keep_mask.float()
        accept_len = ((1.0 + accepted) * block_valid).sum() / block_valid.sum().clamp(min=1.0)
        metrics["dflash/acceptance_length"] = accept_len.item()

    return loss, metrics


@torch.no_grad()
def compute_base_next1_metrics(
    base_logits_flat: torch.Tensor,
    input_ids_flat: torch.Tensor,
    loss_mask_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> dict[str, float]:
    """Base-model ``next_1`` accuracy + loss over packed (rmpad) logits.

    ``next_1`` is the base policy's own next-token prediction at the same anchor
    population the draft trains on (response tokens with room for a full block).
    """
    device = base_logits_flat.device
    valid = loss_mask_flat.clone()
    for i in range(cu_seqlens.numel() - 1):
        s = int(cu_seqlens[i].item())
        e = int(cu_seqlens[i + 1].item())
        valid[max(e - block_size, s):e] = 0.0
    if valid[:-1].sum() < 0.5:
        return {}

    pred = base_logits_flat.argmax(dim=-1)  # (total_nnz,)
    valid_pred = valid[:-1]
    denom = valid_pred.sum().clamp(min=1.0)
    correct = (pred[:-1] == input_ids_flat[1:]).float() * valid_pred
    ce = F.cross_entropy(base_logits_flat[:-1].float(), input_ids_flat[1:], reduction="none")
    return {
        "dflash/acc_next_1": (correct.sum() / denom).item(),
        "dflash/loss_next_1": ((ce * valid_pred).sum() / denom).item(),
    }
