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

"""Trainable Qwen3.5 MTP (Multi-Token Prediction) module.

This is the FSDP-shardable body of the native Qwen3.5 MTP head. Its parameter
names match the ``mtp.*`` block stored in the Qwen3.5 checkpoint (and expected by
vLLM's :class:`Qwen3_5MultiTokenPredictor`):

    fc                       Linear(2H -> H, no bias)
    pre_fc_norm_embedding    RMSNorm(H)
    pre_fc_norm_hidden       RMSNorm(H)
    layers.{i}.input_layernorm / post_attention_layernorm    RMSNorm(H)
    layers.{i}.self_attn.{q,k,v,o}_proj / q_norm / k_norm     (gated attention)
    layers.{i}.mlp.{gate,up,down}_proj                        SwiGLU MLP
    norm                     RMSNorm(H)

It owns **no** ``embed_tokens`` / ``lm_head``: during RL it shares the base
policy's embedding (the monkey-patch feeds it a precomputed, gradient-isolated
``next_embedding``) and projects the MTP hidden states with the base (detached)
``lm_head`` weight, exactly mirroring DFlash. The MTP head consumes the base
model's **post-final-norm** hidden states (the same tensor vLLM passes as
``target_hidden_states`` -- see ``Qwen3NextModel.forward`` which returns the
post-``norm`` hidden, and ``gpu_model_runner`` which forwards it unchanged because
Qwen3.5 defines no ``get_mtp_target_hidden_states`` override).

The attention is causal over the packed (remove-padding) sequence and is run with
``flash_attn_varlen_func`` so no dense ``(S, S)`` mask is materialized. RoPE /
RMSNorm / MLP / partial-rotary handling are reused verbatim from the installed
``transformers`` Qwen3.5 implementation so the math matches the trained weights.
"""

from typing import Callable, Optional

import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5MLP,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

__all__ = ["Qwen3_5MTPModule", "Qwen3_5MoeMTPModule"]


def _repeat_kv_packed(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads on packed ``(T, n_kv, head_dim)`` -> ``(T, n_kv * n_rep, head_dim)``."""
    if n_rep == 1:
        return x
    t, n_kv, hd = x.shape
    return x[:, :, None, :].expand(t, n_kv, n_rep, hd).reshape(t, n_kv * n_rep, hd)


def _flash_varlen_core(q, k, v, cu_seqlens, max_seqlen, scaling):
    """Causal varlen attention over packed tokens via flash-attn (GPU).

    ``q`` is ``(T, n_heads, head_dim)``; ``k`` / ``v`` are ``(T, n_kv, head_dim)``.
    Returns ``(T, n_heads, head_dim)``.
    """
    from flash_attn import flash_attn_varlen_func

    # flash-attn requires int32 cu_seqlens; the engine passes int64 nested-tensor
    # offsets (``input_ids.offsets()``), so coerce defensively.
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)

    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        softmax_scale=scaling,
        causal=True,
    )


def _eager_varlen_core(q, k, v, cu_seqlens, max_seqlen, scaling):
    """Reference eager causal varlen attention (CPU / no flash-attn).

    Same contract as :func:`_flash_varlen_core`. Used as the CPU fallback so the
    packed MTP attention -- including the Ulysses all-to-all path -- is unit-testable
    without a GPU; numerically equivalent to flash for the causal softmax.
    """
    del max_seqlen
    n_heads, n_kv = q.shape[1], k.shape[1]
    if n_heads != n_kv:
        k = _repeat_kv_packed(k, n_heads // n_kv)
        v = _repeat_kv_packed(v, n_heads // n_kv)
    out = torch.empty_like(q)
    bounds = cu_seqlens.tolist()
    for i in range(len(bounds) - 1):
        s, e = int(bounds[i]), int(bounds[i + 1])
        if e <= s:
            continue
        qi = q[s:e].transpose(0, 1).float()  # (n_heads, L, hd)
        ki = k[s:e].transpose(0, 1).float()
        vi = v[s:e].transpose(0, 1).float()
        scores = torch.matmul(qi, ki.transpose(-1, -2)) * scaling  # (n_heads, L, L)
        length = e - s
        causal = torch.triu(torch.ones(length, length, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[s:e] = torch.matmul(probs, vi).transpose(0, 1).to(out.dtype)
    return out


def _core_varlen_attention(q, k, v, cu_seqlens, max_seqlen, scaling):
    """Dispatch packed varlen attention: flash on CUDA, eager elsewhere."""
    if q.is_cuda:
        return _flash_varlen_core(q, k, v, cu_seqlens, max_seqlen, scaling)
    return _eager_varlen_core(q, k, v, cu_seqlens, max_seqlen, scaling)


def _ulysses_attention(q, k, v, cu_seqlens, max_seqlen, scaling, sp_size=1, sp_group=None):
    """Ulysses sequence-parallel wrapper around packed causal varlen attention.

    ``q`` / ``k`` / ``v`` are this rank's **SP-local** packed projections (rotary
    already applied) of shape ``(local_nnz, n_heads | n_kv, head_dim)``. With SP off
    this is a plain causal varlen attention. With SP on, it mirrors the base policy's
    Ulysses attention (``verl.models.transformers.monkey_patch``):

    1. ``repeat_kv`` so the KV-head count is divisible by ``sp_size`` (matches the
       base's ``max(sp // n_kv, 1)`` rule so flash still sees a valid GQA layout).
    2. ``gather_seq_scatter_heads``: all-to-all that gathers the full sequence and
       scatters the head dim -> ``(total_nnz, n_heads / sp, head_dim)``. Passing
       ``unpadded_dim_size=total_nnz`` trims the SP pad so the flash call runs on the
       exact global packed sequence with the unsliced ``cu_seqlens`` (no padded varlen
       bookkeeping needed).
    3. causal varlen attention over the full sequence (this rank owns a head subset).
    4. ``gather_heads_scatter_seq``: inverse all-to-all back to ``(local_nnz, n_heads,
       head_dim)``.

    Because rotary is applied to the local slice *before* the all-to-all and each
    rank's local positions are its true global positions, the gathered q/k carry the
    correct global RoPE. The all-to-alls are autograd-aware, so the SP gradient is
    exact; the ``sp_size`` loss scaling in :func:`online.mtp_train_forward` then makes
    FSDP's mean over the SP mesh recover the single-rank full-batch gradient (same as
    the base policy).

    The round trip keys off the caller's **local slice length** (``local_nnz``): the
    gathered sequence is ``local_nnz * sp_size`` and the inverse scatter returns exactly
    ``local_nnz`` rows. This keeps the geometry aligned with the base policy's SP slice
    even when the packed length was *bucketed* (padded to a coarser multiple than
    ``sp_size`` to curb kernel recompilation), in which case ``local_nnz * sp_size``
    exceeds the real ``cu_seqlens[-1]``. The extra pad tail is isolated as a trailing
    varlen segment so it never attends to (or from) real tokens; its rows are masked out
    of the loss downstream.
    """
    if sp_size <= 1 or sp_group is None:
        return _core_varlen_attention(q, k, v, cu_seqlens, max_seqlen, scaling)

    from verl.utils.ulysses import gather_heads_scatter_seq, gather_seq_scatter_heads

    local_nnz = q.shape[0]
    padded_total = local_nnz * sp_size  # full gathered length (>= real total under bucketing)
    real_total = int(cu_seqlens[-1].item())
    n_kv = k.shape[1]
    repeats = max(sp_size // n_kv, 1)
    if repeats > 1:
        k = _repeat_kv_packed(k, repeats)
        v = _repeat_kv_packed(v, repeats)
    if q.shape[1] % sp_size != 0 or k.shape[1] % sp_size != 0:
        raise ValueError(
            f"Ulysses SP requires the (possibly kv-repeated) head counts to be divisible by sp_size={sp_size}: "
            f"got n_heads={q.shape[1]}, n_kv={k.shape[1]}."
        )
    # Isolate the SP/bucket pad tail [real_total, padded_total) as its own causal
    # segment so flash never mixes it with real tokens (mirrors the base model).
    if padded_total > real_total:
        cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_tensor([padded_total])])
        max_seqlen = max(int(max_seqlen), padded_total - real_total)
    # (local_nnz, H, hd) -> (padded_total, H/sp, hd). unpadded_dim_size=0 keeps the full
    # gathered length (no trim), so the pad tail survives for the inverse scatter.
    q = gather_seq_scatter_heads(q, seq_dim=0, head_dim=1, group=sp_group)
    k = gather_seq_scatter_heads(k, seq_dim=0, head_dim=1, group=sp_group)
    v = gather_seq_scatter_heads(v, seq_dim=0, head_dim=1, group=sp_group)
    attn = _core_varlen_attention(q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens, max_seqlen, scaling)
    # (padded_total, H/sp, hd) -> (local_nnz, H, hd)
    attn = gather_heads_scatter_seq(attn, head_dim=1, seq_dim=0, group=sp_group)
    return attn


class Qwen3_5MTPAttention(nn.Module):
    """Gated causal self-attention matching ``Qwen3_5Attention`` (packed / varlen)."""

    def __init__(self, config, rms_norm_cls=Qwen3_5RMSNorm) -> None:
        super().__init__()
        self.config = config
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        bias = getattr(config, "attention_bias", False)
        # attn_output_gate: q_proj emits 2x so it can be split into query + gate.
        self.attn_output_gate = getattr(config, "attn_output_gate", True)
        q_out = self.num_heads * self.head_dim * (2 if self.attn_output_gate else 1)
        self.q_proj = nn.Linear(config.hidden_size, q_out, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        # ``rms_norm_cls`` is the base policy's RMSNorm (OpSlot-guarded) when the
        # engine set ``rms_norm_implementation`` so the head is accelerated too.
        self.q_norm = rms_norm_cls(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = rms_norm_cls(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen, sp_size=1, sp_group=None):
        # ``hidden_states`` is this rank's SP-local slice ``(local_nnz, H)``; rotary is
        # applied to the local slice (its positions are the true global positions) and
        # the Ulysses all-to-all in ``_ulysses_attention`` reconstructs the full
        # sequence for the causal attention before scattering back to local.
        local_nnz = hidden_states.shape[0]
        if self.attn_output_gate:
            q, gate = torch.chunk(
                self.q_proj(hidden_states).view(local_nnz, self.num_heads, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(local_nnz, self.num_heads * self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(local_nnz, self.num_heads, self.head_dim)
            gate = None
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(hidden_states).view(local_nnz, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(local_nnz, self.num_kv_heads, self.head_dim)

        cos, sin = position_embeddings
        # apply_rotary_pos_emb expects (B, n_heads, S, D) + cos/sin (B, S, rot).
        q, k = apply_rotary_pos_emb(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), cos, sin, unsqueeze_dim=1
        )
        q = q.squeeze(0).transpose(0, 1).contiguous()
        k = k.squeeze(0).transpose(0, 1).contiguous()

        attn = _ulysses_attention(
            q, k, v.contiguous(), cu_seqlens, max_seqlen, self.scaling, sp_size=sp_size, sp_group=sp_group
        )
        attn = attn.reshape(local_nnz, self.num_heads * self.head_dim)
        if gate is not None:
            attn = attn * torch.sigmoid(gate)
        return self.o_proj(attn)


class Qwen3_5MTPLayer(nn.Module):
    """One MTP decoder layer (matches ``Qwen3_5DecoderLayer`` full-attention)."""

    def __init__(self, config, rms_norm_cls=Qwen3_5RMSNorm) -> None:
        super().__init__()
        self.self_attn = Qwen3_5MTPAttention(config, rms_norm_cls=rms_norm_cls)
        self.mlp = Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen, sp_size=1, sp_rank=0, sp_group=None):
        del sp_rank  # dense MLP is per-token; only the attention needs the SP context.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, position_embeddings, cu_seqlens, max_seqlen, sp_size=sp_size, sp_group=sp_group
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3_5MTPModule(nn.Module):
    """Trainable Qwen3.5 MTP body (no ``embed_tokens`` / ``lm_head``).

    ``forward`` runs on the *packed* (remove-padding) sequence and returns the
    final MTP hidden states ``(total_nnz, H)``. The caller projects them with the
    shared base ``lm_head`` to predict the token two positions ahead.
    """

    def __init__(self, config, base_norm_cls=None) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1) or 1
        # Source RMSNorm from the base policy's (OpSlot-guarded) class when it is a
        # verified drop-in, so ``rms_norm_implementation=liger_kernel`` accelerates
        # the dense MTP head exactly like the target model; else use stock HF.
        rms_norm_cls = base_norm_cls if base_norm_cls is not None else Qwen3_5RMSNorm
        self._rms_norm_cls = rms_norm_cls
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.pre_fc_norm_embedding = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [Qwen3_5MTPLayer(config, rms_norm_cls=rms_norm_cls) for _ in range(self.num_mtp_layers)]
        )
        self.norm = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)

    def init_weights(self) -> None:
        """Randomly (re)initialize the MTP head for training from scratch.

        Mirrors ``transformers`` ``Qwen3_5PreTrainedModel._init_weights``: Linear
        weights/biases ~ ``normal_(0, initializer_range)`` and RMSNorm weights set
        to ones. Used when no ``mtp.*`` warm-start weights are loaded so the head
        starts from a sensible distribution rather than PyTorch's default
        Kaiming-uniform Linear init.
        """
        std = getattr(self.config, "initializer_range", 0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, self._rms_norm_cls):
                module.weight.data.fill_(1.0)

    def _build_position_embeddings(self, hidden_states, position_ids, total_nnz):
        """Compute (cos, sin) for the packed sequence from (m)RoPE position ids."""
        device = hidden_states.device
        if position_ids is None:
            pos = torch.arange(total_nnz, device=device).view(1, total_nnz)
        else:
            pos = position_ids
            if pos.dim() == 1:
                pos = pos.view(1, total_nnz)
            elif pos.dim() == 2 and pos.shape[0] in (3, 4):
                # mRoPE grids packed as (n_grid, total_nnz); drop the text row when
                # the full [text, t, h, w] layout is present, matching
                # Qwen3_5TextModel.forward, then add the batch axis -> (3, 1, T).
                pos = pos[1:] if pos.shape[0] == 4 else pos
                pos = pos.unsqueeze(1)
            else:
                pos = pos.reshape(1, total_nnz)
        return self.rotary_emb(hidden_states, pos)

    def forward(
        self,
        next_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_ids: Optional[torch.Tensor] = None,
        sp_size: int = 1,
        sp_rank: int = 0,
        sp_group=None,
    ) -> torch.Tensor:
        # ``target_hidden`` / ``next_embedding`` / ``position_ids`` are this rank's
        # SP-local slice; the layer's Ulysses attention reconstructs the full sequence
        # internally, so only the local slice is materialized here.
        local_nnz = target_hidden.shape[0]
        embed = self.pre_fc_norm_embedding(next_embedding)
        hidden = self.pre_fc_norm_hidden(target_hidden)
        hidden_states = self.fc(torch.cat([embed, hidden], dim=-1))

        position_embeddings = self._build_position_embeddings(hidden_states, position_ids, local_nnz)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, position_embeddings, cu_seqlens, max_seqlen,
                sp_size=sp_size, sp_rank=sp_rank, sp_group=sp_group,
            )
        return self.norm(hidden_states)


# =============================================================================
# Qwen3.5-MoE MTP head
# =============================================================================
#
# The Qwen3.5-MoE checkpoint stores the native ``mtp.*`` block as a *sparse*
# decoder layer: a full-attention block (identical in structure to the dense
# ``Qwen3_5MTPAttention`` -- gated ``q_proj``, head-dim ``q/k_norm``, partial
# RoPE) followed by a sparse MoE MLP (``gate`` router + per-expert ``experts.*``
# + ``shared_expert`` + ``shared_expert_gate``). The only architectural
# difference from the dense head is the MLP. To make the MoE MTP head
# expert-parallel (and so it can run under the *same* fused MoE kernel +
# EP all-to-all as the base policy), the sparse MLP class is *injected* from
# VeOmni's patched modeling file (``Qwen3_5MoeSparseMoeBlock``) rather than
# re-implemented here -- its experts are stored as the fused 3D
# ``gate_up_proj`` / ``down_proj`` parameters that VeOmni's ``ParallelPlan``
# shards along the expert dim. The norms / rotary are sourced from the
# ``transformers`` MoE modeling file so the RoPE / RMSNorm (``1 + weight``)
# math matches the trained weights.


def _import_moe_primitives(moe_block_cls=None):
    """Import the Qwen3.5-MoE norm / rotary primitives (lazy; GPU-only deps).

    Prefer the VeOmni *generated* modeling module that the base's ``moe_block_cls``
    is defined in: its ``Qwen3_5MoeRMSNorm.forward`` carries the ``veomni_rms_norm``
    OpSlot guard, so the MTP head's RMSNorm is dispatched to the fused Liger kernel by
    the *same* ``rms_norm_implementation`` binding that patches the target model (the
    slot is a module global already bound by ``_bind_veomni_ops`` at model build). Fall
    back to the stock HF primitives when the generated module can't be resolved (e.g.
    unit-test stubs, non-VeOmni engines).

    Rotary is deliberately the HF impl for Qwen3.5 (partial rotary + interleaved mRoPE);
    VeOmni does NOT Liger-patch rotary for this family (it would apply RoPE to the full
    head_dim and produce NaNs), so the generated ``apply_rotary_pos_emb`` is an
    unmodified copy of HF's -- the MTP head already matches the target either way.
    """
    if moe_block_cls is not None:
        try:
            import importlib

            gen = importlib.import_module(moe_block_cls.__module__)
            rms = getattr(gen, "Qwen3_5MoeRMSNorm", None)
            rotary = getattr(gen, "Qwen3_5MoeTextRotaryEmbedding", None)
            apply_fn = getattr(gen, "apply_rotary_pos_emb", None)
            if rms is not None and rotary is not None and apply_fn is not None:
                return rms, rotary, apply_fn
        except Exception:
            pass

    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    return Qwen3_5MoeRMSNorm, Qwen3_5MoeTextRotaryEmbedding, apply_rotary_pos_emb


class Qwen3_5MoeMTPAttention(nn.Module):
    """Gated causal self-attention for the MoE MTP layer (packed / varlen).

    Structurally identical to :class:`Qwen3_5MTPAttention` (gated ``q_proj``,
    head-dim ``q/k_norm``, partial RoPE, sigmoid output gate) but built from the
    Qwen3.5-MoE primitives so the RMSNorm convention and rotary match the MoE
    ``mtp.*`` weights.
    """

    def __init__(self, config, rms_norm_cls, apply_rotary_fn) -> None:
        super().__init__()
        self.config = config
        self._apply_rotary = apply_rotary_fn
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        bias = getattr(config, "attention_bias", False)
        self.attn_output_gate = getattr(config, "attn_output_gate", True)
        q_out = self.num_heads * self.head_dim * (2 if self.attn_output_gate else 1)
        self.q_proj = nn.Linear(config.hidden_size, q_out, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        self.q_norm = rms_norm_cls(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = rms_norm_cls(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen, sp_size=1, sp_group=None):
        # See Qwen3_5MTPAttention.forward: ``hidden_states`` is the SP-local slice and
        # the Ulysses all-to-all reconstructs the full sequence for causal attention.
        local_nnz = hidden_states.shape[0]
        if self.attn_output_gate:
            q, gate = torch.chunk(
                self.q_proj(hidden_states).view(local_nnz, self.num_heads, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(local_nnz, self.num_heads * self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(local_nnz, self.num_heads, self.head_dim)
            gate = None
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(hidden_states).view(local_nnz, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(local_nnz, self.num_kv_heads, self.head_dim)

        cos, sin = position_embeddings
        q, k = self._apply_rotary(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), cos, sin, unsqueeze_dim=1
        )
        q = q.squeeze(0).transpose(0, 1).contiguous()
        k = k.squeeze(0).transpose(0, 1).contiguous()

        attn = _ulysses_attention(
            q, k, v.contiguous(), cu_seqlens, max_seqlen, self.scaling, sp_size=sp_size, sp_group=sp_group
        )
        attn = attn.reshape(local_nnz, self.num_heads * self.head_dim)
        if gate is not None:
            attn = attn * torch.sigmoid(gate)
        return self.o_proj(attn)


class Qwen3_5MoeMTPLayer(nn.Module):
    """One MoE MTP decoder layer: gated attention + injected sparse-MoE MLP."""

    def __init__(self, config, moe_block_cls, rms_norm_cls, apply_rotary_fn) -> None:
        super().__init__()
        self.self_attn = Qwen3_5MoeMTPAttention(config, rms_norm_cls, apply_rotary_fn)
        self.mlp = moe_block_cls(config)
        self.input_layernorm = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen, sp_size=1, sp_rank=0, sp_group=None):
        del sp_rank  # the SP-local slice is the layer input; only attention needs sp ctx.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Ulysses-aware attention: the all-to-all reconstructs the full sequence for the
        # causal attention, so each rank only materializes its SP-local q/k/v slice.
        hidden_states = self.self_attn(
            hidden_states, position_embeddings, cu_seqlens, max_seqlen, sp_size=sp_size, sp_group=sp_group
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        # The whole layer runs on this rank's SP-local token slice, so the sparse-MoE
        # block's expert-parallel all-to-all naturally sees the base policy's per-rank
        # token distribution (no extra slice/gather, no sp_size-fold redundant experts).
        # The block expects (batch, seq, hidden); VeOmni's patched block returns a bare
        # tensor while HF returns (output, router_logits).
        mlp_out = self.mlp(hidden_states.unsqueeze(0))
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        return residual + mlp_out.squeeze(0)


class Qwen3_5MoeMTPModule(nn.Module):
    """Trainable Qwen3.5-MoE MTP body (no ``embed_tokens`` / ``lm_head``).

    Mirrors :class:`Qwen3_5MTPModule` but the per-layer MLP is a sparse MoE block
    (injected ``moe_block_cls``) so the head is expert-parallel-shardable and
    runs through the same fused MoE kernel as the base policy.
    """

    def __init__(self, config, moe_block_cls: Callable) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1) or 1
        rms_norm_cls, rotary_cls, apply_rotary_fn = _import_moe_primitives(moe_block_cls)
        self._apply_rotary = apply_rotary_fn
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.pre_fc_norm_embedding = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [Qwen3_5MoeMTPLayer(config, moe_block_cls, rms_norm_cls, apply_rotary_fn) for _ in range(self.num_mtp_layers)]
        )
        self.norm = rms_norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = rotary_cls(config=config)
        self._rms_norm_cls = rms_norm_cls

        # --- Router load-balancing (aux) loss, consistent with HF/veomni Qwen3.5-MoE ---
        # HF/veomni add ``router_aux_loss_coef * load_balancing_loss_func(router_logits)``
        # inside ``Qwen3_5MoeForCausalLM.forward`` when ``output_router_logits`` is set.
        # The MoE MTP head runs its own decoder layers (never HF's ForCausalLM), so we
        # replicate that path here: a forward hook captures each layer's router logits and
        # ``compute_router_aux_loss`` returns the same aux loss for the training loop to add.
        self.num_experts = int(getattr(config, "num_experts", 0) or 0)
        self.num_experts_per_tok = int(getattr(config, "num_experts_per_tok", 1) or 1)
        self.router_aux_loss_coef = float(getattr(config, "router_aux_loss_coef", 0.0) or 0.0)
        self.output_router_logits = bool(getattr(config, "output_router_logits", False))
        self._router_aux_enabled = (
            self.output_router_logits and self.router_aux_loss_coef > 0.0 and self.num_experts > 0
        )
        self._collect_router_logits = False
        self._router_logits: list[torch.Tensor] = []
        for layer in self.layers:
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is not None:
                gate.register_forward_hook(self._router_logits_hook)

        # Resolve the *same* load-balancing dispatch the base model uses, so the MTP
        # drafter flips eager<->triton via the identical ``load_balancing_loss_implementation``
        # binding. ``moe_block_cls`` is the base's VeOmni sparse block, so its module holds
        # the OpSlot ``veomni_load_balancing_loss`` (bound by ``_bind_veomni_ops``) and the
        # eager PyTorch ``load_balancing_loss_func`` fallback (see the base
        # ``Qwen3_5MoeForCausalLM.forward`` dispatch). Cache the slot object (not its bound
        # kernel) so ``use_non_eager_impl`` reflects the live binding at call time.
        self._lb_slot = None
        self._lb_eager_func = None
        if self._router_aux_enabled:
            try:
                import importlib

                gen_mod = importlib.import_module(moe_block_cls.__module__)
                self._lb_slot = getattr(gen_mod, "veomni_load_balancing_loss", None)
                self._lb_eager_func = getattr(gen_mod, "load_balancing_loss_func", None)
            except Exception:
                self._lb_slot = None
                self._lb_eager_func = None

    def _router_logits_hook(self, module, args, output) -> None:
        """Capture per-layer router logits for the load-balancing aux loss.

        Mirrors HF's ``OutputRecorder(Qwen3_5MoeTopKRouter, index=0)``: the router
        returns ``(router_logits, router_scores, router_indices)`` and index 0 is the
        routing matrix that ``load_balancing_loss_func`` consumes (the same
        double-softmax convention HF/veomni use).
        """
        if not self._collect_router_logits:
            return
        logits = output[0] if isinstance(output, (tuple, list)) else output
        self._router_logits.append(logits)

    def collect_router_logits(self, enable: bool = True) -> None:
        """Enable/disable router-logit capture for the current forward(s)."""
        self._collect_router_logits = bool(enable)

    def reset_router_logits(self) -> None:
        """Drop any captured router logits (call before an unroll)."""
        self._router_logits = []

    def _load_balancing_loss(self, gate_logits: tuple[torch.Tensor, ...]):
        """Dispatch the load-balancing loss exactly like the base model.

        Mirrors ``Qwen3_5MoeForCausalLM.forward``'s guard:
        ``if veomni_load_balancing_loss.use_non_eager_impl: <fused triton> else: <eager
        pytorch>``. Both the OpSlot and the eager fallback are the base model's own
        objects, so ``load_balancing_loss_implementation=triton`` flips the MTP drafter
        and the target through the identical binding. Falls back to VeOmni's / HF's
        ``load_balancing_loss_func`` only if the base module could not be resolved.
        """
        slot = self._lb_slot
        if slot is not None and slot.use_non_eager_impl:
            return slot(gate_logits, self.num_experts, self.num_experts_per_tok)
        if self._lb_eager_func is not None:
            return self._lb_eager_func(gate_logits, self.num_experts, self.num_experts_per_tok)
        try:
            from veomni.ops.kernels.load_balancing_loss import load_balancing_loss_func
        except Exception:
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func
        return load_balancing_loss_func(gate_logits, self.num_experts, self.num_experts_per_tok)

    def compute_router_aux_loss(self):
        """Load-balancing aux loss over the captured router logits (or ``None``).

        Consistent with HF/veomni Qwen3.5-MoE: gated on ``output_router_logits`` and
        scaled by ``router_aux_loss_coef``. The kernel (fused Triton vs eager PyTorch) is
        selected by the same ``load_balancing_loss_implementation`` option that drives the
        base model (see :meth:`_load_balancing_loss`). Returns a scalar tensor on the
        router graph so the caller can add it to the drafter loss.
        """
        if not self._router_aux_enabled or not self._router_logits:
            return None
        aux = self._load_balancing_loss(tuple(self._router_logits))
        if not torch.is_tensor(aux):
            return None
        return self.router_aux_loss_coef * aux

    def init_weights(self) -> None:
        """Randomly (re)initialize the MoE MTP head for training from scratch.

        Linear / fused-expert weights ~ ``normal_(0, initializer_range)``;
        RMSNorm weights follow the Qwen3.5-MoE ``(1 + weight)`` convention so
        they are zero-initialized (effective gain 1). The router gate is
        ``normal_(0, initializer_range)`` to match HF/veomni Qwen3.5-MoE
        ``_init_weights`` (the ``torch.zeros`` in ``Qwen3_5MoeTopKRouter.__init__``
        is only a placeholder that ``post_init`` overwrites with ``normal_``).
        """
        std = getattr(self.config, "initializer_range", 0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, self._rms_norm_cls):
                module.weight.data.zero_()
        # Fused 3D expert params (gate_up_proj / down_proj) and the router gate
        # are nn.Parameters, not nn.Linear; init them explicitly.
        for name, p in self.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("gate_up_proj", "down_proj"):
                p.data.normal_(mean=0.0, std=std)
            elif name.endswith("gate.weight") and p.dim() == 2:
                # Router gate (num_experts, hidden). Match HF/veomni Qwen3.5-MoE
                # ``_init_weights``, which sets the gate to ``normal_(0, initializer_range)``.
                # A zero gate makes softmax uniform, so top-k deterministically selects
                # experts ``0..k-1`` for every token, collapsing all routed tokens onto
                # expert-parallel rank 0 (the memory imbalance / OOM on EP-rank-0).
                p.data.normal_(mean=0.0, std=std)

    def _build_position_embeddings(self, hidden_states, position_ids, total_nnz):
        """Compute (cos, sin) for the packed sequence; mRoPE expects (3, 1, T)."""
        device = hidden_states.device
        if position_ids is None:
            pos = torch.arange(total_nnz, device=device).view(1, 1, total_nnz).expand(3, 1, total_nnz)
        else:
            pos = position_ids
            if pos.dim() == 1:
                pos = pos.view(1, 1, total_nnz).expand(3, 1, total_nnz)
            elif pos.dim() == 2:
                # mRoPE grids packed as (n_grid, T); drop the text row of a full
                # [text, t, h, w] layout, then broadcast a single grid to 3.
                pos = pos[1:] if pos.shape[0] == 4 else pos
                if pos.shape[0] == 1:
                    pos = pos.expand(3, total_nnz)
                pos = pos.unsqueeze(1)
            else:
                pos = pos.reshape(1, 1, total_nnz).expand(3, 1, total_nnz)
        return self.rotary_emb(hidden_states, pos)

    def forward(
        self,
        next_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_ids: Optional[torch.Tensor] = None,
        sp_size: int = 1,
        sp_rank: int = 0,
        sp_group=None,
    ) -> torch.Tensor:
        # SP-local slice in, SP-local slice out (see Qwen3_5MTPModule.forward).
        local_nnz = target_hidden.shape[0]
        embed = self.pre_fc_norm_embedding(next_embedding)
        hidden = self.pre_fc_norm_hidden(target_hidden)
        hidden_states = self.fc(torch.cat([embed, hidden], dim=-1))

        position_embeddings = self._build_position_embeddings(hidden_states, position_ids, local_nnz)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, position_embeddings, cu_seqlens, max_seqlen,
                sp_size=sp_size, sp_rank=sp_rank, sp_group=sp_group,
            )
        return self.norm(hidden_states)
