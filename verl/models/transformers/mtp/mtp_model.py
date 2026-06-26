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


def _flash_varlen_attention(q, k, v, cu_seqlens, max_seqlen, scaling):
    """Causal varlen attention over packed tokens via flash-attn.

    ``q`` is ``(T, n_heads, head_dim)``; ``k`` / ``v`` are ``(T, n_kv, head_dim)``.
    Returns ``(T, n_heads, head_dim)``.
    """
    from flash_attn import flash_attn_varlen_func

    # flash-attn requires int32 cu_seqlens; the engine passes int64 nested-tensor
    # offsets (``input_ids.offsets()``), so coerce defensively.
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)

    out = flash_attn_varlen_func(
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
    return out


class Qwen3_5MTPAttention(nn.Module):
    """Gated causal self-attention matching ``Qwen3_5Attention`` (packed / varlen)."""

    def __init__(self, config) -> None:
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
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen):
        total_nnz = hidden_states.shape[0]
        if self.attn_output_gate:
            q, gate = torch.chunk(
                self.q_proj(hidden_states).view(total_nnz, self.num_heads, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(total_nnz, self.num_heads * self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(total_nnz, self.num_heads, self.head_dim)
            gate = None
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(hidden_states).view(total_nnz, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(total_nnz, self.num_kv_heads, self.head_dim)

        cos, sin = position_embeddings
        # apply_rotary_pos_emb expects (B, n_heads, S, D) + cos/sin (B, S, rot).
        q, k = apply_rotary_pos_emb(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), cos, sin, unsqueeze_dim=1
        )
        q = q.squeeze(0).transpose(0, 1).contiguous()
        k = k.squeeze(0).transpose(0, 1).contiguous()

        attn = _flash_varlen_attention(q, k, v.contiguous(), cu_seqlens, max_seqlen, self.scaling)
        attn = attn.reshape(total_nnz, self.num_heads * self.head_dim)
        if gate is not None:
            attn = attn * torch.sigmoid(gate)
        return self.o_proj(attn)


class Qwen3_5MTPLayer(nn.Module):
    """One MTP decoder layer (matches ``Qwen3_5DecoderLayer`` full-attention)."""

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = Qwen3_5MTPAttention(config)
        self.mlp = Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, cu_seqlens, max_seqlen)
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

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1) or 1
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList([Qwen3_5MTPLayer(config) for _ in range(self.num_mtp_layers)])
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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
            elif isinstance(module, Qwen3_5RMSNorm):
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
    ) -> torch.Tensor:
        total_nnz = target_hidden.shape[0]
        embed = self.pre_fc_norm_embedding(next_embedding)
        hidden = self.pre_fc_norm_hidden(target_hidden)
        hidden_states = self.fc(torch.cat([embed, hidden], dim=-1))

        position_embeddings = self._build_position_embeddings(hidden_states, position_ids, total_nnz)
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings, cu_seqlens, max_seqlen)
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


def _import_moe_primitives():
    """Import the Qwen3.5-MoE norm / rotary primitives (lazy; GPU-only deps)."""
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

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen):
        total_nnz = hidden_states.shape[0]
        if self.attn_output_gate:
            q, gate = torch.chunk(
                self.q_proj(hidden_states).view(total_nnz, self.num_heads, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(total_nnz, self.num_heads * self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(total_nnz, self.num_heads, self.head_dim)
            gate = None
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(hidden_states).view(total_nnz, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(total_nnz, self.num_kv_heads, self.head_dim)

        cos, sin = position_embeddings
        q, k = self._apply_rotary(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), cos, sin, unsqueeze_dim=1
        )
        q = q.squeeze(0).transpose(0, 1).contiguous()
        k = k.squeeze(0).transpose(0, 1).contiguous()

        attn = _flash_varlen_attention(q, k, v.contiguous(), cu_seqlens, max_seqlen, self.scaling)
        attn = attn.reshape(total_nnz, self.num_heads * self.head_dim)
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

    def forward(self, hidden_states, position_embeddings, cu_seqlens, max_seqlen):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, cu_seqlens, max_seqlen)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        # The sparse block expects (batch, seq, hidden); the MTP head runs on a
        # single packed sequence, so add/drop a unit batch axis. VeOmni's patched
        # block returns a bare tensor; HF returns (output, router_logits).
        mlp_out = self.mlp(hidden_states.unsqueeze(0))
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        hidden_states = mlp_out.squeeze(0)
        return residual + hidden_states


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
        rms_norm_cls, rotary_cls, apply_rotary_fn = _import_moe_primitives()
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

    def init_weights(self) -> None:
        """Randomly (re)initialize the MoE MTP head for training from scratch.

        Linear / fused-expert weights ~ ``normal_(0, initializer_range)``;
        RMSNorm weights follow the Qwen3.5-MoE ``(1 + weight)`` convention so
        they are zero-initialized (effective gain 1). The router gate is
        zero-initialized (uniform routing at init, matching HF's
        ``Qwen3_5MoeTopKRouter``).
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
                # router gate (num_experts, hidden); HF init is zeros.
                p.data.zero_()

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
    ) -> torch.Tensor:
        total_nnz = target_hidden.shape[0]
        embed = self.pre_fc_norm_embedding(next_embedding)
        hidden = self.pre_fc_norm_hidden(target_hidden)
        hidden_states = self.fc(torch.cat([embed, hidden], dim=-1))

        position_embeddings = self._build_position_embeddings(hidden_states, position_ids, total_nnz)
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings, cu_seqlens, max_seqlen)
        return self.norm(hidden_states)
