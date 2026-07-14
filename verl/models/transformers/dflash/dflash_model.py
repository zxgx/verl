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

"""Self-contained DFlash draft model definition.

This module is intentionally dependency-light (torch + transformers Qwen3
components only) so that it can be **copied verbatim** into an exported
checkpoint as ``dflash.py`` and referenced via ``auto_map`` for
``trust_remote_code`` loading. It must NOT import anything from verl or from
the standalone SpecForge framework.

Two views of the same draft live here:

* :class:`DFlashDraftTransformer` -- the trainable body (``layers``, ``fc``,
  ``hidden_norm``, ``norm``). It owns **no** ``embed_tokens`` / ``lm_head``:
  during RL it shares the base policy's embedding / output projection (the
  monkey-patch feeds it a precomputed ``noise_embedding`` and projects the
  draft hidden states with the base ``lm_head``). This keeps the draft small
  and lets FSDP shard it as a normal submodule of the base model.

* :class:`DFlashDraftModel` -- the **export** wrapper (``embed_tokens`` +
  transformer + ``lm_head``). The parameter layout matches what vLLM's
  ``DFlashQwen3ForCausalLM`` expects: top-level ``embed_tokens``, ``layers.*``,
  ``fc``, ``hidden_norm``, ``norm`` and ``lm_head``. vLLM prepends ``model.``
  to every non-``lm_head`` name when loading, so the checkpoint must store
  these names *without* a ``model.`` prefix.

Compared to a vanilla draft transformer, the DFlash attention is **non-causal**
and cross-attends to context key/values built from the base model's
multi-layer hidden states.
"""

from typing import Optional

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3Config,
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    repeat_kv,
    rotate_half,
)

__all__ = [
    "DFlashDraftModel",
    "DFlashDraftTransformer",
    "build_target_layer_ids",
    "extract_context_feature",
]


_COMPILED_FLEX_FLASH = None


def _flex_flash_forward(query, key, value, block_mask, scaling):
    """FlexAttention via the FlashAttention-4 (``BACKEND="FLASH"``) cute-dsl kernel.

    Called instead of HF's ``flex_attention_forward`` on the flash path because HF
    always returns the log-sum-exp, and the FA4 backward cannot differentiate
    through it (``dLSE`` unsupported), which breaks training. We call
    ``flex_attention`` directly with ``return_lse=False`` so no LSE ever enters the
    autograd graph. Compilation is required -- ``BACKEND="FLASH"`` is an inductor
    lowering. GQA is handled the same way as transformers' flex integration: use
    ``enable_gqa`` when the query-head count is a power of two, else expand the kv
    heads (the flex GQA path requires power-of-two head counts).

    ``query``/``key``/``value`` are ``(B, H, S, D)``; returns ``(B, H, q_len, D)``.
    """
    global _COMPILED_FLEX_FLASH
    if _COMPILED_FLEX_FLASH is None:
        from functools import partial

        from torch.nn.attention.flex_attention import flex_attention

        # The FLASH lowering cannot compile symbolic shapes, so force static
        # compilation (dynamic=False) and rely on the caller bucketing the
        # attention problem to a bounded set of shapes (online.py's
        # _pad_to_fa4_buckets). Each bucket recompiles this one frame once;
        # raise dynamo's per-frame recompile budget so a long training run's
        # bucket set never trips the limit -- tripping it silently falls back
        # to eager flex attention, which materializes the full score matrix
        # and OOMs at packed-training sizes.
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        _COMPILED_FLEX_FLASH = torch.compile(
            partial(flex_attention, return_lse=False, kernel_options={"BACKEND": "FLASH"}),
            dynamic=False,
        )

    num_q_heads, num_kv_heads = query.shape[1], key.shape[1]
    enable_gqa = num_q_heads != num_kv_heads
    if enable_gqa and (num_q_heads & (num_q_heads - 1)) != 0:
        key = repeat_kv(key, num_q_heads // num_kv_heads)
        value = repeat_kv(value, num_q_heads // num_kv_heads)
        enable_gqa = False
    return _COMPILED_FLEX_FLASH(query, key, value, block_mask=block_mask, enable_gqa=enable_gqa, scale=scaling)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Apply RoPE. Queries may be shorter than keys (draft vs context+draft)."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Evenly-spaced selection of base-model layers to use as context features."""
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1
    end = num_target_layers - 3
    span = end - start
    return [int(round(start + (i * span) / (num_draft_layers - 1))) for i in range(num_draft_layers)]


def extract_context_feature(hidden_states, layer_ids: list[int]) -> torch.Tensor:
    """Concatenate hidden states from selected base-model layers.

    ``hidden_states`` is the HF ``output_hidden_states`` tuple where index 0 is
    the embedding output, so layer ``i`` lives at index ``i + 1``.
    """
    offset = 1
    selected = [hidden_states[layer_id + offset] for layer_id in layer_ids]
    return torch.cat(selected, dim=-1)


class Qwen3DFlashAttention(nn.Module):
    """Non-causal attention cross-attending to base-model context features."""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        # Applied to the attention OUTPUT (pre-o_proj), not the probability
        # matrix: the flex kernels (Triton and FA4) cannot express prob-matrix
        # dropout (HF's flex wrapper raises on dropout > 0; the FA4 kernel has
        # no dropout arg), so output dropout is the uniform, backend-agnostic
        # form. Kernel-level dropout is always passed as 0 below.
        self.attention_dropout = config.attention_dropout
        self.attn_output_dropout = nn.Dropout(config.attention_dropout)
        self.is_causal = False
        n_heads = config.num_attention_heads
        n_kv = config.num_key_value_heads
        bias = config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, n_kv * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, n_kv * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, config.hidden_size, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        layer_types = getattr(config, "layer_types", None)
        self.sliding_window = (
            config.sliding_window if layer_types is not None and layer_types[layer_idx] == "sliding_attention" else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        **kwargs,
    ):
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)

        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)
        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        use_fa4_flex = (
            self.config._attn_implementation == "flex_attention"
            and getattr(self.config, "flex_kernel_backend", "triton") == "flash"
        )
        if use_fa4_flex:
            # FlashAttention-4 cute-dsl flex kernel (see _flex_flash_forward). Returns
            # (B, H, q_len, D); transpose to (B, q_len, H, D) to match the HF path.
            attn_output = _flex_flash_forward(q, k, v, attention_mask, self.scaling)
            attn_output = attn_output.transpose(1, 2).contiguous()
        else:
            attn_fn = eager_attention_forward
            if self.config._attn_implementation != "eager":
                attn_fn = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
            attn_output, _ = attn_fn(
                self,
                q,
                k,
                v,
                attention_mask,
                # Always 0: attention dropout is applied uniformly to the output
                # below (see __init__) because the flex kernels cannot express
                # prob-matrix dropout.
                dropout=0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.attn_output_dropout(attn_output)
        return self.o_proj(attn_output)


class Qwen3DFlashDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3DFlashAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


def _resolve_target_layer_ids(config: Qwen3Config) -> list[int]:
    dflash_config = getattr(config, "dflash_config", {}) or {}
    num_target_layers = getattr(config, "num_target_layers", config.num_hidden_layers)
    return list(
        dflash_config.get(
            "target_layer_ids",
            build_target_layer_ids(num_target_layers, config.num_hidden_layers),
        )
    )


class DFlashDraftTransformer(nn.Module):
    """Trainable DFlash draft body (no ``embed_tokens`` / ``lm_head``).

    Consumes a precomputed ``noise_embedding`` (from the base policy's embedding)
    and the concatenated base ``target_hidden`` context, and returns the final
    draft hidden states. The caller projects them to logits with the base
    ``lm_head`` (training) or the export wrapper's ``lm_head`` (vLLM serving).
    """

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [Qwen3DFlashDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.target_layer_ids = _resolve_target_layer_ids(config)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        position_ids: torch.LongTensor,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = noise_embedding
        target_hidden = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)


class DFlashDraftModel(Qwen3PreTrainedModel):
    """Export / vLLM wrapper: ``embed_tokens`` + draft transformer + ``lm_head``.

    Used to materialize a self-contained, ``trust_remote_code``-loadable
    checkpoint. During RL training the body is a :class:`DFlashDraftTransformer`
    attached to the base model instead (see ``monkey_patch.py``).
    """

    config_class = Qwen3Config
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        dflash_config = getattr(config, "dflash_config", {}) or {}

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.transformer = DFlashDraftTransformer(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.block_size = getattr(config, "block_size", dflash_config.get("block_size", 16))
        self.mask_token_id = dflash_config.get("mask_token_id", None)
        self.post_init()

    # Expose transformer submodules at the top level so the exported state_dict
    # uses the flat names vLLM's DFlash drafter expects (layers.*, fc, ...).
    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        flat = {}
        for name, tensor in sd.items():
            flat[name.replace("transformer.", "", 1) if name.startswith("transformer.") else name] = tensor
        return flat

    @property
    def target_layer_ids(self):
        return self.transformer.target_layer_ids

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        last_hidden = self.transformer(
            position_ids=position_ids,
            noise_embedding=noise_embedding,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            **kwargs,
        )
        logits = self.lm_head(last_hidden)
        return CausalLMOutputWithPast(logits=logits, hidden_states=last_hidden)

    def load_flat_state_dict(self, flat_state: dict):
        """Load a flat (vLLM-layout) state dict that omits the ``transformer.`` prefix."""
        remapped = {}
        for name, tensor in flat_state.items():
            if name in ("embed_tokens.weight", "lm_head.weight"):
                remapped[name] = tensor
            else:
                remapped[f"transformer.{name}"] = tensor
        return self.load_state_dict(remapped, strict=False)
