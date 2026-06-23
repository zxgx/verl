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

"""Monkey-patch that attaches a trainable Qwen3.5 MTP head to a base causal-LM.

Mirrors ``verl/models/transformers/dflash/monkey_patch.py`` (same gradient
isolation + shared-weight design) but for the native MTP module:

* The MTP head consumes the base model's **post-final-norm** hidden states
  (captured via a forward hook on the final norm, ``.detach()``-ed), plus the
  base embedding of the shifted next token under ``no_grad``, and projects logits
  with the base ``lm_head`` weight *detached*. Its gradients never reach the base.
* Weight sync streams the trained head under its native ``mtp.*`` names in the
  **same** (un-prefixed) weight stream as the base model -- the vLLM base model
  skips ``mtp.*`` while the vLLM MTP drafter loads them, so no prefix routing is
  needed (unlike DFlash's independent drafter).
"""

import logging
import os
from types import MethodType
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ..dflash.monkey_patch import (
    _full_detach,
    _full_detach_on_device,
    _locate_final_norm,
    _normalize_device,
    _stream_device,
)
from .builder import MTP_WEIGHT_PREFIX, build_mtp_module
from .online import mtp_train_forward

logger = logging.getLogger(__file__)

_MTP_LAYER_CLASS = "Qwen3_5MTPLayer"


def _make_mtp_final_hook(model: nn.Module):
    def hook(module, args, output):
        if not getattr(model, "_mtp_active", False):
            return
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.detach()
        if hidden.dim() == 3:
            hidden = hidden.squeeze(0)
        model._mtp_final_hidden = hidden

    return hook


def _gather_mtp_hidden(model: nn.Module, inputs: dict) -> torch.Tensor:
    """SP-gather the captured base post-final-norm hidden ``(total_nnz, H)``."""
    hidden = getattr(model, "_mtp_final_hidden", None)
    if hidden is None:
        raise RuntimeError(
            "MTP training requires the base final hidden state, but no final-norm capture hook "
            "fired. This is an internal error in the MTP patch setup."
        )
    sp_size = inputs.get("sp_size", 1)
    sp_group = inputs.get("sp_group", None)
    pad_size = inputs.get("pad_size", 0)
    if sp_size > 1 and sp_group is not None:
        from verl.utils.ulysses import gather_outputs_and_unpad

        hidden = gather_outputs_and_unpad(hidden, gather_dim=0, unpad_dim=0, padding_size=pad_size, group=sp_group)
    return hidden


def _run_mtp_branch(model: nn.Module, output):
    cfg = model._mtp_cfg
    inputs = model._mtp_inputs
    input_ids_flat = inputs["input_ids"]
    cu_seqlens = inputs["cu_seqlens"]
    loss_mask_flat = inputs["loss_mask"]
    position_ids = inputs.get("position_ids", None)

    target_hidden = _gather_mtp_hidden(model, inputs)

    embed_module = model.get_input_embeddings()
    out_embed = model.get_output_embeddings()
    lm_weight = out_embed.weight if out_embed is not None else embed_module.weight

    def embed_fn(ids):
        with torch.no_grad():
            return embed_module(ids)

    def logits_fn(hidden):
        # clone() into head-owned storage: full_tensor() may alias an FSDP2
        # all-gather buffer freed on reshard (see DFlash for the rationale).
        weight = _full_detach(lm_weight).to(hidden.dtype).clone()
        return F.linear(hidden, weight)

    loss_type = getattr(cfg, "loss_type", "ce")
    lm_head_weight = None
    if loss_type in ("kl", "tv", "e2e_tv"):
        lm_head_weight = _full_detach(lm_weight).clone()

    loss, metrics = mtp_train_forward(
        mtp_module=model.mtp_module,
        input_ids=input_ids_flat,
        target_hidden=target_hidden,
        loss_mask=loss_mask_flat,
        cu_seqlens=cu_seqlens,
        embed_fn=embed_fn,
        logits_fn=logits_fn,
        position_ids=position_ids,
        num_steps=max(int(getattr(cfg, "num_speculative_tokens", 1) or 1), 1),
        loss_decay_gamma=getattr(cfg, "loss_decay_gamma", None),
        loss_type=loss_type,
        lm_head_weight=lm_head_weight,
        target_final_hidden=target_hidden if loss_type in ("kl", "tv", "e2e_tv") else None,
        kl_direction=getattr(cfg, "kl_direction", "forward"),
        loss_temperature=getattr(cfg, "loss_temperature", 1.0),
        loss_teacher_temperature=getattr(cfg, "loss_teacher_temperature", 1.0),
        loss_backend=getattr(cfg, "loss_backend", "chunked"),
        loss_chunk_size=getattr(cfg, "loss_chunk_size", 1024),
        sp_group=inputs.get("sp_group", None),
    )
    if loss is None:
        return None, {}
    return cfg.loss_coef * loss, metrics


def _make_patched_forward(original_forward):
    def patched_forward(self, *args, **kwargs):
        output = original_forward(*args, **kwargs)
        if getattr(self, "_mtp_active", False) and getattr(self, "_mtp_inputs", None) is not None:
            try:
                loss, metrics = _run_mtp_branch(self, output)
            finally:
                self._mtp_final_hidden = None
            if loss is not None:
                output.mtp_loss = loss
                output.mtp_metrics = metrics
        return output

    return patched_forward


# --------------------------------------------------------------------------- #
# Helper methods bound onto the patched model instance                         #
# --------------------------------------------------------------------------- #


def _mtp_optimizer_param_groups(self):
    cfg = self._mtp_cfg
    params = [p for p in self.mtp_module.parameters() if p.requires_grad]
    return [{"params": params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]


def _mtp_weight_sources(self):
    """Pre-offload detached snapshots of the MTP params (see DFlash rationale)."""
    return {name: tensor.detach() for name, tensor in self.mtp_module.state_dict().items()}


def _iter_mtp_weights(self, sources=None):
    """Yield ``("mtp.<name>", full_tensor)`` for the vLLM MTP drafter.

    Emitted in the same (un-prefixed) stream as the base weights: vLLM's base
    Qwen3.5 model skips ``mtp.*`` while the MTP drafter remaps ``mtp.* -> model.*``
    and loads them. The shared ``embed_tokens`` / ``lm_head`` ride along in the
    base weight stream (and are tied), so they are not re-emitted here.
    """
    device = getattr(self, "_mtp_device", None) or _stream_device()
    items = sources.items() if sources is not None else self.mtp_module.state_dict().items()
    for name, tensor in items:
        yield MTP_WEIGHT_PREFIX + name, _full_detach_on_device(tensor, device)


def _save_mtp_checkpoint(self, save_dir: str):
    """Export the trained MTP weights as ``mtp.*`` safetensors (rank 0 writes)."""
    flat = {MTP_WEIGHT_PREFIX + name: _full_detach(t).cpu() for name, t in self.mtp_module.state_dict().items()}
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        from safetensors.torch import save_file

        save_file({k: v.to(torch.float32).contiguous() for k, v in flat.items()}, os.path.join(save_dir, "mtp.safetensors"))
        logger.info("Exported MTP checkpoint (%d tensors) to %s", len(flat), save_dir)


def apply_mtp_monkey_patch(
    model: nn.Module,
    mtp_config,
    hf_config,
    base_model_path: str,
    *,
    device: Optional[torch.device] = None,
    param_dtype: torch.dtype = torch.float32,
    shard_fn: Optional[Callable[[nn.Module], nn.Module]] = None,
    broadcast: bool = True,
    require_warmstart: bool = False,
) -> nn.Module:
    """Attach + wire the trainable Qwen3.5 MTP head onto ``model`` in place."""
    module, warm_started = build_mtp_module(mtp_config, hf_config, base_model_path, dtype=param_dtype)
    if require_warmstart and not warm_started:
        raise ValueError(
            "MTP frozen mode (mtp.enable_train=False, mtp.enable_rollout=True) requires real warm-start "
            "weights, but none were found under the base checkpoint's mtp.* block or "
            f"mtp.draft_model_path={mtp_config.draft_model_path!r}. A randomly-initialized frozen MTP head "
            "yields ~0 acceptance. Provide trained weights or set mtp.enable_train=True."
        )
    if device is not None:
        module = module.to(device)

    if broadcast and dist.is_available() and dist.is_initialized():
        for tensor in list(module.parameters()) + list(module.buffers()):
            dist.broadcast(tensor.data, src=0)

    if shard_fn is not None:
        module = shard_fn(module)

    model.add_module("mtp_module", module)

    final_norm = _locate_final_norm(model)
    if final_norm is None:
        raise RuntimeError(
            "MTP training needs the base model's final norm (it produces the hidden states the MTP head "
            "consumes), but it could not be located. Expose a `.model.norm` / `.norm` / language-model `.norm`."
        )
    model._mtp_hook_handles = [final_norm.register_forward_hook(_make_mtp_final_hook(model))]

    nsl = list(getattr(model, "_no_split_modules", None) or [])
    if _MTP_LAYER_CLASS not in nsl:
        model._no_split_modules = nsl + [_MTP_LAYER_CLASS]

    model._mtp_active = False
    model._mtp_inputs = None
    model._mtp_final_hidden = None
    model._mtp_cfg = mtp_config
    model._mtp_device = _normalize_device(device)
    # The base rollout model must not receive the mtp_module submodule's own names;
    # the head is re-emitted separately under its native mtp.* names.
    existing = tuple(getattr(model, "_aux_module_prefixes", ()) or ())
    if "mtp_module." not in existing:
        model._aux_module_prefixes = existing + ("mtp_module.",)
    # When an HF checkpoint is exported, re-key the head back to the native
    # ``mtp.*`` block so the saved model matches the input checkpoint layout
    # (the head is embedded in the base safetensors, like Qwen3.5-4B), rather
    # than leaking under its runtime ``mtp_module.*`` name.
    rename = dict(getattr(model, "_hf_aux_rename_prefixes", {}) or {})
    rename["mtp_module."] = MTP_WEIGHT_PREFIX
    model._hf_aux_rename_prefixes = rename

    model.mtp_optimizer_param_groups = MethodType(_mtp_optimizer_param_groups, model)
    model.iter_mtp_weights = MethodType(_iter_mtp_weights, model)
    model.mtp_weight_sources = MethodType(_mtp_weight_sources, model)
    model.save_mtp_checkpoint = MethodType(_save_mtp_checkpoint, model)

    model.forward = MethodType(_make_patched_forward(model.forward), model)

    logger.info(
        "Applied MTP monkey-patch (num_mtp_layers=%d, warm_started=%s, sharded=%s).",
        module.num_mtp_layers,
        warm_started,
        shard_fn is not None,
    )
    return model
