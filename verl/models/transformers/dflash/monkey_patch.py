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

"""Monkey-patch that turns any base causal-LM into a DFlash draft trainer.

The patch attaches a :class:`DFlashDraftTransformer` as a submodule of the base
model, registers forward hooks to capture the base model's intermediate hidden
states, and wraps the base ``forward`` so that -- when DFlash training is active
-- it additionally computes the gradient-isolated DFlash draft loss and attaches
it to the model output as ``dflash_loss`` / ``dflash_metrics``.

Design goals (mirrors ``verl/models/transformers/monkey_patch.py``):

* **Model-agnostic.** Only depends on ``get_input_embeddings`` /
  ``get_output_embeddings`` and a locatable decoder-layer ``ModuleList`` -- no
  per-model special-casing and no changes to the base forward path.
* **Gradient isolation.** The draft consumes *detached* base hidden states, a
  *no_grad* base embedding for the noise tokens, and the base ``lm_head`` weight
  *detached* for the draft logits. A single combined backward therefore keeps
  base-vs-draft gradients fully separate.
* **Shared weights.** The draft owns no ``embed_tokens`` / ``lm_head``; it reuses
  the base policy's (always current, no copies). The export wrapper assembles a
  self-contained checkpoint from the base copies + trained draft body.

The engine is responsible only for backend-specific concerns via small generic
hooks: FSDP-sharding the draft (``shard_fn``), feeding the per-step packed
inputs (``_dflash_inputs``), adding the draft optimizer param group
(``dflash_optimizer_param_groups``), streaming drafter weights to the rollout
engine (``iter_drafter_weights``) and exporting the checkpoint
(``save_dflash_checkpoint``).
"""

import logging
from types import MethodType
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor

from .builder import build_draft_transformer, export_dflash_checkpoint
from .online import dflash_train_forward

logger = logging.getLogger(__file__)

_DFLASH_LAYER_CLASS = "Qwen3DFlashDecoderLayer"


def _full_detach(tensor: torch.Tensor) -> torch.Tensor:
    """Gather a (possibly sharded) tensor into a full, detached tensor."""
    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach()


def _stream_device() -> Optional[torch.device]:
    """Device that streamed weights must live on for CUDA-IPC weight sync."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return None


def _normalize_device(device) -> Optional[torch.device]:
    """Coerce an int / str / torch.device (or None) into a torch.device."""
    if device is None:
        return _stream_device()
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        return torch.device("cuda", device)
    return torch.device(device)


def _full_detach_on_device(tensor: torch.Tensor, device: Optional[torch.device]) -> torch.Tensor:
    """Gather a tensor and place it on ``device`` (defaults to the cuda stream device).

    The colocate weight transfer sends large weights via CUDA IPC
    (``reduce_tensor``), which only supports CUDA tensors. Drafter weights must
    therefore be materialized on the GPU before being streamed, mirroring how the
    base model's ``full_tensor()`` results are GPU-resident.
    """
    tensor = _full_detach(tensor)
    target = _normalize_device(device)
    if target is not None and tensor.device != target:
        tensor = tensor.to(target)
    return tensor.contiguous()


def _locate_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the base model's decoder-layer ``ModuleList`` generically."""
    inner = getattr(model, "model", None)
    if inner is not None and isinstance(getattr(inner, "layers", None), nn.ModuleList):
        return inner.layers
    for name, mod in model.named_modules():
        if "dflash_draft" in name:
            continue
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and "DecoderLayer" in type(mod[0]).__name__:
            return mod
    raise RuntimeError("DFlash: could not locate the base model's decoder layers for hook registration.")


def _make_capture_hook(model: nn.Module, layer_id: int):
    def hook(module, args, output):
        if not getattr(model, "_dflash_active", False):
            return
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.detach()
        if hidden.dim() == 3:
            hidden = hidden.squeeze(0)
        model._dflash_captured[layer_id] = hidden

    return hook


def _gather_context_hidden(model: nn.Module, inputs: dict) -> torch.Tensor:
    """Assemble the full packed ``(total_nnz, L*H)`` context from captured hidden states.

    The forward hooks capture each selected base layer's (detached) output. Under
    Ulysses SP these are sequence-sharded ``(local_nnz, H)``; we all-gather + unpad
    them across the SP group (using the base model's ``pad_size``) to reconstruct
    the full sequence before concatenating across layers. With ``sp_size == 1`` the
    captured tensors are already full and used as-is.
    """
    captured = model._dflash_captured
    missing = [lid for lid in model._dflash_target_layer_ids if lid not in captured]
    if missing:
        raise RuntimeError(
            f"DFlash: missing captured hidden states for base layers {missing}. "
            "Check that target_layer_ids are within the base model depth."
        )

    sp_size = inputs.get("sp_size", 1)
    sp_group = inputs.get("sp_group", None)
    pad_size = inputs.get("pad_size", 0)

    layer_hiddens = []
    for lid in model._dflash_target_layer_ids:
        hidden = captured[lid]
        if sp_size > 1 and sp_group is not None:
            from verl.utils.ulysses import gather_outputs_and_unpad

            hidden = gather_outputs_and_unpad(
                hidden, gather_dim=0, unpad_dim=0, padding_size=pad_size, group=sp_group
            )
        layer_hiddens.append(hidden)
    return torch.cat(layer_hiddens, dim=-1)


def _run_dflash_branch(model: nn.Module, output):
    cfg = model._dflash_cfg
    inputs = model._dflash_inputs
    input_ids_flat = inputs["input_ids"]
    cu_seqlens = inputs["cu_seqlens"]
    loss_mask_flat = inputs["loss_mask"]

    target_hidden_rmpad = _gather_context_hidden(model, inputs)

    embed_module = model.get_input_embeddings()
    out_embed = model.get_output_embeddings()
    lm_weight = out_embed.weight if out_embed is not None else embed_module.weight

    def embed_fn(ids):
        with torch.no_grad():
            return embed_module(ids)

    def logits_fn(hidden):
        # ``full_tensor()`` on a root-FSDP-unit param aliases the all-gather
        # buffer that FSDP2 frees on the post-forward reshard. F.linear saves
        # this weight for the draft backward, so we must ``clone()`` into
        # draft-owned storage or backward hits a freed (size-0) storage.
        weight = _full_detach(lm_weight).to(hidden.dtype).clone()
        return F.linear(hidden, weight)

    loss, metrics = dflash_train_forward(
        draft_transformer=model.dflash_draft,
        input_ids=input_ids_flat,
        target_hidden=target_hidden_rmpad,
        loss_mask=loss_mask_flat,
        cu_seqlens=cu_seqlens,
        embed_fn=embed_fn,
        logits_fn=logits_fn,
        mask_token_id=model._dflash_mask_token_id,
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        loss_decay_gamma=cfg.loss_decay_gamma,
        attention_backend=model._dflash_attn_backend,
        sp_group=inputs.get("sp_group", None),
        sp_size=inputs.get("sp_size", 1),
        sp_rank=inputs.get("sp_rank", 0),
        position_ids=inputs.get("position_ids", None),
    )
    if loss is None:
        return None, {}

    return cfg.loss_coef * loss, metrics


def _make_patched_forward(original_forward):
    def patched_forward(self, *args, **kwargs):
        output = original_forward(*args, **kwargs)
        if getattr(self, "_dflash_active", False) and getattr(self, "_dflash_inputs", None) is not None:
            try:
                loss, metrics = _run_dflash_branch(self, output)
            finally:
                self._dflash_captured = {}
            if loss is not None:
                output.dflash_loss = loss
                output.dflash_metrics = metrics
        return output

    return patched_forward


# --------------------------------------------------------------------------- #
# Helper methods bound onto the patched model instance                         #
# --------------------------------------------------------------------------- #


def _dflash_optimizer_param_groups(self):
    """Return the optimizer param group(s) for the draft (own LR / weight decay)."""
    cfg = self._dflash_cfg
    params = [p for p in self.dflash_draft.parameters() if p.requires_grad]
    return [{"params": params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]


def _iter_drafter_weights(self):
    """Yield ``(prefixed_name, full_tensor)`` for the standalone vLLM DFlash drafter.

    Tensors are materialized on the GPU stream device because the colocate weight
    transfer sends large weights over CUDA IPC, which rejects CPU tensors.
    """
    prefix = self._dflash_cfg.drafter_weight_prefix
    device = getattr(self, "_dflash_device", None) or _stream_device()
    embed_w = _full_detach_on_device(self.get_input_embeddings().weight, device)
    out_embed = self.get_output_embeddings()
    lm_w = _full_detach_on_device(out_embed.weight, device) if out_embed is not None else embed_w
    yield prefix + "embed_tokens.weight", embed_w
    yield prefix + "lm_head.weight", lm_w
    for name, tensor in self.dflash_draft.state_dict().items():
        yield prefix + name, _full_detach_on_device(tensor, device)


def _save_dflash_checkpoint(self, save_dir: str):
    """Assemble + export a self-contained vLLM-/HF-loadable DFlash checkpoint.

    All ranks participate in the (collective) full-tensor gathers; only rank 0
    writes the files.
    """
    flat = {}
    embed_w = _full_detach(self.get_input_embeddings().weight).cpu()
    out_embed = self.get_output_embeddings()
    flat["embed_tokens.weight"] = embed_w
    flat["lm_head.weight"] = (_full_detach(out_embed.weight).cpu() if out_embed is not None else embed_w)
    for name, tensor in self.dflash_draft.state_dict().items():
        flat[name] = _full_detach(tensor).cpu()

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if rank == 0:
        export_dflash_checkpoint(self._dflash_export_config, flat, save_dir)


def apply_dflash_monkey_patch(
    model: nn.Module,
    dflash_config,
    *,
    device: Optional[torch.device] = None,
    param_dtype: torch.dtype = torch.float32,
    shard_fn: Optional[Callable[[nn.Module], nn.Module]] = None,
    broadcast: bool = True,
    require_warmstart: bool = False,
) -> nn.Module:
    """Attach + wire a DFlash draft trainer onto ``model`` in place.

    Args:
        model: the base causal-LM (already parallelized by the engine).
        dflash_config: a ``DFlashConfig``.
        device: device to build the draft body on (defaults to model's device).
        param_dtype: dtype for the trainable draft params (fp32 under mixed prec).
        shard_fn: optional callback that FSDP-shards the draft body so gradient
            reduction is handled by FSDP. When ``None`` the draft stays replicated
            (the caller must then handle gradient averaging).
        broadcast: broadcast freshly-initialized draft params from rank 0 so all
            ranks start identically (skip when warm-started from a shared ckpt).
        require_warmstart: fail if ``draft_model_path`` did not yield real
            weights. Used by frozen mode (``enable_train=False``), where a
            randomly-initialized draft would silently give ~0 acceptance.
    """
    # Locate base decoder layers BEFORE attaching the draft (so the search does
    # not pick up the draft's own decoder layers).
    base_layers = _locate_decoder_layers(model)

    transformer, draft_config, warm_started = build_draft_transformer(dflash_config, dtype=param_dtype)
    if require_warmstart and not warm_started:
        raise ValueError(
            "DFlash frozen mode (dflash.enable_train=False, dflash.enable_rollout=True) requires a "
            "warm-started draft, but no weights were loaded from "
            f"dflash.draft_model_path={dflash_config.draft_model_path!r}. A randomly-initialized frozen "
            "draft yields ~0 acceptance and no rollout speedup. Point draft_model_path at a directory "
            "containing the trained draft weights, or set dflash.enable_train=True to train from scratch."
        )
    if device is not None:
        transformer = transformer.to(device)

    if broadcast and dist.is_available() and dist.is_initialized():
        for tensor in list(transformer.parameters()) + list(transformer.buffers()):
            dist.broadcast(tensor.data, src=0)

    target_layer_ids = list(transformer.target_layer_ids)

    if shard_fn is not None:
        transformer = shard_fn(transformer)

    model.add_module("dflash_draft", transformer)

    # Capture hooks on the selected base layers (output[layer_id] -> context).
    model._dflash_captured = {}
    model._dflash_hook_handles = [
        base_layers[lid].register_forward_hook(_make_capture_hook(model, lid)) for lid in target_layer_ids
    ]

    # Make sure the draft decoder layer class is recognized by FSDP wrap policy
    # (relevant when the engine shards via _no_split_modules).
    nsl = list(getattr(model, "_no_split_modules", None) or [])
    if _DFLASH_LAYER_CLASS not in nsl:
        model._no_split_modules = nsl + [_DFLASH_LAYER_CLASS]

    dflash_block = getattr(draft_config, "dflash_config", {}) or {}
    mask_token_id = dflash_config.mask_token_id
    if mask_token_id is None:
        mask_token_id = dflash_block.get("mask_token_id")
    if mask_token_id is None:
        raise ValueError(
            "DFlash requires a mask_token_id (set dflash.mask_token_id or "
            "dflash_config.mask_token_id in the draft config.json)."
        )

    # State + config carried on the instance.
    model._dflash_active = False
    model._dflash_inputs = None
    model._dflash_cfg = dflash_config
    model._dflash_device = _normalize_device(device)
    model._dflash_export_config = draft_config
    model._dflash_target_layer_ids = target_layer_ids
    model._dflash_mask_token_id = int(mask_token_id)
    model._dflash_attn_backend = draft_config._attn_implementation
    # Submodule prefixes the engine should NOT stream to the base rollout model.
    model._aux_module_prefixes = ("dflash_draft.",)

    # Generic helper hooks consumed by the engine.
    model.dflash_optimizer_param_groups = MethodType(_dflash_optimizer_param_groups, model)
    model.iter_drafter_weights = MethodType(_iter_drafter_weights, model)
    model.save_dflash_checkpoint = MethodType(_save_dflash_checkpoint, model)

    # Patch the forward to add the gradient-isolated DFlash branch.
    model.forward = MethodType(_make_patched_forward(model.forward), model)

    logger.info(
        "Applied DFlash monkey-patch (block_size=%d, target_layers=%s, sharded=%s).",
        dflash_config.block_size,
        target_layer_ids,
        shard_fn is not None,
    )
    return model
