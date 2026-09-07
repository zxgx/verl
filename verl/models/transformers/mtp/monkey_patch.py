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
from .builder import MTP_WEIGHT_PREFIX, build_mtp_module, get_text_config, is_moe_base
from .online import mtp_train_forward

logger = logging.getLogger(__file__)

# MTP decoder-layer classes that FSDP must treat as atomic wrap units.
_MTP_LAYER_CLASSES = ("Qwen3_5MTPLayer", "Qwen3_5MoeMTPLayer")
_MOE_SPARSE_BLOCK_CLASS = "Qwen3_5MoeSparseMoeBlock"


def _find_moe_sparse_block_cls(model: nn.Module):
    """Return the base policy's sparse-MoE block class (or None for dense bases).

    Reusing the *exact* class the base model was built with (VeOmni's patched
    ``Qwen3_5MoeSparseMoeBlock``) keeps the MTP experts on the same fused MoE
    kernel + expert-parallel all-to-all path as the policy, rather than coupling
    to a specific GPU/NPU import.
    """
    for module in model.modules():
        if module.__class__.__name__ == _MOE_SPARSE_BLOCK_CLASS:
            return module.__class__
    return None


def _find_base_rms_norm_cls(model: nn.Module):
    """Return the base policy's text RMSNorm class, preferring a VeOmni-generated
    one (whose ``forward`` carries the ``veomni_rms_norm`` OpSlot guard).

    Gated (``*RMSNormGated``) and vision (``*Vision*``) norms are skipped so we
    match the norm used by the base's text decoder layers. Returns ``None`` when
    no RMSNorm module is found.
    """
    fallback = None
    for module in model.modules():
        cls = type(module)
        name = cls.__name__
        if not name.endswith("RMSNorm") or "Gated" in name or "Vision" in name:
            continue
        if "veomni" in getattr(cls, "__module__", ""):
            return cls
        fallback = fallback or cls
    return fallback


def _same_rms_norm_convention(cls, ref_cls) -> bool:
    """Whether ``cls`` shares ``ref_cls``'s RMSNorm weight convention.

    Distinguished by the default weight init (``ones`` -> ``weight * x``; ``zeros``
    -> ``(1 + weight) * x``). This deliberately avoids invoking ``forward``: when
    the OpSlot is already bound to a CUDA-only Liger kernel, calling it on a CPU
    probe tensor would raise and be misread as "incompatible".
    """
    try:
        return bool(torch.equal(cls(8).weight.detach().cpu(), ref_cls(8).weight.detach().cpu()))
    except Exception:
        return False


def _resolve_dense_rms_norm_cls(model: nn.Module, ref_cls):
    """Pick the RMSNorm class the dense MTP head should build its norms with.

    VeOmni's *generated* modeling module replaces ``RMSNorm.forward`` with an
    ``OpSlot`` guard bound to the fused Liger kernel when the engine sets
    ``rms_norm_implementation=liger_kernel``. A head that instantiates the *stock*
    ``transformers`` RMSNorm would silently stay eager, so we reuse the base
    policy's (guarded) class -- but only when it is a verified drop-in for
    ``ref_cls``. The convention guard also naturally rejects cross-family mixes
    (e.g. a Qwen3 base norm into a Qwen3.5 head) that would corrupt warm-started
    weights; in that case ``ref_cls`` (stock HF) is returned unchanged.
    """
    base_cls = _find_base_rms_norm_cls(model)
    if base_cls is None or base_cls is ref_cls:
        return ref_cls
    if not _same_rms_norm_convention(base_cls, ref_cls):
        logger.info(
            "Dense MTP RMSNorm kept as %s: base policy norm %s has a different weight convention.",
            ref_cls.__name__,
            base_cls.__name__,
        )
        return ref_cls
    logger.info(
        "Dense MTP RMSNorm sourced from base policy class %s (OpSlot-guarded; follows rms_norm_implementation).",
        base_cls.__name__,
    )
    return base_cls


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


def _local_mtp_hidden(model: nn.Module) -> torch.Tensor:
    """The captured base post-final-norm hidden, **as-is** (SP-local under Ulysses).

    Under Ulysses SP the base policy runs sequence-sharded, so this captured tensor is
    already this rank's local slice ``(parts, H)``; the MTP head consumes it directly
    (Ulysses-aware attention reconstructs the full sequence internally) instead of
    gathering the full ``(total_nnz, H)`` student activation.
    """
    hidden = getattr(model, "_mtp_final_hidden", None)
    if hidden is None:
        raise RuntimeError(
            "MTP training requires the base final hidden state, but no final-norm capture hook "
            "fired. This is an internal error in the MTP patch setup."
        )
    return hidden


def _gather_mtp_hidden(model: nn.Module, inputs: dict) -> torch.Tensor:
    """SP-gather the captured base hidden to the full sequence ``(total_nnz, H)``.

    Used for the (detached) teacher distribution of ``kl`` / ``tv`` / ``e2e_tv``: a
    supervised anchor's teacher position can fall in a neighbouring rank's slice, so the
    teacher hidden must be readable on the global index space. It carries no grad, so
    the full buffer does not affect the SP gradient scaling.
    """
    hidden = _local_mtp_hidden(model)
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

    # Student hidden stays SP-local (the head's Ulysses attention reconstructs the full
    # sequence); the teacher hidden (kl/tv) is gathered to the global index space below.
    target_hidden = _local_mtp_hidden(model)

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

    # Always hand the loss a head-owned (detached) lm_head clone so EVERY loss
    # type -- CE included -- runs through the configurable memory-efficient
    # backend (``loss_backend`` = chunked / triton / torch) instead of the dense
    # ``logits_fn`` (M, V) fallback. ``clone()`` for the same FSDP2 reshard-free
    # reason as ``logits_fn``: the chunked / triton kernels save this weight for
    # their backward recompute, after the base unit may have resharded.
    loss_type = getattr(cfg, "loss_type", "ce")
    lm_head_weight = _full_detach(lm_weight).clone()
    # The teacher distribution is read at (global) label positions that may live on a
    # neighbouring SP rank, so gather the (detached, grad-free) base hidden to the full
    # sequence. kl/tv/e2e_tv need it for the loss; every loss type (incl. ce) uses it for
    # the rejection-sampling TV acceptance metrics. It carries no grad, so for ce this
    # only adds the gather + a no-grad teacher projection for the metric.
    target_final_hidden = _gather_mtp_hidden(model, inputs)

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
        target_final_hidden=target_final_hidden,
        kl_direction=getattr(cfg, "kl_direction", "forward"),
        e2e_tv_reduce_granularity=getattr(cfg, "e2e_tv_reduce_granularity", "block"),
        loss_temperature=getattr(cfg, "loss_temperature", 1.0),
        loss_teacher_temperature=getattr(cfg, "loss_teacher_temperature", 1.0),
        loss_backend=getattr(cfg, "loss_backend", "chunked"),
        loss_chunk_size=getattr(cfg, "loss_chunk_size", 1024),
        sp_group=inputs.get("sp_group", None),
        sp_size=inputs.get("sp_size", 1),
        sp_rank=inputs.get("sp_rank", 0),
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


def _gather_ep_experts(local_tensor: torch.Tensor) -> torch.Tensor:
    """All-gather an EP-local expert tensor ``(E_local, ...)`` to the full ``(E, ...)``.

    ``ParallelPlan.apply`` slices the expert dim into *plain local* parameters
    (the EP dim is not tracked by the FSDP DTensor mesh), so reconstructing the
    full expert stack for export needs an explicit all-gather over ``ep_group``.
    Concatenation follows ``ep_rank`` order, which matches the ``Shard(0)``
    redistribute used at slice time.
    """
    from veomni.distributed import parallel_state

    ps = parallel_state.get_parallel_state()
    if not ps.ep_enabled:
        return local_tensor
    local = local_tensor.contiguous()
    gathered = [torch.empty_like(local) for _ in range(ps.ep_size)]
    dist.all_gather(gathered, local, group=ps.ep_group)
    return torch.cat(gathered, dim=0)


def _unfuse_mtp_experts(name: str, full_tensor: torch.Tensor):
    """Yield per-expert HF keys from a fused expert tensor (export layout).

    ``...experts.gate_up_proj`` ``(E, 2I, H)`` -> per-expert ``gate_proj`` ``(I, H)``
    + ``up_proj`` ``(I, H)``; ``...experts.down_proj`` ``(E, H, I)`` -> per-expert
    ``down_proj`` ``(H, I)``. Mirrors :func:`builder._fuse_moe_expert_state_dict`.
    """
    prefix, leaf = name.rsplit(".", 1)
    num_experts = full_tensor.shape[0]
    if leaf == "gate_up_proj":
        half = full_tensor.shape[1] // 2
        for e in range(num_experts):
            yield f"{prefix}.{e}.gate_proj.weight", full_tensor[e, :half, :].contiguous()
            yield f"{prefix}.{e}.up_proj.weight", full_tensor[e, half:, :].contiguous()
    elif leaf == "down_proj":
        for e in range(num_experts):
            yield f"{prefix}.{e}.down_proj.weight", full_tensor[e].contiguous()


def _iter_mtp_export_items(self, sources, gather_fn):
    """Yield ``(name_without_prefix, full_tensor)`` in the checkpoint layout.

    Dense heads pass through unchanged. MoE heads EP-gather + unfuse the fused
    ``experts.{gate_up,down}_proj`` parameters into the per-expert HF keys that
    the input checkpoint (and vLLM's ``Qwen3_5MultiTokenPredictor``) expect.
    ``gather_fn`` resolves the (FSDP-sharded) tensor to a full local tensor.

    The fused-expert keys are detected *structurally* (not via the module class)
    because FSDP2 ``fully_shard`` rewrites the module's class name.
    """
    items = sources.items() if sources is not None else self.mtp_module.state_dict().items()
    for name, tensor in items:
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("gate_up_proj", "down_proj") and name.endswith("experts." + leaf):
            full = _gather_ep_experts(gather_fn(tensor))
            yield from _unfuse_mtp_experts(name, full)
        else:
            yield name, gather_fn(tensor)


def _iter_mtp_weights(self, sources=None):
    """Yield ``("mtp.<name>", full_tensor)`` for the vLLM MTP drafter.

    Emitted in the same (un-prefixed) stream as the base weights: vLLM's base
    Qwen3.5 model skips ``mtp.*`` while the MTP drafter remaps ``mtp.* -> model.*``
    and loads them. The shared ``embed_tokens`` / ``lm_head`` ride along in the
    base weight stream (and are tied), so they are not re-emitted here. MoE heads
    stream per-expert ``experts.{e}.*`` keys (vLLM fuses them internally).
    """
    device = getattr(self, "_mtp_device", None) or _stream_device()
    for name, tensor in _iter_mtp_export_items(self, sources, lambda t: _full_detach_on_device(t, device)):
        yield MTP_WEIGHT_PREFIX + name, tensor


def _collect_hf_expert_full_state(self):
    """Collective EP-gather of MoE expert weights for the single-file HF export.

    verl's rank-0-only full state dict gathers the FSDP mesh but **not** the
    expert-parallel mesh, so on each rank the experts are an EP-local slice. This
    walks the live (sharded) params on every rank, FSDP- and EP-gathers the
    expert tensors, and returns the COMPLETE expert weights to merge into the
    rank-0 HF state dict so the embedded ``mtp.*`` head and its frozen target ship
    in one checkpoint matching the input layout:

    * base MoE experts -> full **fused** ``experts.{gate_up,down}_proj`` (the
      transformers ``@use_experts_implementation`` save hook then unfuses them to
      the per-expert layout, so feeding the full 256-expert fused tensor yields a
      complete per-expert base, matching the input);
    * the trained MTP head -> per-expert ``mtp.*`` keys (gather + unfuse), since
      the base save model has no ``mtp`` submodule to convert them.

    Collective: **every rank must call this**. Returned tensors are CPU/float32
    and only consumed on rank 0. Returns ``{}`` for dense bases / non-MoE heads
    (then the normal rank-0 full state dict + aux rename path is already
    complete).
    """
    out: dict[str, torch.Tensor] = {}
    # Base MoE experts (skip the MTP head's own params; handled separately).
    for name, tensor in self.state_dict().items():
        if name.startswith("mtp_module."):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("gate_up_proj", "down_proj") and name.endswith("experts." + leaf):
            full = _gather_ep_experts(_full_detach(tensor))
            out[name] = full.to("cpu", torch.float32).contiguous()
    # MTP head: only the (MoE) per-expert keys; dense / non-expert mtp params are
    # handled by the rank-0 aux rename path (mtp_module.* -> mtp.*).
    if hasattr(self, "mtp_module"):
        for name, tensor in _iter_mtp_export_items(self, None, _full_detach):
            if ".mlp.experts." in name:
                out[MTP_WEIGHT_PREFIX + name] = tensor.to("cpu", torch.float32).contiguous()
    return out


def _save_mtp_checkpoint(self, save_dir: str):
    """Export the trained MTP weights as ``mtp.*`` safetensors (rank 0 writes).

    The full-tensor / EP all-gathers are collective, so every rank walks the
    state dict; only rank 0 writes the file.
    """
    flat = {
        MTP_WEIGHT_PREFIX + name: tensor.cpu()
        for name, tensor in _iter_mtp_export_items(self, None, _full_detach)
    }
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
    moe_block_cls = None
    base_norm_cls = None
    if is_moe_base(get_text_config(hf_config)):
        moe_block_cls = _find_moe_sparse_block_cls(model)
        if moe_block_cls is None:
            raise RuntimeError(
                "MoE base detected for MTP, but no Qwen3_5MoeSparseMoeBlock module was found on the "
                "base model. The MoE MTP head must reuse the policy's sparse block for the fused "
                "expert-parallel kernel."
            )
    else:
        # Dense head: reuse the base policy's (OpSlot-guarded) RMSNorm so
        # rms_norm_implementation=liger_kernel accelerates the MTP norms too.
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

        base_norm_cls = _resolve_dense_rms_norm_cls(model, Qwen3_5RMSNorm)
    module, warm_started = build_mtp_module(
        mtp_config,
        hf_config,
        base_model_path,
        dtype=param_dtype,
        moe_block_cls=moe_block_cls,
        base_norm_cls=base_norm_cls,
    )
    if require_warmstart and not warm_started:
        raise ValueError(
            "MTP frozen mode (mtp.enable_train=False, mtp.enable_rollout=True) requires real warm-start "
            "weights from the target checkpoint's mtp.* block, but the head was initialized from scratch "
            "(mtp.init_from_scratch=True). A randomly-initialized frozen MTP head yields ~0 acceptance. "
            "Use a target checkpoint with trained mtp.* weights and set mtp.init_from_scratch=False, or "
            "set mtp.enable_train=True."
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
    layer_cls_name = type(module.layers[0]).__name__
    if layer_cls_name not in nsl:
        model._no_split_modules = nsl + [layer_cls_name]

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
    # Collective hook the checkpoint manager calls to EP-gather the experts so
    # the embedded HF file carries the COMPLETE target + mtp.* head (single-file
    # rule). No-op for dense bases.
    model.collect_hf_expert_full_state = MethodType(_collect_hf_expert_full_state, model)

    model.forward = MethodType(_make_patched_forward(model.forward), model)

    logger.info(
        "Applied MTP monkey-patch (num_mtp_layers=%d, warm_started=%s, sharded=%s).",
        module.num_mtp_layers,
        warm_started,
        shard_fn is not None,
    )
    return model
