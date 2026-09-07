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
  base-vs-draft gradients fully separate. Isolation only holds end-to-end because the
  engine also clips the two under *separate* global norms (``dflash.max_grad_norm`` vs
  ``actor.optim.clip_grad``): a shared clip would leave the draft's gradient magnitude
  rescaling the policy's update even though no gradient crosses between them.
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

from verl.utils import perf_profiler

from .builder import build_draft_transformer, export_dflash_checkpoint
from .kernel_patch import apply_drafter_kernel_patches
from .online import dflash_train_forward
from .sp_patterns import MERGING_SP_MODES

logger = logging.getLogger(__file__)

_DFLASH_LAYER_CLASS = "Qwen3DFlashDecoderLayer"


def _full_detach(tensor: torch.Tensor) -> torch.Tensor:
    """Gather a (possibly sharded) tensor into a full, detached tensor."""
    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach()


def _dflash_cached_lm_head(model: nn.Module, lm_weight: torch.Tensor) -> torch.Tensor:
    """Full (all-gathered) detached ``lm_head`` weight, cached per fwd/bwd pass.

    ``_full_detach`` runs ``full_tensor()`` on the FSDP-sharded ``(V, H)`` head, i.e. a
    large all-gather across the DP mesh. ``_run_dflash_branch`` fires once per
    micro-batch, so under the default (un-cached) path this collective is repeated for
    every micro-batch of a step even though the base weights are identical across them
    (the optimizer only steps *between* fwd/bwd passes).

    When the engine opens a cache scope (``_dflash_lm_head_cache_on``) for the duration
    of one ``forward_backward_batch`` -- where the base weights are provably constant --
    we gather + clone once and reuse the clone for the remaining micro-batches, skipping
    the repeat all-gather. The scope is cleared (tensor freed, flag reset) at the end of
    the pass, so a later weight update (optimizer step / weight sync / reload) always
    re-gathers. Outside a scope the behavior is byte-for-byte the original per-call
    gather. The clone (rather than the raw ``full_tensor()`` view) is still required: the
    chunked / triton loss kernels save this weight for their backward recompute after the
    base FSDP unit has resharded and freed the all-gather buffer.
    """
    if getattr(model, "_dflash_lm_head_cache_on", False):
        cached = getattr(model, "_dflash_lm_head_full", None)
        if cached is not None:
            return cached
        full = _full_detach(lm_weight).clone()
        model._dflash_lm_head_full = full
        return full
    return _full_detach(lm_weight).clone()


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


def _locate_final_norm(model: nn.Module) -> Optional[nn.Module]:
    """Locate the base model's final pre-logit norm (the lm_head input producer).

    The teacher next-token distribution for the KL / TV draft losses is
    ``softmax(final_norm_output @ lm_head.T)``. The final norm is the RMSNorm that
    sits right after the decoder stack inside the text backbone, so we locate it as
    the ``norm`` sibling of the decoder-layer ``ModuleList`` found by
    :func:`_locate_decoder_layers`. This handles the multimodal nesting used by
    e.g. Qwen3.5 (``model.model.language_model.norm``) where the text decoder is not
    a direct ``model.model`` child. Returns ``None`` when no such module is found
    (the caller then errors only if a distillation loss is set).
    """
    try:
        layers = _locate_decoder_layers(model)
    except RuntimeError:
        layers = None
    if layers is not None:
        for mod in model.modules():
            if getattr(mod, "layers", None) is layers and isinstance(getattr(mod, "norm", None), nn.Module):
                return mod.norm
    # Fallbacks for layouts where the norm is not a sibling of the decoder layers.
    inner = getattr(model, "model", None)
    lang = getattr(inner, "language_model", None) if inner is not None else None
    for candidate in (
        getattr(lang, "norm", None),
        getattr(inner, "norm", None) if inner is not None else None,
        getattr(model, "norm", None),
    ):
        if isinstance(candidate, nn.Module):
            return candidate
    return None


def _make_final_hidden_hook(model: nn.Module):
    def hook(module, args, output):
        if not getattr(model, "_dflash_active", False):
            return
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.detach()
        if hidden.dim() == 3:
            hidden = hidden.squeeze(0)
        model._dflash_final_hidden = hidden

    return hook


def _gather_context_hidden(model: nn.Module, inputs: dict, sp_mode: str = "cfp") -> torch.Tensor:
    """Assemble the packed ``(*, L*H)`` draft context from the captured hidden states.

    The forward hooks capture each selected base layer's (detached) output. Under
    sequence parallelism these are sequence-sharded ``(local_nnz, H)``:

    * ``sp_mode="cfp"`` all-gathers + unpads them across the SP group (using the
      base model's ``pad_size``) so every rank holds the full ``(total_nnz, L*H)``
      context and the draft attention needs no communication;
    * ``sp_mode="usp"`` leaves the shard alone -- the draft attention's all-to-all
      reassembles the sequence, so this gather (and the redundant per-rank context
      K/V projection it feeds) is exactly the cost Ulysses trades away;
    * the merging modes (:data:`MERGING_SP_MODES`) leave the shard alone too, and for a
      stronger reason: they keep the context sharded by design and merge partial
      attention across ranks. Gathering here would put the whole sequence on every rank,
      which is not merely wasteful -- the draft then prices its ``sp_size``-times-too-long
      "global" context wrongly and labels rows with positions no query can read.

    With ``sp_size == 1`` the captured tensors are already full and used as-is.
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
    gather = sp_size > 1 and sp_group is not None and sp_mode not in ("usp", *MERGING_SP_MODES)

    layer_hiddens = []
    for lid in model._dflash_target_layer_ids:
        hidden = captured[lid]
        if gather:
            from verl.utils.ulysses import gather_outputs_and_unpad

            hidden = gather_outputs_and_unpad(hidden, gather_dim=0, unpad_dim=0, padding_size=pad_size, group=sp_group)
        layer_hiddens.append(hidden)
    return torch.cat(layer_hiddens, dim=-1)


def _gather_final_hidden(model: nn.Module, inputs: dict) -> torch.Tensor:
    """SP-gather the captured base final hidden ``(total_nnz, H)`` for KL/TV teachers.

    Mirrors :func:`_gather_context_hidden` but for the single (post-final-norm)
    tensor that the shared ``lm_head`` turns into the teacher next-token logits.
    This one is gathered under ``sp_mode="usp"`` as well: the teacher row for a
    supervised draft position is looked up by *absolute* packed index, and a rank's
    blocks can be anchored anywhere in the sequence. It is a single-layer
    ``(total_nnz, H)`` tensor, i.e. ``1 / L`` of what the CFP context gather costs.
    """
    hidden = getattr(model, "_dflash_final_hidden", None)
    if hidden is None:
        raise RuntimeError(
            "DFlash KL/TV loss requires the base final hidden state, but no final-norm "
            "capture hook fired. This is an internal error in the DFlash patch setup."
        )
    sp_size = inputs.get("sp_size", 1)
    sp_group = inputs.get("sp_group", None)
    pad_size = inputs.get("pad_size", 0)
    if sp_size > 1 and sp_group is not None:
        from verl.utils.ulysses import gather_outputs_and_unpad

        hidden = gather_outputs_and_unpad(hidden, gather_dim=0, unpad_dim=0, padding_size=pad_size, group=sp_group)
    return hidden


def _entropy_deficit_ema_ce(model: nn.Module, cfg, *, device) -> Optional[torch.Tensor]:
    """Module-owned ``(n_bins,)`` EMA of per-entropy-bin drafter CE, or ``None`` if off.

    Lives on the model so it persists across micro-batches and steps. Initialized to
    ones -- uniform sampling -- until the first CE observations land; every rank that
    shares the same all-reduced update keeps an identical buffer, which is what keeps
    the next sampling pass synchronized under SP.
    """
    n_bins = getattr(cfg, "entropy_deficit_bins", None)
    if n_bins is None:
        return None
    ema = getattr(model, "_dflash_entropy_deficit_ema", None)
    if ema is None or int(ema.numel()) != int(n_bins):
        model._dflash_entropy_deficit_ema = torch.ones(int(n_bins), device=device, dtype=torch.float32)
        ema = model._dflash_entropy_deficit_ema
    elif ema.device != device:
        ema = ema.to(device=device)
        model._dflash_entropy_deficit_ema = ema
    return ema


def _run_dflash_branch(model: nn.Module, output):
    """Time the whole draft branch, then run it (see :func:`_dflash_branch`).

    The timed region has to start *here*, not at the draft forward: under
    ``sp_mode="cfp"`` the branch opens by all-gathering the sequence-sharded base
    context (:func:`_gather_context_hidden`), and that collective is the price CFP
    pays for having none inside the draft forward/backward. Timing only the draft
    forward would hand CFP a free lunch and make the two SP modes incomparable.

    The region is rank-aligned: both modes run collectives in here (CFP's context
    gather, Ulysses' two all-to-alls, and in both the anchor-seed broadcast and the
    loss-normalizer all-reduce), so without a barrier at the boundary a rank that
    reached the branch early would charge the wait for its peers to the drafter.
    """
    with perf_profiler.record(perf_profiler.DRAFTER_FORWARD, align=True):
        loss, metrics = _dflash_branch(model, output)
    # Opens the drafter's backward span, closed by the post-accumulate-grad hooks
    # that ``apply_dflash_monkey_patch`` put on the draft parameters. Identity (and
    # free) when the step is not being measured.
    if isinstance(loss, torch.Tensor) and loss.requires_grad:
        loss = perf_profiler.mark_backward_start(loss, perf_profiler.DRAFTER_BACKWARD)
    return loss, metrics


def _dflash_branch(model: nn.Module, output):
    cfg = model._dflash_cfg
    inputs = model._dflash_inputs
    input_ids_flat = inputs["input_ids"]
    cu_seqlens = inputs["cu_seqlens"]
    loss_mask_flat = inputs["loss_mask"]

    sp_mode = getattr(cfg, "sp_mode", "cfp")
    # Timed apart from the rest of the branch because this gather *is* the difference
    # between the two SP modes: CFP pays it to make the draft attention collective-free,
    # Ulysses skips it and pays two all-to-alls inside the attention instead.
    with perf_profiler.record(perf_profiler.DRAFTER_GATHER):
        target_hidden_rmpad = _gather_context_hidden(model, inputs, sp_mode=sp_mode)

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

    # Always hand the loss a head-owned (detached) lm_head clone so EVERY loss
    # type -- CE included -- runs through the configurable memory-efficient
    # backend (``loss_backend`` = chunked / triton / torch) instead of the dense
    # ``logits_fn`` (M, V) fallback. For CE this is numerically identical to
    # ``F.cross_entropy`` (see tests/models/test_draft_loss.py); it only trades a
    # logit recompute in the backward for not storing the full ``(M, V)`` slab,
    # which otherwise OOMs at long sequences / many anchors. ``clone()`` for the
    # same FSDP2 reshard-free reason as ``logits_fn``: the chunked / triton kernels
    # save this weight for their backward recompute, after the base unit may have
    # resharded.
    # KL / TV / e2e_tv need the base final pre-logit hidden (the teacher next-token
    # distribution) for the loss; every loss type (incl. CE) uses it for the
    # rejection-sampling TV acceptance metrics. Gather it whenever the final-norm hook
    # captured it (grad-free), so CE only pays the gather + a no-grad teacher projection
    # for the metric -- the loss math is unchanged.
    loss_type = getattr(cfg, "loss_type", "ce")
    lm_head_weight = _dflash_cached_lm_head(model, lm_weight)
    target_final_hidden = None
    if getattr(model, "_dflash_final_hidden", None) is not None:
        # Counted with the context gather above: both modes pay this one, so it is part
        # of the drafter's collective cost either way.
        with perf_profiler.record(perf_profiler.DRAFTER_GATHER):
            target_final_hidden = _gather_final_hidden(model, inputs)

    # Student softmax temperature (tau) for gac / e2e_gac, annealed as the global
    # step advances (constant | cosine). The engine threads global_step /
    # total_training_steps onto ``_dflash_inputs``; when absent (default 0) the
    # schedule holds the initial ``loss_temperature``. A hard floor inside
    # ``scheduled_temperature`` keeps tau > 0 so the 1/tau gac gradient stays finite.
    from ..draft_loss import scheduled_temperature

    loss_temperature = scheduled_temperature(
        initial=getattr(cfg, "loss_temperature", 1.0),
        minimum=getattr(cfg, "loss_temperature_min", 0.0),
        scheduler=getattr(cfg, "loss_temperature_scheduler", "constant"),
        step=int(inputs.get("global_step", 0) or 0),
        total_steps=int(inputs.get("total_training_steps", 0) or 0),
    )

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
        # Same source the draft attention layers read (set by build_draft_config),
        # so the bucketing gate in online.py can never disagree with the kernel.
        flex_kernel_backend=getattr(model._dflash_export_config, "flex_kernel_backend", "triton"),
        flex_mask_compile=getattr(cfg, "flex_mask_compile", False),
        flex_mask_arith=getattr(cfg, "flex_mask_arith", True),
        sp_group=inputs.get("sp_group", None),
        sp_size=inputs.get("sp_size", 1),
        sp_rank=inputs.get("sp_rank", 0),
        sp_mode=sp_mode,
        sp_n_query_chunks=getattr(cfg, "sp_n_query_chunks", 1),
        position_ids=inputs.get("position_ids", None),
        loss_type=loss_type,
        lm_head_weight=lm_head_weight,
        target_final_hidden=target_final_hidden,
        kl_direction=getattr(cfg, "kl_direction", "forward"),
        e2e_tv_reduce_granularity=getattr(cfg, "e2e_tv_reduce_granularity", "block"),
        loss_temperature=loss_temperature,
        loss_teacher_temperature=getattr(cfg, "loss_teacher_temperature", 1.0),
        loss_backend=getattr(cfg, "loss_backend", "chunked"),
        loss_chunk_size=getattr(cfg, "loss_chunk_size", 1024),
        advantages=inputs.get("advantages", None),
        vgrpo_agg_mode=getattr(cfg, "vgrpo_agg_mode", "token-mean"),
        vgrpo_clip_low=getattr(cfg, "vgrpo_clip_low", 0.2),
        vgrpo_clip_high=getattr(cfg, "vgrpo_clip_high", 0.2),
        vgrpo_positive_advantage_only=getattr(cfg, "vgrpo_positive_advantage_only", False),
        adv_anchor_lambda=getattr(cfg, "adv_anchor_lambda", None),
        adv_anchor_min=getattr(cfg, "adv_anchor_min", 32),
        adv_anchor_length_proportional=getattr(cfg, "adv_anchor_length_proportional", False),
        adv_anchor_dispersion_kappa=getattr(cfg, "adv_anchor_dispersion_kappa", None),
        adv_anchor_global_norm=getattr(cfg, "adv_anchor_global_norm", False),
        adv_weight_beta=getattr(cfg, "adv_weight_beta", None),
        adv_weight_floor=getattr(cfg, "adv_weight_floor", 0.5),
        adv_weight_mode=getattr(cfg, "adv_weight_mode", "full"),
        entropy=inputs.get("entropy", None),
        entropy_anchor_alpha=getattr(cfg, "entropy_anchor_alpha", None),
        entropy_deficit_bins=getattr(cfg, "entropy_deficit_bins", None),
        entropy_deficit_ema=getattr(cfg, "entropy_deficit_ema", 0.9),
        entropy_deficit_floor=getattr(cfg, "entropy_deficit_floor", 0.05),
        entropy_deficit_is_correct=getattr(cfg, "entropy_deficit_is_correct", True),
        entropy_deficit_ema_ce=_entropy_deficit_ema_ce(model, cfg, device=inputs["input_ids"].device),
        spec_accept_codes=inputs.get("spec_accept_codes", None),
        spec_reject_kappa=getattr(cfg, "spec_reject_kappa", None),
        spec_reject_tau=getattr(cfg, "spec_reject_tau", 2.0),
        spec_reject_baseline=getattr(cfg, "spec_reject_baseline", 1.0),
        spec_reject_is_correct=getattr(cfg, "spec_reject_is_correct", True),
        old_logp_packed=inputs.get("old_logp", None),
        anchor_mask=inputs.get("anchor_mask", None),
        anchor_seed=inputs.get("anchor_seed", None),
        return_old_logprob=bool(inputs.get("return_old_logprob", False)),
    )
    if inputs.get("return_old_logprob", False):
        # ``loss`` is the (total_nnz, block_size) behavior log-prob grid; no loss_coef.
        return loss, metrics
    if loss is None:
        return None, {}

    # Surface the (possibly annealed) student temperature alongside the other
    # actor/dflash/* metrics so the schedule is visible in the training logs.
    if isinstance(metrics, dict):
        metrics["dflash/loss_temperature"] = float(loss_temperature)
    return cfg.loss_coef * loss, metrics


def _make_patched_forward(original_forward):
    def patched_forward(self, *args, **kwargs):
        output = original_forward(*args, **kwargs)
        if getattr(self, "_dflash_active", False) and getattr(self, "_dflash_inputs", None) is not None:
            inputs = self._dflash_inputs
            try:
                result, metrics = _run_dflash_branch(self, output)
            finally:
                self._dflash_captured = {}
                self._dflash_final_hidden = None
            if inputs.get("return_old_logprob", False):
                # Behavior log-prob recompute pass: expose the (total_nnz, block_size)
                # grid so the engine can carry it on the batch for the vgrpo update.
                output.dflash_old_logp = result
            elif result is not None:
                output.dflash_loss = result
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


def _drafter_weight_sources(self):
    """Capture (pre-offload) detached refs to the drafter's source tensors.

    The colocate weight sync streams the standalone drafter (base embed / lm_head
    + draft body) lazily through :func:`_iter_drafter_weights`. That generator is
    consumed *after* the engine offloads params to CPU, so gathering live params
    then forces slow CPU all-gathers + host->device copies. Capturing detached
    snapshots here (before the offload) keeps each shard's GPU storage pinned, so
    the later ``full_tensor()`` gathers stay fast GPU all-gathers. Returns the
    mapping consumed by ``iter_drafter_weights(sources=...)``.
    """
    out_embed = self.get_output_embeddings()
    return {
        "embed": self.get_input_embeddings().weight.detach(),
        "lm_head": out_embed.weight.detach() if out_embed is not None else None,
        "draft": {name: tensor.detach() for name, tensor in self.dflash_draft.state_dict().items()},
    }


def _iter_drafter_weights(self, sources=None):
    """Yield ``(prefixed_name, full_tensor)`` for the standalone vLLM DFlash drafter.

    Tensors are materialized on the GPU stream device because the colocate weight
    transfer sends large weights over CUDA IPC, which rejects CPU tensors. When
    ``sources`` (from :func:`_drafter_weight_sources`, captured before the param
    offload) is provided the gathers run against those pinned-GPU snapshots;
    otherwise the live params are read (identical to the pre-optimization path).
    """
    prefix = self._dflash_cfg.drafter_weight_prefix
    device = getattr(self, "_dflash_device", None) or _stream_device()
    if sources is None:
        out_embed = self.get_output_embeddings()
        embed_src = self.get_input_embeddings().weight
        lm_src = out_embed.weight if out_embed is not None else None
        draft_items = self.dflash_draft.state_dict().items()
    else:
        embed_src = sources["embed"]
        lm_src = sources["lm_head"]
        draft_items = sources["draft"].items()
    embed_w = _full_detach_on_device(embed_src, device)
    lm_w = _full_detach_on_device(lm_src, device) if lm_src is not None else embed_w
    yield prefix + "embed_tokens.weight", embed_w
    yield prefix + "lm_head.weight", lm_w
    for name, tensor in draft_items:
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
    flat["lm_head.weight"] = _full_detach(out_embed.weight).cpu() if out_embed is not None else embed_w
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
    rms_norm_implementation: str = "eager",
    swiglu_mlp_implementation: str = "eager",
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
        rms_norm_implementation: fused-kernel backend for the drafter's
            ``Qwen3RMSNorm`` modules (synced with ``engine.rms_norm_implementation``).
            ``"eager"`` keeps the stock HF implementation.
        swiglu_mlp_implementation: fused-kernel backend for the drafter's
            ``Qwen3MLP`` modules (synced with ``engine.swiglu_mlp_implementation``).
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
    # Swap in veomni's fused Liger kernels (RMSNorm / SwiGLU) on the drafter's
    # stock Qwen3 submodules. This mirrors the base model's kernel selection and
    # only replaces forward methods, so the exported checkpoint format is intact.
    apply_drafter_kernel_patches(
        transformer,
        rms_norm_implementation=rms_norm_implementation,
        swiglu_mlp_implementation=swiglu_mlp_implementation,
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
    model._dflash_final_hidden = None
    model._dflash_hook_handles = [
        base_layers[lid].register_forward_hook(_make_capture_hook(model, lid)) for lid in target_layer_ids
    ]

    # Capture the base final pre-logit hidden (the teacher next-token distribution)
    # from the model's final norm. KL / TV / e2e_tv need it for the loss; every loss
    # type (incl. CE) uses it for the rejection-sampling TV acceptance metrics. The
    # hook no-ops unless DFlash is active, so it is harmless / cheap for CE. When the
    # final norm can't be located we hard-fail only for the losses that require it (the
    # metric silently degrades for CE rather than breaking training).
    _dflash_loss_type = getattr(dflash_config, "loss_type", "ce")
    final_norm = _locate_final_norm(model)
    if final_norm is not None:
        model._dflash_hook_handles.append(final_norm.register_forward_hook(_make_final_hidden_hook(model)))
    elif _dflash_loss_type in ("kl", "tv", "e2e_tv", "gac", "e2e_gac"):
        raise RuntimeError(
            "DFlash dflash.loss_type='kl'/'tv'/'e2e_tv'/'gac'/'e2e_gac' needs the base model's final norm to "
            "build the teacher distribution, but it could not be located. Use loss_type='ce' or expose "
            "a `.model.norm` / `.norm` module."
        )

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
    # Per-forward/backward cache of the all-gathered base ``lm_head`` (see
    # ``_dflash_cached_lm_head``). ``_on`` is opened by the engine for the scope of a
    # single fwd/bwd pass (constant base weights across its micro-batches); default off
    # keeps the un-cached (gather-every-call) behavior for other call paths.
    model._dflash_lm_head_full = None
    model._dflash_lm_head_cache_on = False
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
    model.drafter_weight_sources = MethodType(_drafter_weight_sources, model)
    model.save_dflash_checkpoint = MethodType(_save_dflash_checkpoint, model)

    # Patch the forward to add the gradient-isolated DFlash branch.
    model.forward = MethodType(_make_patched_forward(model.forward), model)

    # Close the drafter's backward span (opened on the draft loss in
    # ``_run_dflash_branch``) when the last draft parameter receives its gradient.
    # No-ops unless the step is armed via ``trainer.perf_profile_steps``.
    perf_profiler.watch_backward_end(transformer.parameters(), perf_profiler.DRAFTER_BACKWARD)

    logger.info(
        "Applied DFlash monkey-patch (block_size=%d, target_layers=%s, sharded=%s).",
        dflash_config.block_size,
        target_layer_ids,
        shard_fn is not None,
    )
    return model
