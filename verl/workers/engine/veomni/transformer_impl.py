# Copyright 2024 Bytedance Ltd. and/or its affiliates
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


import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from veomni.arguments import OpsImplementationConfig
from veomni.distributed import parallel_state
from veomni.distributed.offloading import build_activation_offloading_context
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models.auto import build_foundation_model
from veomni.optim import build_lr_scheduler, build_optimizer
from veomni.utils.seqlen_pos_transform_utils import prepare_fa_kwargs_from_position_ids

import verl.utils.torch_functional as verl_F
from verl.models.transformers.dflash import (
    apply_dflash_monkey_patch,
    build_rmpad_loss_mask,
    build_rmpad_response_layout,
)
from verl.models.transformers.mtp import apply_mtp_monkey_patch
from verl.trainer.config import CheckpointConfig
from verl.utils import perf_profiler
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import fsdp_version, materialize_grad_norm
from verl.utils.model import convert_weight_keys
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.ulysses import (
    get_ulysses_sequence_parallel_group,
    set_ulysses_sequence_parallel_group,
)
from verl.utils.veomni.router_replay import RouterReplayAction, VeOmniRouterReplay
from verl.workers.config import HFModelConfig, VeOmniEngineConfig, VeOmniOptimizerConfig
from verl.workers.engine.dflash_lr import attach_drafter_lr_schedule

from ..base import BaseEngineCtx, EngineRegistry
from ..fsdp.transformer_impl import FSDPEngine, FSDPEngineWithLMHead, FSDPEngineWithValueHead
from ..utils import enable_full_determinism, postprocess_batch_func, prepare_micro_batches
from .utils import (
    MOE_PARAM_HANDERS,
    VL_TYPE2INDEX,
    load_veomni_model_to_gpu,
    load_veomni_optimizer,
    offload_veomni_model_to_cpu,
    offload_veomni_optimizer,
)

logger = logging.getLogger(__file__)


def _split_draft_params_by_extra_parallel(
    params: Sequence[torch.nn.Parameter],
    *,
    extra_parallel_names: Sequence[str],
) -> tuple[dict[str, list[torch.nn.Parameter]], list[torch.nn.Parameter]]:
    """Classify draft parameters by ExtraParallel (e.g. EP) FSDP mesh.

    Matches the routing in ``veomni.optim.optimizer.build_extra_parallel_fsdp2_optimizer``
    so DFlash tensors land on the same underlying AdamW as the base model.
    """
    per_ep: dict[str, list[torch.nn.Parameter]] = {name: [] for name in extra_parallel_names}
    non_ep: list[torch.nn.Parameter] = []
    for p in params:
        if not p.requires_grad:
            continue
        placed = False
        if isinstance(p, DTensor):
            mesh = getattr(p, "device_mesh", None)
            mesh_names = getattr(mesh, "mesh_dim_names", []) if mesh is not None else []
            for para in extra_parallel_names:
                if f"{para}_fsdp" in mesh_names:
                    per_ep[para].append(p)
                    placed = True
                    break
        if not placed:
            non_ep.append(p)
    return per_ep, non_ep


class _ParamSubsetView:
    """A subset of a parallelized model's parameters, shaped like a model for VeOmni's clip.

    ``veomni.distributed.fsdp2.clip_grad_norm`` dispatches on the attributes a model carries
    (``_extra_parallel_param_groups`` for the ExtraParallel reduction,
    ``_fsdp_cpu_offload_enabled`` for the offload one) and otherwise reads ``parameters()``.
    Handing it this view is what lets the same reduction clip one isolated parameter bucket
    (policy vs DFlash draft vs MTP head) instead of the whole module.
    """

    def __init__(self, params, extra_parallel_groups=None, cpu_offload: bool = False):
        self._params = list(params)
        if extra_parallel_groups is not None:
            self._extra_parallel_param_groups = extra_parallel_groups
        self._fsdp_cpu_offload_enabled = cpu_offload

    def parameters(self):
        return iter(self._params)


def _register_dflash_param_groups_multi_optimizer(
    module: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dflash_groups: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add DFlash param groups to each sub-optimizer inside VeOmni ``MultiOptimizer``.

    ``MultiOptimizer`` does not initialize ``torch.optim.Optimizer`` state (no
    ``defaults``), so ``add_param_group`` must not be called on the wrapper.
    Also extend ``module._extra_parallel_param_groups`` so EP-aware grad
    clipping includes draft parameters.

    Returns the created param-group dicts (the live objects appended to the
    sub-optimizers, whose ``lr`` the scheduler updates in place) so callers can
    read the current drafter LR for metric reporting.
    """
    ps = parallel_state.get_parallel_state()
    optimizers_dict = getattr(optimizer, "optimizers_dict", None)
    if optimizers_dict is None:
        raise RuntimeError("Expected MultiOptimizer with optimizers_dict; got optimizer without optimizers_dict.")

    ep_groups = getattr(module, "_extra_parallel_param_groups", None)
    if ep_groups is None:
        raise RuntimeError(
            "DFlash + MultiOptimizer requires model._extra_parallel_param_groups "
            "(set by VeOmni ExtraParallel+FSDP2 optimizer build). "
            "If you hit this on a custom optimizer path, report the configuration."
        )

    created_groups: list[dict[str, Any]] = []
    for group in dflash_groups:
        group_opts = {k: v for k, v in group.items() if k != "params"}
        per_ep, non_ep = _split_draft_params_by_extra_parallel(
            group["params"],
            extra_parallel_names=ps.extra_parallel_names,
        )
        for para in ps.extra_parallel_names:
            plist = per_ep.get(para) or []
            if not plist:
                continue
            sub = optimizers_dict.get(para)
            if sub is None:
                raise RuntimeError(
                    f"DFlash training: draft has {para}-sharded parameters but the VeOmni "
                    f"MultiOptimizer has no sub-optimizer key {para!r}. "
                    "Unsupported optimizer / parallelism combination for DFlash."
                )
            new_group = {"params": plist, **group_opts}
            sub.add_param_group(new_group)
            created_groups.append(new_group)
            ep_groups[para].extend(plist)

        if non_ep:
            sub = optimizers_dict.get("non_extra_parallel")
            if sub is None:
                raise RuntimeError(
                    "DFlash training: draft has non-ExtraParallel parameters but the VeOmni "
                    "MultiOptimizer has no 'non_extra_parallel' sub-optimizer."
                )
            new_group = {"params": non_ep, **group_opts}
            sub.add_param_group(new_group)
            created_groups.append(new_group)
            ep_groups["non_extra_parallel"].extend(non_ep)

    return created_groups


class VeOmniEngine(FSDPEngine):
    _veomni_handles_position_ids = True

    def _apply_veomni_input_transforms(self, model_inputs: dict, micro_batch: TensorDict):
        """Apply VeOmni-specific input transforms shared by LM and value heads.

        Handles vision-language model masks, sequence parallel sharding,
        and flash attention kwargs from position_ids.
        """
        input_ids_rmpad = model_inputs["input_ids"]
        sp_enabled = parallel_state.get_parallel_state().sp_enabled
        sp_shard_collator = OmniSequenceShardCollator() if sp_enabled else None

        if self.module.config.model_type in VL_TYPE2INDEX.keys():
            image_mask = input_ids_rmpad == VL_TYPE2INDEX[self.module.config.model_type]["IMAGE_INPUT_INDEX"]
            video_mask = input_ids_rmpad == VL_TYPE2INDEX[self.module.config.model_type]["VIDEO_INPUT_INDEX"]
            model_inputs.update({"image_mask": image_mask, "video_mask": video_mask})

            if sp_enabled:
                sp_shard_collator(model_inputs)

        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        if use_remove_padding and model_inputs.get("position_ids", None) is not None:
            model_inputs.update(_prepare_veomni_flash_attention_kwargs(model_inputs["position_ids"]))
            if sp_enabled:
                model_inputs["position_ids"] = sp_shard_collator.sp_slice(model_inputs["position_ids"], dim=-1)

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: VeOmniEngineConfig,
        optimizer_config: VeOmniOptimizerConfig,
        checkpoint_config: CheckpointConfig,
        **kwargs,
    ):
        """
        Initialize the VeOmniEngine.

        Sets up distributed device meshes, LoRA, and offload policies based on config.

        Args:
            config: Configuration object with VeOmni and model settings.
        """

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        # VeOmniEngine only supports fsdp2.
        self.data_parallel_mode = "fsdp2"
        self.rank = dist.get_rank()

        fsdp_size = self.engine_config.fsdp_size
        world_size = dist.get_world_size()
        dp_size = world_size // self.engine_config.ulysses_parallel_size

        if fsdp_size < 0 or fsdp_size >= dp_size:
            data_parallel_replicate_size = 1
            data_parallel_shard_size = dp_size
        else:
            if dp_size % fsdp_size != 0:
                raise ValueError(
                    f"Data parallel size ({dp_size}) must be divisible by fsdp_size ({fsdp_size}). "
                    "Please adjust your parallel configuration."
                )
            data_parallel_replicate_size = dp_size // fsdp_size
            data_parallel_shard_size = fsdp_size

        parallel_state.init_parallel_state(
            dp_size=dp_size,
            dp_replicate_size=data_parallel_replicate_size,
            dp_shard_size=data_parallel_shard_size,
            extra_parallel_sizes=(self.engine_config.expert_parallel_size,),
            ulysses_size=self.engine_config.ulysses_parallel_size,
            dp_mode=self.data_parallel_mode,
        )

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        self.use_remove_padding = self.model_config.use_remove_padding

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = self.model_config.lora_rank > 0

        self.use_ulysses_sp = parallel_state.get_parallel_state().sp_enabled
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_parallel_size

        if self.use_ulysses_sp:
            self.ulysses_parallel_group = parallel_state.get_parallel_state().device_mesh["sp"].get_group()
        else:
            self.ulysses_parallel_group = None

        if self.engine_config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.engine_config.use_torch_compile  #  use torch compile by default
            else entropy_from_logits
        )

        # Router replay (R2 / R3) for MoE models. Controller is attached in
        # initialize() after the model is built; here we only record intent.
        self._router_replay_mode: str = self.engine_config.router_replay.mode
        self.enable_routing_replay: bool = self._router_replay_mode != "disabled"
        self._router_replay: VeOmniRouterReplay | None = None
        if self.enable_routing_replay:
            logger.info("VeOmniEngine: router_replay enabled, mode=%s", self._router_replay_mode)

        # DFlash speculative-decoding draft (optional, gradient-isolated add-on).
        # All draft logic lives in the model patch (verl/models/transformers/dflash);
        # the engine only wires in a few generic hooks. The draft is attached as an
        # FSDP-wrapped submodule of self.module, so its state (active flag, packed
        # inputs, helper methods) lives on the module instance, not the engine.
        self.dflash_config = getattr(self.model_config, "dflash", None)
        self._dflash_train_enabled = (
            self.dflash_config is not None
            and self.dflash_config.enable
            and self.dflash_config.enable_train
            and not self.engine_config.forward_only
        )
        # Toggled on only for the dedicated behavior-log-prob pass so the (forward-only)
        # log-prob path recomputes the drafter's ``old_log_prob`` for the vgrpo ratio.
        self._dflash_compute_old_logp = False
        # The draft is "present" on this engine (built + streamed to the rollout
        # drafter) whenever it is trained OR used by the rollout. Frozen mode
        # (enable_rollout=True, enable_train=False) builds + syncs the warm-started
        # draft without computing any draft loss, so the colocate rollout drafter
        # (which loads with load_format="dummy") receives real weights.
        self._dflash_present = (
            self.dflash_config is not None
            and self.dflash_config.enable
            and (self.dflash_config.enable_train or self.dflash_config.enable_rollout)
            and not self.engine_config.forward_only
        )
        self._dflash_num_micro_batches = 1
        # References to the draft's optimizer param-group dicts (when training). The LR
        # scheduler updates each group's ``lr`` in place, so reading ``group["lr"]`` here
        # yields the current drafter LR for metric reporting (see _maybe_compute_dflash_loss).
        self._dflash_optim_groups: list[dict[str, Any]] = []
        if self._dflash_train_enabled and not self.use_remove_padding:
            # The frozen path never runs the draft forward, so the rmpad loss-mask
            # requirement only applies when actually training the draft.
            raise RuntimeError("DFlash RL training requires model.use_remove_padding=True.")
        if self._dflash_present:
            logger.info(
                "VeOmniEngine: DFlash draft %s (block_size=%d, ulysses_parallel_size=%d).",
                "training enabled" if self._dflash_train_enabled else "frozen (rollout-only, not trained)",
                self.dflash_config.block_size,
                self.ulysses_sequence_parallel_size,
            )

        # MTP native speculative head (optional, gradient-isolated add-on). Mirrors
        # the DFlash wiring; all head logic lives in verl/models/transformers/mtp.
        self.mtp_config = getattr(self.model_config, "mtp", None)
        self._mtp_train_enabled = (
            self.mtp_config is not None
            and self.mtp_config.enable
            and self.mtp_config.enable_train
            and not self.engine_config.forward_only
        )
        self._mtp_present = (
            self.mtp_config is not None
            and self.mtp_config.enable
            and (self.mtp_config.enable_train or self.mtp_config.enable_rollout)
            and not self.engine_config.forward_only
        )
        self._mtp_num_micro_batches = 1
        # Drafter-only SFT warm-up: freeze the target model and train only the MTP
        # head. Only meaningful while the MTP loss is actually being optimized.
        self._mtp_freeze_base = self._mtp_train_enabled and bool(getattr(self.mtp_config, "freeze_base", False))
        if self._dflash_present and self._mtp_present:
            raise RuntimeError(
                "DFlash and MTP speculative heads cannot be enabled together on the VeOmni engine; "
                "enable exactly one of model.dflash / model.mtp."
            )
        if self._mtp_train_enabled and not self.use_remove_padding:
            raise RuntimeError("MTP RL training requires model.use_remove_padding=True.")
        if self._mtp_present:
            logger.info(
                "VeOmniEngine: MTP head %s (loss_type=%s, ulysses_parallel_size=%d).",
                "training enabled" if self._mtp_train_enabled else "frozen (rollout-only, not trained)",
                self.mtp_config.loss_type,
                self.ulysses_sequence_parallel_size,
            )

    def initialize(self):
        """
        Build the model, optimizer, and learning rate scheduler under VeOmni.

        Applies device, dtype, and precision configurations, including mixed precision.
        Sets up checkpoint manager and FLOPs counter.
        """
        self._moe_monitor = None
        self._moe_monitor_step = 0

        self._build_model_optimizer()
        self._init_moe_monitor()

        if self.enable_routing_replay:
            # Defense in depth: the VeOmniActorConfig check is the primary
            # fail-fast point and runs *before* engine init. By the time we get here,
            # ``_build_model_optimizer()`` has already finished — this
            # second check exists to catch direct ``VeOmniEngine``
            # instantiation paths that bypass the worker (e.g. unit tests,
            # standalone debug scripts) so the user gets a typed config
            # error instead of an opaque mid-step ``AttributeError`` on
            # ``input_ids.offsets()``.
            if not self.engine_config.use_remove_padding:
                raise RuntimeError(
                    "router_replay requires use_remove_padding=True. In VeOmni engine, "
                    "the non-remove-padding path also disables Ulysses SP slicing and "
                    "the fused-kernel log_probs path, and is not a tested production "
                    "configuration for MoE routing replay. Set "
                    "actor.model.use_remove_padding=True or "
                    "router_replay.mode='disabled'."
                )
            # Mirror the forward path's seqlen-bucket padding (see
            # FSDPEngine.prepare_model_inputs -> ulysses_pad_and_slice_inputs,
            # pad_to_multiple=seqlen_bucket_size) so REPLAY slices targets/mask
            # to the SAME per-rank length as the native router's top_indices.
            seqlen_bucket = getattr(self.engine_config, "seqlen_bucket_size", 1)
            self._router_replay = VeOmniRouterReplay(
                sp_group=self.ulysses_parallel_group,
                pad_to_multiple=seqlen_bucket if seqlen_bucket and seqlen_bucket > 1 else 1,
            )
            # Fails loudly if the VeOmni build in the environment does not
            # export `set_active_replay` yet (plan requires upgrading VeOmni
            # or disabling router_replay).
            self._router_replay.install(self.module)

        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
        )

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_optimizer,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def _build_optimizer(self, module):
        optimizer = build_optimizer(
            module,
            lr=self.optimizer_config.lr,
            betas=self.optimizer_config.betas,
            weight_decay=self.optimizer_config.weight_decay,
            optimizer_type=self.optimizer_config.optimizer,
        )
        get_optimizer_pre_hook = getattr(module, "get_optimizer_pre_hook", None)
        if get_optimizer_pre_hook is not None:
            optimizer_pre_hook = get_optimizer_pre_hook(module, module.config, self.data_parallel_mode)
            optimizer.register_step_pre_hook(optimizer_pre_hook)

        return optimizer

    def _build_lr_scheduler(self, optimizer):
        optim_config = self.optimizer_config
        lr_scheduler = build_lr_scheduler(
            optimizer,
            train_steps=optim_config.total_training_steps,
            lr=optim_config.lr,
            lr_min=optim_config.lr_min,
            lr_decay_style=optim_config.lr_scheduler_type,
            lr_decay_ratio=optim_config.lr_decay_ratio,
            lr_warmup_ratio=optim_config.lr_warmup_steps_ratio,
            lr_start=optim_config.lr_start,
        )
        attach_drafter_lr_schedule(
            lr_scheduler, self._dflash_optim_groups, self.dflash_config, optim_config.total_training_steps
        )

        return lr_scheduler

    def set_lr_scheduler_total_steps(self, total_training_steps: int):
        self.optimizer_config.total_training_steps = total_training_steps
        if getattr(self, "optimizer", None) is None:
            return
        self.lr_scheduler = self._build_lr_scheduler(self.optimizer)
        # FSDPCheckpointManager caches the scheduler object passed at construction time.
        # Repoint it to the rebuilt scheduler so checkpoint save/resume operate on the
        # scheduler that training actually uses. This method is invoked before the first
        # optimizer step (and, on resume, before load_checkpoint), so no progress is lost.
        if getattr(self, "checkpoint_manager", None) is not None:
            self.checkpoint_manager.lr_scheduler = self.lr_scheduler

    def _dflash_shard_fn(self, transformer):
        """FSDP2-shard the DFlash draft body to mirror the base model's policy.

        Sharding the draft as its own FSDP unit means FSDP handles gradient
        reduction across data-parallel ranks (no manual all-reduce needed).
        Mirrors veomni's ``parallelize_model_fsdp2`` (bf16 params, fp32 reduce).
        """
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

        ps = parallel_state.get_parallel_state()
        fsdp_kwargs = {
            "mesh": ps.fsdp_mesh,
            "reshard_after_forward": getattr(self.engine_config, "reshard_after_forward", True),
        }
        # The base model is upcast to fp32 + sharded with a bf16 forward / fp32
        # reduce mixed-precision policy by veomni; match it for the draft.
        fsdp_kwargs["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=True,
        )
        transformer = transformer.float()
        for layer in transformer.layers:
            fully_shard(layer, **fsdp_kwargs)
        fully_shard(transformer, **fsdp_kwargs)
        return transformer

    def _build_dflash(self, module, optimizer, train: bool = True):
        """Apply the DFlash model patch and (when training) register its optimizer group.

        The patch attaches an FSDP-sharded ``dflash_draft`` submodule + a wrapped
        forward that computes the gradient-isolated draft loss.

        When ``train`` is True we add the draft params as a dedicated optimizer
        group (own lr / weight decay) so the base policy's optimization is
        untouched. When ``train`` is False (frozen / rollout-only) we require a
        warm-started draft, freeze its parameters, and skip the optimizer group:
        the draft is only built so its weights can be streamed to the rollout
        drafter.
        """
        freeze_base = getattr(self.dflash_config, "freeze_base", False)
        apply_dflash_monkey_patch(
            module,
            self.dflash_config,
            device=get_device_id(),
            param_dtype=torch.float32 if self.engine_config.mixed_precision else torch.bfloat16,
            shard_fn=self._dflash_shard_fn,
            # Require a warm-started draft unless this is from-scratch drafter SFT
            # (freeze_base). Frozen rollout (train=False) AND RL co-training
            # (train=True, freeze_base=False) both want a real draft checkpoint and
            # should fail loudly on a missing/mistyped draft_model_path rather than
            # silently random-initializing.
            require_warmstart=not (train and freeze_base),
            # Sync the drafter's fused-kernel selection with the base model so the
            # hand-written Qwen3 drafter benefits from the same Liger RMSNorm /
            # SwiGLU kernels (the drafter is not covered by veomni's codegen patch).
            rms_norm_implementation=self.engine_config.rms_norm_implementation,
            swiglu_mlp_implementation=self.engine_config.swiglu_mlp_implementation,
        )
        if train and freeze_base:
            # Drafter SFT: freeze the base verifier so only the draft trains. The base
            # forward still runs (the draft reads its detached hidden states). The
            # optimizer was already built over the then-trainable base, so freezing now
            # just leaves those params with no gradient and the optimizer skips them.
            for name, param in module.named_parameters():
                if "dflash_draft" not in name:
                    param.requires_grad_(False)
        if train:
            dflash_groups = list(module.dflash_optimizer_param_groups())
            if getattr(optimizer, "_is_multi_optimizer", False):
                self._dflash_optim_groups = _register_dflash_param_groups_multi_optimizer(
                    module, optimizer, dflash_groups
                )
            else:
                for group in dflash_groups:
                    optimizer.add_param_group(group)
                self._dflash_optim_groups = dflash_groups
        else:
            module.dflash_draft.requires_grad_(False)
        log_gpu_memory_usage("After build DFlash draft", logger=logger)

    def _mtp_shard_fn(self, transformer):
        """FSDP2-shard the MTP head (mirrors ``_dflash_shard_fn``)."""
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

        ps = parallel_state.get_parallel_state()
        fsdp_kwargs = {
            "mesh": ps.fsdp_mesh,
            "reshard_after_forward": getattr(self.engine_config, "reshard_after_forward", True),
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=True,
            ),
        }
        transformer = transformer.float()
        for layer in transformer.layers:
            fully_shard(layer, **fsdp_kwargs)
        fully_shard(transformer, **fsdp_kwargs)
        return transformer

    def _mtp_moe_shard_fn(self, transformer):
        """Parallelize the MoE MTP head: EP-slice experts + FSDP2 (mirrors the base).

        Replicates the expert-parallel path of veomni's ``parallelize_model_fsdp2``
        on the standalone MTP submodule so its experts ride the *same* fused MoE
        kernel + EP all-to-all as the base policy:

        1. ``ParallelPlan.apply`` slices the fused ``experts.{gate_up,down}_proj``
           along the expert dim onto the ``ep`` mesh (each rank keeps 256/ep_size
           experts).
        2. ``fully_shard`` each layer's experts on the ``ep_fsdp`` sub-mesh
           (``Shard(1)``) with the EP gradient-divide factor, so their grads are
           DTensors on the ``ep_fsdp`` mesh and the VeOmni ``MultiOptimizer``
           routes them to the dedicated EP sub-optimizer.
        3. ``fully_shard`` the rest of each layer (attention / gate / shared
           expert / norms) and the root on the regular ``fsdp_mesh``.
        """
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
        from torch.distributed._tensor import Shard
        from veomni.distributed.parallel_plan import ParallelPlan

        ps = parallel_state.get_parallel_state()
        transformer = transformer.float()
        fsdp_kwargs = {
            "mesh": ps.fsdp_mesh,
            "reshard_after_forward": getattr(self.engine_config, "reshard_after_forward", True),
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=True,
            ),
        }

        if ps.ep_enabled:
            ep_plan = {
                "ep": {
                    "layers.*.mlp.experts.gate_up_proj": Shard(0),
                    "layers.*.mlp.experts.down_proj": Shard(0),
                }
            }
            ParallelPlan(extra_parallel_plan=ep_plan).apply(
                transformer, {"ep": ps.extra_parallel_fsdp_device_mesh["ep"]}
            )
            ep_fsdp_kwargs = dict(fsdp_kwargs)
            ep_fsdp_kwargs["mesh"] = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
            ep_fsdp_kwargs["shard_placement_fn"] = lambda param: Shard(1)
            grad_divide = ps.ep_gradient_divide_factor
            for layer in transformer.layers:
                experts = layer.mlp.experts
                fully_shard(experts, **ep_fsdp_kwargs)
                experts.set_gradient_divide_factor(grad_divide)
                fully_shard(layer, **fsdp_kwargs)
        else:
            for layer in transformer.layers:
                fully_shard(layer, **fsdp_kwargs)
        fully_shard(transformer, **fsdp_kwargs)
        return transformer

    def _build_mtp(self, module, optimizer, train: bool = True):
        """Apply the MTP model patch and (when training) register its optimizer group.

        Dense bases use FSDP-only sharding (``_mtp_shard_fn``); MoE bases use the
        EP-aware ``_mtp_moe_shard_fn`` so the MTP experts shard + run exactly like
        the base policy's experts. Sequence parallelism (Ulysses) is supported in
        both (the per-token loss is partitioned across the SP group in
        ``mtp_train_forward``); EP for the dense head is a no-op (no experts).
        """
        from verl.models.transformers.mtp.builder import get_text_config, is_moe_base

        is_moe = is_moe_base(get_text_config(self.model_config.hf_config))
        shard_fn = self._mtp_moe_shard_fn if is_moe else self._mtp_shard_fn
        apply_mtp_monkey_patch(
            module,
            self.mtp_config,
            self.model_config.hf_config,
            self.model_config.local_path,
            device=get_device_id(),
            param_dtype=torch.float32 if self.engine_config.mixed_precision else torch.bfloat16,
            shard_fn=shard_fn,
            require_warmstart=not train,
        )
        if train:
            mtp_groups = list(module.mtp_optimizer_param_groups())
            if getattr(optimizer, "_is_multi_optimizer", False):
                _register_dflash_param_groups_multi_optimizer(module, optimizer, mtp_groups)
            else:
                for group in mtp_groups:
                    optimizer.add_param_group(group)
        else:
            module.mtp_module.requires_grad_(False)
        log_gpu_memory_usage("After build MTP head", logger=logger)

    def _freeze_base_for_drafter_sft(self, module) -> None:
        """Freeze every base/target parameter so only the speculative head trains.

        Used by the drafter SFT warm-up (``mtp.freeze_base=True``): the MTP head is
        gradient-isolated from the base already, so freezing the base leaves the MTP
        loss as the sole trainable objective (the base CE term has no trainable
        leaves and becomes a frozen perplexity diagnostic). The MTP / DFlash
        submodules keep their ``requires_grad`` so they remain trainable.
        """
        aux_prefixes = ("mtp_module.", "dflash_draft.")
        num_frozen = 0
        for name, p in module.named_parameters():
            if name.startswith(aux_prefixes):
                continue
            if p.requires_grad:
                p.requires_grad_(False)
                num_frozen += 1
        logger.info(
            "VeOmniEngine: drafter SFT warm-up — froze %d base parameter tensor(s); training the MTP head only.",
            num_frozen,
        )

    def _get_model_config_path(self):
        """Return the config path (or PretrainedConfig) for build_foundation_model.

        Subclasses can override to modify the HF config before model construction
        (e.g. VeOmniEngineWithValueHead rewrites architectures to ForTokenClassification).
        """
        return self.model_config.local_hf_config_path

    def _build_model_optimizer(self):
        # build_foundation_model runs apply_ops_config(ops_implementation)
        # before constructing the model, so per-model device_patch files see
        # the resolved kernel backends.
        ops_implementation = OpsImplementationConfig(
            attn_implementation=self.engine_config.attn_implementation,
            moe_implementation=self.engine_config.moe_implementation,
            cross_entropy_loss_implementation=self.engine_config.cross_entropy_loss_implementation,
            rms_norm_implementation=self.engine_config.rms_norm_implementation,
            swiglu_mlp_implementation=self.engine_config.swiglu_mlp_implementation,
            rotary_pos_emb_implementation=self.engine_config.rotary_pos_emb_implementation,
            load_balancing_loss_implementation=self.engine_config.load_balancing_loss_implementation,
        )

        # Load base model with specified configuration and dtype
        module = build_foundation_model(
            config_path=self._get_model_config_path(),
            weights_path=self.model_config.local_path,
            torch_dtype="float32" if self.engine_config.mixed_precision else "bfloat16",
            attn_implementation=self.engine_config.attn_implementation,
            ops_implementation=ops_implementation,
            init_device=self.engine_config.init_device,
        )
        log_gpu_memory_usage("After load base model", logger=logger)

        # Qwen3.5's GatedDeltaNet (linear-attention) layers dispatch to FLA Triton
        # kernels (l2norm / causal_conv1d / fused gated-(RMS)Norm) whose autotune key
        # and a ``tl.constexpr`` both specialize on ``NB`` = a coarse bucket of the
        # packed token count. ``NB`` is *unused inside the kernel bodies*, yet under
        # RL (fixed #sequences per micro-batch ⇒ variable token count) it keeps
        # crossing buckets and forces re-autotune + JIT recompile long past warmup.
        # Swap in NB-free wrappers (numerically identical; single compilation) so
        # linear-attention compilation is token-count-independent.
        model_type = getattr(getattr(module, "config", None), "model_type", "") or ""
        if model_type.startswith("qwen3_5"):
            from verl.models.transformers.qwen3_5_nb_free_kernels import apply_qwen3_5_nb_free_kernel_patch

            apply_qwen3_5_nb_free_kernel_patch()

        # Applies parallel strategies to the model.
        log_gpu_memory_usage("Before parallelize model", logger=logger)
        module = build_parallelize_model(
            module,
            init_device=self.engine_config.init_device,
            weights_path=self.model_config.local_path,
            enable_full_shard=self.engine_config.enable_full_shard,
            enable_mixed_precision=self.engine_config.mixed_precision,
            enable_gradient_checkpointing=self.model_config.enable_gradient_checkpointing,
            enable_fsdp_offload=self.engine_config.enable_fsdp_offload,
            basic_modules=list(
                set(getattr(module, "_no_split_modules", None) or []) | set(self.engine_config.basic_modules)
            ),
            enable_reentrant=self.engine_config.enable_reentrant,
            enable_forward_prefetch=self.engine_config.forward_prefetch,
        )
        log_gpu_memory_usage("After parallelize model", logger=logger)

        if not self.engine_config.forward_only:
            # Initialize optimizer with model parameters and config settings
            optimizer = self._build_optimizer(module)
            # Build the DFlash draft + dedicated optimizer param group BEFORE the
            # scheduler so its base lr is tracked by the lr schedule. Frozen mode
            # (present but not trained) builds + freezes the draft without an
            # optimizer group so it can still be synced to the rollout drafter.
            if self._dflash_present:
                self._build_dflash(module, optimizer, train=self._dflash_train_enabled)
            if self._mtp_present:
                self._build_mtp(module, optimizer, train=self._mtp_train_enabled)
            # Drafter-only SFT warm-up: freeze the target model after the optimizer
            # (and MTP group) are built. The base tensors stay in the optimizer
            # groups but receive no gradient, so AdamW skips them and allocates no
            # optimizer state for them; only the MTP head is updated.
            if self._mtp_freeze_base:
                self._freeze_base_for_drafter_sft(module)
            # Create learning rate scheduler with warmup and decay settings
            lr_scheduler = self._build_lr_scheduler(optimizer)
        else:
            optimizer = None
            lr_scheduler = None

        self.module = module
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.model_fwd_context, self.model_bwd_context = build_activation_offloading_context(
            self.model_config.enable_activation_offload,
            self.model_config.enable_gradient_checkpointing,
            self.engine_config.activation_gpu_limit,
        )

    # ------------------------------------------------------------------ #
    # MoE expert-load monitor                                            #
    # ------------------------------------------------------------------ #

    def _init_moe_monitor(self) -> None:
        """Construct, attach hooks, and activate the MoE load-balance monitor."""
        interval = self.engine_config.moe_load_balance_monitor_interval
        if interval <= 0:
            return
        num_experts = getattr(self.module.config, "num_experts", None)
        if num_experts is None:
            logger.warning("moe_load_balance_monitor_interval > 0 but model has no num_experts; skipping.")
            return

        from veomni.utils.moe_monitor import MoERouterMonitor, attach_moe_router_monitor, set_active_monitor

        ps = parallel_state.get_parallel_state()
        self._moe_monitor = MoERouterMonitor(num_experts=num_experts, dp_group=ps.fsdp_group)
        set_active_monitor(self._moe_monitor)
        attached = attach_moe_router_monitor(self.module, self._moe_monitor)
        if attached == 0:
            logger.warning("MoE monitor: no recognized routers found; disabling.")
            self._moe_monitor.disable()
            set_active_monitor(None)
            self._moe_monitor = None
        else:
            logger.info(f"MoE monitor: attached to {attached} router(s), interval={interval}.")

    def _log_moe_metrics(self, outputs: Any) -> None:
        """All-reduce counts and log MoE metrics.

        Scalars and heatmap are logged directly via ``wandb.log`` on rank 0
        to avoid verl's ``allgather_dict_into_dict`` wrapping them in lists
        (which breaks wandb chart rendering).
        """
        moe_metrics = self._moe_monitor.compute_metrics(current_step=self._moe_monitor_step)
        if not moe_metrics:
            return

        if self.rank != 0:
            return

        try:
            import wandb
        except ImportError:
            return
        if wandb.run is None:
            return

        log_dict = {}
        for k, v in moe_metrics.items():
            if k.endswith("expert_load_heatmap"):
                start, end = self._moe_monitor._last_step_range
                log_dict[k] = wandb.Image(v, caption=f"Steps {start}-{end}")
            else:
                log_dict[k] = v
        wandb.log(log_dict, step=self._moe_monitor_step)

    def _clip_param_subset_norm_(self, params, max_norm: float, norm_type: float = 2.0) -> torch.Tensor:
        """Clip one isolated bucket through VeOmni's own (mesh-aware) grad-norm reduction.

        Under expert parallelism a bucket spans two device meshes -- experts are sharded on
        ``<para>_fsdp`` and everything else on ``dp_shard_sp`` -- and the generic util stacks
        all per-parameter norms into one op, which DTensor rejects across meshes. VeOmni's
        ``clip_grad_norm`` instead reduces each mesh's local p-th powers over that mesh's own
        process groups, so it is also the only reduction that counts an expert gradient once
        rather than once per EP rank. Feeding it a subset view of the model's ExtraParallel
        groups keeps that math while restricting it to this bucket.
        """
        from veomni.distributed.fsdp2 import clip_grad_norm as veomni_clip_grad_norm

        params = list(params)
        groups = getattr(self.module, "_extra_parallel_param_groups", None)
        subset_groups = None
        if groups is not None:
            owner = {id(p): key for key, plist in groups.items() for p in plist}
            subset_groups = {key: [] for key in groups}
            unregistered = []
            for param in params:
                key = owner.get(id(param))
                if key is None:
                    unregistered.append(param)
                else:
                    subset_groups[key].append(param)
            if unregistered:
                # Registered in no optimizer group: fall back to the mesh the param is
                # actually sharded on, so its norm is still reduced over that mesh's groups
                # instead of being counted as a dense one.
                names = parallel_state.get_parallel_state().extra_parallel_names
                per_para, non_para = _split_draft_params_by_extra_parallel(unregistered, extra_parallel_names=names)
                for para, plist in per_para.items():
                    subset_groups.setdefault(para, []).extend(plist)
                subset_groups.setdefault("non_extra_parallel", []).extend(non_para)

        view = _ParamSubsetView(
            params,
            extra_parallel_groups=subset_groups,
            cpu_offload=getattr(self.module, "_fsdp_cpu_offload_enabled", False),
        )
        return veomni_clip_grad_norm(view, max_norm, norm_type=norm_type)

    def _clip_grads(self, aux_max_norms: dict[str, float]):
        """VeOmni's whole-module clip path; isolated (per-submodule) clipping is inherited.

        Mirrors :meth:`FSDPEngine._clip_grads` but keeps VeOmni's own backend selection for
        the no-aux case: its parallelized module exposes ``clip_grad_norm_`` under FSDP1 and
        falls back to the generic util otherwise.
        """
        if aux_max_norms:
            return super()._clip_grads(aux_max_norms)

        self.aux_grad_norms: dict[str, float] = {}
        if hasattr(self.module, "clip_grad_norm_"):
            grad_norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.optimizer_config.clip_grad)
        return materialize_grad_norm(grad_norm), None

    def optimizer_step(self):
        """
        Perform an optimization step using the optimizer.

        The DFlash draft / MTP head are FSDP-sharded submodules of ``self.module``, so their
        gradients are reduce-scattered by FSDP alongside the base params. They are clipped
        under their *own* global norm (``dflash.max_grad_norm`` / ``mtp.max_grad_norm``) so
        that neither side's gradient magnitude can rescale the other's update; ``grad_norm``
        below is therefore the policy's own norm.
        """
        grad_norm, isolated = self._clip_grads(self._aux_clip_max_norms())
        if isolated is not None:
            self._drop_nonfinite_aux_grads(isolated)

        # Lazily build the grad-spike skipper (optim.grad_spike_skip_factor).
        skipper = getattr(self, "_grad_spike_skipper", None)
        if skipper is None and getattr(self.optimizer_config, "grad_spike_skip_factor", None):
            from verl.utils.grad_spike import GradSpikeSkipper

            skipper = GradSpikeSkipper(
                factor=self.optimizer_config.grad_spike_skip_factor,
                window=self.optimizer_config.grad_spike_skip_window,
                min_history=self.optimizer_config.grad_spike_skip_min_history,
                max_consecutive_skips=getattr(self.optimizer_config, "grad_spike_skip_max_consecutive", 8),
            )
            self._grad_spike_skipper = skipper

        self.grad_step_skipped = False
        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: grad_norm is not finite: {grad_norm}")
            self.grad_step_skipped = True
            if self._skip_policy_update(isolated):
                self.optimizer.step()
        elif skipper is not None and skipper.should_skip(grad_norm.item()):
            # A clipped-but-misdirected spike update can collapse the model;
            # dropping this one step is far cheaper than the recovery (see
            # verl/utils/grad_spike.py). The pre-clip norm is identical on all
            # ranks (all-reduced by the clip), so every rank skips
            # consistently. The LR schedule still advances. The skipper tracks the
            # policy's own norm, so a co-trained drafter's spikes neither trigger nor
            # mask a policy skip, and its update survives one.
            print(
                f"WARN: grad spike: norm {grad_norm.item():.3f} > {skipper.factor:g} x "
                f"median {skipper.last_median:.3f} (ratio {skipper.last_ratio:.1f}); "
                f"skipping optimizer step"
            )
            self.grad_step_skipped = True
            if self._skip_policy_update(isolated):
                self.optimizer.step()
        else:
            if skipper is not None and skipper.last_escape:
                print(
                    f"WARN: grad spike persisted for {skipper.max_consecutive_skips} consecutive steps; "
                    f"treating norm {grad_norm.item():.3f} as a regime shift -- applying (clipped) "
                    f"updates again and re-learning the baseline"
                )
            self.optimizer.step()
        return grad_norm.item()

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> Any:
        """
        Perform a forward pass and optionally a backward pass on a batch of data.

        Args:
            data: The input data for the forward pass, typically containing tensors and metadata.
            loss_function: The loss function to optimize. See `verl.workers.roles.utils.losses` for examples.
            forward_only: If True, perform only the forward pass. If False, perform forward and backward pass.

        Returns:
            Any: The output of the forward pass, which can be used for loss computation or other purposes.
        """
        if self._moe_monitor is not None:
            if forward_only:
                self._moe_monitor.pause()
            else:
                self._moe_monitor.resume()

        tu.assign_non_tensor(data, sp_size=parallel_state.get_parallel_state().ulysses_size)

        # compute num_tokens in global batch for loss normalization
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        # Record local micro-batch count so the DFlash / MTP branch can normalize
        # its loss for gradient accumulation (matches SpecForge accumulation_steps).
        self._dflash_num_micro_batches = max(len(micro_batches), 1)
        self._mtp_num_micro_batches = self._dflash_num_micro_batches

        # Open a DFlash lm_head cache scope for this pass: the base weights are constant
        # across these micro-batches (the optimizer only steps between passes), so the
        # branch all-gathers the shared (V, H) head once and reuses the clone instead of
        # re-gathering per micro-batch. Cleared in the finally so a later weight update
        # re-gathers. See monkey_patch._dflash_cached_lm_head.
        dflash_lm_head_cache = self._dflash_present and hasattr(self.module, "_dflash_lm_head_full")
        if dflash_lm_head_cache:
            self.module._dflash_lm_head_full = None
            self.module._dflash_lm_head_cache_on = True

        # Router replay state machine: decide RECORD vs REPLAY for this step.
        # RECORD: R2 compute_log_prob (forward_only=True).
        # REPLAY: R2 actor update, or R3 always (forward_only=True and False).
        rr_active = self.enable_routing_replay and tu.get_non_tensor_data(data, "enable_routing_replay", default=False)
        if rr_active:
            assert self._router_replay is not None
            if self._router_replay_mode == "R2" and forward_only:
                self._router_replay.begin_record()
            else:
                self._router_replay.begin_replay()

        # Wrap the per-step body in try/finally so the controller is always
        # reset to DISABLED even if forward / backward / postprocess raises.
        # Without this, an exception leaves _recorded / _targets pinned
        # (GPU memory) until the next successful step's begin_record/replay
        # clears them, which may never happen if the caller (Ray actor) tears
        # down the worker after the failure.
        try:
            output_lst = []
            # Per-microbatch metadata for RECORD aggregation (pad_size for SP pad trim,
            # cu_seqlens for per-sample split). Collected via side-channel on the
            # micro_batch TensorDict during prepare_model_inputs.
            pad_size_per_mb: list[int] = []
            cu_seqlens_per_mb: list[torch.Tensor] = []

            for micro_batch in micro_batches:
                if rr_active:
                    # Singular form: stash the entire list as one NonTensorData.
                    # The plural ``assign_non_tensor`` auto-dispatches lists to a
                    # NonTensorStack (batch_size=[len(list)]), which mutates the
                    # lazy-stacked micro_batch's batch_size and is rejected.
                    tu.assign_non_tensor_data(micro_batch, "_router_replay_pad_size_out", pad_size_per_mb)
                    tu.assign_non_tensor_data(micro_batch, "_router_replay_cu_seqlens_out", cu_seqlens_per_mb)

                with perf_profiler.record(perf_profiler.MICRO_FORWARD, align=True), self.model_fwd_context:
                    loss, meta_info = self.forward_step(
                        micro_batch, loss_function=loss_function, forward_only=forward_only
                    )
                if not forward_only:
                    with perf_profiler.record(perf_profiler.MICRO_BACKWARD, align=True), self.model_bwd_context:
                        loss.backward()

                output_lst.append(meta_info)

                # Advance the per-mb counter on the controller. RECORD bumps
                # ``_mb_index`` so the next micro-batch's first router fire writes
                # into the next slot (recompute-in-backward of *this* mb has
                # already finished by here, so its detection window is closed).
                # Skip the bump after the last micro-batch: collect_recorded
                # cross-checks that every layer has exactly num_micro_batches
                # entries, so we must not advance past the last one.
                if rr_active and self._router_replay.action is RouterReplayAction.RECORD:
                    if len(output_lst) < len(micro_batches):
                        self._router_replay.advance_record_microbatch()

            if rr_active and self._router_replay.action is RouterReplayAction.RECORD:
                # ``collect_recorded`` already checks pad_size_per_mb internally;
                # cu_seqlens_per_mb is engine-local, so we cross-check here for
                # a clear error if anything (e.g. a deep-copying TD op) breaks
                # the by-reference side-channel contract.
                n_mb = len(micro_batches)
                if not (len(pad_size_per_mb) == len(cu_seqlens_per_mb) == n_mb):
                    raise RuntimeError(
                        f"router_replay RECORD aggregation: side-channel lengths "
                        f"diverge — pad_size_per_mb={len(pad_size_per_mb)}, "
                        f"cu_seqlens_per_mb={len(cu_seqlens_per_mb)}, "
                        f"num_micro_batches={n_mb}."
                    )
                # Per-microbatch recorded indices -> per-sample nested tensors,
                # attached to each output_lst entry so postprocess_batch_func can
                # unbind + restore the original batch order, matching log_probs /
                # entropy flow.
                per_mb_flat = self._router_replay.collect_recorded(
                    pad_size_per_mb=pad_size_per_mb,
                    num_micro_batches=n_mb,
                )
                for i, (flat, cu) in enumerate(zip(per_mb_flat, cu_seqlens_per_mb, strict=True)):
                    output_lst[i].setdefault("model_output", {})["routed_experts"] = (
                        torch.nested.nested_tensor_from_jagged(flat, offsets=cu)
                    )

            result = postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
            if not forward_only and self._moe_monitor is not None:
                self._moe_monitor_step += 1
                interval = self.engine_config.moe_load_balance_monitor_interval
                if interval > 0 and self._moe_monitor_step % interval == 0:
                    self._log_moe_metrics(result)
            return result
        finally:
            if rr_active:
                self._router_replay.clear()
            if dflash_lm_head_cache:
                # Free the cached (V, H) head and close the scope so the next pass
                # re-gathers against possibly-updated base weights.
                self.module._dflash_lm_head_cache_on = False
                self.module._dflash_lm_head_full = None

    def get_data_parallel_rank(self):
        return parallel_state.get_parallel_state().device_mesh.get_local_rank("dp")

    def get_data_parallel_size(self):
        return torch.distributed.get_world_size() // parallel_state.get_parallel_state().ulysses_size

    def get_data_parallel_group(self):
        if parallel_state.get_parallel_state().ulysses_size > 1:
            return parallel_state.get_parallel_state().device_mesh.get_group(mesh_dim="dp")
        else:
            return torch.distributed.group.WORLD

    def get_model_parallel_group(self):
        raise NotImplementedError

    def get_context_parallel_group(self):
        raise NotImplementedError

    def is_mp_src_rank_with_outputs(self):
        """
        Whether the current rank is the first rank in model parallel group that contains model outputs
        """
        if parallel_state.get_parallel_state().ulysses_size > 1:
            is_collect = parallel_state.get_parallel_state().device_mesh["ulysses"].get_local_rank() == 0
        else:
            is_collect = True
        return is_collect

    def train_mode(self, **kwargs):
        """
        Return a context manager that switches to training mode with VeOmni-specific handling.

        Includes parameter and optimizer offload entry/exit.
        """
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        """
        Return a context manager that switches to evaluation mode with VeOmni-specific handling.

        Includes activation offload entry/exit.
        """
        return EngineEvalModeCtx(self, **kwargs)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move model parameters, optimizer states, or both to the specified device.
        Note that this function executes irrespective of offload config. It serves as manual control.

        Args:
            device: Target device identifier.
            model: If True, move the model.
            optimizer: If True, move the optimizer states.
        """
        super(FSDPEngine, self).to(device=device, model=model, optimizer=optimizer, grad=grad)

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_veomni_model_to_gpu(self.module)
            if optimizer and self.optimizer is not None:
                load_veomni_optimizer(self.optimizer, device)
        elif device == "cpu":
            if model:
                offload_veomni_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_veomni_optimizer(self.optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """
        Save VeOmni checkpoint, handling parameter offload as needed.
        """
        origin_module_device = next(self.module.parameters()).device.type
        if self._is_offload_param or origin_module_device == "cpu":
            load_veomni_model_to_gpu(self.module)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )

        if self._dflash_train_enabled and hasattr(self.module, "save_dflash_checkpoint"):
            import os

            # DFlash is a standalone drafter: export it to its own directory
            # (separate target + drafter dirs, matching the input layout).
            # Collective gather inside; only rank 0 writes the files.
            self.module.save_dflash_checkpoint(os.path.join(local_path, "dflash"))

        # NOTE: the MTP head is intentionally NOT written to a standalone ``mtp/``
        # directory. The native Qwen3.5 layout stores ``mtp.*`` *inside* the base
        # safetensors, so the trained head is embedded into the single
        # ``huggingface/`` checkpoint by the checkpoint manager (via the aux
        # rename + collect_hf_expert_full_state EP gather), matching the input.

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_veomni_model_to_cpu(self.module)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        """
        Load VeOmni checkpoint, restoring parameters and optimizer state.
        """
        if self._is_offload_param:
            load_veomni_model_to_gpu(self.module)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_veomni_model_to_cpu(self.module)

        if self._is_offload_optimizer:
            offload_veomni_optimizer(self.optimizer)

    def get_per_tensor_param(self, **kwargs):
        load_veomni_model_to_gpu(self.module)

        params = self.module.state_dict()
        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))

        # Auxiliary submodules (e.g. the DFlash draft) must not be streamed to the
        # base rollout model; they are emitted separately via iter_drafter_weights.
        aux_prefixes = tuple(getattr(self.module, "_aux_module_prefixes", ()))
        # Stream the drafter whenever the draft is present (trained or frozen), so the
        # colocate rollout drafter (load_format="dummy") receives real weights.
        emit_drafter = self._dflash_present and hasattr(self.module, "iter_drafter_weights")

        # Capture the drafter source refs (detached snapshots of embed/lm_head/draft
        # body) BEFORE offloading. Like the base `state_dict()` snapshot above, these
        # detached refs stay pinned to their GPU storage across the CPU offload, so
        # the lazy full-tensor gathers in the generator run as fast GPU all-gathers.
        # Capturing them lazily (post-offload) would instead force slow CPU
        # all-gathers + host->device copies (observed ~11s for a 4B drafter).
        drafter_sources = (
            self.module.drafter_weight_sources()
            if emit_drafter and hasattr(self.module, "drafter_weight_sources")
            else None
        )

        # MTP head: streamed under its native mtp.* names in the SAME (un-prefixed)
        # stream as the base weights. The vLLM base model skips mtp.* while the vLLM
        # MTP drafter loads them, so no prefix routing is needed (unlike DFlash).
        emit_mtp = self._mtp_present and hasattr(self.module, "iter_mtp_weights")
        mtp_sources = (
            self.module.mtp_weight_sources() if emit_mtp and hasattr(self.module, "mtp_weight_sources") else None
        )

        if self._is_offload_param:
            offload_veomni_model_to_cpu(self.module)

        device = get_device_id()
        ps = parallel_state.get_parallel_state()
        model_type = getattr(self.module.config, "model_type", "default")
        process_func = MOE_PARAM_HANDERS.get(model_type, lambda n, t: iter([(n, t)]))

        def param_generator():
            for name, param in params.items():
                if aux_prefixes and name.startswith(aux_prefixes):
                    continue
                unsharded_tensor = param.full_tensor() if isinstance(param, DTensor) else param

                is_expert_layer = "mlp.experts." in name
                is_proj = any(p in name for p in ["down_proj", "gate_proj", "up_proj", "gate_up_proj"])

                if is_expert_layer and is_proj and ps.ep_enabled:
                    output_shape = list(unsharded_tensor.shape)
                    output_shape[0] *= ps.extra_parallel_sizes["ep"]
                    stacked_tensor = torch.empty(output_shape, dtype=unsharded_tensor.dtype, device=device)

                    # all gather expert tensors [32, H, I] -> [128, H, I]
                    torch.distributed.all_gather_into_tensor(stacked_tensor, unsharded_tensor, group=ps.ep_group)
                    yield from process_func(name, stacked_tensor)

                    del stacked_tensor
                else:
                    if is_expert_layer:
                        yield from process_func(name, unsharded_tensor)
                    else:
                        yield name, unsharded_tensor

            if emit_drafter:
                # Emit the standalone DFlash drafter weights (base embed/lm_head +
                # trained draft body), prefixed so the colocate worker routes them
                # only to the independent vLLM DFlash drafter. Sources were captured
                # pre-offload so these gathers stay on GPU.
                yield from self.module.iter_drafter_weights(sources=drafter_sources)

            if emit_mtp:
                # Emit the trained MTP head under mtp.* (un-prefixed stream).
                yield from self.module.iter_mtp_weights(sources=mtp_sources)

        # TODO: support VeOmni LoRA
        return param_generator(), None


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, VeOmniEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        if hasattr(self.engine.module, "_dflash_active"):
            # The draft branch stays off for a plain log-prob recompute, but is turned on
            # when ``_dflash_compute_old_logp`` is set (vgrpo drafter) so the drafter's
            # behavior ``old_log_prob`` rides this same forward-only actor pass that
            # recomputes the base old log-prob -- no dedicated second forward.
            self.engine.module._dflash_active = self.engine._dflash_train_enabled and getattr(
                self.engine, "_dflash_compute_old_logp", False
            )
        if hasattr(self.engine.module, "_mtp_active"):
            self.engine.module._mtp_active = False
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, VeOmniEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if parallel_state.get_parallel_state().dp_shard_size > 1:
            if fsdp_version(self.engine.module) == 1:
                self.engine.module._handle.reshard(True)
            elif fsdp_version(self.engine.module) == 2:
                self.engine.module.reshard()

        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, VeOmniEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        if hasattr(self.engine.module, "_dflash_active"):
            # Only activate the draft branch (capture hooks + loss) when training.
            # In frozen mode the draft is present but never run on the trainer.
            self.engine.module._dflash_active = self.engine._dflash_train_enabled
        if hasattr(self.engine.module, "_mtp_active"):
            self.engine.module._mtp_active = self.engine._mtp_train_enabled
        # TODO: Switch to eval mode after Integrating the CI environment
        # VeOmni (ref: https://github.com/ByteDance-Seed/VeOmni/pull/421)
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, VeOmniEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)
        self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@dataclass
class OmniSequenceShardCollator:
    """
    Data collator to chunk inputs along the sequence length.
    """

    # features to slice sequence dimension
    sp_slice_features: dict[str, int] = field(
        default_factory=lambda: {
            "input_ids": -1,
            "labels": -1,
            "pixel_values": 0,
            "pixel_values_videos": 0,
        },
        metadata={"help": "features to slice sequence dimension."},
    )

    # features to padding sequence dimension
    padding_features: dict[str, int] = field(
        default_factory=lambda: {
            "pixel_values": 0,
            "pixel_values_videos": 0,
        },
        metadata={"help": "features to padding sequence dimension."},
    )

    # padding scale for padding features
    padding_scale: dict[str, int] = field(
        default_factory=lambda: {"pixel_values": 4, "pixel_values_videos": 4},
        metadata={"help": "padding scale for padding features."},
    )

    def __post_init__(self):
        self.sp_size = parallel_state.get_parallel_state().sp_size
        self.sp_rank = parallel_state.get_parallel_state().sp_rank

    def sp_slice(self, feature: torch.Tensor, dim: int = -1) -> dict[str, "torch.Tensor"]:
        seq_length = feature.size(dim)
        sp_chunk_size = (seq_length + self.sp_size - 1) // self.sp_size
        return feature.narrow(dim, self.sp_rank * sp_chunk_size, sp_chunk_size)

    def sp_padding(
        self, tensor: "torch.Tensor", dim: int = -1, pad_value: int = 0, pad_scale: int = 1
    ) -> "torch.Tensor":
        """
        Pads a tensor with pad_length to aligns tensor with sp size.
        """
        seq_length = tensor.size(dim)
        scale_sp_size = self.sp_size * pad_scale

        sp_chunk_size = (seq_length + scale_sp_size - 1) // scale_sp_size
        pad_size = sp_chunk_size * scale_sp_size - seq_length
        if pad_size == 0:
            return tensor

        pad_shape = list(tensor.shape)
        pad_shape[dim] = pad_size
        pad = torch.full(pad_shape, fill_value=pad_value, dtype=tensor.dtype, device=tensor.device)
        return torch.cat((tensor, pad), dim=dim)

    def __call__(self, batch: Sequence[dict[str, "torch.Tensor"]]) -> dict[str, "torch.Tensor"]:
        for key in batch.keys():
            if key in self.padding_features.keys():
                batch[key] = self.sp_padding(
                    batch[key],
                    dim=self.sp_slice_features.get(key, -1),
                    pad_value=self.padding_features[key],
                    pad_scale=self.padding_scale.get(key, 1),
                )

        # sp slice
        for key in batch.keys():
            if key in self.sp_slice_features.keys():
                batch[key] = self.sp_slice(batch[key], dim=self.sp_slice_features[key])

        return batch


def _prepare_veomni_flash_attention_kwargs(position_ids: torch.Tensor) -> dict[str, torch.Tensor | int]:
    """Normalize packed position_ids layout and derive varlen FlashAttention kwargs.

    Supported formats for use_remove_padding=true:
        - 2D: (1, total_nnz) - standard packed format
        - 3D: (rope_dim, 1, total_nnz) - VeRL mRoPE packed format
    """
    if position_ids.dim() == 2:
        # (1, total_nnz) - standard packed format
        fa_position_ids = position_ids
    elif position_ids.dim() == 3:
        # (rope_dim, 1, total_nnz) - VeRL mRoPE packed format
        if position_ids.shape[1] == 1:
            fa_position_ids = position_ids[0]
        else:
            raise ValueError(
                f"Unsupported 3D position_ids shape: {tuple(position_ids.shape)}, expected (rope_dim, 1, total_nnz)"
            )
    else:
        raise ValueError(
            f"Unsupported position_ids rank: {position_ids.dim()}, "
            f"expected 2 (1, total_nnz) or 3 (rope_dim, 1, total_nnz)"
        )

    (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(fa_position_ids)
    return {
        "cu_seq_lens_q": cu_seq_lens_q,
        "cu_seq_lens_k": cu_seq_lens_k,
        "max_length_q": max_length_q,
        "max_length_k": max_length_k,
    }


@EngineRegistry.register(model_type="language_model", backend=["veomni"], device=["cuda", "npu"])
class VeOmniEngineWithLMHead(VeOmniEngine, FSDPEngineWithLMHead):
    def prepare_model_inputs(self, micro_batch: TensorDict):
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)
        self._apply_veomni_input_transforms(model_inputs, micro_batch)

        # MTP: hand the patched base forward the packed per-sample inputs it needs.
        if self._mtp_train_enabled and getattr(self.module, "_mtp_active", False):
            self._set_mtp_inputs(micro_batch, output_args)

        # Activate VeOmni's chunk_logprobs path: ForCausalLMLoss short-circuits
        # to per-token log_probs/entropy on return_log_probs=True. Pass the
        # already-rolled labels as shift_labels so chunk_logprobs skips its
        # internal causal shift and the output seq length matches the input —
        # prepare_model_outputs().squeeze(0) then lands at (total_nnz,).
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        if use_fused_kernels and use_remove_padding:
            input_ids_rmpad = model_inputs["input_ids"]
            shift_labels = output_args["input_ids_rmpad_rolled"].unsqueeze(0)
            model_inputs["labels"] = input_ids_rmpad
            model_inputs["shift_labels"] = shift_labels
            model_inputs["return_log_probs"] = True

            # Pass teacher top-K tensors so ForCausalLMLoss routes to
            # chunk_topk_distill_function for fused distillation. TD keys
            # teacher_ids / teacher_logprobs are populated by verl's native
            # distillation pipeline (see verl/trainer/distillation/losses.py).
            distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)
            if distillation_use_topk and "teacher_ids" in micro_batch.keys():
                if "teacher_logprobs" not in micro_batch.keys():
                    raise ValueError(
                        "teacher_ids present without teacher_logprobs; "
                        "both must be provided together for fused top-K distillation."
                    )
                # Kernel kwarg names follow veomni's chunk_topk_distill_function API.
                teacher_topk_ids = micro_batch["teacher_ids"].values().unsqueeze(0)
                teacher_topk_log_probs = micro_batch["teacher_logprobs"].values().unsqueeze(0)
                # SP-slice along seqlen (dim=1); teacher tensors are 3D
                # (1, total_nnz, K) so use slice_input_tensor directly —
                # ulysses_pad_and_slice_inputs hardcodes 2D.
                if self.use_ulysses_sp:
                    from verl.utils.ulysses import slice_input_tensor

                    teacher_topk_ids = slice_input_tensor(teacher_topk_ids, dim=1, padding=True)
                    teacher_topk_log_probs = slice_input_tensor(teacher_topk_log_probs, dim=1, padding=True)
                model_inputs["teacher_topk_ids"] = teacher_topk_ids
                model_inputs["teacher_topk_log_probs"] = teacher_topk_log_probs

        # Router replay plumbing. Two responsibilities:
        #   (1) snapshot the ulysses pad_size for this micro-batch so
        #       forward_backward_batch can trim it during RECORD aggregation;
        #   (2) during REPLAY, slice this micro-batch's routed_experts along
        #       the same pad+SP rule that super().prepare_model_inputs used
        #       for input_ids, then feed per-layer targets to the controller.
        self._maybe_push_router_replay_state(micro_batch, output_args)

        return model_inputs, output_args

    def _set_dflash_inputs(self, micro_batch: TensorDict, output_args: dict) -> None:
        """Stash the packed per-sample inputs the patched forward's draft branch needs.

        The heavy DFlash logic (anchor sampling, masks, loss, metrics) lives in the
        model patch; here we only marshal the packed ``input_ids``, sample
        boundaries and a packed response loss-mask off the micro-batch, plus the
        Ulysses SP context (group / size / rank and the base model's ``pad_size``)
        so the patch can gather the sequence-sharded context hidden states and
        partition the draft blocks across the SP group.
        """
        input_ids_nested = micro_batch["input_ids"]
        cu_seqlens = input_ids_nested.offsets()
        input_ids_flat = input_ids_nested.values()  # (total_nnz,)

        # RL micro-batches carry a padded `response_mask`; SFT micro-batches carry a
        # packed per-token `loss_mask` (1 on the supervised/assistant tokens) that is
        # already the per-token target mask the draft wants, so it's used verbatim.
        response_mask = micro_batch.get("response_mask", None)
        resp_sel = None
        response_lens = None
        if response_mask is not None:
            loss_mask_flat, resp_sel, response_lens = build_rmpad_response_layout(
                response_mask, cu_seqlens, input_ids_flat.numel()
            )
        else:
            loss_mask = micro_batch.get("loss_mask", None)
            if loss_mask is None:
                raise RuntimeError("DFlash training requires 'response_mask' or 'loss_mask' in the micro-batch.")
            loss_mask_values = loss_mask.values() if hasattr(loss_mask, "values") else loss_mask.reshape(-1)
            loss_mask_flat = loss_mask_values.reshape(-1).float()

        # Full (pre-SP-slice) packed RoPE positions from the base input. mRoPE packs
        # them as (rope_dim, total_nnz); the draft uses standard 1D RoPE, so take the
        # first (temporal) component, mirroring _prepare_veomni_flash_attention_kwargs.
        position_ids_nested = micro_batch.get("position_ids", None)
        position_ids_flat = None
        if position_ids_nested is not None:
            pos_vals = position_ids_nested.values() if hasattr(position_ids_nested, "values") else position_ids_nested
            if pos_vals.dim() > 1:
                pos_vals = pos_vals[0]
            position_ids_flat = pos_vals.reshape(-1)

        # Several draft losses reuse the base RL rollout's group-relative advantage --
        # vgrpo inside the loss value, the adv_weight_beta / adv_anchor_lambda knobs to
        # reshape the per-row weight and the anchor allocation. Pack the per-token
        # advantage (aligned to the full pre-SP-slice sequence) when the configured loss
        # needs it. The behavior log-prob recompute (``compute_old_logp``) only needs
        # -CE, so advantages are not required on that forward-only pass.
        from verl.models.transformers.dflash import (
            dflash_needs_advantages,
            dflash_needs_entropy,
            dflash_needs_spec_accept,
        )

        compute_old_logp = getattr(self, "_dflash_compute_old_logp", False)
        dflash_cfg = getattr(self.module, "_dflash_cfg", None)
        is_vgrpo = dflash_cfg is not None and getattr(dflash_cfg, "loss_type", "ce") == "vgrpo"
        advantages_flat = None
        if dflash_needs_advantages(dflash_cfg) and not compute_old_logp:
            advantages = micro_batch.get("advantages", None)
            if advantages is None or response_mask is None:
                raise RuntimeError(
                    "The configured DFlash draft loss consumes the rollout advantage but 'advantages' / "
                    "'response_mask' are missing from the micro-batch."
                )
            from verl.models.transformers.dflash import build_rmpad_advantages

            advantages_flat = build_rmpad_advantages(
                advantages,
                response_mask,
                cu_seqlens,
                input_ids_flat.numel(),
                resp_sel=resp_sel,
            )

        # Tier-1 deficit allocation: pack the base-policy entropy the log-prob pass already
        # computed (kept on the batch when entropy_deficit_bins is set).
        entropy_flat = None
        if dflash_needs_entropy(dflash_cfg) and not compute_old_logp:
            entropys = micro_batch.get("entropys", None)
            if entropys is None or response_mask is None:
                raise RuntimeError(
                    "The configured DFlash draft loss allocates anchors by base entropy but 'entropys' / "
                    "'response_mask' are missing from the micro-batch. The trainer must keep entropys "
                    "on the batch when dflash.entropy_deficit_bins is set."
                )
            from verl.models.transformers.dflash import build_rmpad_advantages

            entropy_flat = build_rmpad_advantages(
                entropys,
                response_mask,
                cu_seqlens,
                input_ids_flat.numel(),
                resp_sel=resp_sel,
            )

        # Idea B: pack the rollout's per-token acceptance record so the allocator can
        # anchor where the drafter was actually rejected at serving time.
        spec_accept_flat = None
        if dflash_needs_spec_accept(dflash_cfg) and not compute_old_logp:
            spec_accept_codes = micro_batch.get("spec_accept_codes", None)
            if spec_accept_codes is None or response_mask is None:
                raise RuntimeError(
                    "The configured DFlash draft loss allocates anchors by the rollout acceptance "
                    "record but 'spec_accept_codes' / 'response_mask' are missing from the "
                    "micro-batch. The rollout engine must run the "
                    "vllm-spec-rounds-per-request patch."
                )
            from verl.models.transformers.dflash import build_rmpad_advantages

            # Same response-aligned scatter as advantages; the codes are small exact
            # integers, so the float32 round trip is lossless.
            spec_accept_flat = build_rmpad_advantages(
                spec_accept_codes,
                response_mask,
                cu_seqlens,
                input_ids_flat.numel(),
                resp_sel=resp_sel,
            ).to(torch.int8)

        # For the update, reconstruct the sequence-aligned behavior tensor recomputed on the
        # actor log-prob pass -- carried per-response-token like ``advantages`` -- into
        # packed (total_nnz, block_size + 1): [:, :-1] is the behavior log-prob grid, [:, -1]
        # is the frozen anchor mask replayed so both passes evaluate the same anchors.
        # Absent for the first step / non-vgrpo, so the vgrpo ratio degenerates to 1.
        old_logp_flat = None
        anchor_mask_flat = None
        if is_vgrpo and not compute_old_logp:
            old_logp_padded = micro_batch.get("dflash_old_log_prob", None)
            if old_logp_padded is not None and response_mask is not None:
                from verl.models.transformers.dflash import build_rmpad_block_grid

                packed = build_rmpad_block_grid(
                    old_logp_padded,
                    response_mask,
                    cu_seqlens,
                    input_ids_flat.numel(),
                    resp_sel=resp_sel,
                    response_lens=response_lens,
                )
                old_logp_flat = packed[:, :-1].contiguous()
                anchor_mask_flat = packed[:, -1].contiguous()

        sp_size = self.ulysses_sequence_parallel_size
        sp_group = self.ulysses_parallel_group
        sp_rank = torch.distributed.get_rank(group=sp_group) if sp_size > 1 else 0

        self.module._dflash_inputs = {
            "input_ids": input_ids_flat,
            "cu_seqlens": cu_seqlens,
            "loss_mask": loss_mask_flat,
            "advantages": advantages_flat,
            "entropy": entropy_flat,
            "spec_accept_codes": spec_accept_flat,
            "old_logp": old_logp_flat,
            "anchor_mask": anchor_mask_flat,
            "anchor_seed": self._next_dflash_anchor_seed(micro_batch),
            "return_old_logprob": compute_old_logp,
            "position_ids": position_ids_flat,
            "pad_size": output_args.get("pad_size", 0),
            "sp_group": sp_group,
            "sp_size": sp_size,
            "sp_rank": sp_rank,
            # Progress along the run, used by the draft branch to anneal the gac /
            # e2e_gac student temperature (loss_temperature_scheduler). global_step is
            # threaded from the trainer as non-tensor meta; absent (e.g. RL co-train)
            # it defaults to 0 so the schedule simply holds the initial temperature.
            "global_step": int(tu.get_non_tensor_data(data=micro_batch, key="global_step", default=0)),
            "total_training_steps": int(getattr(self.optimizer_config, "total_training_steps", 0) or 0),
        }

    def _maybe_compute_dflash_loss(
        self, *, raw_output, model_output, output_args, micro_batch: TensorDict, forward_only: bool
    ):
        """Read the gradient-isolated DFlash draft loss attached by the model patch.

        The patched base forward computes the draft loss + metrics in-line and
        stashes them on the output; here we just normalize for gradient
        accumulation and wrap the metrics. Returns ``None`` when DFlash is
        disabled or produced no loss this micro-batch.
        """
        if forward_only or not self._dflash_train_enabled:
            return None
        loss = getattr(raw_output, "dflash_loss", None)
        if loss is None:
            return None
        metrics = getattr(raw_output, "dflash_metrics", {}) or {}

        # Normalize for gradient accumulation across local micro-batches.
        scaled_loss = loss / self._dflash_num_micro_batches

        from verl.utils.metric import AggregationType, Metric

        metric_dict = {f"actor/{k}": Metric(value=v, aggregation=AggregationType.MEAN) for k, v in metrics.items()}
        # Report the drafter's current LR alongside the other actor/dflash/* metrics
        # (only reachable when the draft is trained). The draft optimizes on its own
        # param group / LR schedule, distinct from the base actor LR reported as
        # ``actor/lr``; the scheduler updates ``group["lr"]`` in place each step.
        if self._dflash_optim_groups:
            drafter_lr = float(self._dflash_optim_groups[0]["lr"])
            metric_dict["actor/dflash/lr"] = Metric(value=drafter_lr, aggregation=AggregationType.MEAN)
        return scaled_loss, metric_dict

    def _set_mtp_inputs(self, micro_batch: TensorDict, output_args: dict) -> None:
        """Stash the packed per-sample inputs the patched forward's MTP branch needs.

        The MTP head consumes the full (pre-SP-slice) packed ``input_ids``, sample
        boundaries, a packed response loss-mask and the full (m)RoPE positions; the
        SP context lets the patch gather the sequence-sharded base hidden states.
        """
        input_ids_nested = micro_batch["input_ids"]
        cu_seqlens = input_ids_nested.offsets()
        input_ids_flat = input_ids_nested.values()

        # RL co-training packs a ``(B, resp_len)`` response_mask (prompt|response
        # split) that build_rmpad_loss_mask expands to the packed layout. The SFT
        # warm-up trainer (MultiTurnSFTDataset) instead carries a per-token
        # ``loss_mask`` nested tensor that is already in the packed layout (1 on the
        # supervised assistant tokens), so use it directly when present.
        response_mask = micro_batch.get("response_mask", None)
        if response_mask is not None:
            loss_mask_flat = build_rmpad_loss_mask(response_mask, cu_seqlens, input_ids_flat.numel())
        else:
            loss_mask_nested = micro_batch.get("loss_mask", None)
            if loss_mask_nested is None:
                raise RuntimeError(
                    "MTP requires 'response_mask' (RL co-training) or 'loss_mask' (SFT warm-up) "
                    "in the training micro-batch."
                )
            loss_mask_flat = (
                (loss_mask_nested.values() if hasattr(loss_mask_nested, "values") else loss_mask_nested)
                .reshape(-1)
                .float()
            )

        # Full (pre-SP-slice) packed (m)RoPE positions. Keep all grid rows so the
        # MTP attention matches the base / vLLM rotary; the MTP module strips the
        # text row when the [text, t, h, w] layout is present.
        position_ids_nested = micro_batch.get("position_ids", None)
        position_ids_flat = None
        if position_ids_nested is not None:
            pos_vals = position_ids_nested.values() if hasattr(position_ids_nested, "values") else position_ids_nested
            if pos_vals.dim() == 1:
                position_ids_flat = pos_vals.reshape(-1)
            else:
                # (total_nnz, n_grid) or (n_grid, total_nnz) -> (n_grid, total_nnz).
                total_nnz = input_ids_flat.numel()
                if pos_vals.shape[-1] == total_nnz:
                    position_ids_flat = pos_vals.reshape(-1, total_nnz)
                else:
                    position_ids_flat = pos_vals.reshape(total_nnz, -1).transpose(0, 1).contiguous()

        sp_size = self.ulysses_sequence_parallel_size
        sp_group = self.ulysses_parallel_group
        sp_rank = torch.distributed.get_rank(group=sp_group) if sp_size > 1 else 0

        self.module._mtp_inputs = {
            "input_ids": input_ids_flat,
            "cu_seqlens": cu_seqlens,
            "loss_mask": loss_mask_flat,
            "position_ids": position_ids_flat,
            "pad_size": output_args.get("pad_size", 0),
            "sp_group": sp_group,
            "sp_size": sp_size,
            "sp_rank": sp_rank,
        }

    def _maybe_compute_mtp_loss(
        self, *, raw_output, model_output, output_args, micro_batch: TensorDict, forward_only: bool
    ):
        """Read the gradient-isolated MTP head loss attached by the model patch."""
        if forward_only or not self._mtp_train_enabled:
            return None
        loss = getattr(raw_output, "mtp_loss", None)
        if loss is None:
            return None
        metrics = getattr(raw_output, "mtp_metrics", {}) or {}
        scaled_loss = loss / self._mtp_num_micro_batches

        from verl.utils.metric import AggregationType, Metric

        metric_dict = {f"actor/{k}": Metric(value=v, aggregation=AggregationType.MEAN) for k, v in metrics.items()}
        return scaled_loss, metric_dict

    def _maybe_push_router_replay_state(self, micro_batch: TensorDict, output_args: dict) -> None:
        rr = self._router_replay
        if rr is None:
            return

        # RR's pack/unpack rule assumes ``input_ids`` is a jagged NestedTensor
        # built by ``left_right_2_no_padding`` — both the cu_seqlens snapshot
        # below and ``slice_microbatch_replay_targets`` rely on the same
        # pad+slice rule that ``super().prepare_model_inputs`` applies to it.
        # The engine-init guard already rejects ``use_remove_padding=False``,
        # but this check defends against future callers that bypass the guard
        # (debug tools, sub-engine instantiations) and converts an opaque
        # ``AttributeError: 'Tensor' object has no attribute 'offsets'`` into
        # a clear invariant failure.
        input_ids = micro_batch["input_ids"]
        if not (isinstance(input_ids, torch.Tensor) and input_ids.is_nested):
            raise RuntimeError(
                "router_replay: micro_batch['input_ids'] must be a jagged "
                "NestedTensor (produced by left_right_2_no_padding). Got "
                f"type={type(input_ids).__name__}, is_nested="
                f"{getattr(input_ids, 'is_nested', False)}. RR currently "
                "supports only the use_remove_padding=True data path."
            )

        pad_sink = tu.get_non_tensor_data(micro_batch, "_router_replay_pad_size_out", default=None)
        if pad_sink is not None:
            pad_sink.append(int(output_args.get("pad_size", 0)))

        # Snapshot cu_seqlens for per-sample split during RECORD aggregation.
        cu_sink = tu.get_non_tensor_data(micro_batch, "_router_replay_cu_seqlens_out", default=None)
        if cu_sink is not None:
            cu_sink.append(input_ids.offsets().clone())

        if rr.action is RouterReplayAction.REPLAY:
            routed = micro_batch.get("routed_experts", None)
            if routed is None:
                # Strict: no silent fallback. A missing routed_experts in
                # REPLAY means the trainer-side plumbing (compute_log_prob ->
                # update_actor for R2, or rollout -> compute_log_prob for R3)
                # has dropped the field somewhere upstream — silently running
                # the actor update on native router decisions would re-introduce
                # exactly the floating-point divergence RR is meant to remove.
                raise RuntimeError(
                    "router_replay REPLAY: micro_batch missing 'routed_experts'. "
                    "Verify that compute_log_prob (R2) or the rollout path (R3) "
                    "attached routed_experts to the batch before this engine "
                    "call, and that left_right_2_no_padding preserved it."
                )
            # Nested-jagged [bs, seq, L, topk] → rmpad values [mb_nnz, L, topk].
            # slice_microbatch_replay_targets reuses slice_input_tensor to
            # mirror the exact pad+slice rule super().prepare_model_inputs
            # already applied to input_ids.
            flat = routed.values() if hasattr(routed, "values") else routed
            per_layer = rr.slice_microbatch_replay_targets(flat)

            # Per-token replay mask — R3 only.
            #
            # R2 RECORD captures the actor's full-sequence routing
            # (prompt + response) in compute_log_prob, so REPLAY
            # substitutes uniformly. Applying a response-only mask
            # would let prompt tokens fall through to a fresh native
            # call — atomic-add nondeterminism in the fused MoE
            # experts means that call may pick different indices than
            # RECORD, breaking the bit-equal forward guarantee R2
            # exists for. The divergence then propagates through
            # attention KV into response logits and gradients.
            #
            # R3 RECORD runs at the rollout backend, which only
            # captures response-token routing during generation;
            # prefill is not instrumented and prompt-token positions
            # carry zero placeholders. Substituting those zeros sends
            # every prompt token's topk slots to expert 0, corrupting
            # the EP all-to-all token distribution. R3 must mask
            # prompt tokens out and let them go through native routing.
            replay_mask = None
            if self._router_replay_mode == "R3":
                response_mask = micro_batch.get("response_mask", None)
                if response_mask is None:
                    raise RuntimeError(
                        "router_replay R3: micro_batch missing 'response_mask'. "
                        "R3 needs the response_mask to know which tokens have "
                        "real recorded routing (response) vs. zero placeholders "
                        "(prompt). Verify left_right_2_no_padding preserved it."
                    )
                # Build a per-rmpad-token bool mask in the SAME [total_nnz]
                # layout as ``input_ids.values()`` (also matches
                # ``routed_experts.values()`` since they share the same
                # ``index_first_axis(unpad_input(input_ids).indices)``
                # transform): per sample i, ``prompt_lens[i]`` zeros
                # followed by ``response_lens[i]`` ones.
                #
                # We CANNOT use ``micro_batch['loss_mask']`` directly —
                # after ``left_right_2_no_padding`` it's still a strided
                # ``(bs, max_response_len)`` tensor (not nested), which
                # neither has the right shape nor a valid ``.values()``
                # for a strided layout.
                total_lens = input_ids.offsets().diff()  # (bs,)
                response_lens = response_mask.sum(dim=-1).to(total_lens.dtype)  # (bs,)
                prompt_lens = total_lens - response_lens  # (bs,)
                # Defensive: response_lens > total_lens means the
                # response_mask describes more tokens than the input has,
                # which is data corruption. Failing here surfaces a clear
                # message instead of letting repeat_interleave silently
                # produce a malformed mask.
                if torch.any(prompt_lens < 0):
                    raise RuntimeError(
                        f"router_replay R3: response_mask sum exceeds total token "
                        f"count for some samples — prompt_lens={prompt_lens.tolist()}. "
                        "Likely cause: response_mask was not aligned with the "
                        "input_ids the actor sees (rollout/trainer plumbing bug)."
                    )
                bs = total_lens.size(0)
                # values=[0, 1, 0, 1, ...] (length 2*bs), counts=[p_0, r_0, p_1, r_1, ...]
                values = torch.tensor([False, True], dtype=torch.bool, device=total_lens.device).repeat(bs)
                counts = torch.stack([prompt_lens, response_lens], dim=1).flatten()
                mask_flat = torch.repeat_interleave(values, counts)
                # Defensive: the constructed mask must align with
                # routed_experts at the rmpad layer, otherwise the
                # downstream ``torch.where(mask, target, native)`` would
                # silently misalign and the EP all-to-all would still
                # blow up. Fail-fast here with a clearer message.
                if mask_flat.numel() != flat.size(0):
                    raise RuntimeError(
                        f"router_replay R3: constructed replay_mask has "
                        f"{mask_flat.numel()} entries but routed_experts.values() "
                        f"has {flat.size(0)}. response_mask + input_ids.offsets() "
                        "do not describe the same total token count."
                    )
                # Mirror the same pad+slice rule used for routed_experts.
                replay_mask = rr.slice_microbatch_replay_mask(mask_flat)

            rr.set_microbatch_targets(per_layer, replay_mask=replay_mask)


@EngineRegistry.register(model_type="value_model", backend=["veomni"], device=["cuda", "npu"])
class VeOmniEngineWithValueHead(VeOmniEngine, FSDPEngineWithValueHead):
    """Value model engine using VeOmni's FSDP2 + sequence parallelism.

    Combines VeOmniEngine (model init, parallel state, activation offloading)
    with FSDPEngineWithValueHead (TokenClassification output -> per-token values).
    """

    def _get_model_config_path(self):
        """Return a modified HF config that loads ForTokenClassification(num_labels=1).

        Uses HF's AutoModelForTokenClassification model mapping to resolve the
        canonical ForTokenClassification class name for this model family, then
        sets config.architectures so VeOmni's MODELING_REGISTRY dispatches to it.
        """
        from transformers import AutoModelForTokenClassification
        from veomni.models.auto import build_config

        config = build_config(self.model_config.local_hf_config_path)
        config.num_labels = 1
        config.classifier_dropout = 0.0
        config.hidden_dropout = "0"
        config.summary_dropout_prob = 0.0
        config.tie_word_embeddings = False
        token_cls = AutoModelForTokenClassification._model_mapping.get(type(config), None)
        if token_cls is None:
            raise ValueError(f"No ForTokenClassification class in transformers for {type(config).__name__}.")
        config.architectures = [token_cls.__name__]
        return config

    def prepare_model_inputs(self, micro_batch: TensorDict):
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)
        self._apply_veomni_input_transforms(model_inputs, micro_batch)
        return model_inputs, output_args
