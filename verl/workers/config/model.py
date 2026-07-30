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
from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING
from transformers import AutoConfig

from verl.base_config import BaseConfig
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import import_external_libs
from verl.utils.model import get_generation_config, update_model_config

__all__ = ["HFModelConfig", "MtpConfig", "DFlashConfig"]


@dataclass
class DFlashConfig(BaseConfig):
    """
    Configuration for the DFlash speculative-decoding draft module.

    DFlash trains a small draft transformer on top of the base policy's hidden
    states. It is integrated via a model monkey-patch
    (``verl/models/transformers/dflash``) as an optional, flexible add-on to the
    RL training loop. The base RL training semantics are never modified: the
    draft consumes detached base hidden states, embeds noise tokens with the base
    embedding under ``no_grad``, projects its logits with the base ``lm_head``
    weight *detached*, and is optimized via a dedicated parameter group -- so its
    gradients never propagate to the base model. The draft shares (rather than
    copies) the base ``embed_tokens`` / ``lm_head``; the exported checkpoint
    assembles a self-contained, vLLM-loadable package from them.

    The design is intentionally generic so the draft architecture / inputs /
    outputs can be swapped later (e.g. to integrate native MTP heads).

    Three-way enable flags mirror :class:`MtpConfig`:
        enable: master switch (load/save the draft module).
        enable_train: compute the DFlash loss and update the draft during RL.
        enable_rollout: enable DFlash speculative decoding in the rollout engine.

    Frozen draft (enable=True, enable_train=False, enable_rollout=True): the actor
    engine builds the warm-started draft and streams its weights to the rollout
    drafter on every weight sync, but computes no draft loss and runs no optimizer
    step. This is required because the colocate rollout loads with
    ``load_format="dummy"`` -- without the trainer-side sync the drafter would hold
    random weights and accept ~0 tokens. Frozen mode requires real weights in
    ``draft_model_path`` (it fails fast otherwise) and the draft does not adapt as
    the base policy drifts, so acceptance may decay over a long run.

    Draft model:
        draft_model_path: path to a DFlash draft checkpoint directory. Used both
            to warm-start training (when provided) and as the vLLM
            ``speculative_config.model``. Must contain ``config.json`` (with a
            ``dflash_config`` block) and, optionally, weights. When no weights
            are present, the draft is randomly initialized for training.
        draft_config_path: optional explicit path to the draft ``config.json``
            (defaults to ``draft_model_path``).

    Block / loss hyper-parameters (mirror SpecForge):
        block_size: speculative block length B. The draft predicts B-1 tokens.
        num_anchors: max parallel draft blocks sampled per sequence.
        loss_decay_gamma: exponential per-position loss decay (None disables).
        loss_coef: scaling factor applied to the DFlash loss before backward.
        max_grad_norm: gradient clip for the draft parameter group.

    Draft-supervision loss (verl/models/transformers/draft_loss.py):
        loss_type: which objective supervises the draft.
            ``"ce"`` (default) is the original hard-label cross-entropy against
            the realized next token. ``"kl"`` / ``"tv"`` instead distill the base
            policy's (teacher) next-token distribution into the draft so it tracks
            the target during RL drift, which is what speculative acceptance
            rewards (TV gives the exact per-token acceptance objective).
            ``"e2e_tv"`` is the end-to-end multi-step TV loss (Bebop,
            arXiv:2606.12370 Eq. 13): it composes the per-step TV distances within
            a block into ``1 - (1/gamma) sum_j prod_{i<=j} (1 - d_TV_i)``, directly
            optimizing the (rejection-sampling) acceptance *length* rather than an
            independently decayed per-position TV. ``"gac"`` / ``"e2e_gac"`` are the
            greedy-acceptance analogues of ``tv`` / ``e2e_tv``: they optimize
            ``A_tau = sum_v softmax(z_s / loss_temperature)_v p_t(v)``, the acceptance
            of a *greedy* (argmax) drafter, which as ``loss_temperature -> 0`` recovers
            the exact serving objective ``p_t(arg max p_s)`` (use ``loss_temperature``
            as the draft sampling temperature tau, e.g. annealed 1.0 -> 0.3). The
            ``kl`` / ``tv`` / ``e2e_tv`` / ``gac`` / ``e2e_gac`` paths capture the base
            model's final pre-logit hidden state and reuse the shared (detached)
            ``lm_head`` to form the teacher distribution, so no extra teacher model is
            needed.
        kl_direction: ``"forward"`` (``KL(p_t||p_s)``, mode-covering, default) or
            ``"reverse"`` (``KL(p_s||p_t)``, mode-seeking). Used only for
            ``loss_type="kl"``.
        e2e_tv_reduce_granularity: how the ``loss_type="e2e_tv"`` numerator is
            normalized (ignored by ``ce`` / ``kl`` / ``tv``, which always reduce
            per token). ``"block"`` (default) reduces the per-block e2e loss as a
            mean over draft blocks -- every block is one drafting opportunity at
            inference, so this matches the deployment metric (mean accepted length
            per draft attempt). ``"token"`` weights each block by its contiguous
            valid-step count ``gamma`` (a no-grad constant), which is exactly a mean
            over every valid step-prefix of ``1 - prod_{i<=j}(1 - d_TV_i)``; this
            aligns e2e_tv's per-step gradient weighting with the per-token
            ``ce`` / ``kl`` / ``tv`` losses (useful for apples-to-apples loss-variant
            comparisons and steadier normalization under variable block counts).
        loss_temperature / loss_teacher_temperature: student / teacher softmax
            temperatures for the distillation losses. ``loss_temperature`` is the
            *initial* student temperature ``tau``; it can be annealed over training
            (see ``loss_temperature_scheduler``).
        loss_temperature_scheduler: schedule for the student temperature ``tau`` as
            the global step advances (``gac`` / ``e2e_gac``). ``"constant"`` (default)
            holds ``loss_temperature`` for the whole run; ``"cosine"`` half-cosine
            anneals it from ``loss_temperature`` down to ``loss_temperature_min`` over
            ``total_training_steps``, sharpening the relaxed acceptance ``A_tau``
            toward the greedy (argmax) serving objective while keeping a warm,
            well-conditioned start. See :func:`draft_loss.scheduled_temperature`.
        loss_temperature_min: floor the cosine schedule anneals ``tau`` toward
            (ignored by ``"constant"``). A hard internal floor
            (``draft_loss.TEMPERATURE_FLOOR``) still applies so the ``1 / tau`` gac
            gradient scaling never blows up / collapses when this is set to ~0.
        loss_backend: ``"chunked"`` (default, memory-efficient autograd), ``"torch"``
            (materialized reference) or ``"triton"`` (fused kernel; falls back is
            the caller's responsibility). All three are numerically equivalent.
        loss_chunk_size: vocab-streaming token chunk for the chunked / triton
            backends.

    Optimization:
        lr: learning rate for the dedicated DFlash parameter group.
        weight_decay: weight decay for the DFlash parameter group.

    vLLM rollout parameters:
        method: speculative method name ("dflash").
        num_speculative_tokens: number of draft tokens (defaults to block_size-1).

    Weight sync:
        drafter_weight_prefix: sentinel prefix used to route draft weights to the
            vLLM drafter during live weight sync without touching base weights.
    """

    enable: bool = False
    enable_train: bool = False
    enable_rollout: bool = False

    draft_model_path: Optional[str] = None
    draft_config_path: Optional[str] = None

    block_size: int = 16
    num_anchors: int = 512
    loss_decay_gamma: Optional[float] = 7.0
    loss_coef: float = 1.0
    max_grad_norm: float = 1.0

    loss_type: str = "ce"
    kl_direction: str = "forward"
    e2e_tv_reduce_granularity: str = "block"
    loss_temperature: float = 1.0
    loss_teacher_temperature: float = 1.0
    # Student-temperature (``tau``) annealing for gac / e2e_gac (see
    # draft_loss.scheduled_temperature): "constant" (hold loss_temperature) or
    # "cosine" (anneal loss_temperature -> loss_temperature_min over
    # total_training_steps). A hard floor keeps tau > 0 so the 1/tau gac gradient
    # scaling stays finite even when loss_temperature_min is ~0.
    loss_temperature_scheduler: str = "constant"
    loss_temperature_min: float = 0.0
    loss_backend: str = "chunked"
    loss_chunk_size: int = 1024

    # V-GRPO (advantage-weighted policy-gradient) drafter loss (loss_type="vgrpo").
    # Replaces the teacher-forced SFT supervision with a PPO-clip policy gradient that
    # reuses the base RL rollout's group-relative advantage. The drafter's log-prob of
    # the realized next token is exactly ``-CE`` (reusing the cross-entropy the loss
    # already computes, so no extra forward / log-prob pass is needed), so the objective
    # is ``-min(rho * A, clip(rho) * A)`` with ``rho = exp(log pi - log pi_old)``. Because
    # a single training forward has ``log pi_old == log pi`` (detached), ``rho == 1`` and
    # the objective reduces to the advantage-weighted MLE ``A * CE`` -- the honest
    # single-step (ppo_epochs=1) policy gradient -- while the clip range still activates
    # if a genuine stale ``log pi_old`` is supplied later.
    #   vgrpo_agg_mode: normalization granularity (mirrors actor.loss_agg_mode):
    #       "token-mean" (pool every supervised draft token, default) or
    #       "seq-mean-token-mean" (per-trajectory token-mean then mean over trajectories,
    #       so each trajectory is weighted equally like the group-relative advantage).
    #   vgrpo_clip_low / vgrpo_clip_high: PPO ratio clip range (1 - low, 1 + high).
    #   vgrpo_positive_advantage_only: clamp advantages to >= 0. For a drafter, negative
    #       advantage trains it to mispredict the target's realized tokens, which lowers
    #       speculative acceptance; enabling this keeps only the "imitate the good
    #       trajectories harder" signal.
    vgrpo_agg_mode: str = "token-mean"
    vgrpo_clip_low: float = 0.2
    vgrpo_clip_high: float = 0.2
    vgrpo_positive_advantage_only: bool = False

    # FlexAttention kernel backend for the draft's (non-causal, block-sparse)
    # attention. Only applies when the draft runs on ``flex_attention``:
    #   "triton" -- the default torch.compile Triton flex kernel (works anywhere).
    #   "flash"  -- FlashAttention-4 cute-dsl kernel (torch flex BACKEND="FLASH").
    #               Requires a recent ``flash_attn.cute`` (main, with
    #               ``block_sparsity``) and a Hopper/Blackwell GPU (SM90/SM100).
    flex_kernel_backend: str = "triton"

    # Draft attention dropout (None keeps the draft config.json value, typically
    # 0.0). Applied to the attention OUTPUT (pre-o_proj), not the probability
    # matrix -- the flex kernels (Triton and FA4) cannot express prob-matrix
    # dropout -- so it is backend-agnostic and identical across kernels.
    attention_dropout: Optional[float] = None

    lr: float = 6e-4
    weight_decay: float = 0.0

    # Drafter SFT: freeze the base verifier so only the draft is trained. The base
    # forward still runs (the draft consumes its detached hidden states), but its
    # parameters receive no updates. Used for the offline "SFT the drafter from
    # scratch" stage; leave False for RL co-training where the base also updates.
    freeze_base: bool = False

    # Optional explicit overrides; otherwise read from the draft config.json.
    mask_token_id: Optional[int] = None
    target_layer_ids: Optional[list[int]] = None

    method: str = "dflash"
    num_speculative_tokens: Optional[int] = None

    drafter_weight_prefix: str = "dflash_drafter."

    def __post_init__(self):
        if self.loss_type not in ("ce", "kl", "tv", "e2e_tv", "gac", "e2e_gac", "vgrpo"):
            raise ValueError(
                "dflash.loss_type must be one of "
                f"('ce', 'kl', 'tv', 'e2e_tv', 'gac', 'e2e_gac', 'vgrpo'), got {self.loss_type!r}"
            )
        if self.kl_direction not in ("forward", "reverse"):
            raise ValueError(f"dflash.kl_direction must be 'forward' or 'reverse', got {self.kl_direction!r}")
        if self.e2e_tv_reduce_granularity not in ("block", "token"):
            raise ValueError(
                f"dflash.e2e_tv_reduce_granularity must be 'block' or 'token', got {self.e2e_tv_reduce_granularity!r}"
            )
        if self.loss_temperature_scheduler not in ("constant", "cosine"):
            raise ValueError(
                "dflash.loss_temperature_scheduler must be 'constant' or 'cosine', "
                f"got {self.loss_temperature_scheduler!r}"
            )
        if self.loss_temperature_min < 0.0:
            raise ValueError(f"dflash.loss_temperature_min must be >= 0, got {self.loss_temperature_min!r}")
        if self.loss_temperature_scheduler == "cosine" and self.loss_temperature_min > self.loss_temperature:
            raise ValueError(
                "dflash.loss_temperature_min must be <= loss_temperature for the cosine schedule "
                f"(got min={self.loss_temperature_min!r} > initial={self.loss_temperature!r})"
            )
        if self.vgrpo_agg_mode not in ("token-mean", "seq-mean-token-mean"):
            raise ValueError(
                f"dflash.vgrpo_agg_mode must be 'token-mean' or 'seq-mean-token-mean', got {self.vgrpo_agg_mode!r}"
            )
        if self.loss_backend not in ("chunked", "torch", "triton"):
            raise ValueError(
                f"dflash.loss_backend must be one of ('chunked', 'torch', 'triton'), got {self.loss_backend!r}"
            )
        if self.flex_kernel_backend not in ("triton", "flash"):
            raise ValueError(
                f"dflash.flex_kernel_backend must be 'triton' or 'flash', got {self.flex_kernel_backend!r}"
            )
        if self.attention_dropout is not None and not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError(f"dflash.attention_dropout must be in [0, 1), got {self.attention_dropout!r}")


@dataclass
class MtpConfig(BaseConfig):
    """
    Configuration for the MTP (Multi-Token Prediction) speculative-decoding head.

    MTP trains the native multi-token-prediction module that ships inside many
    modern checkpoints (e.g. the ``mtp.*`` weights of the Qwen3.5 family or the
    ``num_nextn_predict_layers`` blocks of DeepSeek-V3). Two backends consume this
    config:

    * **Megatron** (``examples/mtp_trainer``): the MTP block is built by
      Megatron-Core / mbridge and its loss is injected inside the patched
      ``GPTModel._postprocess`` (see ``verl/models/mcore/mtp_patch.py``). This path
      uses ``detach_encoder`` / ``mtp_loss_scaling_factor``.
    * **VeOmni / FSDP** (``examples/rl_spec``): the MTP module is attached as a
      gradient-isolated submodule via a model monkey-patch
      (``verl/models/transformers/mtp``), mirroring the DFlash draft. It consumes
      the *detached* base post-final-norm hidden states + the (shifted) base
      embedding under ``no_grad`` and projects logits with the *detached* shared
      ``lm_head``, so its gradients never reach the base policy. It is optimized by
      a dedicated parameter group and its ``mtp.*`` weights are streamed to the
      vLLM MTP drafter on every weight sync. This path reuses the DFlash
      hyper-parameters below (``loss_type`` / ``lr`` / ``weight_decay`` / ...).

    Three-way enable flags (mirror :class:`DFlashConfig`):
        enable: master switch (load/save the MTP module).
        enable_train: compute the MTP loss and update the module during training.
        enable_rollout: enable MTP speculative decoding in the rollout engine.

    Megatron-only training parameters:
        detach_encoder: detach encoder params during MTP training (Megatron path).
        mtp_loss_scaling_factor: MTP loss scaling factor (Megatron path).

    Draft/warm-start (VeOmni path):
        init_from_scratch: when ``True`` the MTP head is randomly initialized
            (HF-style ``normal_(0, initializer_range)``) instead of warm-starting
            from the target checkpoint's native ``mtp.*`` block. Use this to SFT a
            fresh drafter from scratch. Only valid with ``enable_train=True`` (a
            frozen rollout-only head needs trained weights). Default ``False``.
            When ``False`` the head is always warm-started from the target model
            path's ``mtp.*`` weights, and a checkpoint lacking that block is a hard
            error.

    Draft-supervision loss (shared with DFlash, see
    ``verl/models/transformers/draft_loss.py``):
        loss_type: ``"ce"`` (hard-label cross-entropy against the realized next
            token, the classic MTP objective), ``"kl"`` / ``"tv"`` (distill the base
            policy's next-token distribution so the head tracks the target during
            RL drift; TV is the exact *sampled*-draft acceptance objective),
            ``"e2e_tv"`` (end-to-end multi-step TV that composes the per-depth TV
            distances into the acceptance-length objective; only meaningful when
            ``num_speculative_tokens > 1``), or ``"gac"`` / ``"e2e_gac"`` (the
            greedy-draft acceptance analogues optimizing
            ``A_tau = sum_v softmax(z_s / loss_temperature)_v p_t(v)``, which as
            ``loss_temperature -> 0`` recovers the serving objective
            ``p_t(arg max p_s)``).
        kl_direction: ``"forward"`` / ``"reverse"`` for ``loss_type="kl"``.
        e2e_tv_reduce_granularity: ``"block"`` (default, mean over draft blocks --
            matches the per-draft-attempt deployment metric) or ``"token"`` (weight
            each anchor block by its valid-step count ``gamma``, i.e. a mean over
            every valid step-prefix of ``1 - prod_{i<=j}(1 - d_TV_i)``, aligning
            e2e_tv's per-step gradient weighting with the per-token ``ce`` / ``kl`` /
            ``tv`` losses). Ignored unless ``loss_type="e2e_tv"``.
        loss_temperature / loss_teacher_temperature: student / teacher softmax
            temperatures for the distillation losses.
        loss_backend: ``"chunked"`` (default) / ``"torch"`` / ``"triton"``.
        loss_chunk_size: vocab-streaming chunk size.
        loss_decay_gamma: exponential per-depth loss decay across the unrolled MTP
            speculative steps -- depth ``d`` is weighted by ``exp(-d / gamma)``
            (``None`` disables / uniform); only relevant when
            ``num_speculative_tokens > 1``.
        loss_coef: scaling factor applied to the MTP loss before backward.
        max_grad_norm: gradient clip for the MTP parameter group.

    Optimization (VeOmni path):
        lr: learning rate for the dedicated MTP parameter group.
        weight_decay: weight decay for the MTP parameter group.

    vLLM rollout parameters:
        method: "mtp"
        num_speculative_tokens: number of draft tokens (defaults to 1). For the
            VeOmni training path this also sets the number of speculative depths
            the MTP head is unrolled / supervised over (the single native MTP
            layer is chained autoregressively, mirroring the vLLM drafter loop), so
            training matches the rollout draft length. The SGLang
            ``speculative_num_steps`` knob is the equivalent draft length for the
            SGLang rollout and should be kept consistent.

    SGLang rollout parameters:
        speculative_algorithm: EAGLE / NEXTN
        speculative_num_steps: 3
        speculative_eagle_topk: 1
        speculative_num_draft_tokens: 4
    """

    enable: bool = False
    enable_train: bool = False
    enable_rollout: bool = False

    # Megatron-only training knobs.
    detach_encoder: bool = False
    mtp_loss_scaling_factor: float = 0.1

    # Randomly initialize the MTP head (ignore any mtp.* warm-start weights) so it
    # can be SFT'd from scratch. Only valid with enable_train=True.
    init_from_scratch: bool = False

    # Draft-supervision loss (unified with DFlash).
    loss_type: str = "ce"
    kl_direction: str = "forward"
    e2e_tv_reduce_granularity: str = "block"
    loss_temperature: float = 1.0
    loss_teacher_temperature: float = 1.0
    loss_backend: str = "chunked"
    loss_chunk_size: int = 1024
    loss_decay_gamma: Optional[float] = None
    loss_coef: float = 1.0
    max_grad_norm: float = 1.0

    # Optimization for the dedicated MTP parameter group (VeOmni / FSDP path).
    lr: float = 6e-4
    weight_decay: float = 0.0

    # Drafter-only SFT warm-up (VeOmni / FSDP path). When True *and* ``enable_train``
    # is set, the engine freezes every base/target parameter (``requires_grad=False``)
    # so only the MTP head is optimized -- the supervised objective becomes the MTP
    # loss alone (the base CE term has no trainable leaves and degrades to a frozen
    # diagnostic). Leave False for RL co-training, where the base policy is updated.
    freeze_base: bool = False

    speculative_algorithm: str = "EAGLE"
    speculative_num_steps: int = 3
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int = 4

    method: str = "mtp"
    num_speculative_tokens: int = 1

    def __post_init__(self):
        if self.loss_type not in ("ce", "kl", "tv", "e2e_tv", "gac", "e2e_gac"):
            raise ValueError(
                f"mtp.loss_type must be one of ('ce', 'kl', 'tv', 'e2e_tv', 'gac', 'e2e_gac'), got {self.loss_type!r}"
            )
        if self.kl_direction not in ("forward", "reverse"):
            raise ValueError(f"mtp.kl_direction must be 'forward' or 'reverse', got {self.kl_direction!r}")
        if self.e2e_tv_reduce_granularity not in ("block", "token"):
            raise ValueError(
                f"mtp.e2e_tv_reduce_granularity must be 'block' or 'token', got {self.e2e_tv_reduce_granularity!r}"
            )
        if self.loss_backend not in ("chunked", "torch", "triton"):
            raise ValueError(
                f"mtp.loss_backend must be one of ('chunked', 'torch', 'triton'), got {self.loss_backend!r}"
            )
        if self.init_from_scratch and not self.enable_train:
            raise ValueError(
                "mtp.init_from_scratch=True requires mtp.enable_train=True: a randomly-initialized "
                "head must be trained (a frozen rollout-only head needs warm-start weights)."
            )


@dataclass
class HFModelConfig(BaseConfig):
    # note that we separate model_path, model_config_path and tokenizer_path in case they are different
    _mutable_fields = {
        "model_type",
        "hf_config_path",
        "tokenizer_path",
        "hf_config",
        "generation_config",
        "tokenizer",
        "processor",
        "local_path",
        "architectures",
        "local_hf_config_path",
        "local_tokenizer_path",
        "mtp",
        "dflash",
    }

    path: str = MISSING
    local_path: Optional[str] = None
    hf_config_path: Optional[str] = None
    local_hf_config_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    local_tokenizer_path: Optional[str] = None

    # model type, e.g., "language_model", "value_model"
    model_type: str = "language_model"

    # whether to load tokenizer. This is useful when we only want to load model config
    load_tokenizer: bool = True

    hf_config: Any = None
    generation_config: Any = None
    tokenizer: Any = None
    processor: Any = None

    # whether to use shared memory
    use_shm: bool = False
    trust_remote_code: bool = False

    # custom chat template for the model
    custom_chat_template: Optional[str] = None

    external_lib: Optional[str] = None

    override_config: dict = field(default_factory=dict)

    enable_gradient_checkpointing: bool = True
    enable_activation_offload: bool = False

    use_remove_padding: bool = True

    # TODO: unify fsdp and megatron lora config
    # fsdp lora related. We may setup a separate config later
    lora_rank: int = 0
    lora_alpha: int = 16
    target_modules: Optional[Any] = "all-linear"  # allow both "all-linear" and ["q_proj","k_proj"]
    target_parameters: Optional[list[str]] = None  # for lora adapter on nn.Parameter

    exclude_modules: Optional[str] = None

    # megatron lora config
    lora: dict[str, Any] = field(default_factory=dict)

    # path to pre-trained LoRA adapter to load for continued training
    lora_adapter_path: Optional[str] = None
    use_liger: bool = False

    use_fused_kernels: bool = False
    fused_kernel_options: dict = field(default_factory=dict)

    # TiledMLP configuration for memory-efficient MLP computation
    tiled_mlp: dict = field(default_factory=lambda: {"enabled": False, "num_shards": 4})

    architectures: Optional[list[str]] = None

    mtp: MtpConfig = field(default_factory=MtpConfig)

    dflash: DFlashConfig = field(default_factory=DFlashConfig)

    def __post_init__(self):
        import_external_libs(self.external_lib)

        if self.hf_config_path is None:
            self.hf_config_path = self.path
        if self.tokenizer_path is None:
            self.tokenizer_path = self.path

        self.local_path = copy_to_local(self.path, use_shm=self.use_shm)

        # construct tokenizer
        if self.load_tokenizer:
            self.local_tokenizer_path = copy_to_local(self.tokenizer_path, use_shm=self.use_shm)
            self.tokenizer = hf_tokenizer(self.local_tokenizer_path, trust_remote_code=self.trust_remote_code)
            self.processor = hf_processor(self.local_tokenizer_path, trust_remote_code=self.trust_remote_code)

        # For base models (e.g. Qwen3.5-2b-Base), the processor may not have a chat_template
        # while the tokenizer does. Sync it so that processor.apply_chat_template() works.
        if (
            self.processor is not None
            and not getattr(self.processor, "chat_template", None)
            and getattr(self.tokenizer, "chat_template", None)
        ):
            self.processor.chat_template = self.tokenizer.chat_template

        if self.custom_chat_template is not None:
            if self.processor is not None:
                self.processor.chat_template = self.custom_chat_template
            else:
                self.tokenizer.chat_template = self.custom_chat_template

        self.local_hf_config_path = copy_to_local(self.hf_config_path, use_shm=self.use_shm)
        self.generation_config = get_generation_config(
            self.local_hf_config_path, trust_remote_code=self.trust_remote_code
        )

        # construct hf_config
        attn_implementation = self.override_config.get("attn_implementation", "flash_attention_2")
        self.hf_config = AutoConfig.from_pretrained(
            self.local_hf_config_path, trust_remote_code=self.trust_remote_code, attn_implementation=attn_implementation
        )

        override_config_kwargs = {}

        if self.tokenizer is not None:
            override_config_kwargs.update(
                {
                    "bos_token_id": self.tokenizer.bos_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "pad_token_id": self.tokenizer.pad_token_id,
                }
            )

        # TODO: (vermouth1992). self.config.model in megatron differs from that of fsdp in the override_config.
        override_config = (
            self.override_config["model_config"] if "model_config" in self.override_config else self.override_config
        )
        override_config_kwargs.update(override_config)
        update_model_config(self.hf_config, override_config_kwargs=override_config_kwargs)

        self.share_embeddings_and_output_weights = getattr(self.hf_config, "tie_word_embeddings", False)

        # get model architectures
        self.architectures = getattr(self.hf_config, "architectures", None)
        assert self.architectures is not None and len(self.architectures) == 1, (
            "Expect only one architecture, got {}".format(self.architectures)
        )

        # per model patch
        if getattr(self.hf_config, "model_type", None) == "kimi_vl":
            self.hf_config.text_config.topk_method = "greedy"

        # When MTP is disabled, zero out MTP layer counts from hf_config so that
        # downstream engine/worker code does not need to handle each MTP field format
        # individually. Supports both DeepSeek-style (num_nextn_predict_layers) and
        # Qwen3.5-style (mtp_num_hidden_layers, possibly nested under text_config).
        if not self.mtp.enable:
            if hasattr(self.hf_config, "num_nextn_predict_layers"):
                self.hf_config.num_nextn_predict_layers = 0
            if hasattr(self.hf_config, "mtp_num_hidden_layers"):
                self.hf_config.mtp_num_hidden_layers = 0
            if hasattr(self.hf_config, "text_config") and hasattr(self.hf_config.text_config, "mtp_num_hidden_layers"):
                self.hf_config.text_config.mtp_num_hidden_layers = 0

        # Ensure target_modules is a str or list[str] (only if not None)
        if self.target_modules is not None:
            if not isinstance(self.target_modules, (str | list)):
                raise TypeError(
                    "target_modules must be a string or a list of strings, "
                    f"but got {type(self.target_modules).__name__}"
                )
            if isinstance(self.target_modules, list):
                for x in self.target_modules:
                    if not isinstance(x, str):
                        raise TypeError(
                            f"All elements in target_modules list must be strings, but found {type(x).__name__}"
                        )

    def get_processor(self):
        return self.processor if self.processor is not None else self.tokenizer
