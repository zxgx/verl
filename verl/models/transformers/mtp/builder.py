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

"""Build / warm-start utilities for the trainable Qwen3.5 MTP module."""

import json
import logging
import os

import torch
from torch import nn

from verl.utils.fs import copy_to_local

from .mtp_model import Qwen3_5MoeMTPModule, Qwen3_5MTPModule

logger = logging.getLogger(__file__)

# The native MTP weights live under this prefix in the base Qwen3.5 checkpoint and
# in the stream vLLM's MTP drafter consumes.
MTP_WEIGHT_PREFIX = "mtp."


def get_text_config(hf_config):
    """Return the text sub-config that carries the MTP / attention hyper-params."""
    return getattr(hf_config, "text_config", hf_config)


def is_moe_base(text_config) -> bool:
    """Whether the base model is a Mixture-of-Experts variant.

    A MoE base stores a *sparse* ``mtp.*`` block (per-expert ``experts.*`` +
    ``gate`` router + ``shared_expert``), so the MTP head must use the
    expert-parallel :class:`Qwen3_5MoeMTPModule` rather than the dense one.
    """
    model_type = str(getattr(text_config, "model_type", "")).lower()
    num_experts = getattr(text_config, "num_experts", None)
    return "moe" in model_type or bool(num_experts)


def _fuse_moe_expert_state_dict(state: dict, num_experts: int) -> dict:
    """Fuse per-expert HF MoE keys into VeOmni's 3D fused-expert layout.

    The checkpoint stores experts as per-expert 2D weights::

        layers.{l}.mlp.experts.{e}.gate_proj.weight   (I, H)
        layers.{l}.mlp.experts.{e}.up_proj.weight     (I, H)
        layers.{l}.mlp.experts.{e}.down_proj.weight   (H, I)

    VeOmni's ``Qwen3_5MoeExperts`` instead holds two stacked 3D parameters::

        layers.{l}.mlp.experts.gate_up_proj   (E, 2I, H)   # [gate; up] on dim 1
        layers.{l}.mlp.experts.down_proj      (E, H, I)

    (``gate_up_proj`` rows ``[0:I]`` are gate, ``[I:2I]`` are up, matching the
    ``.chunk(2)`` in the experts forward.) All non-expert keys pass through.
    """
    import re

    pat = re.compile(r"^(layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    # group[prefix][proj] = list indexed by expert id
    grouped: dict[str, dict[str, list]] = {}
    fused: dict = {}
    for key, tensor in state.items():
        m = pat.match(key)
        if m is None:
            fused[key] = tensor
            continue
        prefix, eid, proj = m.group(1), int(m.group(2)), m.group(3)
        slot = grouped.setdefault(prefix, {"gate_proj": [None] * num_experts, "up_proj": [None] * num_experts, "down_proj": [None] * num_experts})
        slot[proj][eid] = tensor

    for prefix, projs in grouped.items():
        for proj_name, mats in projs.items():
            missing = [i for i, t in enumerate(mats) if t is None]
            if missing:
                raise ValueError(f"MoE warm-start: {prefix}.{proj_name} missing experts {missing[:8]}... ({len(missing)} total).")
        gate = torch.stack(projs["gate_proj"], dim=0)  # (E, I, H)
        up = torch.stack(projs["up_proj"], dim=0)  # (E, I, H)
        fused[f"{prefix}.gate_up_proj"] = torch.cat([gate, up], dim=1)  # (E, 2I, H)
        fused[f"{prefix}.down_proj"] = torch.stack(projs["down_proj"], dim=0)  # (E, H, I)
    return fused


def _find_weight_files(local_dir: str) -> list[str]:
    files = []
    for name in os.listdir(local_dir):
        if name.endswith(".safetensors") or (name.endswith(".bin") and name.startswith("pytorch_model")):
            files.append(os.path.join(local_dir, name))
    return sorted(files)


def _load_mtp_state_dict(local_dir: str) -> dict:
    """Load the ``mtp.*`` tensors from a checkpoint dir, stripping the prefix.

    Uses the safetensors weight-map index when present so we only read the shard
    files that actually contain MTP tensors (the base 4B checkpoint stores them in
    a single shard); otherwise scans every weight file.
    """
    index_path = os.path.join(local_dir, "model.safetensors.index.json")
    state: dict = {}
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f).get("weight_map", {})
        shard_files = {
            os.path.join(local_dir, shard)
            for key, shard in weight_map.items()
            if key.startswith(MTP_WEIGHT_PREFIX)
        }
        from safetensors.torch import safe_open

        for shard in sorted(shard_files):
            with safe_open(shard, framework="pt") as g:
                for key in g.keys():
                    if key.startswith(MTP_WEIGHT_PREFIX):
                        state[key[len(MTP_WEIGHT_PREFIX) :]] = g.get_tensor(key)
        return state

    for wf in _find_weight_files(local_dir):
        if wf.endswith(".safetensors"):
            from safetensors.torch import load_file

            shard = load_file(wf)
        else:
            shard = torch.load(wf, map_location="cpu")
        for key, tensor in shard.items():
            if key.startswith(MTP_WEIGHT_PREFIX):
                state[key[len(MTP_WEIGHT_PREFIX) :]] = tensor
    return state


def build_mtp_module(
    mtp_config,
    hf_config,
    base_model_path: str,
    dtype: torch.dtype = torch.float32,
    moe_block_cls=None,
    base_norm_cls=None,
) -> tuple[nn.Module, bool]:
    """Construct (and warm-start) the trainable MTP module.

    Args:
        mtp_config: a :class:`verl.workers.config.model.MtpConfig`.
        hf_config: the base model HF config (may nest a ``text_config``).
        base_model_path: local path to the target/base checkpoint, which holds the
            native ``mtp.*`` weights used to warm-start the head (unless
            ``init_from_scratch`` is set).
        dtype: dtype for the trainable parameters.
        moe_block_cls: the sparse-MoE block class to use for the MoE MTP layer
            MLP (e.g. VeOmni's patched ``Qwen3_5MoeSparseMoeBlock``). Required
            for MoE bases; ignored for dense bases. Injecting the *exact* class
            the base policy uses keeps the MTP experts on the same fused MoE
            kernel + EP path.
        base_norm_cls: the base policy's RMSNorm class (VeOmni OpSlot-guarded) for
            the *dense* head, so ``rms_norm_implementation`` accelerates the MTP
            norms like the target. Ignored for MoE bases (the MoE head sources its
            norms from ``moe_block_cls``'s generated module). ``None`` -> stock HF.

    Returns:
        ``(module, warm_started)``. ``warm_started`` is ``False`` only when
        ``mtp_config.init_from_scratch`` forces a random init; otherwise the head
        is warm-started from the target checkpoint's ``mtp.*`` block (and a
        missing block raises ``ValueError``), so ``warm_started`` is ``True``.
    """
    text_config = get_text_config(hf_config)
    is_moe = is_moe_base(text_config)
    num_mtp_layers = getattr(text_config, "mtp_num_hidden_layers", 0) or 0
    if num_mtp_layers <= 0:
        raise ValueError(
            "MTP training requires mtp_num_hidden_layers > 0 in the model text config, but it is "
            f"{num_mtp_layers}. Ensure model.mtp.enable=True (which keeps the field) and that the "
            "checkpoint defines a native MTP block."
        )
    if num_mtp_layers > 1:
        logger.warning(
            "MTP module has %d layers; the VeOmni trainer supervises a single-step (1-token-ahead) "
            "objective per layer. Multi-step chaining is not implemented.",
            num_mtp_layers,
        )

    if is_moe:
        if moe_block_cls is None:
            raise ValueError(
                "MoE MTP head requires a sparse-MoE block class (moe_block_cls), but none was "
                "provided. The monkey-patch should pass the base policy's Qwen3_5MoeSparseMoeBlock."
            )
        module = Qwen3_5MoeMTPModule(text_config, moe_block_cls).to(dtype)
    else:
        module = Qwen3_5MTPModule(text_config, base_norm_cls=base_norm_cls).to(dtype)

    # Train-from-scratch: skip warm-start and randomly (re)initialize the head
    # (HF-style normal init), ignoring the target checkpoint's native mtp.* block.
    if getattr(mtp_config, "init_from_scratch", False):
        module.init_weights()
        logger.info("MTP module randomly initialized from scratch (mtp.init_from_scratch=True).")
        return module, False

    # Warm-start: the native mtp.* block always ships inside the target model
    # checkpoint, so it is the single source of warm-start weights. A missing
    # mtp.* block is a hard error (set mtp.init_from_scratch=True to train fresh).
    local = copy_to_local(base_model_path) if base_model_path else None
    state = _load_mtp_state_dict(local) if local and os.path.isdir(local) else {}
    if is_moe and state:
        state = _fuse_moe_expert_state_dict(state, int(getattr(text_config, "num_experts", 0)))
    if not state:
        raise ValueError(
            f"No native mtp.* weights found in the target model path {base_model_path!r}. The MTP head is "
            "warm-started from the target checkpoint's mtp.* block, so its safetensors must contain mtp.* "
            "tensors. Point model.path at a checkpoint that includes the MTP block, or set "
            "model.mtp.init_from_scratch=True to train a fresh head from scratch."
        )
    missing, unexpected = module.load_state_dict({k: v.to(dtype) for k, v in state.items()}, strict=False)
    logger.info(
        "MTP warm-start from %s: %d tensors loaded, %d missing, %d unexpected.",
        base_model_path,
        len(state),
        len(missing),
        len(unexpected),
    )
    return module, True
