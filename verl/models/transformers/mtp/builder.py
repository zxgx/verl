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

from verl.utils.fs import copy_to_local

from .mtp_model import Qwen3_5MTPModule

logger = logging.getLogger(__file__)

# The native MTP weights live under this prefix in the base Qwen3.5 checkpoint and
# in the stream vLLM's MTP drafter consumes.
MTP_WEIGHT_PREFIX = "mtp."


def get_text_config(hf_config):
    """Return the text sub-config that carries the MTP / attention hyper-params."""
    return getattr(hf_config, "text_config", hf_config)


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
) -> tuple[Qwen3_5MTPModule, bool]:
    """Construct (and warm-start) the trainable MTP module.

    Args:
        mtp_config: a :class:`verl.workers.config.model.MtpConfig`.
        hf_config: the base model HF config (may nest a ``text_config``).
        base_model_path: local path to the base checkpoint (holds the native
            ``mtp.*`` weights used for warm-start when no explicit
            ``draft_model_path`` is set).
        dtype: dtype for the trainable parameters.

    Returns:
        ``(module, warm_started)``. ``warm_started`` is ``False`` when no real
        MTP weights were found (module is randomly initialized).
    """
    text_config = get_text_config(hf_config)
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

    module = Qwen3_5MTPModule(text_config).to(dtype)

    weights_dir = mtp_config.draft_model_path or base_model_path
    warm_started = False
    if weights_dir is not None:
        local = copy_to_local(weights_dir)
        if os.path.isdir(local):
            state = _load_mtp_state_dict(local)
            if state:
                missing, unexpected = module.load_state_dict(
                    {k: v.to(dtype) for k, v in state.items()}, strict=False
                )
                warm_started = True
                logger.info(
                    "MTP warm-start from %s: %d tensors loaded, %d missing, %d unexpected.",
                    weights_dir,
                    len(state),
                    len(missing),
                    len(unexpected),
                )
    if not warm_started:
        logger.info("MTP module initialized from scratch (no warm-start weights found).")
    return module, warm_started
