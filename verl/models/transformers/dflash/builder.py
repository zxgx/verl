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

"""Build / warm-start / export utilities for the DFlash draft module."""

import json
import logging
import os
import shutil
import tempfile

import torch
from transformers import Qwen3Config

from verl.utils.fs import copy_to_local
from verl.workers.config.model import DFlashConfig

from .dflash_model import DFlashDraftModel, DFlashDraftTransformer

logger = logging.getLogger(__file__)

_DFLASH_MODEL_FILENAME = "dflash.py"


def _load_draft_config_dict(dflash_config: DFlashConfig) -> dict:
    """Load the draft model's HF config dict from the configured path."""
    cfg_path = dflash_config.draft_config_path or dflash_config.draft_model_path
    if cfg_path is None:
        raise ValueError(
            "dflash.draft_model_path (or dflash.draft_config_path) must be set to a "
            "directory containing the draft config.json with a dflash_config block."
        )
    local = copy_to_local(cfg_path)
    if os.path.isdir(local):
        local = os.path.join(local, "config.json")
    with open(local) as f:
        return json.load(f)


def build_draft_config(dflash_config: DFlashConfig) -> Qwen3Config:
    """Construct the draft ``Qwen3Config`` with DFlash-specific attributes.

    Overrides from :class:`DFlashConfig` (block_size, mask_token_id,
    target_layer_ids) take precedence over the on-disk config so the trainer and
    the rollout drafter stay consistent.
    """
    raw = _load_draft_config_dict(dflash_config)
    dflash_block = dict(raw.get("dflash_config", {}) or {})

    if dflash_config.mask_token_id is not None:
        dflash_block["mask_token_id"] = dflash_config.mask_token_id
    if dflash_config.target_layer_ids is not None:
        dflash_block["target_layer_ids"] = list(dflash_config.target_layer_ids)
    dflash_block.setdefault("use_aux_hidden_state", True)

    config_kwargs = {k: v for k, v in raw.items() if k not in ("dflash_config", "auto_map", "architectures")}
    config = Qwen3Config(**config_kwargs)
    config.dflash_config = dflash_block
    config.block_size = dflash_config.block_size
    if not hasattr(config, "num_target_layers"):
        config.num_target_layers = raw.get("num_target_layers", config.num_hidden_layers)
    config.architectures = ["DFlashDraftModel"]
    config.auto_map = {"AutoModel": "dflash.DFlashDraftModel"}

    # The DFlash attention is non-causal with a custom mask, which flash-attention
    # cannot express as-is. Use FlexAttention when available (avoids materializing
    # the dense mask for many anchors), otherwise fall back to SDPA.
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa: F401

        config._attn_implementation = "flex_attention"
    except ImportError:
        config._attn_implementation = "sdpa"

    # FlexAttention kernel backend ("triton" default, or "flash" for the FA4
    # cute-dsl kernel). Read by ``Qwen3DFlashAttention`` in dflash_model.py.
    config.flex_kernel_backend = dflash_config.flex_kernel_backend

    # Optional draft attention-dropout override (applied to the attention
    # output; see Qwen3DFlashAttention). None keeps the on-disk config value.
    if dflash_config.attention_dropout is not None:
        config.attention_dropout = dflash_config.attention_dropout
    if dflash_config.flex_kernel_backend == "flash" and config._attn_implementation != "flex_attention":
        logger.warning(
            "dflash.flex_kernel_backend='flash' requested but FlexAttention is unavailable; "
            "the draft falls back to '%s' and ignores the flash kernel option.",
            config._attn_implementation,
        )
    return config


def _find_weight_files(local_dir: str) -> list[str]:
    files = []
    for name in os.listdir(local_dir):
        if name.endswith(".safetensors") or (name.endswith(".bin") and name.startswith("pytorch_model")):
            files.append(os.path.join(local_dir, name))
    return sorted(files)


def _load_flat_state_dict(local_dir: str) -> dict:
    state_dict: dict = {}
    for wf in _find_weight_files(local_dir):
        if wf.endswith(".safetensors"):
            from safetensors.torch import load_file

            state_dict.update(load_file(wf))
        else:
            state_dict.update(torch.load(wf, map_location="cpu"))
    return state_dict


def build_draft_transformer(
    dflash_config: DFlashConfig, dtype: torch.dtype = torch.float32
) -> tuple[DFlashDraftTransformer, Qwen3Config, bool]:
    """Build (and optionally warm-start) the trainable DFlash draft body.

    The body owns no ``embed_tokens`` / ``lm_head`` -- those are shared with the
    base policy at train time and assembled from it at export time. Returns the
    module on CPU in ``dtype``, the resolved draft config, and a ``warm_started``
    flag indicating whether real weights were loaded from ``draft_model_path``
    (``False`` means the body is randomly initialized).
    """
    config = build_draft_config(dflash_config)
    transformer = DFlashDraftTransformer(config).to(dtype)

    loaded = False
    if dflash_config.draft_model_path is not None:
        local = copy_to_local(dflash_config.draft_model_path)
        if os.path.isdir(local):
            flat = _load_flat_state_dict(local)
            if flat:
                # Drop embed/lm_head -- the body shares the base policy's copies.
                body = {k: v for k, v in flat.items() if k not in ("embed_tokens.weight", "lm_head.weight")}
                missing, unexpected = transformer.load_state_dict(body, strict=False)
                loaded = True
                logger.info(
                    "DFlash warm-start from %s: %d missing, %d unexpected keys",
                    dflash_config.draft_model_path,
                    len(missing),
                    len(unexpected),
                )
    if not loaded:
        logger.info("DFlash draft initialized from scratch (no warm-start weights found).")

    return transformer, config, loaded


def export_dflash_checkpoint(
    config: Qwen3Config,
    flat_state: dict,
    save_dir: str,
):
    """Save a vLLM-/HF-loadable DFlash checkpoint from a flat state dict.

    ``flat_state`` must contain ``embed_tokens.weight``, ``lm_head.weight`` and
    the draft body params (``layers.*``, ``fc.weight``, ``hidden_norm.weight``,
    ``norm.weight``) -- the layout vLLM's DFlash drafter expects.
    """
    os.makedirs(save_dir, exist_ok=True)
    model = DFlashDraftModel(config)
    model.load_flat_state_dict({k: v.to(torch.float32) for k, v in flat_state.items()})
    # safetensors' save_file mmaps/ftruncates the output file, which some network
    # FUSE mounts (notably the HDFS FUSE used for a writable OUT_DIR) do not
    # implement -> it fails with ENOSYS ("Function not implemented", os error 38)
    # and leaves a 0-byte model.safetensors. torch.save (the FSDP shards) and
    # shutil.copyfile go through plain read/write and work on the same mount, so
    # serialize to local disk first and then stream-copy every produced file to
    # save_dir with shutil.
    with tempfile.TemporaryDirectory() as tmp_dir:
        model.save_pretrained(tmp_dir, safe_serialization=True)
        # Copy the self-contained model definition so auto_map / trust_remote_code works.
        src = os.path.join(os.path.dirname(__file__), "dflash_model.py")
        shutil.copyfile(src, os.path.join(tmp_dir, _DFLASH_MODEL_FILENAME))
        for name in sorted(os.listdir(tmp_dir)):
            shutil.copyfile(os.path.join(tmp_dir, name), os.path.join(save_dir, name))
    logger.info("Exported DFlash checkpoint to %s", save_dir)


def get_num_speculative_tokens(dflash_config: DFlashConfig) -> int:
    if dflash_config.num_speculative_tokens is not None:
        return dflash_config.num_speculative_tokens
    return dflash_config.block_size - 1
