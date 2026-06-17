# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""CPU tests for the frozen DFlash draft path (enable_train=False, enable_rollout=True).

These cover the model-patch / builder pieces that the VeOmni engine's frozen
branch relies on:

1. ``build_draft_transformer`` reports whether warm-start weights were loaded.
2. ``apply_dflash_monkey_patch(require_warmstart=True)`` fails fast on a random
   (un-warm-started) draft, and succeeds when weights are present.
3. After the engine freezes the draft (``requires_grad_(False)``), the optimizer
   param-group helper yields no trainable params -- i.e. nothing would be added
   to the optimizer -- while ``iter_drafter_weights`` still emits the prefixed
   base embed / lm_head + draft body for the rollout sync.
"""

import json
import os

import pytest
import torch

from verl.models.transformers.dflash.builder import build_draft_transformer
from verl.models.transformers.dflash.monkey_patch import apply_dflash_monkey_patch
from verl.workers.config.model import DFlashConfig

MASK_TOKEN_ID = 255
VOCAB_SIZE = 256
HIDDEN_SIZE = 64
BLOCK_SIZE = 4
DRAFTER_PREFIX = "dflash_drafter."


def _write_draft_config(dirpath: str):
    cfg = {
        "model_type": "qwen3",
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "vocab_size": VOCAB_SIZE,
        "max_position_embeddings": 512,
        "head_dim": 16,
        "attention_dropout": 0.0,
        "num_target_layers": 2,
        "dflash_config": {"target_layer_ids": [0, 1], "mask_token_id": MASK_TOKEN_ID},
    }
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump(cfg, f)


def _write_draft_weights(dirpath: str, dflash_config: DFlashConfig):
    """Save a real draft body state dict so warm-start succeeds."""
    from safetensors.torch import save_file

    transformer, _, _ = build_draft_transformer(dflash_config, dtype=torch.float32)
    state = {k: v.contiguous() for k, v in transformer.state_dict().items()}
    save_file(state, os.path.join(dirpath, "model.safetensors"))


def _build_base_model():
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    base_cfg = Qwen3Config(
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=512,
        head_dim=16,
        attention_dropout=0.0,
    )
    return Qwen3ForCausalLM(base_cfg)


def test_build_draft_transformer_reports_warmstart(tmp_path):
    cfg_dir = tmp_path / "draft"
    cfg_dir.mkdir()
    _write_draft_config(str(cfg_dir))
    dflash_config = DFlashConfig(
        enable=True, enable_rollout=True, draft_model_path=str(cfg_dir), block_size=BLOCK_SIZE
    )

    # No weights yet -> warm_started is False.
    _, _, warm = build_draft_transformer(dflash_config, dtype=torch.float32)
    assert warm is False

    # With weights present -> warm_started is True.
    _write_draft_weights(str(cfg_dir), dflash_config)
    _, _, warm = build_draft_transformer(dflash_config, dtype=torch.float32)
    assert warm is True


def test_require_warmstart_raises_without_weights(tmp_path):
    cfg_dir = tmp_path / "draft"
    cfg_dir.mkdir()
    _write_draft_config(str(cfg_dir))
    dflash_config = DFlashConfig(
        enable=True, enable_rollout=True, enable_train=False, draft_model_path=str(cfg_dir), block_size=BLOCK_SIZE
    )
    base = _build_base_model()
    with pytest.raises(ValueError, match="frozen mode"):
        apply_dflash_monkey_patch(
            base, dflash_config, device=None, param_dtype=torch.float32, shard_fn=None,
            broadcast=False, require_warmstart=True,
        )


def test_frozen_draft_freezes_and_emits_prefixed_weights(tmp_path):
    cfg_dir = tmp_path / "draft"
    cfg_dir.mkdir()
    _write_draft_config(str(cfg_dir))
    dflash_config = DFlashConfig(
        enable=True, enable_rollout=True, enable_train=False, draft_model_path=str(cfg_dir), block_size=BLOCK_SIZE
    )
    _write_draft_weights(str(cfg_dir), dflash_config)

    base = _build_base_model()
    apply_dflash_monkey_patch(
        base, dflash_config, device=None, param_dtype=torch.float32, shard_fn=None,
        broadcast=False, require_warmstart=True,
    )

    # Mirror the engine's frozen branch: freeze the draft, skip the optimizer group.
    base.dflash_draft.requires_grad_(False)

    assert all(not p.requires_grad for p in base.dflash_draft.parameters())
    # The optimizer-group helper filters requires_grad, so frozen -> no trainable params.
    groups = base.dflash_optimizer_param_groups()
    assert sum(len(g["params"]) for g in groups) == 0

    # Drafter weights are still emitted (prefixed) for the rollout sync.
    emitted = dict(base.iter_drafter_weights())
    assert f"{DRAFTER_PREFIX}embed_tokens.weight" in emitted
    assert f"{DRAFTER_PREFIX}lm_head.weight" in emitted
    body_keys = [k for k in emitted if k.startswith(DRAFTER_PREFIX)]
    assert len(body_keys) > 2  # embed + lm_head + draft body params
    assert all(k.startswith(DRAFTER_PREFIX) for k in emitted)


def test_trainable_draft_keeps_grads_and_optimizer_group(tmp_path):
    """Training path (require_warmstart=False) still works from scratch."""
    cfg_dir = tmp_path / "draft"
    cfg_dir.mkdir()
    _write_draft_config(str(cfg_dir))
    dflash_config = DFlashConfig(
        enable=True, enable_rollout=True, enable_train=True, draft_model_path=str(cfg_dir), block_size=BLOCK_SIZE
    )
    base = _build_base_model()
    # No weights present: training-from-scratch must NOT raise.
    apply_dflash_monkey_patch(
        base, dflash_config, device=None, param_dtype=torch.float32, shard_fn=None,
        broadcast=False, require_warmstart=False,
    )
    assert any(p.requires_grad for p in base.dflash_draft.parameters())
    groups = base.dflash_optimizer_param_groups()
    assert sum(len(g["params"]) for g in groups) > 0
