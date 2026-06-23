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
"""CPU tests for the MTP builder / monkey-patch plumbing (no flash-attn needed).

These mirror ``test_dflash_frozen.py`` but for the native Qwen3.5 MTP head, and
cover the pieces the VeOmni engine relies on without running the (GPU-only)
flash-attn forward:

1. ``build_mtp_module`` warm-starts from the checkpoint ``mtp.*`` block and reports
   whether real weights were loaded; its parameter names / shapes match the
   checkpoint block exactly.
2. ``apply_mtp_monkey_patch(require_warmstart=True)`` fails fast on a random
   (un-warm-started) head and succeeds once weights are present.
3. After the engine freezes the head, the optimizer param-group helper yields no
   trainable params, while ``iter_mtp_weights`` still emits the head under its
   native ``mtp.*`` names (and does NOT re-emit the shared embed / lm_head, which
   ride the base weight stream -- unlike DFlash's standalone drafter).
4. ``save_mtp_checkpoint`` writes the ``mtp.*`` safetensors.
"""

import os

import pytest
import torch
from torch import nn

from verl.models.transformers.mtp.builder import MTP_WEIGHT_PREFIX, build_mtp_module
from verl.models.transformers.mtp.monkey_patch import apply_mtp_monkey_patch
from verl.workers.config.model import MtpConfig

HIDDEN_SIZE = 64
VOCAB_SIZE = 256
HEAD_DIM = 16


def _text_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=512,
        head_dim=HEAD_DIM,
        mtp_num_hidden_layers=1,
        rms_norm_eps=1e-6,
    )


def _write_mtp_weights(dirpath: str, hf_config):
    """Save a real MTP-body state dict under ``mtp.*`` so warm-start succeeds."""
    from safetensors.torch import save_file

    module, _ = build_mtp_module(MtpConfig(enable=True), hf_config, base_model_path=None, dtype=torch.float32)
    state = {MTP_WEIGHT_PREFIX + k: v.contiguous() for k, v in module.state_dict().items()}
    save_file(state, os.path.join(dirpath, "model.safetensors"))


class _StubBase(nn.Module):
    """Minimal base-model surface the MTP patch needs (no flash-attn forward)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE) for _ in range(2)])
        self.model.norm = nn.LayerNorm(HIDDEN_SIZE)
        self._embed = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self._lm_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
        self._no_split_modules = []

    def get_input_embeddings(self):
        return self._embed

    def get_output_embeddings(self):
        return self._lm_head

    def forward(self, *args, **kwargs):  # never called in these tests
        raise NotImplementedError


def _patch(base, mtp_config, hf_config, base_model_path, require_warmstart):
    apply_mtp_monkey_patch(
        base,
        mtp_config,
        hf_config,
        base_model_path=base_model_path,
        device=None,
        param_dtype=torch.float32,
        shard_fn=None,
        broadcast=False,
        require_warmstart=require_warmstart,
    )


def test_build_mtp_module_reports_warmstart(tmp_path):
    hf = _text_config()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()

    # No weights yet -> warm_started is False, but params/shapes still match the block.
    module, warm = build_mtp_module(MtpConfig(enable=True), hf, base_model_path=str(ckpt), dtype=torch.float32)
    assert warm is False
    assert len(module.state_dict()) == 15

    _write_mtp_weights(str(ckpt), hf)
    _, warm = build_mtp_module(MtpConfig(enable=True), hf, base_model_path=str(ckpt), dtype=torch.float32)
    assert warm is True


def test_build_mtp_module_requires_mtp_layers():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    hf = Qwen3_5TextConfig(
        hidden_size=HIDDEN_SIZE, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=128, vocab_size=VOCAB_SIZE, head_dim=HEAD_DIM, mtp_num_hidden_layers=0,
    )
    with pytest.raises(ValueError, match="mtp_num_hidden_layers"):
        build_mtp_module(MtpConfig(enable=True), hf, base_model_path=None, dtype=torch.float32)


def test_require_warmstart_raises_without_weights(tmp_path):
    hf = _text_config()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    cfg = MtpConfig(enable=True, enable_rollout=True, enable_train=False)
    with pytest.raises(ValueError, match="frozen mode"):
        _patch(_StubBase(), cfg, hf, str(ckpt), require_warmstart=True)


def test_frozen_head_freezes_and_emits_mtp_prefixed_weights(tmp_path):
    hf = _text_config()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write_mtp_weights(str(ckpt), hf)

    base = _StubBase()
    cfg = MtpConfig(enable=True, enable_rollout=True, enable_train=False)
    _patch(base, cfg, hf, str(ckpt), require_warmstart=True)

    # Mirror the engine's frozen branch: freeze the head, skip the optimizer group.
    base.mtp_module.requires_grad_(False)
    assert all(not p.requires_grad for p in base.mtp_module.parameters())
    groups = base.mtp_optimizer_param_groups()
    assert sum(len(g["params"]) for g in groups) == 0

    emitted = dict(base.iter_mtp_weights())
    assert emitted, "frozen MTP head must still emit weights for the rollout sync"
    assert all(k.startswith(MTP_WEIGHT_PREFIX) for k in emitted)
    assert f"{MTP_WEIGHT_PREFIX}fc.weight" in emitted
    # The shared embed / lm_head ride the base weight stream, never re-emitted here.
    assert not any("embed_tokens" in k or "lm_head" in k for k in emitted)


def test_trainable_head_keeps_grads_and_optimizer_group(tmp_path):
    hf = _text_config()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()  # no weights: training-from-scratch must NOT raise
    base = _StubBase()
    cfg = MtpConfig(enable=True, enable_rollout=True, enable_train=True, lr=1e-3, weight_decay=0.1)
    _patch(base, cfg, hf, str(ckpt), require_warmstart=False)

    assert any(p.requires_grad for p in base.mtp_module.parameters())
    groups = base.mtp_optimizer_param_groups()
    assert sum(len(g["params"]) for g in groups) > 0
    assert groups[0]["lr"] == 1e-3 and groups[0]["weight_decay"] == 0.1


def test_save_mtp_checkpoint_writes_prefixed_safetensors(tmp_path):
    from safetensors.torch import load_file

    hf = _text_config()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    base = _StubBase()
    _patch(base, MtpConfig(enable=True, enable_train=True), hf, str(ckpt), require_warmstart=False)

    out = tmp_path / "out"
    base.save_mtp_checkpoint(str(out))
    saved = load_file(str(out / "mtp.safetensors"))
    assert saved and all(k.startswith(MTP_WEIGHT_PREFIX) for k in saved)


def test_hf_export_rekeys_mtp_head_to_native_block(tmp_path):
    """When exporting an HF checkpoint, the runtime ``mtp_module.*`` head is
    re-keyed back to the native ``mtp.*`` block (matching the input layout) and
    cast to the base dtype, while any other aux submodule (e.g. a DFlash draft)
    is dropped from the base checkpoint."""
    from verl.utils.checkpoint.fsdp_checkpoint_manager import remap_aux_module_state_dict_for_hf

    hf = _text_config()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    base = _StubBase()
    _patch(base, MtpConfig(enable=True, enable_train=True), hf, str(ckpt), require_warmstart=False)

    # The patch must declare the mtp_module. -> mtp. HF rename.
    assert base._hf_aux_rename_prefixes.get("mtp_module.") == MTP_WEIGHT_PREFIX
    assert "mtp_module." in base._aux_module_prefixes

    # A representative full state dict: base weights (bf16) + the runtime head
    # (fp32) + a co-located standalone drafter that must NOT leak into the base.
    state_dict = {
        "model.layers.0.weight": torch.zeros(HIDDEN_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(VOCAB_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16),
    }
    for name, tensor in base.mtp_module.state_dict().items():
        state_dict[f"mtp_module.{name}"] = tensor.to(torch.float32)
    state_dict["dflash_draft.layers.0.weight"] = torch.zeros(HIDDEN_SIZE, HIDDEN_SIZE)
    # Simulate a model that also carries a DFlash draft prefix in its aux set.
    base._aux_module_prefixes = tuple(base._aux_module_prefixes) + ("dflash_draft.",)

    out = remap_aux_module_state_dict_for_hf(state_dict, base)

    # Native mtp.* keys reproduced exactly from the runtime head names...
    expected_mtp = {f"{MTP_WEIGHT_PREFIX}{k}" for k in base.mtp_module.state_dict()}
    assert expected_mtp <= set(out)
    # ...with no runtime/standalone aux names leaking into the base checkpoint.
    assert not any(k.startswith(("mtp_module.", "dflash_draft.")) for k in out)
    # Renamed head adopts the base weights' dtype (dtype-uniform export).
    assert out[f"{MTP_WEIGHT_PREFIX}fc.weight"].dtype == torch.bfloat16
    # Base weights pass through untouched.
    assert "model.layers.0.weight" in out and "lm_head.weight" in out


def test_model_merger_reconciles_drafter_state_dict(tmp_path):
    """`verl.model_merger` re-keys an MTP head (mtp_module.* -> mtp.*) into the
    base model and drops/surfaces a DFlash draft, so merging a VeOmni drafter
    checkpoint yields the input checkpoint layout."""
    import types

    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    local_dir = tmp_path / "ckpt"
    target_dir = tmp_path / "merged"
    (local_dir / "dflash").mkdir(parents=True)
    (local_dir / "dflash" / "model.safetensors").write_bytes(b"")
    merger.config = types.SimpleNamespace(local_dir=str(local_dir), target_dir=str(target_dir))

    state_dict = {
        "model.layers.0.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "mtp_module.fc.weight": torch.zeros(4, 8, dtype=torch.float32),
        "mtp_module.norm.weight": torch.zeros(4, dtype=torch.float32),
        "dflash_draft.layers.0.mlp.up_proj.weight": torch.zeros(4, 4),
    }
    out = merger._reconcile_drafter_state_dict(state_dict)

    assert {"mtp.fc.weight", "mtp.norm.weight"} <= set(out)
    assert not any(k.startswith(("mtp_module.", "dflash_draft.")) for k in out)
    assert out["mtp.fc.weight"].dtype == torch.bfloat16  # cast to base dtype
    # Standalone DFlash drafter surfaced next to the merged base model.
    assert (target_dir / "dflash" / "model.safetensors").exists()
    # Ordinary (non-drafter) checkpoints are returned unchanged.
    plain = {"model.embed_tokens.weight": torch.zeros(2, 2)}
    assert merger._reconcile_drafter_state_dict(plain) is plain
