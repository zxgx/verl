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

    module, _ = build_mtp_module(
        MtpConfig(enable=True, enable_train=True, init_from_scratch=True),
        hf_config,
        base_model_path=None,
        dtype=torch.float32,
    )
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

    # init_from_scratch -> random head, warm_started is False, shapes still match the block.
    module, warm = build_mtp_module(
        MtpConfig(enable=True, enable_train=True, init_from_scratch=True),
        hf,
        base_model_path=str(ckpt),
        dtype=torch.float32,
    )
    assert warm is False
    assert len(module.state_dict()) == 15

    # Warm-start (not from scratch) with no native mtp.* in the target path is a hard error.
    with pytest.raises(ValueError, match="No native mtp.* weights"):
        build_mtp_module(MtpConfig(enable=True), hf, base_model_path=str(ckpt), dtype=torch.float32)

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
    # A frozen rollout head warm-starts from the target mtp.* block; an empty target
    # path (no init_from_scratch, which would require enable_train) is a hard error.
    cfg = MtpConfig(enable=True, enable_rollout=True, enable_train=False)
    with pytest.raises(ValueError, match="No native mtp.* weights"):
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
    ckpt.mkdir()  # no weights: training-from-scratch must NOT raise (init_from_scratch=True)
    base = _StubBase()
    cfg = MtpConfig(
        enable=True, enable_rollout=True, enable_train=True, init_from_scratch=True, lr=1e-3, weight_decay=0.1
    )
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
    _patch(base, MtpConfig(enable=True, enable_train=True, init_from_scratch=True), hf, str(ckpt), require_warmstart=False)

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
    _patch(base, MtpConfig(enable=True, enable_train=True, init_from_scratch=True), hf, str(ckpt), require_warmstart=False)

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


def test_hf_export_drops_fused_expert_aux_keys():
    """For a MoE MTP head the rank-0 full state dict only holds the EP-local
    fused experts; ``remap`` must DROP those fused ``experts.{gate_up,down}_proj``
    aux keys (the complete per-expert weights are injected separately by
    ``collect_hf_expert_full_state``), while still renaming the non-expert head
    params ``mtp_module.* -> mtp.*``."""
    import types

    from verl.utils.checkpoint.fsdp_checkpoint_manager import remap_aux_module_state_dict_for_hf

    model = types.SimpleNamespace(
        _aux_module_prefixes=("mtp_module.",),
        _hf_aux_rename_prefixes={"mtp_module.": MTP_WEIGHT_PREFIX},
    )
    state_dict = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.zeros(4, 8, 4),  # base fused, kept
        "mtp_module.fc.weight": torch.zeros(4, 8),  # non-expert head -> renamed
        "mtp_module.layers.0.mlp.experts.gate_up_proj": torch.zeros(4, 8, 4),  # fused aux -> dropped
        "mtp_module.layers.0.mlp.experts.down_proj": torch.zeros(4, 4, 8),  # fused aux -> dropped
    }
    out = remap_aux_module_state_dict_for_hf(state_dict, model)

    # Non-expert head renamed; base fused experts untouched (non-aux pass-through).
    assert f"{MTP_WEIGHT_PREFIX}fc.weight" in out
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in out
    # Fused aux-expert keys are dropped (no runtime name, no renamed fused name).
    assert not any(k.startswith("mtp_module.") for k in out)
    assert not any(k.endswith("experts.gate_up_proj") and k.startswith(MTP_WEIGHT_PREFIX) for k in out)
    assert not any(k.endswith("experts.down_proj") and k.startswith(MTP_WEIGHT_PREFIX) for k in out)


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


def test_model_merger_unfuses_moe_drafter_experts():
    """A MoE MTP head stores experts fused; the merger must unfuse them into the
    per-expert ``mtp.*`` HF layout (the remap drops the fused keys)."""
    import types

    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    merger.config = types.SimpleNamespace(local_dir=None, target_dir=None)

    num_experts, inter, hidden = 4, 3, 5
    gate_up = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.float32)
    down = torch.randn(num_experts, hidden, inter, dtype=torch.float32)
    state_dict = {
        "model.layers.0.weight": torch.zeros(4, 4, dtype=torch.bfloat16),  # sets ref dtype
        "mtp_module.layers.0.mlp.experts.gate_up_proj": gate_up,
        "mtp_module.layers.0.mlp.experts.down_proj": down,
        "mtp_module.layers.0.mlp.gate.weight": torch.zeros(num_experts, hidden, dtype=torch.float32),
    }
    out = merger._reconcile_drafter_state_dict(state_dict)

    # No fused expert keys survive; the router gate is renamed through.
    assert not any(k.endswith(("gate_up_proj", "down_proj")) for k in out)
    assert "mtp.layers.0.mlp.gate.weight" in out
    base = "mtp.layers.0.mlp.experts"
    for e in range(num_experts):
        g = out[f"{base}.{e}.gate_proj.weight"]
        u = out[f"{base}.{e}.up_proj.weight"]
        d = out[f"{base}.{e}.down_proj.weight"]
        assert g.shape == (inter, hidden) and u.shape == (inter, hidden) and d.shape == (hidden, inter)
        # values match the corresponding slices of the fused tensors (cast to ref dtype)
        torch.testing.assert_close(g, gate_up[e, :inter, :].to(torch.bfloat16))
        torch.testing.assert_close(u, gate_up[e, inter:, :].to(torch.bfloat16))
        torch.testing.assert_close(d, down[e].to(torch.bfloat16))


def test_fsdp_merger_reconstructs_expert_parallel_param():
    """``_merge_expert_parallel_param`` rebuilds the full fused expert stack from
    EP- and FSDP-sharded local slices, covering ep_fsdp_size > 1 (experts both
    EP-sliced on dim 0 and FSDP-sharded on dim 1)."""
    import types

    from torch.distributed._tensor import Shard

    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    ep_size, ep_fsdp_size = 4, 2
    world_size = ep_size * ep_fsdp_size
    num_experts = 8  # -> e_local = 2
    e_local = num_experts // ep_size
    hidden, inter = 6, 4  # down_proj layout (E, hidden, inter); shard inner dim (1) = hidden

    merger = FSDPModelMerger.__new__(FSDPModelMerger)
    merger.model_config = types.SimpleNamespace(num_experts=num_experts)
    assert merger._num_experts() == num_experts

    full = torch.arange(num_experts * hidden * inter, dtype=torch.float32).reshape(num_experts, hidden, inter)

    # Build per-rank local shards mirroring VeOmni's layout (para_outside=False):
    #   rank g -> ep_rank = g % ep_size, ep_fsdp_rank = g // ep_size
    #   expert slice [ep_rank*e_local : (ep_rank+1)*e_local], FSDP-sharded on dim 1.
    local_shards = [None] * world_size
    fsdp_chunks = hidden // ep_fsdp_size
    for g in range(world_size):
        ep_rank = g % ep_size
        ep_fsdp_rank = g // ep_size
        expert_slice = full[ep_rank * e_local : (ep_rank + 1) * e_local]
        local_shards[g] = expert_slice[:, ep_fsdp_rank * fsdp_chunks : (ep_fsdp_rank + 1) * fsdp_chunks, :].contiguous()

    merged = merger._merge_expert_parallel_param(local_shards, Shard(1), world_size)
    assert merged.shape == full.shape
    torch.testing.assert_close(merged, full)
