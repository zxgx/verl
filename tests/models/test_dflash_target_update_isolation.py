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
"""End-to-end (CPU) check that co-training a DFlash draft leaves the target update alone.

The DFlash patch isolates gradients structurally: the draft consumes detached base hidden
states, a ``no_grad`` embedding and a detached ``lm_head``, so the draft loss contributes
no gradient to any base parameter. That is necessary but *not* sufficient for the target's
RL update to be unchanged -- the two also have to be clipped apart. A single
``clip_grad_norm_`` over the whole module derives one coefficient from the joint norm
``sqrt(||g_target||^2 + ||g_draft||^2)``, so a draft whose gradient is large relative to
``clip_grad`` silently shrinks the *policy's* step even though no gradient crosses between
them.

These tests run one real optimizer step through the patched forward on a tiny Qwen3 and
compare the base parameters against a no-draft run of the same step:

* ``test_target_update_identical_with_and_without_draft`` -- bitwise identical under the
  isolated clip, over a multi-step trajectory. This is the property the co-training design
  claims. Note it is the *training-side* claim only: it holds per batch, so a real RL run
  only reproduces it when the rollout is also identical, i.e. with
  ``dflash.enable_rollout=False`` (speculative decoding resamples the trajectories).
* ``test_shared_clip_changes_the_target_update`` -- the same comparison under the old
  whole-module clip fails, which is the bug being fixed.
* ``test_draft_loss_contributes_no_base_gradient`` -- the structural half, pinned on the
  patched model rather than on the loss function alone.
"""

import json
import os

import pytest
import torch
import torch.nn.functional as F

from verl.models.transformers.dflash.builder import build_draft_transformer
from verl.models.transformers.dflash.monkey_patch import apply_dflash_monkey_patch
from verl.utils.fsdp_utils import clip_grad_norm_isolated
from verl.workers.config.model import DFlashConfig

MASK_TOKEN_ID = 255
VOCAB_SIZE = 256
HIDDEN_SIZE = 64
BLOCK_SIZE = 4
SEQ_LEN = 24
DFLASH_PREFIX = "dflash_draft."
CLIP_GRAD = 1.0
# The from-scratch draft's own gradient is O(1); scaling its loss up puts the joint norm
# well past CLIP_GRAD so a shared clip visibly rescales the policy, while the isolated
# clip must leave the policy untouched.
DRAFT_LOSS_COEF = 200.0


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


def _draft_dir(tmp_path) -> str:
    cfg_dir = tmp_path / "draft"
    if not cfg_dir.exists():
        cfg_dir.mkdir()
        _write_draft_config(str(cfg_dir))
    return str(cfg_dir)


def _dflash_config(tmp_path, loss_coef=DRAFT_LOSS_COEF) -> DFlashConfig:
    return DFlashConfig(
        enable=True,
        enable_train=True,
        draft_model_path=_draft_dir(tmp_path),
        block_size=BLOCK_SIZE,
        num_anchors=8,
        loss_coef=loss_coef,
        max_grad_norm=CLIP_GRAD,
    )


def _build_base_model() -> torch.nn.Module:
    """A tiny base policy, deterministic for a fixed seed."""
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    torch.manual_seed(1234)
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
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(base_cfg)
    model.train()
    return model


def _batch():
    """One packed sequence, identical across runs (own generator, so draft RNG can't shift it)."""
    generator = torch.Generator().manual_seed(7)
    input_ids = torch.randint(0, VOCAB_SIZE - 1, (1, SEQ_LEN), generator=generator)
    loss_mask = torch.zeros(SEQ_LEN)
    loss_mask[SEQ_LEN // 2 :] = 1.0  # second half is the "response"
    return input_ids, loss_mask


def _attach_draft(model, tmp_path, loss_coef=DRAFT_LOSS_COEF):
    apply_dflash_monkey_patch(
        model,
        _dflash_config(tmp_path, loss_coef=loss_coef),
        device=None,
        param_dtype=torch.float32,
        shard_fn=None,
        broadcast=False,
        require_warmstart=False,
    )
    # The builder prefers FlexAttention whenever it imports, which has no CPU backward;
    # every draft layer reads the implementation off the shared config at forward time.
    model._dflash_attn_backend = "sdpa"
    for module in model.dflash_draft.modules():
        config = getattr(module, "config", None)
        if config is not None:
            config._attn_implementation = "sdpa"
    return model


def _set_draft_inputs(model, input_ids, loss_mask):
    """The subset of the engine's ``_set_dflash_inputs`` payload a single-rank run needs."""
    model._dflash_active = True
    model._dflash_inputs = {
        "input_ids": input_ids.reshape(-1),
        "cu_seqlens": torch.tensor([0, input_ids.numel()], dtype=torch.long),
        "loss_mask": loss_mask,
        "advantages": None,
        "old_logp": None,
        "anchor_mask": None,
        "return_old_logprob": False,
        "position_ids": None,
        "sp_size": 1,
        "sp_rank": 0,
        "sp_group": None,
        "pad_size": 0,
        "global_step": 0,
        "total_training_steps": 0,
    }


def _base_named_params(model):
    return {name: p for name, p in model.named_parameters() if not name.startswith(DFLASH_PREFIX)}


def _policy_loss(logits, input_ids):
    return F.cross_entropy(logits[0, :-1].float(), input_ids[0, 1:])


def _run_steps(*, with_draft: bool, isolated: bool, tmp_path, steps: int = 1, lr: float = 1e-2):
    """Run ``steps`` full training steps; returns the post-step base params and draft losses."""
    model = _build_base_model()
    input_ids, loss_mask = _batch()

    if with_draft:
        _attach_draft(model, tmp_path)
        _set_draft_inputs(model, input_ids, loss_mask)

    param_groups = [{"params": list(_base_named_params(model).values())}]
    if with_draft:
        param_groups += list(model.dflash_optimizer_param_groups())
    optimizer = torch.optim.AdamW(param_groups, lr=lr)

    draft_losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        output = model(input_ids=input_ids, use_cache=False)
        loss = _policy_loss(output.logits, input_ids)
        if with_draft:
            assert output.dflash_loss is not None, "the patched forward did not produce a draft loss"
            draft_losses.append(output.dflash_loss.item())
            loss = loss + output.dflash_loss
        loss.backward()

        if isolated:
            clip_grad_norm_isolated(model, CLIP_GRAD, {DFLASH_PREFIX: CLIP_GRAD})
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_GRAD)
        optimizer.step()

    params = {name: p.detach().clone() for name, p in _base_named_params(model).items()}
    return params, draft_losses


def test_draft_loss_contributes_no_base_gradient(tmp_path):
    """The structural half: the draft's loss alone leaves every base gradient at None."""
    model = _build_base_model()
    input_ids, loss_mask = _batch()
    _attach_draft(model, tmp_path)
    _set_draft_inputs(model, input_ids, loss_mask)

    output = model(input_ids=input_ids, use_cache=False)
    output.dflash_loss.backward()

    assert all(p.grad is None for p in _base_named_params(model).values())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.dflash_draft.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the backward span is timed with CUDA events")
def test_drafter_cost_is_attributed_to_the_drafter(tmp_path):
    """The accounting counterpart of the gradient isolation: the drafter's time must
    land on the drafter.

    The patch times the draft branch from its first collective (the CFP context gather)
    through its loss, and opens a backward span on the draft loss that the draft
    parameters' grad hooks close. If either half silently failed, the drafter would look
    free and a CFP-vs-Ulysses comparison would be measuring nothing.
    """
    from verl.utils import perf_profiler

    model = _build_base_model().cuda()
    input_ids, loss_mask = _batch()
    input_ids, loss_mask = input_ids.cuda(), loss_mask.cuda()
    _attach_draft(model, tmp_path)
    model = model.cuda()
    _set_draft_inputs(model, input_ids, loss_mask)
    for key in ("input_ids", "cu_seqlens", "loss_mask"):
        model._dflash_inputs[key] = model._dflash_inputs[key].cuda()

    perf_profiler.configure([0])
    try:
        perf_profiler.begin_step(0)
        with perf_profiler.record(perf_profiler.STEP_TOTAL, align=True):
            with perf_profiler.record(perf_profiler.MICRO_FORWARD, align=True):
                output = model(input_ids=input_ids, use_cache=False)
                loss = _policy_loss(output.logits, input_ids) + output.dflash_loss
            with perf_profiler.record(perf_profiler.MICRO_BACKWARD, align=True):
                loss.backward()
        metrics = perf_profiler.collect()
    finally:
        perf_profiler.configure(None)

    assert metrics["perf/drafter_forward_time_ms"] > 0, "the draft branch region never fired"
    assert metrics["perf/drafter_backward_time_ms"] > 0, "the draft backward span never closed"
    # The drafter's forward is carved out of the model forward it runs inside, so the
    # two halves partition the measured forward rather than double-counting it.
    assert metrics["perf/base_forward_time_ms"] + metrics["perf/drafter_forward_time_ms"] == pytest.approx(
        metrics["perf/forward_time_ms"], rel=1e-6
    )
    assert metrics["perf/drafter_backward_time_ms"] <= metrics["perf/backward_time_ms"] + 1.0


@pytest.mark.parametrize("steps", [1, 3])
def test_target_update_identical_with_and_without_draft(tmp_path, steps):
    """The property co-training claims: the drafter costs the policy nothing.

    Run over several steps so the draft's params (and the magnitude of its gradient) move
    while the policy's trajectory and its optimizer state have to stay bit-identical.
    """
    with_draft, draft_losses = _run_steps(with_draft=True, isolated=True, tmp_path=tmp_path, steps=steps)
    without_draft, _ = _run_steps(with_draft=False, isolated=True, tmp_path=tmp_path, steps=steps)

    # The draft really was co-trained on every step, otherwise the comparison is vacuous.
    assert len(draft_losses) == steps and all(loss > 0 for loss in draft_losses)

    for name, expected in without_draft.items():
        torch.testing.assert_close(
            with_draft[name], expected, rtol=0, atol=0, msg=f"policy param {name} moved differently"
        )


@pytest.mark.parametrize("steps", [1, 3])
def test_shared_clip_changes_the_target_update(tmp_path, steps):
    """The bug: one joint norm rescales the policy's step by the draft's magnitude."""
    shared, _ = _run_steps(with_draft=True, isolated=False, tmp_path=tmp_path, steps=steps)
    without_draft, _ = _run_steps(with_draft=False, isolated=True, tmp_path=tmp_path, steps=steps)

    differing = [name for name, value in shared.items() if not torch.equal(value, without_draft[name])]
    assert differing, "expected the shared clip to perturb the policy update"


def test_isolated_clip_still_clips_the_draft(tmp_path):
    """Isolation must not mean 'unclipped': the draft is held to its own max_grad_norm."""
    model = _build_base_model()
    input_ids, loss_mask = _batch()
    _attach_draft(model, tmp_path)
    _set_draft_inputs(model, input_ids, loss_mask)

    output = model(input_ids=input_ids, use_cache=False)
    (_policy_loss(output.logits, input_ids) + output.dflash_loss).backward()
    norms = clip_grad_norm_isolated(model, CLIP_GRAD, {DFLASH_PREFIX: CLIP_GRAD})

    def clipped_norm(params):
        return torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()

    assert norms.aux[DFLASH_PREFIX].item() > CLIP_GRAD, "draft gradient too small to exercise its clip"
    assert clipped_norm(norms.aux_params[DFLASH_PREFIX]) == pytest.approx(CLIP_GRAD, rel=1e-5)

    # The policy is clipped to its own threshold, i.e. by ``CLIP_GRAD / ||g_policy||``. A
    # shared clip would instead have scaled it by ``CLIP_GRAD / ||g_joint||``, leaving it two
    # orders of magnitude smaller here.
    assert norms.base.item() > CLIP_GRAD
    assert clipped_norm(norms.base_params) == pytest.approx(CLIP_GRAD, rel=1e-5)
    joint = (norms.base.item() ** 2 + norms.aux[DFLASH_PREFIX].item() ** 2) ** 0.5
    assert CLIP_GRAD / joint < 0.01 * CLIP_GRAD / norms.base.item()
