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
"""Gradient-clip isolation between the base policy and a co-trained aux submodule.

A single ``clip_grad_norm_`` over the whole module computes one norm over the
concatenation of every gradient and rescales all of them by one coefficient. With a
co-trained DFlash draft (or MTP head) that couples two independent objectives: the
draft's gradients dominate the joint norm, so the policy's update gets rescaled by a
factor set by the draft rather than by its own gradient. These tests pin that the base
and each aux submodule are clipped under *separate* norms, and that frozen weights stay
out of both.
"""

import pytest
import torch
import torch.nn as nn

from verl.utils.fsdp_utils import clip_grad_norm_isolated, split_params_by_aux_prefix

DFLASH_PREFIX = "dflash_draft."
MTP_PREFIX = "mtp_module."


def _approx(expected, rel=1e-5):
    """Shorthand for the tolerance used throughout: these are exact-arithmetic identities."""
    return pytest.approx(expected, rel=rel)


def _build_model() -> nn.Module:
    """A base policy with a co-located draft and MTP head, mirroring the runtime names."""
    return nn.ModuleDict(
        {
            "model": nn.Linear(4, 4, bias=False),
            "lm_head": nn.Linear(4, 4, bias=False),
            "dflash_draft": nn.Linear(4, 4, bias=False),
            "mtp_module": nn.Linear(4, 4, bias=False),
        }
    )


def _set_grads(model: nn.Module, base: float, draft: float, mtp: float = 0.0) -> None:
    """Give each bucket a gradient whose norm is the requested value.

    Each param has 16 elements, so a constant fill of ``v / 4`` yields a norm of ``v``;
    the base bucket has two params, so its blocks are set to ``base / sqrt(2)`` each.
    """
    for name, param in model.named_parameters():
        numel_root = param.numel() ** 0.5
        if name.startswith(DFLASH_PREFIX):
            value = draft
        elif name.startswith(MTP_PREFIX):
            value = mtp
        else:
            value = base / (2**0.5)
        param.grad = torch.full_like(param, value / numel_root)


def _norm(params) -> float:
    return torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()


def test_split_routes_params_and_drops_frozen():
    model = _build_model()
    _set_grads(model, base=1.0, draft=1.0, mtp=1.0)

    base, aux = split_params_by_aux_prefix(model, (DFLASH_PREFIX, MTP_PREFIX))
    assert len(base) == 2  # model.weight + lm_head.weight
    assert len(aux[DFLASH_PREFIX]) == 1
    assert len(aux[MTP_PREFIX]) == 1

    # A frozen submodule must not land in any bucket: this is what keeps drafter-only SFT
    # (frozen base) and rollout-only mode (frozen draft) isolated.
    model["dflash_draft"].requires_grad_(False)
    base, aux = split_params_by_aux_prefix(model, (DFLASH_PREFIX, MTP_PREFIX))
    assert aux[DFLASH_PREFIX] == []
    assert len(base) == 2


def test_split_keeps_a_trainable_param_that_missed_this_step():
    """Bucket membership must not depend on a gradient that only some ranks produce.

    Each bucket's norm is reduced by its own collective, so the buckets have to be the same
    on every rank. A trainable param can still end a step without a gradient (a rank whose
    micro-batches sampled no draft anchor), and dropping it there would leave that rank
    skipping a collective the others make.
    """
    model = _build_model()
    _set_grads(model, base=1.0, draft=1.0)
    model["dflash_draft"].weight.grad = None

    base, aux = split_params_by_aux_prefix(model, (DFLASH_PREFIX,))

    assert aux[DFLASH_PREFIX] == [model["dflash_draft"].weight]
    norms = clip_grad_norm_isolated(model, base_max_norm=1.0, aux_max_norms={DFLASH_PREFIX: 1.0})
    assert norms.aux[DFLASH_PREFIX].item() == _approx(0.0)  # contributes nothing
    assert norms.base.item() == _approx(1.0)


def test_split_matches_prefix_under_wrapper():
    """An outer FSDP wrapper prefix must not hide the aux submodule."""
    model = nn.ModuleDict({"_fsdp_wrapped_module": _build_model()})
    _set_grads(model, base=1.0, draft=1.0, mtp=1.0)

    base, aux = split_params_by_aux_prefix(model, (DFLASH_PREFIX,))
    assert [n for n, _ in model.named_parameters() if "dflash" in n] == ["_fsdp_wrapped_module.dflash_draft.weight"]
    assert len(aux[DFLASH_PREFIX]) == 1
    assert len(base) == 3  # model, lm_head, mtp_module (no aux prefix declared for it)


def test_policy_grad_untouched_by_draft_spike():
    """The regression this fixes: a draft spike must not rescale the policy's update."""
    model = _build_model()
    _set_grads(model, base=0.08, draft=25.0)
    base_before = model["model"].weight.grad.clone()

    norms = clip_grad_norm_isolated(model, base_max_norm=1.0, aux_max_norms={DFLASH_PREFIX: 1.0})

    # The policy's own norm was far below the threshold, so its gradient is bit-identical.
    assert torch.equal(model["model"].weight.grad, base_before)
    assert norms.base.item() == _approx(0.08)
    # The draft is still clipped, under its own threshold.
    assert norms.aux[DFLASH_PREFIX].item() == _approx(25.0)
    assert _norm(norms.aux_params[DFLASH_PREFIX]) == _approx(1.0)


def test_shared_clip_would_have_scaled_the_policy():
    """Pin the magnitude of the bug the isolated clip removes."""
    model = _build_model()
    _set_grads(model, base=0.08, draft=25.0)
    base_before = model["model"].weight.grad.clone()

    joint = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    assert joint.item() == _approx((0.08**2 + 25.0**2) ** 0.5)
    scale = (model["model"].weight.grad / base_before).unique()
    assert scale.numel() == 1  # one coefficient for the whole model
    assert scale.item() == _approx(1.0 / joint.item(), rel=1e-4)


def test_each_aux_module_clipped_under_its_own_threshold():
    model = _build_model()
    _set_grads(model, base=4.0, draft=10.0, mtp=2.0)

    norms = clip_grad_norm_isolated(
        model,
        base_max_norm=1.0,
        aux_max_norms={DFLASH_PREFIX: 0.5, MTP_PREFIX: 2.0},
    )

    assert _norm(norms.base_params) == _approx(1.0)
    assert _norm(norms.aux_params[DFLASH_PREFIX]) == _approx(0.5)
    # mtp's norm equals its threshold, so it is left alone.
    assert _norm(norms.aux_params[MTP_PREFIX]) == _approx(2.0)
    # Reported norms are pre-clip.
    assert norms.base.item() == _approx(4.0)
    assert norms.aux[DFLASH_PREFIX].item() == _approx(10.0)


def test_frozen_base_reports_only_the_draft():
    """Drafter-only SFT: the frozen base has no trainable param, so there is no base norm."""
    model = _build_model()
    _set_grads(model, base=0.0, draft=3.0)
    for name, param in model.named_parameters():
        if not name.startswith(DFLASH_PREFIX):
            param.requires_grad_(False)
            param.grad = None

    norms = clip_grad_norm_isolated(model, base_max_norm=1.0, aux_max_norms={DFLASH_PREFIX: 1.0})

    assert norms.base is None
    assert norms.base_params == []
    assert norms.aux[DFLASH_PREFIX].item() == _approx(3.0)
    assert _norm(norms.aux_params[DFLASH_PREFIX]) == _approx(1.0)


def test_frozen_draft_reports_only_the_policy():
    """RL with a frozen (rollout-only) draft: the norm is the policy's alone."""
    model = _build_model()
    _set_grads(model, base=2.0, draft=99.0)
    model["dflash_draft"].requires_grad_(False)
    model["dflash_draft"].weight.grad = None
    model["mtp_module"].requires_grad_(False)
    model["mtp_module"].weight.grad = None

    norms = clip_grad_norm_isolated(model, base_max_norm=1.0, aux_max_norms={DFLASH_PREFIX: 1.0})

    assert norms.aux == {}
    assert norms.base.item() == _approx(2.0)
    assert _norm(norms.base_params) == _approx(1.0)


def test_nonfinite_draft_grads_do_not_poison_the_policy_norm():
    """An inf/nan in the draft must leave the policy's norm finite and clippable."""
    model = _build_model()
    _set_grads(model, base=0.5, draft=1.0)
    model["dflash_draft"].weight.grad[0, 0] = float("inf")

    norms = clip_grad_norm_isolated(model, base_max_norm=1.0, aux_max_norms={DFLASH_PREFIX: 1.0})

    assert torch.isfinite(norms.base)
    assert not torch.isfinite(norms.aux[DFLASH_PREFIX])
    # Dropping the offending side's grads leaves the policy's intact, so the optimizer can
    # still apply the policy update (what FSDPEngine._skip_policy_update relies on).
    for param in norms.aux_params[DFLASH_PREFIX]:
        param.grad = None
    assert all(torch.isfinite(p.grad).all() for p in norms.base_params)


# --------------------------------------------------------------------------- #
# Engine glue: which norm is reported, and which side a skip drops              #
# --------------------------------------------------------------------------- #


class _StubOptimizer:
    def __init__(self, module):
        self._module = module
        self.steps = 0
        self.zero_grad_calls = 0

    def step(self):
        self.steps += 1

    def zero_grad(self, set_to_none=True):
        self.zero_grad_calls += 1
        for param in self._module.parameters():
            param.grad = None


def _stub_engine(model, *, draft_max_norm=1.0, clip_grad=1.0, train_draft=True):
    """An FSDPEngine shell carrying only what the clip / skip path touches."""
    from types import SimpleNamespace

    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    engine = object.__new__(FSDPEngine)
    engine.module = model
    engine.optimizer = _StubOptimizer(model)
    engine.optimizer_config = SimpleNamespace(clip_grad=clip_grad)
    engine.dflash_config = SimpleNamespace(max_grad_norm=draft_max_norm)
    engine._dflash_train_enabled = train_draft
    engine._qat_enabled = False
    return engine


def test_engine_reports_policy_norm_and_draft_norm_separately():
    model = _build_model()
    _set_grads(model, base=0.08, draft=25.0)
    engine = _stub_engine(model)

    grad_norm, isolated = engine._clip_grads(engine._aux_clip_max_norms())

    # ``actor/grad_norm`` becomes the policy's own norm, hence comparable to a no-draft run.
    assert grad_norm.item() == _approx(0.08)
    assert engine.aux_grad_norms["dflash/grad_norm"] == _approx(25.0)
    assert engine.aux_grad_norms["dflash/grad_step_skipped"] == 0.0
    assert isolated is not None


def test_engine_falls_back_to_whole_module_clip_without_a_trained_draft():
    model = _build_model()
    _set_grads(model, base=4.0, draft=4.0)
    engine = _stub_engine(model, train_draft=False)

    assert engine._aux_clip_max_norms() == {}
    grad_norm, isolated = engine._clip_grads(engine._aux_clip_max_norms())
    assert isolated is None
    # One joint norm over base + draft (the mtp head's grads are zero), exactly as before
    # this change.
    assert grad_norm.item() == _approx((4.0**2 + 4.0**2) ** 0.5)
    assert engine.aux_grad_norms == {}


def test_draft_blowup_costs_the_draft_its_step_only():
    model = _build_model()
    _set_grads(model, base=0.5, draft=1.0)
    model["dflash_draft"].weight.grad[0, 0] = float("nan")
    engine = _stub_engine(model)

    grad_norm, isolated = engine._clip_grads(engine._aux_clip_max_norms())
    engine._drop_nonfinite_aux_grads(isolated)

    assert engine.aux_grad_norms["dflash/grad_step_skipped"] == 1.0
    assert model["dflash_draft"].weight.grad is None
    # The policy keeps its gradient and its update.
    assert torch.isfinite(grad_norm)
    assert model["model"].weight.grad is not None


def test_policy_skip_preserves_the_draft_update():
    model = _build_model()
    _set_grads(model, base=1.0, draft=1.0)
    engine = _stub_engine(model)

    _, isolated = engine._clip_grads(engine._aux_clip_max_norms())
    should_step = engine._skip_policy_update(isolated)

    assert should_step is True  # the draft still has gradients to apply
    assert model["model"].weight.grad is None
    assert model["lm_head"].weight.grad is None
    assert model["dflash_draft"].weight.grad is not None
    assert engine.optimizer.zero_grad_calls == 0


def test_policy_skip_without_a_draft_drops_the_whole_step():
    model = _build_model()
    _set_grads(model, base=1.0, draft=1.0)
    engine = _stub_engine(model, train_draft=False)

    _, isolated = engine._clip_grads(engine._aux_clip_max_norms())
    assert engine._skip_policy_update(isolated) is False
    assert engine.optimizer.zero_grad_calls == 1
    assert all(p.grad is None for p in model.parameters())


# --------------------------------------------------------------------------- #
# Multi-mesh backends: each bucket's norm must be reduced the engine's way      #
# --------------------------------------------------------------------------- #


def test_each_bucket_goes_through_the_engine_backend():
    """The per-bucket reduction is the engine's, not hard-coded.

    Expert-parallel engines shard experts on a second device mesh, where the default
    single-mesh util cannot compute a norm at all, so the buckets have to be routed through
    the engine's own mesh-aware clip.
    """
    model = _build_model()
    _set_grads(model, base=2.0, draft=3.0)
    calls = []

    def spy(params, max_norm, norm_type=2.0):
        params = list(params)
        calls.append(([name for name, p in model.named_parameters() if any(p is q for q in params)], max_norm))
        return torch.tensor(7.0)

    norms = clip_grad_norm_isolated(
        model,
        base_max_norm=1.0,
        aux_max_norms={DFLASH_PREFIX: 0.5},
        clip_fn=spy,
    )

    assert calls == [
        (["model.weight", "lm_head.weight", "mtp_module.weight"], 1.0),
        (["dflash_draft.weight"], 0.5),
    ]
    assert norms.base.item() == 7.0
    assert norms.aux[DFLASH_PREFIX].item() == 7.0


def test_veomni_backend_keeps_each_bucket_split_across_expert_meshes():
    """The crash this fixes: a bucket spanning two meshes must keep VeOmni's own reduction.

    Under expert parallelism the policy's own parameters already live on two meshes (experts
    on ``ep_fsdp``, everything else on ``dp_shard_sp``). The generic util stacks all
    per-parameter norms in one op, which DTensor rejects across meshes, so the bucket is
    handed to VeOmni's clip as a view of the model's ExtraParallel groups.
    """
    pytest.importorskip("veomni")
    import veomni.distributed.fsdp2 as veomni_fsdp2

    from verl.workers.engine.veomni.transformer_impl import VeOmniEngine

    model = _build_model()
    _set_grads(model, base=2.0, draft=3.0)
    # ``model.weight`` stands in for the EP-sharded experts; the rest is dense.
    model._extra_parallel_param_groups = {
        "ep": [model["model"].weight],
        "non_extra_parallel": [model["lm_head"].weight, model["mtp_module"].weight, model["dflash_draft"].weight],
    }

    engine = _stub_engine(model)
    engine.__class__ = VeOmniEngine
    seen = []

    def fake_clip(view, max_norm, norm_type=2.0, **kwargs):
        seen.append(({key: list(params) for key, params in view._extra_parallel_param_groups.items()}, max_norm))
        return torch.tensor(5.0)

    original = veomni_fsdp2.clip_grad_norm
    veomni_fsdp2.clip_grad_norm = fake_clip
    try:
        grad_norm, isolated = engine._clip_grads(engine._aux_clip_max_norms())
    finally:
        veomni_fsdp2.clip_grad_norm = original

    base_groups, base_max_norm = seen[0]
    draft_groups, draft_max_norm = seen[1]
    # The policy's bucket keeps its expert / dense split, so each mesh is reduced over its
    # own process groups; the draft's bucket carries only the draft.
    assert base_groups["ep"] == [model["model"].weight]
    assert base_groups["non_extra_parallel"] == [model["lm_head"].weight, model["mtp_module"].weight]
    assert base_max_norm == 1.0
    assert draft_groups == {"ep": [], "non_extra_parallel": [model["dflash_draft"].weight]}
    assert draft_max_norm == 1.0
    assert grad_norm.item() == 5.0
    assert isolated is not None


