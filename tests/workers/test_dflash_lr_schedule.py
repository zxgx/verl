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
"""The drafter's LR schedule must be its own, and must not disturb the actor's."""

import math
from dataclasses import dataclass
from typing import Optional

import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR

from verl.workers.engine.dflash_lr import attach_drafter_lr_schedule, make_drafter_lr_lambda

ACTOR_LR, DRAFTER_LR = 1e-6, 6e-5
TOTAL_STEPS = 100


@dataclass
class FakeDFlashConfig:
    lr: float = DRAFTER_LR
    lr_scheduler_type: Optional[str] = "cosine"
    lr_min: float = 5e-5
    lr_warmup_steps_ratio: float = 0.05


def build(actor_warmup_ratio=0.02):
    """An optimizer shaped like the engines': actor groups, then the drafter's."""
    actor = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    drafter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([{"params": actor[:1]}, {"params": actor[1:]}], lr=ACTOR_LR)
    drafter_group = {"params": [drafter], "lr": DRAFTER_LR, "weight_decay": 0.0}
    optimizer.add_param_group(drafter_group)

    # The actor's schedule, mirroring veomni's cosine lambda (a single callable that
    # torch replicates across every param group).
    warmup = int(TOTAL_STEPS * actor_warmup_ratio)

    def actor_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, TOTAL_STEPS - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, LambdaLR(optimizer, actor_lambda), [drafter_group], actor_lambda


def lrs(optimizer):
    return [g["lr"] for g in optimizer.param_groups]


def test_shared_scheduler_drags_the_drafter_onto_the_actors_curve():
    """The behaviour being fixed: without opting in, one lambda drives both."""
    optimizer, scheduler, _, actor_lambda = build()
    for step in range(TOTAL_STEPS):
        scheduler.step()
        actor_lr, _, drafter_lr = lrs(optimizer)
        assert drafter_lr == pytest.approx(actor_lr * DRAFTER_LR / ACTOR_LR, rel=1e-9)
    # ... all the way to zero, which is what stops the drafter tracking the policy.
    assert lrs(optimizer)[2] == pytest.approx(0.0, abs=1e-12)


def test_drafter_gets_its_own_curve_and_the_actor_is_untouched():
    optimizer, scheduler, groups, actor_lambda = build()
    baseline, baseline_sched, _, _ = build()

    assert attach_drafter_lr_schedule(scheduler, groups, FakeDFlashConfig(), TOTAL_STEPS) == 1

    for step in range(TOTAL_STEPS):
        scheduler.step()
        baseline_sched.step()
        # the actor's two groups are bit-identical to a run without the drafter schedule
        assert lrs(optimizer)[:2] == lrs(baseline)[:2]

    drafter_lr = lrs(optimizer)[2]
    assert lrs(optimizer)[0] == pytest.approx(0.0, abs=1e-12), "actor should still anneal to zero"
    assert drafter_lr == pytest.approx(5e-5, rel=1e-6), "drafter should land on its floor, not zero"


def test_floor_is_absolute_not_a_ratio_of_the_actor_lr():
    """The coupled path applies lr_min/actor_lr to the drafter's base; this must not.

    With actor 1e-6 and lr_min 5e-5 the old behaviour would multiply the drafter's
    6e-5 by 50, so getting this wrong is not a rounding error.
    """
    optimizer, scheduler, groups, _ = build()
    attach_drafter_lr_schedule(scheduler, groups, FakeDFlashConfig(), TOTAL_STEPS)
    for _ in range(TOTAL_STEPS * 2):  # past the horizon, the floor must hold
        scheduler.step()
    assert lrs(optimizer)[2] == pytest.approx(5e-5, rel=1e-6)


def test_warmup_ramps_from_zero_over_the_drafters_own_ratio():
    optimizer, scheduler, groups, _ = build(actor_warmup_ratio=0.0)
    attach_drafter_lr_schedule(scheduler, groups, FakeDFlashConfig(), TOTAL_STEPS)

    # 0.05 * 100 = 5 warmup steps, and the actor has none, so the two ramps differ.
    assert lrs(optimizer)[2] == pytest.approx(0.0, abs=1e-12)
    seen = []
    for _ in range(5):
        scheduler.step()
        seen.append(lrs(optimizer)[2])
    assert seen == sorted(seen), "warmup must be monotonically increasing"
    assert seen[-1] == pytest.approx(DRAFTER_LR, rel=1e-6), "peak at the end of warmup"
    assert lrs(optimizer)[0] == pytest.approx(ACTOR_LR * 0.5 * (1 + math.cos(math.pi * 0.05)), rel=1e-6)


def test_the_configured_sweep_schedule_stays_in_its_band():
    """lr 6e-5, lr_min 5e-5, warmup 0.05 over 100 steps: never below the floor."""
    lam = make_drafter_lr_lambda(scheduler_type="cosine", total_steps=100, warmup_ratio=0.05, min_ratio=5e-5 / 6e-5)
    values = [6e-5 * lam(s) for s in range(101)]
    after_warmup = values[5:]
    assert max(after_warmup) == pytest.approx(6e-5, rel=1e-6)
    assert min(after_warmup) == pytest.approx(5e-5, rel=1e-6)
    assert after_warmup == sorted(after_warmup, reverse=True), "cosine must decay monotonically"
    # the point of the floor: the last steps still learn at a useful rate
    assert values[-1] / values[5] > 0.8


def test_unset_scheduler_type_leaves_the_drafter_on_the_actors_schedule():
    optimizer, scheduler, groups, _ = build()
    cfg = FakeDFlashConfig(lr_scheduler_type=None)
    assert attach_drafter_lr_schedule(scheduler, groups, cfg, TOTAL_STEPS) is None
    for _ in range(TOTAL_STEPS):
        scheduler.step()
    assert lrs(optimizer)[2] == pytest.approx(0.0, abs=1e-12)


def test_a_group_the_scheduler_cannot_see_fails_loudly():
    """Silently leaving the drafter on the actor's schedule is the bug, not a fallback."""
    optimizer, scheduler, groups, _ = build()
    stranger = {"params": [torch.nn.Parameter(torch.zeros(2))], "lr": DRAFTER_LR}
    with pytest.raises(RuntimeError, match="silently on the actor's schedule"):
        attach_drafter_lr_schedule(scheduler, groups + [stranger], FakeDFlashConfig(), TOTAL_STEPS)


def test_rejects_a_floor_above_the_base_lr():
    optimizer, scheduler, groups, _ = build()
    with pytest.raises(ValueError, match="lr_min"):
        attach_drafter_lr_schedule(scheduler, groups, FakeDFlashConfig(lr_min=1e-3), TOTAL_STEPS)


def test_rejects_an_unknown_horizon():
    with pytest.raises(ValueError, match="positive total step count"):
        make_drafter_lr_lambda(scheduler_type="cosine", total_steps=-1)
