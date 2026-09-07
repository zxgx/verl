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
"""An independent LR schedule for the DFlash drafter's optimizer param group.

The drafter trains alongside the actor in the same optimizer, in its own param
group with its own base LR. The *schedule* is not its own, though: every engine
builds a single ``LambdaLR`` over the whole optimizer, and torch replicates that
one lambda across all param groups. The drafter's LR is therefore the actor's
schedule shape scaled by ``model.dflash.lr`` -- the two warm up together, anneal
together, and reach zero together.

Coupled, the drafter also cannot be given a floor. veomni's lambdas close over the
*actor's* LR as their reference, so an ``optim.lr_min`` becomes the multiplier
``lr_min / actor.lr`` and lands on the drafter as ``dflash.lr * lr_min / actor.lr``
rather than as ``lr_min``.

The two want different shapes because they are solving different problems. The
actor is optimising a fixed objective and should settle. The drafter is
distilling a target that moves every step, so its task never finishes: annealing
it to zero stops it tracking the actor, and the acceptance rate decays with the
policy it can no longer follow. A floor keeps it learning at a useful rate for as
long as the actor keeps moving.

Both failure modes were measured on geo3k 9B over 150 steps of the same recipe.
Under the shared cosine schedule, rollout acceptance length rose to ~6.0 by step
60 and held there. Forcing the shared schedule to constant -- so that neither
group annealed -- let the actor keep taking full-size steps after its reward had
saturated (entropy +60%, response length +39% over the last third) while the
drafter chased it at an LR that never decayed: the drafter's teacher-forced
acceptance length fell 7.45 -> 6.20 with its loss *rising*, and rollout acceptance
followed from 5.46 down to 4.73.

Setting ``model.dflash.lr_scheduler_type`` opts in. Left unset, the drafter keeps
following the actor's schedule exactly as before.
"""

import math
from typing import Callable, Optional

__all__ = ["make_drafter_lr_lambda", "attach_drafter_lr_schedule"]

SCHEDULER_TYPES = ("constant", "linear", "cosine")


def make_drafter_lr_lambda(
    *,
    scheduler_type: str,
    total_steps: int,
    warmup_ratio: float = 0.0,
    min_ratio: float = 0.0,
) -> Callable[[int], float]:
    """A multiplier on the drafter's *own* base LR.

    ``min_ratio`` is ``lr_min / dflash.lr``, i.e. the floor expressed against the
    drafter's base rather than the actor's. Warmup ramps linearly from zero over
    ``int(total_steps * warmup_ratio)`` steps, matching veomni's convention so
    that a drafter schedule and an actor schedule with the same settings line up.
    """
    if scheduler_type not in SCHEDULER_TYPES:
        raise ValueError(f"drafter lr_scheduler_type must be one of {SCHEDULER_TYPES}, got {scheduler_type!r}")
    if total_steps <= 0:
        raise ValueError(
            f"drafter LR schedule needs a positive total step count, got {total_steps}. It is set from "
            "trainer.total_training_steps; a decaying schedule cannot be built without a horizon."
        )
    warmup_steps = int(total_steps * warmup_ratio)
    min_ratio = float(min_ratio)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        if scheduler_type == "constant":
            return 1.0
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        decayed = 1.0 - progress if scheduler_type == "linear" else 0.5 * (1.0 + math.cos(math.pi * progress))
        return decayed * (1.0 - min_ratio) + min_ratio

    return lr_lambda


def _iter_lambda_schedulers(lr_scheduler):
    """Yield every ``LambdaLR`` behind ``lr_scheduler``.

    veomni returns a ``MultiLRScheduler`` -- a dict of one scheduler per parallel
    mesh -- when the model is MoE/EP sharded, and the drafter's params are spread
    across the corresponding sub-optimizers.
    """
    if getattr(lr_scheduler, "_is_multi_lr_scheduler", False) or isinstance(lr_scheduler, dict):
        for sub in lr_scheduler.values():
            yield from _iter_lambda_schedulers(sub)
    elif hasattr(lr_scheduler, "lr_lambdas"):
        yield lr_scheduler


def attach_drafter_lr_schedule(lr_scheduler, drafter_groups, dflash_config, total_steps: int) -> Optional[int]:
    """Give the drafter's param groups their own lambda, leaving the actor's untouched.

    Rather than rebuild the scheduler, this swaps the per-group entries of
    ``LambdaLR.lr_lambdas``: the actor's lambda then stays byte-for-byte the one
    its engine built, so opting the drafter out cannot perturb the actor's run.

    Returns the number of param groups re-scheduled, or ``None`` if the drafter
    was left following the actor.
    """
    scheduler_type = getattr(dflash_config, "lr_scheduler_type", None)
    if not drafter_groups or scheduler_type is None:
        return None

    base_lr = float(dflash_config.lr)
    lr_min = float(getattr(dflash_config, "lr_min", 0.0))
    if lr_min > base_lr:
        raise ValueError(f"model.dflash.lr_min ({lr_min}) is above model.dflash.lr ({base_lr})")

    lr_lambda = make_drafter_lr_lambda(
        scheduler_type=scheduler_type,
        total_steps=total_steps,
        warmup_ratio=float(getattr(dflash_config, "lr_warmup_steps_ratio", 0.0)),
        min_ratio=lr_min / base_lr if base_lr else 0.0,
    )

    # The engines append the drafter's group dict to the optimizer as-is, so the
    # objects in ``drafter_groups`` are the ones the scheduler drives. That is the
    # same identity the ``actor/dflash/lr`` metric relies on to read the live LR.
    drafter_ids = {id(group) for group in drafter_groups}
    rescheduled = 0
    for scheduler in _iter_lambda_schedulers(lr_scheduler):
        for index, group in enumerate(scheduler.optimizer.param_groups):
            if id(group) not in drafter_ids:
                continue
            scheduler.lr_lambdas[index] = lr_lambda
            # The scheduler already applied the actor's lambda to this group when it
            # was constructed; redo it so the drafter's LR is right before step 1.
            group["lr"] = group["initial_lr"] * lr_lambda(scheduler.last_epoch)
            rescheduled += 1

    if rescheduled != len(drafter_groups):
        raise RuntimeError(
            f"asked to re-schedule {len(drafter_groups)} drafter param group(s) but matched {rescheduled} "
            "in the LR scheduler. The drafter's groups must be the same dict objects the optimizer holds, "
            "which is also what the actor/dflash/lr metric reads; a copy somewhere in between would leave "
            "the drafter silently on the actor's schedule."
        )
    return rescheduled
