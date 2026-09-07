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

"""Static-shape compilation policy shared by the DFlash FlexAttention entry points.

Every DFlash flex path compiles with ``dynamic=False``, so one kernel is built per
attention shape. Two of them have no choice: the FA4 ``BACKEND="FLASH"`` lowering
cannot compile symbolic shapes, and the merging SP patterns need the kernel's
log-sum-exp, which eager FlexAttention only produces by materializing the score
matrix. That makes the *number of distinct shapes* a correctness-adjacent
resource. Past dynamo's per-frame recompile budget it stops compiling the frame
for the remainder of the process and silently runs eager FlexAttention, whose
``math_attention`` builds a dense ``(q_len, kv_len)`` score tensor: at packed-RL
sizes that is tens of GB, so the run dies of a CUDA OOM inside attention, several
steps after the shape churn that actually caused it.

Two mechanisms keep that from happening:

* callers round the attention problem up to shape buckets (:func:`bucket_kv_len`
  here, ``online._pad_to_fa4_buckets`` for the query side), so the shape set is a
  bounded function of the model and the parallel layout rather than of the batch;
* each entry point registers its shapes with a :class:`ShapeBudget`, which fails
  with an actionable error as soon as the set outgrows the budget.

The budget is deliberately tripped by us rather than by dynamo. Dynamo's own
limits are raised above ours so ours fires first, because dynamo's response to
exhausting them is the silent eager fallback described above, and its warning
names neither the shapes involved nor the padding that would have prevented them.

That ordering has to be re-established on every call, not once at setup, because
the limits are process-global and something else in the worker may lower them
back. vLLM does exactly that: ``vllm.compilation.wrapper._compilation_context``
saves ``cache_size_limit`` (an alias of ``recompile_limit``), raises it for its
own compile, then restores the saved value on exit -- so a rollout engine that
starts after :func:`ensure_recompile_budget` reverts it, and under verl's hybrid
engine the rollout shares the training process.
Flipping ``fail_on_recompile_limit_hit`` instead is not an option: it is global
config, and would convert benign recompilation anywhere else in the process
(vLLM's compiled model, other verl kernels) into a hard failure.

``dflash_model.py`` raises the same dynamo limits by hand rather than calling in
here: it is copied verbatim into exported checkpoints and loaded by vLLM through
``auto_map``, so it may not import from ``verl``. It also stays out of the shape
budget below -- its query *and* key shapes are both bucketed upstream by
``online._pad_to_fa4_buckets``, and it is the one path that also runs under
rollout, where a hard failure would take vLLM down rather than a training step.
"""

import torch

# Distinct shapes each compiled flex entry point may see. Sized well above what a
# bucketed run needs -- with the query side aligned to whole bucket-multiples of
# blocks and the key side rounded to ``_KV_BUCKET``, a sweep settles on a handful
# of shapes -- so tripping it means bucketing was bypassed, not that a run is
# merely long.
SHAPE_BUDGET = 64

# Key/value counts are rounded up to a multiple of this. Padded keys are masked
# out, and FlexAttention skips wholly-masked blocks, so the cost of a coarse
# bucket is the padded K/V rows themselves rather than attention work: at
# 8192 rows that is single-digit MB per tensor, which buys a shape set that no
# longer tracks the batch's packed length.
_KV_BUCKET = 8192


def bucket_kv_len(n: int) -> int:
    """Round a key/value count up to the next static-shape bucket."""
    n = int(n)
    return -(-n // _KV_BUCKET) * _KV_BUCKET


def ensure_recompile_budget() -> None:
    """Raise dynamo's recompile limits clear of :data:`SHAPE_BUDGET`.

    Call this on every entry to a compiled flex path, not once at setup: the
    limits are process-global and are restored out from under us by vLLM (see
    the module docstring). Two integer comparisons against an attention launch
    is not a cost worth optimising away.

    Only ever raises, so a caller that has already asked for more keeps it. The
    accumulated limit is a process-wide sum over frames and DFlash compiles
    several (attention and mask build, per pattern), hence the larger multiple.
    """
    config = torch._dynamo.config
    config.recompile_limit = max(config.recompile_limit, 2 * SHAPE_BUDGET)
    config.accumulated_recompile_limit = max(config.accumulated_recompile_limit, 16 * SHAPE_BUDGET)


class ShapeBudget:
    """Fails loudly when a ``dynamic=False`` entry point's shape set stops being bounded.

    ``name`` identifies the entry point in the error; ``levers`` names the padding
    that a caller would widen to fix it.
    """

    def __init__(self, name: str, levers: str, budget: int = SHAPE_BUDGET):
        self.name = name
        self.levers = levers
        self.budget = budget
        self.shapes: set[tuple] = set()

    def record(self, *shape) -> None:
        if shape in self.shapes:
            return
        self.shapes.add(shape)
        if len(self.shapes) <= self.budget:
            return
        raise RuntimeError(
            f"DFlash {self.name} has been asked for {len(self.shapes)} distinct attention shapes, "
            f"more than the {self.budget} it may compile. It is built with dynamic=False, so every "
            f"shape costs a kernel; letting the set grow further would exhaust dynamo's recompile "
            f"budget, after which it silently runs eager FlexAttention and dies of a CUDA OOM "
            f"materializing the score matrix. The shapes should be bounded by {self.levers} -- this "
            f"many means the attention problem is reaching the kernel unbucketed. Newest shape: "
            f"{shape}."
        )
