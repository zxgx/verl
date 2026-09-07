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

"""Step-aware wall-clock / GPU-memory probe for training-step cost breakdowns.

Answers "how long does one training step actually take, and where does the time
go" without the volume (or the overhead) of a full ``torch.profiler`` trace. It
is meant for A/B throughput comparisons -- e.g. the DFlash drafter's
communication-free vs Ulysses sequence parallelism -- where the numbers must land
next to the loss in wandb rather than in a chrome trace.

What it reports, per measured step::

    step_time_ms = base_forward + drafter_forward   (the model forward)
                 + base_backward + drafter_backward (the model backward)
                 + optimizer + unattributed

Four properties make the numbers trustworthy inside a distributed hot loop:

* **Free when off.** Every instrumentation site costs one module-global attribute
  read and a branch; :func:`record` hands back a shared no-op object, so nothing
  is allocated and no clock is read.
* **Step-aware.** Only the globally-configured steps are measured, so kernel
  autotuning / ``torch.compile`` / JIT specialization -- which settle over the
  first steps -- stay out of the numbers. Measure a *window* of steps (e.g.
  ``[10..19]``) and take the median: one step is never enough to see whether a
  number is stable.
* **Rank-aligned.** A step's regions are bracketed by a barrier
  (:func:`configure` ``align=True``), so a region is charged only for its own
  work. Without that, ranks drift across step boundaries and whichever region
  happens to contain the next collective silently absorbs the wait: a rank that
  entered the step early reports a *longer* step and a *longer* region, and since
  every timer is reduced with MAX across ranks, that skew shows up as a phantom
  spike in whatever region owns the collective. This is the single largest source
  of noise in the raw numbers, and it looks exactly like a recompile.
* **Straggler-consistent.** Timers are reduced by picking the rank with the
  largest ``step_total`` and reporting *its* whole breakdown, so the parts always
  belong to one rank and sum to the whole. (Taking an independent MAX per timer,
  the obvious thing to do, yields a breakdown that belongs to no rank and whose
  parts can exceed the step.) Memory peaks are reduced with MAX, since there the
  binding number is the worst rank whatever else it did.

Usage::

    perf_profiler.configure(steps=[10, ..., 19])         # once, at trainer init
    ...
    perf_profiler.begin_step(global_step)                # every step, all ranks
    train_one_step()
    metrics.update(perf_profiler.collect())              # every step, all ranks

Both :func:`begin_step` and :func:`collect` are collective on profiled steps and
must be called by every rank; :func:`collect` returns ``{}`` on unmeasured steps.

Sub-regions of the backward pass cannot be bracketed by a context manager -- the
backward is one opaque ``loss.backward()`` call -- so they are timed with a pair
of CUDA events instead: :func:`mark_backward_start` stamps the graph node that
receives the first gradient, and :func:`watch_backward_end` stamps the last
parameter of the submodule to receive one. See :func:`mark_backward_start` for
the accuracy caveats.
"""

import logging
import os
import time
from typing import Iterable, Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = [
    "begin_step",
    "collect",
    "configure",
    "is_active",
    "mark_backward_start",
    "record",
    "record_work",
    "watch_backward_end",
]

# Canonical timer names, in the order they are packed for the cross-rank reduce.
# Fixed (rather than derived from whatever a rank happened to record) so ranks
# that skipped a region -- e.g. a micro-batch with no supervised draft row --
# still produce an aligned vector instead of deadlocking the reduce.
STEP_TOTAL = "step_total"
STEP_OPTIMIZER = "step_optimizer"
MICRO_FORWARD = "micro_forward"
MICRO_BACKWARD = "micro_backward"
DRAFTER_FORWARD = "drafter_forward"
DRAFTER_BACKWARD = "drafter_backward"
# A component of DRAFTER_FORWARD, not a sibling: the drafter's own collectives.
DRAFTER_GATHER = "drafter_gather"

_TIMER_KEYS = (
    STEP_TOTAL,
    STEP_OPTIMIZER,
    MICRO_FORWARD,
    MICRO_BACKWARD,
    DRAFTER_FORWARD,
    DRAFTER_BACKWARD,
    DRAFTER_GATHER,
)


class _State:
    __slots__ = (
        "enabled",
        "steps",
        "align",
        "align_group",
        "active",
        "step",
        "totals",
        "counts",
        "spans",
        "work",
    )

    def __init__(self):
        self.enabled = False
        self.steps: frozenset[int] = frozenset()
        self.align = True
        self.align_group = None
        self.active = False
        self.step = -1
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        # name -> list of [start_event, end_event] pairs for backward sub-regions.
        self.spans: dict[str, list] = {}
        # name -> (value, report_imbalance); value may be a device tensor.
        self.work: dict[str, tuple] = {}


_STATE = _State()


def configure(steps: Optional[Iterable[int]], enabled: bool = True, align: bool = True) -> None:
    """Arm the probe for the given global steps (empty / ``None`` disables it).

    ``align`` brackets every timed region with a barrier so cross-rank skew is
    charged to the region that produced it instead of to the next region holding
    a collective. Keep it on unless every rank cannot be guaranteed to execute
    the same regions the same number of times in a step (an unequal micro-batch
    count across the DP group would hang on the barrier).
    """
    step_set = frozenset(int(s) for s in (steps or []))
    _STATE.enabled = bool(enabled) and len(step_set) > 0
    _STATE.steps = step_set
    _STATE.align = bool(align)
    _STATE.active = False


def is_active() -> bool:
    """Whether the current step is being measured."""
    return _STATE.active


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _align_group():
    """A CPU (gloo) process group for the alignment barriers, or None.

    Barriers on a gloo group never touch a CUDA stream, so they cannot interleave
    with the NCCL collectives of the model's own parallelism (FSDP reduce-scatter,
    Ulysses all-to-all) and cannot reorder them. Created lazily on the first
    measured step, which every rank reaches together. Falls back to the default
    group when gloo is unavailable.
    """
    if _STATE.align_group is not None:
        return _STATE.align_group
    try:
        _STATE.align_group = dist.new_group(backend="gloo")
    except Exception as exc:  # pragma: no cover - depends on the build's backends
        logger.warning("perf_profiler: no gloo group for alignment barriers (%s); using the default group.", exc)
        _STATE.align_group = dist.group.WORLD
    return _STATE.align_group


def _barrier() -> None:
    """Line every rank up here, having first drained its own device queue."""
    if not (_STATE.align and dist.is_available() and dist.is_initialized()):
        return
    _sync()
    dist.barrier(group=_align_group())


def begin_step(step: int) -> None:
    """Start (or skip) measurement of ``step``; resets timers and the memory peak.

    On a measured step this aligns the ranks first, so the step's wall clock
    starts from a common point and no rank's step time includes a wait it
    inherited from the previous step.
    """
    _STATE.active = _STATE.enabled and int(step) in _STATE.steps
    if not _STATE.active:
        return
    _STATE.step = int(step)
    _STATE.totals = {}
    _STATE.counts = {}
    _STATE.spans = {}
    _STATE.work = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _barrier()


class _NullRegion:
    """Zero-allocation stand-in returned when the current step is not measured."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Region:
    __slots__ = ("name", "start", "align")

    def __init__(self, name: str, align: bool):
        self.name = name
        self.start = 0.0
        self.align = align

    def __enter__(self):
        if self.align:
            _barrier()
        else:
            _sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _sync()
        elapsed = (time.perf_counter() - self.start) * 1e3
        _STATE.totals[self.name] = _STATE.totals.get(self.name, 0.0) + elapsed
        _STATE.counts[self.name] = _STATE.counts.get(self.name, 0) + 1
        return False


_NULL_REGION = _NullRegion()


def record(name: str, align: bool = False):
    """Time a region under ``name`` (milliseconds), accumulating repeated entries.

    Returns a shared no-op context manager unless the current step is measured, so
    an un-profiled step pays one global read and a branch per instrumented site.

    ``align`` starts the region from a cross-rank barrier, which is what makes the
    region's time its own work rather than its own work plus however long this rank
    waited for its peers inside the region's first collective. Use it for any region
    whose cost is being compared across configurations (the drafter's, here); the
    wait it displaces lands in the enclosing region, which is where it belongs.
    Honoured only when :func:`configure` was called with ``align=True``.
    """
    if not _STATE.active:
        return _NULL_REGION
    return _Region(name, align)


def record_work(name: str, value, imbalance: bool = False, accumulate: bool = False) -> None:
    """Record a per-step *work* counter -- how much of something this rank had to do.

    Timers say a step was slow; these say why, by pricing the work itself in units that
    are comparable across parallelism strategies (mask tiles the attention kernel visits,
    rows an elementwise pass touches, bytes a collective moves). They are read at
    :func:`collect`, so ``value`` may be a device tensor and nothing here synchronizes:
    the cost inside the step is the kernel that produced the value, not the bookkeeping.

    Reported as the mean over ranks. With ``imbalance=True`` a companion
    ``<name>_imbalance_pct`` reports how far the busiest rank is above that mean, which is
    the part of a step that no amount of kernel tuning recovers -- the group waits for the
    worst rank. Only meaningful for counters that a strategy can actually skew: sharding
    keys (``ring``, ``split_kv``) skews them, sharding heads (``usp``) cannot.

    Instrumented sites are usually per micro-batch, and the default keeps the last
    micro-batch's value, which is what makes the counters comparable across configurations
    that differ in micro-batch count. Use ``accumulate=True`` for a counter that is a
    *cost* rather than a size -- planner time, say -- where the step's total is the number
    that belongs next to the step's other milliseconds.
    """
    if not _STATE.active:
        return
    if accumulate and name in _STATE.work:
        value = _STATE.work[name][0] + value
    _STATE.work[name] = (value, bool(imbalance))


# --------------------------------------------------------------------------- #
# Backward sub-regions                                                        #
# --------------------------------------------------------------------------- #


def _new_event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class _MarkBackwardStart(torch.autograd.Function):
    """Identity in the forward; stamps the backward's start in the backward."""

    @staticmethod
    def forward(ctx, tensor, name):
        ctx.perf_name = name
        return tensor

    @staticmethod
    def backward(ctx, grad):
        if _STATE.active and torch.cuda.is_available():
            _STATE.spans.setdefault(ctx.perf_name, []).append([_new_event(), None])
        return grad, None


def mark_backward_start(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Open a backward timing span at ``tensor``'s node in the autograd graph.

    Pair with :func:`watch_backward_end` on the parameters of the submodule being
    timed: the span runs from the first gradient arriving at ``tensor`` (in
    practice the submodule's loss) to the last of those parameters receiving its
    gradient. Both ends are CUDA events, so no host synchronization is inserted
    into the backward pass -- the span is read once, at :func:`collect`.

    Two caveats. The span measures elapsed device time on the current stream, so
    work another part of the graph interleaves into it is counted; that is exact
    when the timed submodule is the only thing being differentiated (a frozen
    base), and an upper bound otherwise. And collectives issued on side streams
    (FSDP's gradient reduce-scatter) may extend past the last event.
    """
    if not _STATE.active or not tensor.requires_grad:
        return tensor
    return _MarkBackwardStart.apply(tensor, name)


def watch_backward_end(params: Iterable[torch.nn.Parameter], name: str) -> None:
    """Stamp the end of ``name``'s backward span when these params get gradients.

    Registers a post-accumulate-grad hook on each parameter; the last one to fire
    closes the span. Register once (at model-patch time): the hooks are no-ops on
    unmeasured steps, costing one global read per parameter per backward.
    """

    def _stamp(_param):
        if not _STATE.active or not torch.cuda.is_available():
            return
        pending = _STATE.spans.get(name)
        if pending:
            pending[-1][1] = _new_event()

    for param in params:
        if param.requires_grad:
            param.register_post_accumulate_grad_hook(_stamp)


def _span_total_ms(name: str) -> float:
    """Sum the closed spans of ``name`` (ms). Device-side; called after a sync."""
    total = 0.0
    for start, end in _STATE.spans.get(name, ()):
        if end is not None:
            total += start.elapsed_time(end)
    return total


# --------------------------------------------------------------------------- #
# Cross-rank reduction and reporting                                          #
# --------------------------------------------------------------------------- #


def _reduce(values: list[float], n_timers: int, n_memory: int):
    """Return ``(timers, memory, work_mean, work_max, step_mean)`` across ranks.

    ``values`` is ``[timers..., memory..., work...]``. The timers come back as one
    rank's row -- the rank with the largest ``STEP_TOTAL`` -- so the breakdown is
    internally consistent; each memory entry comes back as its own max over ranks;
    each work counter comes back as both its mean and its max, which is what turns a
    per-rank count into a load-imbalance figure. One all-gather covers all three.
    """
    n_head = n_timers + n_memory
    if not (dist.is_available() and dist.is_initialized()):
        work = values[n_head:]
        return values[:n_timers], values[n_timers:n_head], work, work, values[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    row = torch.tensor(values, dtype=torch.float64, device=device)
    world = dist.get_world_size()
    gathered = torch.empty((world, row.numel()), dtype=torch.float64, device=device)
    dist.all_gather_into_tensor(gathered, row)

    step_totals = gathered[:, 0]
    straggler = int(torch.argmax(step_totals).item())
    timers = gathered[straggler, :n_timers].tolist()
    memory = gathered[:, n_timers:n_head].amax(dim=0).tolist()
    work = gathered[:, n_head:]
    return (
        timers,
        memory,
        work.mean(dim=0).tolist(),
        work.amax(dim=0).tolist(),
        float(step_totals.mean().item()),
    )


def collect(prefix: str = "perf") -> dict[str, float]:
    """Finish the step and return its cost breakdown; ``{}`` when unmeasured.

    Collective on measured steps, so every rank must call it. The reported
    breakdown is the slowest rank's -- the one that sets the step's wall clock --
    with the memory peaks taken over all ranks.
    """
    if not _STATE.active:
        return {}
    _STATE.active = False
    _sync()

    totals = dict(_STATE.totals)
    totals[DRAFTER_BACKWARD] = _span_total_ms(DRAFTER_BACKWARD)

    peak_alloc = peak_reserved = 0.0
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    n_timers = len(_TIMER_KEYS)
    # Work counters are read here, after the sync above, so a device-resident count
    # costs no synchronization at the site that recorded it.
    work_keys = sorted(_STATE.work)
    packed = (
        [totals.get(k, 0.0) for k in _TIMER_KEYS]
        + [peak_alloc, peak_reserved]
        + [float(_STATE.work[k][0]) for k in work_keys]
    )
    reduced, memory, work_mean, work_max, step_mean = _reduce(packed, n_timers, 2)
    timers = dict(zip(_TIMER_KEYS, reduced, strict=True))
    peak_alloc, peak_reserved = memory

    step = timers[STEP_TOTAL]
    forward, backward = timers[MICRO_FORWARD], timers[MICRO_BACKWARD]
    optimizer = timers[STEP_OPTIMIZER]
    drafter_fwd, drafter_bwd = timers[DRAFTER_FORWARD], timers[DRAFTER_BACKWARD]
    drafter = drafter_fwd + drafter_bwd
    # Micro-batch counts are rank-local (and identical in practice, since the
    # engine equalizes them across the DP group); they are not reduced.
    n_micro = _STATE.counts.get(MICRO_FORWARD, 0)

    metrics = {
        # Whole optimizer step: zero_grad + every micro-batch fwd/bwd + optimizer.
        f"{prefix}/step_time_ms": step,
        # ... decomposed. The base terms are what is left of the model's forward /
        # backward once the drafter branch is taken out, so the six add up to the step.
        f"{prefix}/base_forward_time_ms": max(forward - drafter_fwd, 0.0),
        f"{prefix}/drafter_forward_time_ms": drafter_fwd,
        f"{prefix}/base_backward_time_ms": max(backward - drafter_bwd, 0.0),
        f"{prefix}/drafter_backward_time_ms": drafter_bwd,
        f"{prefix}/optimizer_time_ms": optimizer,
        f"{prefix}/unattributed_time_ms": max(step - forward - backward - optimizer, 0.0),
        # The drafter's own cost and what fraction of the step it is.
        f"{prefix}/drafter_time_ms": drafter,
        f"{prefix}/drafter_share_pct": (drafter / step * 100.0) if step > 0 else 0.0,
        # Inside drafter_forward: the context all-gather CFP pays for having no
        # collective in the draft attention (~0 under Ulysses, which gathers nothing).
        f"{prefix}/drafter_gather_time_ms": timers[DRAFTER_GATHER],
        f"{prefix}/forward_time_ms": forward,
        f"{prefix}/backward_time_ms": backward,
        f"{prefix}/num_micro_batches": float(n_micro),
        # How far the slowest rank is ahead of the average one: with aligned
        # regions this is the step's real load imbalance, and a run whose
        # imbalance moves between steps is a run whose numbers are not yet stable.
        f"{prefix}/step_imbalance_pct": ((step / step_mean - 1.0) * 100.0) if step_mean > 0 else 0.0,
        f"{prefix}/mem_peak_allocated_gb": peak_alloc,
        f"{prefix}/mem_peak_reserved_gb": peak_reserved,
    }
    for key, mean, worst in zip(work_keys, work_mean, work_max, strict=True):
        metrics[f"{prefix}/{key}"] = mean
        if _STATE.work[key][1]:
            metrics[f"{prefix}/{key}_imbalance_pct"] = ((worst / mean - 1.0) * 100.0) if mean > 0 else 0.0
    _STATE.totals = {}
    _STATE.counts = {}
    _STATE.spans = {}
    _STATE.work = {}
    return metrics
