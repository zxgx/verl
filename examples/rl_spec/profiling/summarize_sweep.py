#!/usr/bin/env python3
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Turn a DFlash SP-pattern sweep directory into one comparison table.

Reads the ``dflash_prof_{mode}_sp{N}_seq{L}k_mbs{M}.log`` files written by
``run_sp_sweep.sh``, pulls the ``perf/*`` breakdown the profiler emitted on each measured
step, and compares every pattern (``cfp``, ``ring``, ``split_kv``) against ``usp`` at each
(Ulysses size, sequence length, micro-batch) point, on the four quantities that decide
whether a drafter parallelism is worth using:

* end-to-end step time, and its base-forward / drafter / optimizer decomposition;
* the drafter's own cost, forward *and* backward;
* the drafter's share of the step;
* peak GPU memory (max allocated), the ceiling that decides what is runnable at all.

Ulysses is the baseline because it is the pattern in production use; a new pattern earns
its knob only by beating it. The patterns do not have the same asymptotics -- ``usp`` and
``ring`` move O(context) per layer, ``split_kv`` moves O(draft queries) -- so read the
per-subset aggregates rather than the "all points" row: a single average over the sweep
hides the crossover that is the whole question. The two axes are there to place that
crossover: ``total_seq_len / usp_size`` is the context a rank holds, the micro-batch size
scales the draft query count, and the prediction is that ``split_kv`` overtakes ``usp``
once the former outgrows the latter by enough to pay for the query work it replicates.

Each run is reduced over its measured steps with the **median**, not the mean: a single
slow step (an allocator flush, a straggling collective, a late recompile) must not decide
which mode looks faster. The spread across those steps is reported alongside, because a
run whose steps disagree has not converged to a steady state and its numbers should not be
quoted -- see the STABILITY section of the output.

Usage:
    python3 summarize_sweep.py <results_dir>
"""

import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Emitted by verl's console tracking as `step:17 - loss:... - perf/step_time_ms:123.4 - ...`
_STEP_RE = re.compile(r"\bstep:(\d+)\b")
_METRIC_RE = re.compile(r"\bperf/([a-z_]+):(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
# ``_mbs{M}`` and ``_a{A}`` are optional so that sweep directories written before the
# micro-batch and anchor axes existed still parse; those points print as ``mbs?`` / no
# anchor suffix rather than being given a made-up one. The anchor count belongs in the key,
# not just the label: a sweep that walks it holds (Ulysses size, length, micro-batch) fixed,
# so without it those points would collide onto one another.
_NAME_RE = re.compile(
    r"dflash_prof_(?P<mode>cfp|usp|ring|split_kv)_sp(?P<sp>\d+)_seq(?P<seq>\d+)k"
    r"(?:_mbs(?P<mbs>\d+))?(?:_a(?P<anchors>\d+))?$"
)

# The pattern every other one is measured against.
_BASELINE = "usp"
_MODES = ("usp", "cfp", "ring", "split_kv")

# A run is only quotable if its measured steps agree; past this relative spread the
# median is reported with a warning instead.
_SPREAD_LIMIT = 0.05

_STEP_PARTS = (
    "base_forward_time_ms",
    "drafter_forward_time_ms",
    "base_backward_time_ms",
    "drafter_backward_time_ms",
    "optimizer_time_ms",
    "unattributed_time_ms",
)
# A component of drafter_forward, shown next to the partition rather than inside it.
_DRAFTER_GATHER = "drafter_gather_time_ms"


def parse_log(path: Path) -> dict:
    """Reduce one run's measured steps to medians (plus the spread that justifies them)."""
    per_step: dict[int, dict[str, float]] = defaultdict(dict)
    with open(path, errors="replace") as handle:
        for line in handle:
            step_match = _STEP_RE.search(line)
            if not step_match:
                continue
            for name, value in _METRIC_RE.findall(line):
                per_step[int(step_match.group(1))][name] = float(value)

    timed = {step: values for step, values in per_step.items() if "step_time_ms" in values}
    if not timed:
        return {}

    series: dict[str, list[float]] = defaultdict(list)
    for _, values in sorted(timed.items()):
        for name, value in values.items():
            series[name].append(value)

    out = {name: statistics.median(values) for name, values in series.items()}
    out["steps"] = sorted(timed)
    out["drafter_time_ms"] = out.get("drafter_forward_time_ms", 0.0) + out.get("drafter_backward_time_ms", 0.0)
    if out.get("step_time_ms"):
        out["drafter_share_pct"] = out["drafter_time_ms"] / out["step_time_ms"] * 100
    # Spread over the measured steps, relative to the median: the run's own noise floor.
    for name in ("step_time_ms", "drafter_time_ms", "drafter_forward_time_ms"):
        values = series.get(name) or []
        if len(values) > 1 and statistics.median(values) > 0:
            out[f"{name}__spread"] = (max(values) - min(values)) / statistics.median(values)
    return out


def _geomean(ratios: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(r) for r in ratios)) if ratios else float("nan")


def _delta(value: float, baseline: float) -> str:
    """``value`` against the baseline, in percent. Negative means cheaper than Ulysses."""
    if not baseline or not value:
        return "-"
    return f"{(value / baseline - 1) * 100:+.1f}%"


def _present_modes(runs: dict) -> tuple[str, ...]:
    seen = {mode for modes in runs.values() for mode in modes}
    return tuple(mode for mode in _MODES if mode in seen)


def _label(point: tuple[int, int, int, int]) -> str:
    sp, seq, mbs, anchors = point
    tail = f"·a{anchors}" if anchors else ""
    return f"sp{sp}·{seq}k·mbs{mbs or '?'}{tail}"


def _table(runs: dict, modes: tuple[str, ...]) -> None:
    head = (
        f"{'point':>16} {'tok/GPU':>8} {'mode':>9} | {'step ms':>9} {'Δ':>7} | "
        f"{'draft ms':>9} {'Δ':>7} | {'fwd':>8} {'bwd':>8} {'share':>7} | {'alloc GiB':>9} {'Δ':>7}"
    )
    print("STEP TIME (ms), DRAFTER fwd+bwd (ms), DRAFTER SHARE OF STEP (%), PEAK ALLOCATED (GiB)")
    print(f"Δ is against {_BASELINE} at the same point; negative means cheaper than {_BASELINE}")
    print("all timings are the median over the measured steps, on the rank that set the step's wall clock")
    print()
    print(head)
    print("-" * len(head))
    for key, point in sorted(runs.items()):
        sp, seq = key[0], key[1]
        base = point.get(_BASELINE)
        for mode in modes:
            metrics = point.get(mode)
            if not metrics:
                continue
            ref = base if base and mode != _BASELINE else None
            print(
                f"{_label(key):>16} {f'{seq // sp}k':>8} {mode:>9} | "
                f"{metrics['step_time_ms']:>9.0f} "
                f"{(_delta(metrics['step_time_ms'], ref['step_time_ms']) if ref else ''):>7} | "
                f"{metrics['drafter_time_ms']:>9.1f} "
                f"{(_delta(metrics['drafter_time_ms'], ref['drafter_time_ms']) if ref else ''):>7} | "
                f"{metrics.get('drafter_forward_time_ms', 0.0):>8.1f} "
                f"{metrics.get('drafter_backward_time_ms', 0.0):>8.1f} "
                f"{metrics['drafter_share_pct']:>6.1f}% | "
                f"{metrics['mem_peak_allocated_gb']:>9.1f} "
                f"{(_delta(metrics['mem_peak_allocated_gb'], ref['mem_peak_allocated_gb']) if ref else ''):>7}"
            )
        print()


def _work(runs: dict, modes: tuple[str, ...]) -> None:
    """What each pattern had to do, next to what it cost -- the 'why' behind the timings."""
    keys = ("draft_attn_tiles_m", "draft_attn_tiles_m_imbalance_pct", "draft_kv_elem_rows_m", "draft_comm_mb")
    if not any(k in metrics for point in runs.values() for metrics in point.values() for k in keys):
        return
    head = (
        f"{'point':>16} {'mode':>9} | {'attn tiles M':>13} {'imbalance':>10} | "
        f"{'kv rows M':>10} | {'comm MiB':>9} {'Δ':>8}"
    )
    print()
    print("WHAT EACH PATTERN HAD TO DO, per rank per step")
    print("attn tiles: (128x128) score tiles the kernel visits, times the heads this rank holds --")
    print("  the same attention however it is split, so near-equal columns mean the kernels agree and")
    print("  a step-time difference lives outside them. 'imbalance' is the busiest rank over the mean:")
    print("  only the key-sharding patterns (ring, split_kv) can skew it, and the group waits for the worst")
    print("kv rows: (row x head) units of key/value put through norm and RoPE. Ulysses switches heads")
    print("  before the key norm, so it pays these on the whole sequence rather than on a shard")
    print("comm: analytic bytes leaving a rank inside the draft attention -- usp and ring grow with the")
    print("  context, split_kv does not, which is the pattern's whole argument")
    print()
    print(head)
    print("-" * len(head))
    for key, point in sorted(runs.items()):
        base = point.get(_BASELINE)
        for mode in modes:
            metrics = point.get(mode)
            if not metrics:
                continue
            ref = base if base and mode != _BASELINE else None
            comm = metrics.get("draft_comm_mb", 0.0)
            print(
                f"{_label(key):>16} {mode:>9} | "
                f"{metrics.get('draft_attn_tiles_m', 0.0):>13.1f} "
                f"{metrics.get('draft_attn_tiles_m_imbalance_pct', 0.0):>9.1f}% | "
                f"{metrics.get('draft_kv_elem_rows_m', 0.0):>10.1f} | "
                f"{comm:>9.0f} {(_delta(comm, ref.get('draft_comm_mb')) if ref else ''):>8}"
            )
        print()


def _breakdown(runs: dict, modes: tuple[str, ...]) -> None:
    head = (
        f"{'point':>16} {'mode':>9} | "
        + " ".join(f"{part.replace('_time_ms', ''):>16}" for part in _STEP_PARTS)
        + f" | {'(of which gather)':>18}"
    )
    print()
    print("WHERE THE STEP GOES (ms) -- the six parts are a partition of the step, by construction")
    print("'gather' is the drafter's context all-gather, inside drafter_forward: CFP's price for a")
    print("collective-free draft attention, and ~the final-hidden gather alone in every other mode")
    print()
    print(head)
    print("-" * len(head))
    for key, point in sorted(runs.items()):
        for mode in modes:
            metrics = point.get(mode)
            if not metrics:
                continue
            cells = " ".join(f"{metrics.get(part, 0.0):>16.1f}" for part in _STEP_PARTS)
            print(f"{_label(key):>16} {mode:>9} | {cells} | {metrics.get(_DRAFTER_GATHER, 0.0):>18.1f}")


def _aggregates(runs: dict, modes: tuple[str, ...]) -> None:
    others = [mode for mode in modes if mode != _BASELINE]
    if not others:
        return
    print()
    print(f"GEOMETRIC MEAN of the per-point ratios against {_BASELINE} (negative = cheaper than {_BASELINE})")
    print("read the per-sequence-length rows: the patterns differ in asymptotics, so their ranking")
    print("is expected to move along that axis rather than being one number")
    print()
    head = (
        f"{'subset':>12} {'mode':>9} {'n':>3} | {'Δ step':>9} {'Δ drafter':>10} "
        f"{'Δ draft fwd':>12} {'Δ draft bwd':>12} {'Δ alloc':>9}"
    )
    print(head)
    print("-" * len(head))

    def rows_for(mode: str) -> list[tuple[tuple[int, int, int], dict, dict]]:
        return [
            (key, point[mode], point[_BASELINE])
            for key, point in sorted(runs.items())
            if mode in point and _BASELINE in point
        ]

    groups: dict[str, callable] = {"all points": lambda p: True}
    for sp in sorted({key[0] for key in runs}):
        groups[f"sp{sp}"] = lambda p, sp=sp: p[0][0] == sp
    for seq in sorted({key[1] for key in runs}):
        groups[f"{seq}k"] = lambda p, seq=seq: p[0][1] == seq
    for mbs in sorted({key[2] for key in runs}):
        groups[f"mbs{mbs or '?'}"] = lambda p, mbs=mbs: p[0][2] == mbs
    for anchors in sorted({key[3] for key in runs if key[3]}):
        groups[f"a{anchors}"] = lambda p, anchors=anchors: p[0][3] == anchors

    for label, keep in groups.items():
        for mode in others:
            rows = [p for p in rows_for(mode) if keep(p)]
            if not rows:
                continue

            def cell(key: str, width: int, rows=rows) -> str:
                pairs = [(m[key], b[key]) for _, m, b in rows if m.get(key) and b.get(key)]
                if not pairs:
                    return f"{'-':>{width}}"
                value = (_geomean([m / b for m, b in pairs]) - 1) * 100
                return f"{format(value, '+.1f') + '%':>{width}}"

            print(
                f"{label:>12} {mode:>9} {len(rows):>3} | {cell('step_time_ms', 9)} "
                f"{cell('drafter_time_ms', 10)} {cell('drafter_forward_time_ms', 12)} "
                f"{cell('drafter_backward_time_ms', 12)} {cell('mem_peak_allocated_gb', 9)}"
            )
        print()


def _stability(runs: dict) -> None:
    noisy = []
    for point_key, point in sorted(runs.items()):
        for mode, metrics in sorted(point.items()):
            for key in ("step_time_ms", "drafter_time_ms"):
                spread = metrics.get(f"{key}__spread")
                if spread is not None and spread > _SPREAD_LIMIT:
                    noisy.append((point_key, mode, key, spread, len(metrics["steps"])))
    print()
    print("STABILITY -- spread of the measured steps, relative to the median")
    print()
    if not noisy:
        print(f"every run's measured steps agree within {_SPREAD_LIMIT:.0%}; the medians above are steady state")
        return
    print(f"these runs vary by more than {_SPREAD_LIMIT:.0%} across their measured steps -- treat them as provisional:")
    for point_key, mode, key, spread, n_steps in noisy:
        print(f"   {_label(point_key):>16} {mode:>8}  {key:<22} {spread * 100:5.1f}% over {n_steps} steps")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    results_dir = Path(sys.argv[1])

    runs: dict[tuple[int, int, int], dict[str, dict]] = defaultdict(dict)
    for log in sorted(results_dir.glob("dflash_prof_*.log")):
        name = _NAME_RE.search(log.stem)
        if not name:
            continue
        metrics = parse_log(log)
        if not metrics:
            print(f"# no perf metrics in {log.name} (run failed, or stopped before the measured window)")
            continue
        key = (int(name["sp"]), int(name["seq"]), int(name["mbs"] or 0), int(name["anchors"] or 0))
        runs[key][name["mode"]] = metrics

    if not runs:
        print("no completed runs with perf metrics found")
        return 1

    modes = _present_modes(runs)
    _table(runs, modes)
    _work(runs, modes)
    _breakdown(runs, modes)
    _aggregates(runs, modes)
    _stability(runs)

    missing = {point: sorted(set(modes) - got.keys()) for point, got in runs.items() if len(got) < len(modes)}
    if missing:
        print()
        print("# incomplete points (those arms failed or have not run):")
        for point, absent in sorted(missing.items()):
            print(f"#   {_label(point)} missing {', '.join(absent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
