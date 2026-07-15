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
"""Unit tests for the grad-spike optimizer-step skipper (verl/utils/grad_spike.py)."""

import math

import pytest

from verl.utils.grad_spike import GradSpikeSkipper


def test_no_skip_during_min_history():
    """Early training has legitimately huge norms -- never skip before min_history."""
    s = GradSpikeSkipper(factor=5.0, window=32, min_history=8)
    # Wildly varying warmup norms, including huge ones.
    for norm in [180.0, 51.0, 25.0, 14.0, 9.0, 8.0, 7.0, 6.0]:
        assert not s.should_skip(norm)


def test_spike_skipped_and_not_recorded():
    s = GradSpikeSkipper(factor=5.0, window=32, min_history=4)
    for _ in range(8):
        assert not s.should_skip(1.0)
    # 10x the median -> skip; and the spike must not drag the median up.
    assert s.should_skip(10.0)
    assert s.last_median == pytest.approx(1.0)
    assert s.last_ratio == pytest.approx(10.0)
    # Repeated identical spikes keep being skipped (median unchanged).
    assert s.should_skip(10.0)
    assert s.last_median == pytest.approx(1.0)
    # Normal norms keep applying.
    assert not s.should_skip(1.2)


def test_median_adapts_to_gradual_shift():
    """A genuine slow rise in norms must not trigger skips (window slides)."""
    s = GradSpikeSkipper(factor=5.0, window=16, min_history=4)
    norm = 1.0
    for _ in range(60):
        assert not s.should_skip(norm)
        norm *= 1.1  # +10% per step stays far below 5x the sliding median
    assert norm > 100  # rose well past the initial level without a skip


def test_nonfinite_always_skips():
    s = GradSpikeSkipper(factor=5.0, window=8, min_history=2)
    assert s.should_skip(float("nan"))
    assert s.should_skip(float("inf"))
    # Non-finite values must not enter the history.
    assert not s.should_skip(1.0)
    assert not s.should_skip(1.0)


def test_validation():
    with pytest.raises(ValueError):
        GradSpikeSkipper(factor=1.0)
    with pytest.raises(ValueError):
        GradSpikeSkipper(factor=5.0, window=4, min_history=8)
    with pytest.raises(ValueError):
        GradSpikeSkipper(factor=5.0, max_consecutive_skips=0)


def test_regime_shift_escapes_deadlock():
    """The observed failure: a damaged model's grads sit at ~160 vs a frozen
    median of ~3.2. Without the escape, every step is skipped forever (650
    update-less steps observed). With it: skip max_consecutive times, then
    apply, re-learn the new baseline, and resume normal operation."""
    s = GradSpikeSkipper(factor=5.0, window=128, min_history=4, max_consecutive_skips=8)
    for _ in range(8):
        assert not s.should_skip(3.2)

    # Regime shift: grads jump to ~160 and stay there.
    skipped = 0
    applied_at = None
    for i in range(20):
        if s.should_skip(160.0 + i * 0.1):
            skipped += 1
            assert not s.last_escape
        else:
            applied_at = i
            assert s.last_escape, "first post-cap application must be flagged as escape"
            break
    assert skipped == 8, f"expected exactly max_consecutive skips, got {skipped}"
    assert applied_at == 8

    # After the escape the window re-learns: further ~160 norms apply normally
    # (min_history refill, then median ~160 -> ratio ~1).
    for i in range(10):
        assert not s.should_skip(160.0 + i * 0.1)
        assert not s.last_escape

    # ...and a fresh genuine spike vs the NEW baseline is caught again.
    assert s.should_skip(1600.0)


def test_isolated_spikes_still_skipped_under_cap():
    """Short bursts (< max_consecutive) behave exactly as before."""
    s = GradSpikeSkipper(factor=5.0, window=32, min_history=4, max_consecutive_skips=8)
    for _ in range(8):
        assert not s.should_skip(1.0)
    for _ in range(3):
        assert s.should_skip(50.0)  # 3-step burst, all skipped
    assert not s.should_skip(1.1)  # normal step resets the consecutive counter
    for _ in range(3):
        assert s.should_skip(50.0)  # a later burst is still fully skipped
    assert not s.should_skip(0.9)


def test_nonfinite_does_not_escape():
    """NaN/Inf must never be applied, no matter how many arrive in a row."""
    s = GradSpikeSkipper(factor=5.0, window=16, min_history=2, max_consecutive_skips=3)
    assert not s.should_skip(1.0)
    assert not s.should_skip(1.0)
    for _ in range(10):
        assert s.should_skip(float("nan"))
        assert not s.last_escape


def test_observed_dflash_spikes():
    """Replay the two real DFlash drafter collapses.

    Warmup regime (fa4_scratch step ~400): norms ~5-9 with median ~6.5, spike
    56.6 -- an 8.7x ratio, caught at factor 5 but MISSED at factor 10 (why the
    recommended factor for this regime is ~5).
    Steady regime (triton run step ~3680): baseline ~0.2, spike 17.7 (88x) --
    caught at any sane factor.
    """
    warmup_norms = [6.5, 6.9, 5.2, 7.7, 6.3, 7.9, 6.5, 5.1, 8.5, 6.4, 7.5, 4.9, 5.4, 6.9, 6.5, 7.0]

    s5 = GradSpikeSkipper(factor=5.0, window=128, min_history=16)
    s10 = GradSpikeSkipper(factor=10.0, window=128, min_history=16)
    for n in warmup_norms:
        assert not s5.should_skip(n)
        assert not s10.should_skip(n)
    assert s5.should_skip(56.6), "factor 5 must catch the observed step-400 spike"
    assert not s10.should_skip(56.6), "factor 10 misses the 8.7x step-400 spike"

    steady = GradSpikeSkipper(factor=5.0, window=128, min_history=16)
    for n in [0.2, 0.25, 0.18, 0.22, 0.2, 0.21, 0.19, 0.24, 0.2, 0.22, 0.18, 0.2, 0.23, 0.2, 0.21, 0.2]:
        assert not steady.should_skip(n)
    assert steady.should_skip(17.7), "the triton step-3680 spike (88x) must be caught"
    assert math.isfinite(steady.last_ratio) and steady.last_ratio > 80
