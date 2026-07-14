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

"""Gradient-spike detection for optimizer-step skipping.

A single pathological batch can emit a gradient with a norm 10-100x the
running level; even clipped to ``clip_grad``, the resulting (misdirected)
update can collapse a from-scratch model and cost hundreds of steps of
recovery (observed twice in DFlash drafter SFT: grad_norm 56 at a ~6.5
median, and 17.7 at a ~0.2 median -- both followed by ~700-step recoveries).
Skipping the optimizer step for that one batch costs a single step instead.
"""

import math
import statistics
from collections import deque

__all__ = ["GradSpikeSkipper"]


class GradSpikeSkipper:
    """Skip optimizer steps whose grad norm spikes above the running median.

    ``should_skip(grad_norm)`` returns True when ``grad_norm`` exceeds
    ``factor x median(recent applied norms)``. Details that matter:

    * Only norms of *applied* steps enter the window, so a spike (or a short
      burst of spikes) cannot drag the median up and mask itself.
    * No skipping until ``min_history`` applied steps have been observed --
      early training legitimately has large, rapidly-decaying norms.
    * Non-finite norms always skip (never recorded, never escape-capped):
      applying a NaN/Inf gradient is never correct.
    * **Escape hatch**: after ``max_consecutive_skips`` finite skips in a row,
      the norm level is treated as a genuine regime shift rather than a
      transient: the window is cleared, the current step is APPLIED, and
      skipping re-arms only after ``min_history`` fresh applied steps.
      Without this, a damaged model whose gradients are legitimately elevated
      deadlocks against the frozen median and never updates again (observed:
      a collapsed DFlash drafter sat at norm ~160 vs a frozen median of 3.2
      for 650 steps, skipping every update and unable to recover).
    * The decision is deterministic in the input sequence. Under FSDP the
      clipped global grad norm is identical on every rank (it is all-reduced),
      so every rank makes the same skip decision with no extra communication.
    * State is in-memory only: after a checkpoint resume the window refills
      and skipping re-arms after ``min_history`` fresh steps.
    """

    def __init__(self, factor: float, window: int = 128, min_history: int = 16, max_consecutive_skips: int = 8):
        if not factor > 1.0:
            raise ValueError(f"grad-spike factor must be > 1, got {factor}")
        if not 1 <= min_history <= window:
            raise ValueError(f"need 1 <= min_history ({min_history}) <= window ({window})")
        if not max_consecutive_skips >= 1:
            raise ValueError(f"max_consecutive_skips must be >= 1, got {max_consecutive_skips}")
        self.factor = float(factor)
        self.min_history = int(min_history)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self._norms: deque[float] = deque(maxlen=int(window))
        self._consecutive_skips = 0
        # Set by every should_skip call; for logging.
        self.last_median: float = float("nan")
        self.last_ratio: float = float("nan")
        # True when the last call applied a spike step via the escape hatch.
        self.last_escape: bool = False

    def should_skip(self, grad_norm: float) -> bool:
        grad_norm = float(grad_norm)
        self.last_escape = False
        if not math.isfinite(grad_norm):
            # Never applied, never counts toward the escape: a NaN/Inf update
            # is unconditionally wrong, even during a regime shift.
            return True
        if len(self._norms) < self.min_history:
            self._norms.append(grad_norm)
            self._consecutive_skips = 0
            self.last_median = float("nan")
            self.last_ratio = float("nan")
            return False
        median = statistics.median(self._norms)
        self.last_median = median
        self.last_ratio = grad_norm / median if median > 0 else float("inf")
        if median > 0 and grad_norm > self.factor * median:
            self._consecutive_skips += 1
            if self._consecutive_skips > self.max_consecutive_skips:
                # Regime shift: believe reality. Re-learn the baseline from the
                # current level and apply (clipped) updates so recovery can start.
                self._norms.clear()
                self._norms.append(grad_norm)
                self._consecutive_skips = 0
                self.last_escape = True
                return False
            return True
        self._consecutive_skips = 0
        self._norms.append(grad_norm)
        return False
