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
"""Tests for the benchmarking pair: the step-aware perf probe and the synthetic dataset.

Both exist to make throughput / memory A/B runs (e.g. the DFlash drafter under
communication-free vs Ulysses sequence parallelism) trustworthy, so the tests
focus on the properties that would silently corrupt such a comparison:

* the probe must be inert on un-profiled steps -- otherwise it taxes the very
  thing it measures -- and must not emit metrics for them;
* the synthetic dataset must produce exactly the requested shape, since the whole
  point is that the sequence length is a controlled variable rather than a
  property of whichever rows the shuffler drew.
"""

import time

import pytest
import torch
from omegaconf import OmegaConf

from verl.utils import perf_profiler
from verl.utils.dataset.synthetic_sft_dataset import SyntheticSFTDataset


@pytest.fixture(autouse=True)
def _reset_profiler():
    yield
    perf_profiler.configure(None)


# --------------------------------------------------------------------------- #
# perf profiler                                                               #
# --------------------------------------------------------------------------- #


def test_profiler_is_inert_when_unconfigured():
    """With no configured steps nothing is active and ``record`` allocates nothing."""
    perf_profiler.configure(None)
    perf_profiler.begin_step(7)
    assert not perf_profiler.is_active()
    # The same shared no-op object every time -- that is what makes an un-profiled
    # step free at each instrumentation site.
    assert perf_profiler.record("x") is perf_profiler.record("y")
    with perf_profiler.record("x"):
        pass
    assert perf_profiler.collect() == {}


def test_profiler_only_measures_configured_steps():
    perf_profiler.configure([21, 22])

    perf_profiler.begin_step(20)
    assert not perf_profiler.is_active()
    assert perf_profiler.collect() == {}

    perf_profiler.begin_step(21)
    assert perf_profiler.is_active()
    with perf_profiler.record(perf_profiler.STEP_TOTAL):
        pass
    metrics = perf_profiler.collect()
    assert metrics, "a configured step must produce metrics"
    assert not perf_profiler.is_active(), "collect() must close the step"


def _measure_one_step(step=0, sleeps=(("base", 0.02), ("drafter", 0.01), ("backward", 0.03), ("optim", 0.005))):
    """Run one instrumented step whose regions have known, distinguishable durations."""
    durations = dict(sleeps)
    perf_profiler.configure([step])
    perf_profiler.begin_step(step)
    with perf_profiler.record(perf_profiler.STEP_TOTAL, align=True):
        with perf_profiler.record(perf_profiler.MICRO_FORWARD, align=True):
            time.sleep(durations["base"])
            with perf_profiler.record(perf_profiler.DRAFTER_FORWARD, align=True):
                time.sleep(durations["drafter"])
        with perf_profiler.record(perf_profiler.MICRO_BACKWARD, align=True):
            time.sleep(durations["backward"])
        with perf_profiler.record(perf_profiler.STEP_OPTIMIZER, align=True):
            time.sleep(durations["optim"])
    return perf_profiler.collect(prefix="perf")


def test_profiler_reports_the_expected_metric_set():
    metrics = _measure_one_step()
    for key in (
        "perf/step_time_ms",
        "perf/base_forward_time_ms",
        "perf/drafter_forward_time_ms",
        "perf/base_backward_time_ms",
        "perf/drafter_backward_time_ms",
        "perf/optimizer_time_ms",
        "perf/unattributed_time_ms",
        "perf/drafter_time_ms",
        "perf/drafter_share_pct",
        "perf/num_micro_batches",
        "perf/step_imbalance_pct",
        "perf/mem_peak_allocated_gb",
        "perf/mem_peak_reserved_gb",
    ):
        assert key in metrics, f"missing {key}"
        assert isinstance(metrics[key], float)
    assert metrics["perf/num_micro_batches"] == 1.0


def test_profiler_breakdown_adds_up_to_the_step():
    """The reported parts must be a partition of the step, or a comparison built on
    them is comparing quantities that do not belong to the same whole."""
    metrics = _measure_one_step()
    parts = (
        metrics["perf/base_forward_time_ms"]
        + metrics["perf/drafter_forward_time_ms"]
        + metrics["perf/base_backward_time_ms"]
        + metrics["perf/drafter_backward_time_ms"]
        + metrics["perf/optimizer_time_ms"]
        + metrics["perf/unattributed_time_ms"]
    )
    assert parts == pytest.approx(metrics["perf/step_time_ms"], rel=0.05)
    # The nested drafter region is taken out of the forward it sits inside, rather
    # than double-counted: 20 ms of base + 10 ms of drafter, not 30 + 10.
    assert metrics["perf/drafter_forward_time_ms"] == pytest.approx(10, abs=8)
    assert metrics["perf/base_forward_time_ms"] == pytest.approx(20, abs=8)
    assert metrics["perf/drafter_share_pct"] == pytest.approx(
        metrics["perf/drafter_time_ms"] / metrics["perf/step_time_ms"] * 100
    )


def test_work_counters_are_reported_next_to_the_timers():
    """A work counter must survive the same reduce as the timers, and cost no sync.

    ``record_work`` is called from inside the timed drafter region, so it takes the value
    as a device tensor and reads it only at ``collect`` -- passing a tensor here is what
    pins that, since converting it at the call site would have to synchronize.
    """
    perf_profiler.configure([7])
    perf_profiler.begin_step(7)
    with perf_profiler.record(perf_profiler.STEP_TOTAL):
        perf_profiler.record_work("draft_attn_tiles_m", torch.tensor(12.0), imbalance=True)
        perf_profiler.record_work("draft_comm_mb", 480.0)
    metrics = perf_profiler.collect()

    assert metrics["perf/draft_attn_tiles_m"] == 12.0
    assert metrics["perf/draft_comm_mb"] == 480.0
    # Single rank: it *is* the mean, so it cannot be above it.
    assert metrics["perf/draft_attn_tiles_m_imbalance_pct"] == 0.0
    # Only the counter that asked for it gets an imbalance figure -- an analytic volume is
    # the same on every rank by construction and a 0% there would invite the wrong reading.
    assert "perf/draft_comm_mb_imbalance_pct" not in metrics


def test_work_counters_are_inert_off_step():
    perf_profiler.configure([7])
    perf_profiler.begin_step(8)
    perf_profiler.record_work("draft_attn_tiles_m", 1.0, imbalance=True)
    assert perf_profiler.collect() == {}


def test_profiler_accumulates_repeated_regions():
    """Micro-batches enter the same region several times per step; the times add up."""
    perf_profiler.configure([3])
    perf_profiler.begin_step(3)
    for _ in range(4):
        with perf_profiler.record(perf_profiler.MICRO_FORWARD):
            time.sleep(0.005)
    metrics = perf_profiler.collect()
    assert metrics["perf/num_micro_batches"] == 4.0
    assert metrics["perf/base_forward_time_ms"] == pytest.approx(20, abs=15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the backward span is timed with CUDA events")
def test_profiler_times_a_backward_subgraph():
    """The drafter's backward is a subgraph of one ``loss.backward()`` call, so it is
    timed by marking the loss and watching the submodule's parameters, not by a
    context manager. This is the mechanism the drafter fwd/bwd split rests on."""
    drafter = torch.nn.Linear(256, 256, device="cuda")
    base = torch.nn.Linear(256, 256, device="cuda")
    perf_profiler.watch_backward_end(drafter.parameters(), perf_profiler.DRAFTER_BACKWARD)

    perf_profiler.configure([1])
    perf_profiler.begin_step(1)
    x = torch.randn(1024, 256, device="cuda")
    with perf_profiler.record(perf_profiler.STEP_TOTAL):
        with perf_profiler.record(perf_profiler.MICRO_FORWARD):
            loss = base(x).square().mean()
            drafter_loss = drafter(x.detach()).square().mean()
            drafter_loss = perf_profiler.mark_backward_start(drafter_loss, perf_profiler.DRAFTER_BACKWARD)
        with perf_profiler.record(perf_profiler.MICRO_BACKWARD):
            (loss + drafter_loss).backward()
    metrics = perf_profiler.collect()

    assert metrics["perf/drafter_backward_time_ms"] > 0, "the span never closed"
    assert metrics["perf/drafter_backward_time_ms"] <= metrics["perf/backward_time_ms"] + 1.0
    assert metrics["perf/drafter_time_ms"] == pytest.approx(
        metrics["perf/drafter_forward_time_ms"] + metrics["perf/drafter_backward_time_ms"]
    )


# --------------------------------------------------------------------------- #
# synthetic dataset                                                           #
# --------------------------------------------------------------------------- #


def _config(**overrides):
    base = dict(pad_mode="no_padding", max_length=1 << 20, micro_batch_size_per_gpu=4, synthetic_num_samples=16)
    base.update(overrides)
    return OmegaConf.create(base)


def test_synthetic_dataset_honors_explicit_lengths():
    ds = SyntheticSFTDataset(config=_config(synthetic_prompt_len=64, synthetic_response_len=192))
    assert len(ds) == 16

    row = ds[0]
    assert set(row) == {"input_ids", "position_ids", "loss_mask"}
    assert row["input_ids"].shape == (256,)
    assert row["input_ids"].dtype == torch.long
    torch.testing.assert_close(row["position_ids"], torch.arange(256))
    # Only the response half is supervised, exactly as a real SFT row would be.
    assert row["loss_mask"][:64].sum() == 0
    assert row["loss_mask"][64:].sum() == 192


def test_synthetic_dataset_splits_total_over_the_micro_batch():
    """``synthetic_total_seq_len`` names tokens per micro-batch, so a rank sees exactly
    that many regardless of how many samples the micro-batch holds."""
    micro_bsz = 4
    total = 4096
    ds = SyntheticSFTDataset(config=_config(synthetic_total_seq_len=total, micro_batch_size_per_gpu=micro_bsz))
    seq_len = ds[0]["input_ids"].numel()
    assert seq_len * micro_bsz == total
    assert ds.prompt_len + ds.response_len == seq_len
    assert ds.prompt_len == int(seq_len * 0.25)


def test_synthetic_dataset_rows_are_shaped_alike_but_not_identical():
    ds = SyntheticSFTDataset(config=_config(synthetic_prompt_len=8, synthetic_response_len=24))
    a, b = ds[0], ds[1]
    assert a["input_ids"].shape == b["input_ids"].shape
    assert not torch.equal(a["input_ids"], b["input_ids"])
    # Rows are independent objects: a collator must never see two samples aliasing
    # the same storage.
    assert a["position_ids"].data_ptr() != b["position_ids"].data_ptr()
    # Ids stay inside the embedding table.
    assert int(a["input_ids"].max()) < ds.vocab_size


def test_synthetic_dataset_rejects_shapes_it_cannot_deliver():
    with pytest.raises(ValueError, match="divisible"):
        SyntheticSFTDataset(config=_config(synthetic_total_seq_len=1000, micro_batch_size_per_gpu=3))
    with pytest.raises(ValueError, match="max_length"):
        SyntheticSFTDataset(config=_config(synthetic_prompt_len=64, synthetic_response_len=192, max_length=128))
    with pytest.raises(NotImplementedError):
        SyntheticSFTDataset(config=_config(pad_mode="right_padding"))
