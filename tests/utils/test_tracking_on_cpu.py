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

import sys
import threading
import types
from unittest.mock import MagicMock, patch

from verl.utils.tracking import AsyncGenerationsLogger, ValidationGenerationsLogger


def test_validation_generations_logger_logs_trackio_traces():
    mock_trackio = MagicMock()
    mock_trackio.context_vars = types.SimpleNamespace(current_run=MagicMock())
    mock_trackio.context_vars.current_run.get.return_value = None
    mock_trackio.Trace.side_effect = lambda messages, metadata=None: {
        "_type": "trackio.trace",
        "messages": messages,
        "metadata": metadata or {},
    }

    with patch.dict(sys.modules, {"trackio": mock_trackio}):
        ValidationGenerationsLogger().log(
            ["trackio"],
            samples=[["question", "answer", 0.5]],
            step=7,
        )

    mock_trackio.Trace.assert_called_once()
    trace_kwargs = mock_trackio.Trace.call_args.kwargs
    assert trace_kwargs["messages"] == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    # The trackio trace ``source`` now mirrors the generalized ``log_key`` (defaults to
    # the validation stream key) so different generation streams are distinguishable.
    assert trace_kwargs["metadata"]["source"] == "val/generations"
    assert trace_kwargs["metadata"]["score"] == 0.5
    mock_trackio.log.assert_called_once()
    assert mock_trackio.log.call_args.kwargs["step"] == 7
    assert "val/generations" in mock_trackio.log.call_args.args[0]


def test_validation_generations_logger_extra_columns_trackio():
    """Extra per-sample columns (e.g. special-token text) must surface via the backends."""
    mock_trackio = MagicMock()
    mock_trackio.context_vars = types.SimpleNamespace(current_run=MagicMock())
    mock_trackio.context_vars.current_run.get.return_value = None
    mock_trackio.Trace.side_effect = lambda messages, metadata=None: {
        "messages": messages,
        "metadata": metadata or {},
    }

    column_names = ("input", "output", "score", "input_with_special_tokens", "output_with_special_tokens")
    with patch.dict(sys.modules, {"trackio": mock_trackio}):
        ValidationGenerationsLogger().log(
            ["trackio"],
            samples=[["q", "a", 0.5, "<bos>q<eos>", "<bos>a<eos>"]],
            step=3,
            log_key="train/rollout_generations",
            column_names=column_names,
        )

    meta = mock_trackio.Trace.call_args.kwargs["metadata"]
    assert meta["input_with_special_tokens"] == "<bos>q<eos>"
    assert meta["output_with_special_tokens"] == "<bos>a<eos>"
    assert meta["score"] == 0.5


def test_async_generations_logger_flushes_on_finish():
    """All queued samples must be logged (in order) before finish() returns, using the
    configured log_key and with wandb_use_step disabled for async safety."""
    logged = []
    logged_all = threading.Event()

    logger = AsyncGenerationsLogger(loggers=["wandb"], log_key="train/rollout_generations")

    def fake_log(loggers, samples, step, log_key="val/generations", wandb_use_step=True, column_names=None):
        logged.append((step, log_key, wandb_use_step, len(samples)))
        if len(logged) == 4:
            logged_all.set()

    logger._generations_logger.log = fake_log

    for step in range(4):
        logger.log([("in", "out", float(step))], step)

    logger.finish()

    assert [entry[0] for entry in logged] == [0, 1, 2, 3]
    assert all(entry[1] == "train/rollout_generations" for entry in logged)
    # Async logging must not pass an explicit wandb step (may lag the main loop).
    assert all(entry[2] is False for entry in logged)

    # finish() is idempotent and drops any post-finish logging without raising.
    logger.finish()
    logger.log([("late", "sample", 1.0)], 99)
    assert len(logged) == 4


def test_async_generations_logger_swallows_backend_errors():
    """A failing backend upload must not crash the worker or block finish()."""
    logger = AsyncGenerationsLogger(loggers=["wandb"], log_key="train/rollout_generations")

    def boom(*args, **kwargs):
        raise RuntimeError("backend down")

    logger._generations_logger.log = boom
    logger.log([("in", "out", 0.0)], 0)
    # Should return cleanly despite the worker hitting an exception.
    logger.finish()
    assert not logger._worker.is_alive()
