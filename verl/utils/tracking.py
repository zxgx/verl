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
"""
A unified tracking interface that supports logging data to different backend
"""

import atexit
import dataclasses
import json
import logging
import os
import queue
import threading
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

import orjson

logger = logging.getLogger(__name__)

MLFLOW_MAX_ATTEMPTS = 3
MLFLOW_SLEEP_SECONDS = 5


class Tracking:
    """A unified tracking interface for logging experiment data to multiple backends.

    This class provides a centralized way to log experiment metrics, parameters, and artifacts
    to various tracking backends including WandB, MLflow, SwanLab, TensorBoard, and console.

    Attributes:
        supported_backend: List of supported tracking backends.
        logger: Dictionary of initialized logger instances for each backend.
    """

    supported_backend = [
        "wandb",
        "mlflow",
        "swanlab",
        "vemlp_wandb",
        "tensorboard",
        "console",
        "clearml",
        "trackio",
        "file",
    ]

    def __init__(self, project_name, experiment_name, default_backend: str | list[str] = "console", config=None):
        if isinstance(default_backend, str):
            default_backend = [default_backend]
        for backend in default_backend:
            if backend == "tracking":
                import warnings

                warnings.warn("`tracking` logger is deprecated. use `wandb` instead.", DeprecationWarning, stacklevel=2)
            else:
                assert backend in self.supported_backend, f"{backend} is not supported"

        self.logger = {}

        if "tracking" in default_backend or "wandb" in default_backend:
            import os

            import wandb

            settings = None
            if config and config["trainer"].get("wandb_proxy", None):
                settings = wandb.Settings(https_proxy=config["trainer"]["wandb_proxy"])
            entity = os.environ.get("WANDB_ENTITY", None)
            wandb.init(project=project_name, name=experiment_name, entity=entity, config=config, settings=settings)
            self.logger["wandb"] = wandb

        if "trackio" in default_backend:
            import trackio
            from trackio import context_vars

            if context_vars.current_run.get() is None:
                trackio.init(project=project_name, name=experiment_name, config=config)
            self.logger["trackio"] = _TrackioLoggingAdapter(trackio)

        if "mlflow" in default_backend:
            import os
            import time

            import mlflow

            for _mlflow_attempt in range(1, MLFLOW_MAX_ATTEMPTS + 1):
                try:
                    MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlruns.db")
                    logger.info("Using MLFlow tracking URI: %s", MLFLOW_TRACKING_URI)
                    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

                    # Some cloud providers like Azure ML or Databricks automatically set MLFLOW_RUN_ID
                    # If set, attach to the existing run instead of creating a new one
                    run_id = os.environ.get("MLFLOW_RUN_ID")
                    if run_id:
                        mlflow.start_run(run_id=run_id)
                    else:
                        # Project_name is actually experiment_name in MLFlow
                        # If experiment does not exist, will create a new experiment
                        experiment = mlflow.set_experiment(project_name)
                        mlflow.start_run(experiment_id=experiment.experiment_id, run_name=experiment_name)

                    mlflow.log_params(_compute_mlflow_params_from_objects(config))
                    self.logger["mlflow"] = _MlflowLoggingAdapter()
                    break  # Success
                except Exception as e:
                    logger.warning(
                        "MLflow initialization attempt %d/%d failed: %s", _mlflow_attempt, MLFLOW_MAX_ATTEMPTS, e
                    )
                    if _mlflow_attempt < MLFLOW_MAX_ATTEMPTS:
                        time.sleep(MLFLOW_SLEEP_SECONDS)
                    else:
                        logger.warning("All MLflow initialization attempts failed. Proceeding without MLflow tracking.")

        if "swanlab" in default_backend:
            import os

            import swanlab

            SWANLAB_API_KEY = os.environ.get("SWANLAB_API_KEY", None)
            SWANLAB_LOG_DIR = os.environ.get("SWANLAB_LOG_DIR", "swanlog")
            SWANLAB_MODE = os.environ.get("SWANLAB_MODE", "cloud")
            if SWANLAB_API_KEY:
                swanlab.login(SWANLAB_API_KEY)  # NOTE: previous login information will be overwritten

            if config is None:
                config = {}  # make sure config is not None, otherwise **config will raise error
            swanlab.init(
                project=project_name,
                experiment_name=experiment_name,
                config={"FRAMEWORK": "verl", **config},
                logdir=SWANLAB_LOG_DIR,
                mode=SWANLAB_MODE,
            )
            self.logger["swanlab"] = swanlab

        if "vemlp_wandb" in default_backend:
            import os

            import volcengine_ml_platform
            from volcengine_ml_platform import wandb as vemlp_wandb

            volcengine_ml_platform.init(
                ak=os.environ["VOLC_ACCESS_KEY_ID"],
                sk=os.environ["VOLC_SECRET_ACCESS_KEY"],
                region=os.environ["MLP_TRACKING_REGION"],
            )

            vemlp_wandb.init(
                project=project_name,
                name=experiment_name,
                config=config,
                sync_tensorboard=True,
            )
            self.logger["vemlp_wandb"] = vemlp_wandb

        if "tensorboard" in default_backend:
            self.logger["tensorboard"] = _TensorboardAdapter(project_name, experiment_name)

        if "console" in default_backend:
            from verl.utils.logger import LocalLogger

            self.console_logger = LocalLogger(print_to_console=True)
            self.logger["console"] = self.console_logger

        if "clearml" in default_backend:
            self.logger["clearml"] = ClearMLLogger(project_name, experiment_name, config)

        if "file" in default_backend:
            self.logger["file"] = FileLogger(project_name, experiment_name)

    def log(self, data, step, backend=None):
        for default_backend, logger_instance in self.logger.items():
            if backend is None or default_backend in backend:
                logger_instance.log(data=data, step=step)

    def finish(self):
        """Gracefully flush and close all active logger backends.

        wandb (and vemlp_wandb) stage step-keyed ``log`` calls and only commit the
        pending step on the next step advance or an explicit finish; calling this at
        the end of training commits the final step and marks each run as finished.

        Idempotent and failure-isolated: each backend is finalized at most once, and
        an error while finishing one backend never prevents the others from closing.
        Backends without a ``finish`` method (e.g. mlflow, console) are skipped.
        """
        if getattr(self, "_finished", False):
            return
        self._finished = True

        # Backends whose finish() expects an explicit exit_code; the rest that expose
        # a finish() are closed with a plain call.
        exit_code_backends = ("wandb", "vemlp_wandb")
        for backend, instance in self.logger.items():
            finish_fn = getattr(instance, "finish", None)
            if finish_fn is None:
                continue
            try:
                if backend in exit_code_backends:
                    finish_fn(exit_code=0)
                else:
                    finish_fn()
            except Exception as e:
                logger.warning("Tracking.finish: failed to finish %r logger: %s", backend, e)

    def __del__(self):
        self.finish()


class ClearMLLogger:
    def __init__(self, project_name: str, experiment_name: str, config):
        self.project_name = project_name
        self.experiment_name = experiment_name

        import clearml

        self._task: clearml.Task = clearml.Task.init(
            task_name=experiment_name,
            project_name=project_name,
            continue_last_task=True,
            output_uri=False,
        )

        self._task.connect_configuration(config, name="Hyperparameters")

    def _get_logger(self):
        return self._task.get_logger()

    def log(self, data, step):
        import numpy as np
        import pandas as pd

        # logs = self._rewrite_logs(data)
        logger = self._get_logger()
        for k, v in data.items():
            title, series = k.split("/", 1)

            if isinstance(v, int | float | np.floating | np.integer):
                logger.report_scalar(
                    title=title,
                    series=series,
                    value=v,
                    iteration=step,
                )
            elif isinstance(v, pd.DataFrame):
                logger.report_table(
                    title=title,
                    series=series,
                    table_plot=v,
                    iteration=step,
                )
            else:
                logger.warning(
                    f'Trainer is attempting to log a value of "{v}" of type {type(v)} for key "{k}". This '
                    f"invocation of ClearML logger's function is incorrect so this attribute was dropped. "
                )

    def finish(self):
        self._task.close()


class _TrackioLoggingAdapter:
    def __init__(self, trackio):
        self.trackio = trackio

    def log(self, data, step):
        self.trackio.log(data, step=step)

    def finish(self):
        from trackio import context_vars

        if context_vars.current_run.get() is not None:
            self.trackio.finish()


class FileLogger:
    def __init__(self, project_name: str, experiment_name: str):
        self.project_name = project_name
        self.experiment_name = experiment_name

        self.filepath = os.getenv("VERL_FILE_LOGGER_PATH", None)
        if self.filepath is None:
            root_path = os.path.expanduser(os.getenv("VERL_FILE_LOGGER_ROOT", "."))
            directory = os.path.join(root_path, self.project_name)
            os.makedirs(directory, exist_ok=True)
            self.filepath = os.path.join(directory, f"{self.experiment_name}.jsonl")
        print(f"Creating file logger at {os.path.abspath(self.filepath)}")
        self.fp = open(self.filepath, "wb", buffering=0)

    def log(self, data, step):
        data = {"step": step, "data": data}
        self.fp.write(orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n")

    def finish(self):
        self.fp.close()


class _TensorboardAdapter:
    def __init__(self, project_name, experiment_name):
        import os

        from torch.utils.tensorboard import SummaryWriter

        tensorboard_dir = os.environ.get("TENSORBOARD_DIR", f"tensorboard_log/{project_name}/{experiment_name}")
        os.makedirs(tensorboard_dir, exist_ok=True)
        print(f"Saving tensorboard log to {tensorboard_dir}.")
        self.writer = SummaryWriter(tensorboard_dir)

    def log(self, data, step):
        for key in data:
            self.writer.add_scalar(key, data[key], step)

    def finish(self):
        self.writer.close()


class _MlflowLoggingAdapter:
    def __init__(self):
        import logging
        import re

        self.logger = logging.getLogger(__name__)
        # Suppress noisy "Found credentials from IAM Role" on every MLflow request
        logging.getLogger("botocore.credentials").setLevel(logging.WARNING)
        # MLflow metric key validation logic:
        # https://github.com/mlflow/mlflow/blob/master/mlflow/utils/validation.py#L157C12-L157C44
        # Only characters allowed: slashes, alphanumerics, underscores, periods, dashes, colons,
        # and spaces.
        self._invalid_chars_pattern = re.compile(
            r"[^/\w.\- :]"
        )  # Allowed: slashes, alphanumerics, underscores, periods, dashes, colons, and spaces.
        self._consecutive_slashes_pattern = re.compile(r"/+")
        self._sanitized_key_cache = {}

    def _sanitize_key(self, key):
        if key in self._sanitized_key_cache:
            return self._sanitized_key_cache[key] or key
        # First replace @ with _at_ for backward compatibility
        sanitized = key.replace("@", "_at_")
        # Replace consecutive slashes with a single slash (MLflow treats them as file paths)
        sanitized = self._consecutive_slashes_pattern.sub("/", sanitized)
        # Then replace any other invalid characters with _
        sanitized = self._invalid_chars_pattern.sub("_", sanitized)
        if sanitized == key:
            self._sanitized_key_cache[key] = None
        else:
            self.logger.warning("[MLflow] Metric key '%s' sanitized to '%s' due to invalid characters.", key, sanitized)
            self._sanitized_key_cache[key] = sanitized
        return sanitized

    def log(self, data, step):
        import mlflow

        results = {self._sanitize_key(k): v for k, v in data.items()}
        for _attempt in range(MLFLOW_MAX_ATTEMPTS):
            try:
                mlflow.log_metrics(metrics=results, step=step)
                return
            except Exception as error:
                # No sleep between retries — this runs per training step, so we avoid blocking.
                msg = "mlflow.log_metrics failed (attempt %d/%d): %s"
                args = (_attempt + 1, MLFLOW_MAX_ATTEMPTS, error)
                if _attempt < MLFLOW_MAX_ATTEMPTS - 1:
                    self.logger.info(msg, *args)
                else:
                    self.logger.warning(msg, *args)


def _compute_mlflow_params_from_objects(params) -> dict[str, Any]:
    if params is None:
        return {}

    return _flatten_dict(_transform_params_to_json_serializable(params, convert_list_to_dict=True), sep="/")


def _transform_params_to_json_serializable(x, convert_list_to_dict: bool):
    _transform = partial(_transform_params_to_json_serializable, convert_list_to_dict=convert_list_to_dict)

    if dataclasses.is_dataclass(x):
        return _transform(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {k: _transform(v) for k, v in x.items()}
    if isinstance(x, list):
        if convert_list_to_dict:
            return {"list_len": len(x)} | {f"{i}": _transform(v) for i, v in enumerate(x)}
        else:
            return [_transform(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, Enum):
        return x.value

    return x


def _flatten_dict(raw: dict[str, Any], *, sep: str) -> dict[str, Any]:
    import pandas as pd

    ans = pd.json_normalize(raw, sep=sep).to_dict(orient="records")[0]
    assert isinstance(ans, dict)
    return ans


@dataclasses.dataclass
class ValidationGenerationsLogger:
    project_name: str = None
    experiment_name: str = None

    #: Per-sample field names for the default (input, output, score) triple. Callers can pass a
    #: longer ``column_names`` (e.g. adding a special-token text view) as long as each entry in
    #: ``samples`` has the matching arity.
    DEFAULT_COLUMN_NAMES = ("input", "output", "score")

    def log(self, loggers, samples, step, log_key="val/generations", wandb_use_step=True, column_names=None):
        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES
        column_names = tuple(column_names)
        if "wandb" in loggers:
            self.log_generations_to_wandb(
                samples, step, log_key=log_key, wandb_use_step=wandb_use_step, column_names=column_names
            )
        if "swanlab" in loggers:
            self.log_generations_to_swanlab(samples, step, log_key=log_key, column_names=column_names)
        if "mlflow" in loggers:
            self.log_generations_to_mlflow(samples, step, log_key=log_key, column_names=column_names)
        if "trackio" in loggers:
            self.log_generations_to_trackio(samples, step, log_key=log_key, column_names=column_names)

        if "clearml" in loggers:
            self.log_generations_to_clearml(samples, step, log_key=log_key, column_names=column_names)
        if "tensorboard" in loggers:
            self.log_generations_to_tensorboard(samples, step, log_key=log_key, column_names=column_names)

        if "vemlp_wandb" in loggers:
            self.log_generations_to_vemlp_wandb(
                samples, step, log_key=log_key, wandb_use_step=wandb_use_step, column_names=column_names
            )

    def log_generations_to_vemlp_wandb(
        self, samples, step, log_key="val/generations", wandb_use_step=True, column_names=None
    ):
        from volcengine_ml_platform import wandb as vemlp_wandb

        self._log_generations_to_wandb(
            samples, step, vemlp_wandb, log_key=log_key, wandb_use_step=wandb_use_step, column_names=column_names
        )

    def log_generations_to_wandb(self, samples, step, log_key="val/generations", wandb_use_step=True, column_names=None):
        import wandb

        self._log_generations_to_wandb(
            samples, step, wandb, log_key=log_key, wandb_use_step=wandb_use_step, column_names=column_names
        )

    def _log_generations_to_wandb(
        self, samples, step, wandb, log_key="val/generations", wandb_use_step=True, column_names=None
    ):
        """Log samples to wandb as a single growing table.

        A single table per ``log_key`` accumulates one wide row per step: the row holds all N
        generations for that step flattened side-by-side (``input_i``/``output_i``/... columns).
        Because a logged ``wandb.Table`` cannot be mutated, the table is re-created each step from
        the previously logged rows plus the new row and re-logged under the same key
        (workaround for https://github.com/wandb/wandb/issues/2981). Logging the full accumulated
        table under one key is what makes every step remain visible in the wandb UI.

        ``wandb_use_step`` should be ``False`` for asynchronous logging. A background logging
        thread may lag behind the main training loop, so it cannot pass a monotonically
        increasing ``step``. Crucially, it must also avoid a plain stepless ``wandb.log`` (which
        with the default ``commit=True`` auto-increments the run's internal step): verl logs all
        of its metrics and validation generations with an explicit ``step=``, so bumping the
        shared step counter from here would push it ahead of the training step and cause those
        explicit-step logs (e.g. ``val/generations``) to be dropped as non-monotonic.

        Instead the async path logs with ``commit=False``, which merges the table into the
        current step's pending row without advancing the step counter. The true training step is
        still recorded in the ``step`` column of every row.
        """

        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES

        # Column layout: one "step" column, then the per-generation fields for each of the N
        # samples, flattened side-by-side (e.g. input_1, output_1, ..., input_N, output_N, ...).
        columns = ["step"] + [f"{name}_{i + 1}" for i in range(len(samples)) for name in column_names]

        # Tables are cached per ``log_key`` so independent generation streams (e.g. validation
        # and training rollout trajectories) accumulate separately and do not clobber each other.
        if not hasattr(self, "_wandb_tables"):
            self._wandb_tables = {}
        prev_table = self._wandb_tables.get(log_key)
        # Only reuse prior rows when the column layout matches (the number of samples per step
        # can change, e.g. a smaller final batch); otherwise start a fresh table.
        prev_data = prev_table.data if (prev_table is not None and prev_table.columns == columns) else []

        # Re-create the table from prior rows + this step's row (logged Tables are immutable).
        new_table = wandb.Table(columns=columns, data=prev_data)
        row_data = [step]
        for sample in samples:
            row_data.extend(sample)
        new_table.add_data(*row_data)

        if wandb.run is not None:
            if wandb_use_step:
                wandb.log({log_key: new_table}, step=step)
            else:
                # Async path: merge into the current step without advancing the shared step
                # counter, so verl's explicit-step logs (metrics, val/generations) are not dropped.
                wandb.log({log_key: new_table}, commit=False)
        self._wandb_tables[log_key] = new_table

    def log_generations_to_swanlab(self, samples, step, log_key="val/generations", column_names=None):
        """Log samples to swanlab as text"""
        import swanlab

        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES

        swanlab_table = swanlab.echarts.Table()

        # Create column names
        headers = ["step", *column_names]

        swanlab_row_list = [[step, *sample] for sample in samples]
        swanlab_table.add(headers=headers, rows=swanlab_row_list)

        # Log to swanlab
        swanlab.log({log_key: swanlab_table}, step=step)

    def log_generations_to_mlflow(self, samples, step, log_key="val/generations", column_names=None):
        """Log validation generation to mlflow as artifacts"""
        # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html?highlight=log_artifact#mlflow.log_artifact

        import tempfile

        import mlflow

        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES

        file_prefix = log_key.replace("/", "_")
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                validation_gen_step_file = Path(tmp_dir, f"{file_prefix}_step{step}.json")
                row_data = []
                for sample in samples:
                    data = dict(zip(column_names, sample, strict=False))
                    row_data.append(data)
                with open(validation_gen_step_file, "w") as file:
                    json.dump(row_data, file)
                mlflow.log_artifact(validation_gen_step_file)
        except Exception as e:
            print(f"WARNING: save validation generation file to mlflow failed with error {e}")

    def log_generations_to_trackio(self, samples, step, log_key="val/generations", column_names=None):
        """Log validation generations to trackio as traces."""
        import trackio

        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES

        traces = []
        for sample_index, sample in enumerate(samples):
            fields = dict(zip(column_names, sample, strict=False))
            input_text = fields.get("input", sample[0] if len(sample) else "")
            output_text = fields.get("output", sample[1] if len(sample) > 1 else "")
            score = fields.get("score", sample[2] if len(sample) > 2 else None)

            # Surface any extra fields (e.g. special-token text) as trace metadata.
            extra_metadata = {k: v for k, v in fields.items() if k not in ("input", "output", "score")}

            traces.append(
                trackio.Trace(
                    messages=[
                        {"role": "user", "content": str(input_text)},
                        {"role": "assistant", "content": str(output_text)},
                    ],
                    metadata={
                        "source": log_key,
                        "sample_index": sample_index,
                        "score": score,
                        **extra_metadata,
                    },
                )
            )

        if traces:
            trackio.log({log_key: traces}, step=step)

    def log_generations_to_clearml(self, samples, step, log_key="val/generations", column_names=None):
        """Log validation generation to clearml as table"""

        import clearml
        import pandas as pd

        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES

        task: clearml.Task | None = clearml.Task.current_task()
        if task is None:
            return

        table = [{"step": step, **dict(zip(column_names, sample, strict=False))} for sample in samples]

        logger = task.get_logger()
        logger.report_table(
            series=log_key,
            title=log_key,
            table_plot=pd.DataFrame.from_records(table),
            iteration=step,
        )

    def log_generations_to_tensorboard(self, samples, step, log_key="val/generations", column_names=None):
        """Log samples to tensorboard as text"""
        # Initialize tensorboard writer if not exists
        if not hasattr(self, "writer"):
            from torch.utils.tensorboard import SummaryWriter

            # Use the same directory structure as _TensorboardAdapter
            if self.project_name and self.experiment_name:
                default_dir = os.path.join("tensorboard_log", self.project_name, self.experiment_name)
            else:
                default_dir = "tensorboard_log"

            tensorboard_dir = os.environ.get("TENSORBOARD_DIR", default_dir)
            os.makedirs(tensorboard_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=tensorboard_dir)

        if column_names is None:
            column_names = self.DEFAULT_COLUMN_NAMES

        # Format the samples data into readable text
        text_content = f"**Generation Results - Step {step}**\n\n"

        for i, sample in enumerate(samples):
            text_content += f"### Sample {i + 1}\n"

            if len(sample) >= len(column_names):
                for name, value in zip(column_names, sample, strict=False):
                    text_content += f"**{name.capitalize()}:** {value}\n\n"
            else:
                # Handle cases where sample format might be different
                text_content += f"**Data:** {sample}\n\n"

            text_content += "---\n\n"

        # Log to tensorboard as text
        self.writer.add_text(log_key, text_content, step)
        # Flush to ensure data is written
        self.writer.flush()


# Sentinel enqueued to tell the background worker to stop after draining the queue.
_ASYNC_LOGGER_STOP = object()


class AsyncGenerationsLogger:
    """Log generation/rollout samples from a background daemon thread.

    Uploading rollout trajectories (building a wandb ``Table`` and shipping it to the
    tracking backend) can take a non-trivial amount of time. Doing it inline on the main
    training loop directly increases the measured step time. This wrapper offloads the work
    to a single daemon thread: the main process only pays for a cheap, non-blocking
    ``queue.put`` and continues training while the upload happens in the background.

    Graceful shutdown:
      - The worker thread is a daemon, so it never blocks interpreter exit.
      - :meth:`finish` (also registered via ``atexit``) enqueues a sentinel and joins the
        worker, so any samples queued before a normal or exception-driven exit are still
        flushed to the backend (best-effort, bounded by ``join_timeout``).
      - Backend errors in the worker are logged and swallowed so that a flaky upload can
        never crash training.
    """

    def __init__(
        self,
        loggers,
        project_name: str = None,
        experiment_name: str = None,
        log_key: str = "train/rollout_generations",
        join_timeout: float = 60.0,
        column_names=None,
    ):
        self._loggers = list(loggers) if loggers is not None else []
        self._log_key = log_key
        self._join_timeout = join_timeout
        self._column_names = tuple(column_names) if column_names is not None else None
        self._generations_logger = ValidationGenerationsLogger(
            project_name=project_name,
            experiment_name=experiment_name,
        )
        self._queue: queue.Queue = queue.Queue()
        self._closed = False
        self._lock = threading.Lock()
        self._worker = threading.Thread(
            target=self._run,
            name="async-generations-logger",
            daemon=True,
        )
        self._worker.start()
        atexit.register(self.finish)

    def log(self, samples, step):
        """Enqueue a batch of samples for background logging (non-blocking)."""
        if self._closed:
            logger.warning("AsyncGenerationsLogger.log called after finish(); dropping samples for step %s", step)
            return
        self._queue.put((samples, step))

    def _run(self):
        while True:
            item = self._queue.get()
            try:
                if item is _ASYNC_LOGGER_STOP:
                    return
                samples, step = item
                # Async logging can lag behind the main loop, so let wandb attach the table
                # to the current step (wandb_use_step=False) to avoid dropping late data.
                self._generations_logger.log(
                    self._loggers,
                    samples,
                    step,
                    log_key=self._log_key,
                    wandb_use_step=False,
                    column_names=self._column_names,
                )
            except Exception as e:
                logger.warning("AsyncGenerationsLogger: failed to log generations: %s", e)
            finally:
                self._queue.task_done()

    def finish(self):
        """Flush queued samples and stop the worker thread. Idempotent and best-effort."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(_ASYNC_LOGGER_STOP)
        self._worker.join(timeout=self._join_timeout)
        if self._worker.is_alive():
            logger.warning(
                "AsyncGenerationsLogger: worker still running after %.1fs; %d item(s) may not be flushed",
                self._join_timeout,
                self._queue.qsize(),
            )

    def __del__(self):
        try:
            self.finish()
        except Exception:
            pass
