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

"""Shape-controlled synthetic SFT dataset for throughput / memory benchmarking.

A real corpus makes a bad benchmark: its sequence lengths are a long-tailed
distribution, so the per-step cost of a run mixes the thing being measured with
whichever samples the shuffler happened to draw, and the token count per rank
drifts from step to step. This dataset removes that variable by emitting rows of
exactly the requested shape, which makes two runs (e.g. the DFlash drafter's
communication-free vs Ulysses sequence parallelism) directly comparable and lets
a sweep dial the sequence length independently of any data on disk.

Everything downstream of ``__getitem__`` is unchanged -- the rows carry the same
keys, dtypes and packed (no-padding) layout as
:class:`~verl.utils.dataset.conversation_sft_dataset.ConversationSFTDataset`, so
the collator, the engine, and the DFlash draft branch cannot tell the difference
and the measured cost is the real one.

Sizing is expressed either per sample or per micro-batch::

    data.synthetic_prompt_len=1024 data.synthetic_response_len=3072   # per sample
    data.synthetic_total_seq_len=32768                                # per micro-batch

With ``synthetic_total_seq_len`` the per-sample length is
``total // data.micro_batch_size_per_gpu``, i.e. the knob names the number of
tokens each DP rank (or Ulysses group, which shares the micro-batch) processes
per micro-batch -- the quantity that actually sets activation memory. The
prompt/response split then follows ``synthetic_prompt_len`` if given, else
``synthetic_prompt_ratio``.

Enable it via the standard custom-dataset hook (no ``train_files`` needed)::

    data.custom_cls.path=pkg://verl.utils.dataset.synthetic_sft_dataset
    data.custom_cls.name=SyntheticSFTDataset
"""

import logging
import os
from typing import Optional

import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.dataset.dataset_utils import DatasetPadMode

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["SyntheticSFTDataset"]


class SyntheticSFTDataset(Dataset):
    """Fixed-shape random SFT rows (see module docstring).

    Config keys (read from ``data.*``):
        synthetic_total_seq_len: tokens per micro-batch per DP rank. Divided by
            ``micro_batch_size_per_gpu`` to get the per-sample length; overrides
            the explicit prompt/response lengths below.
        synthetic_prompt_len / synthetic_response_len: per-sample lengths, used
            directly when ``synthetic_total_seq_len`` is unset.
        synthetic_prompt_ratio: prompt share of the sequence (default 0.25),
            used to split ``synthetic_total_seq_len`` when
            ``synthetic_prompt_len`` is not given.
        synthetic_num_samples: dataset length (default 8192). Must cover
            ``train_batch_size * total_training_steps``; the sampler reshuffles
            each epoch, and every row is random anyway, so a short dataset that
            wraps is fine.
        synthetic_vocab_size: id range to sample from. Defaults to the
            tokenizer's vocabulary; ids are drawn below it so nothing lands
            outside the embedding table.
        synthetic_seed: base seed for the per-row generator.
    """

    def __init__(
        self,
        parquet_files: Optional[str | list[str]] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        config: Optional[DictConfig] = None,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        config = config or {}
        self.pad_mode = config.get("pad_mode", DatasetPadMode.NO_PADDING)
        if self.pad_mode != DatasetPadMode.NO_PADDING:
            raise NotImplementedError(
                f"SyntheticSFTDataset currently supports pad_mode='no_padding', got {self.pad_mode!r}."
            )

        micro_bsz = int(config.get("micro_batch_size_per_gpu", 1) or 1)
        total_seq_len = config.get("synthetic_total_seq_len", None)
        prompt_len = config.get("synthetic_prompt_len", None)
        response_len = config.get("synthetic_response_len", None)

        if total_seq_len is not None:
            total_seq_len = int(total_seq_len)
            if total_seq_len % micro_bsz != 0:
                raise ValueError(
                    f"synthetic_total_seq_len={total_seq_len} must be divisible by "
                    f"micro_batch_size_per_gpu={micro_bsz} so every sample has the same length."
                )
            seq_len = total_seq_len // micro_bsz
            if prompt_len is None:
                prompt_len = int(round(seq_len * float(config.get("synthetic_prompt_ratio", 0.25))))
            prompt_len = min(int(prompt_len), seq_len - 1)
            response_len = seq_len - prompt_len
        else:
            prompt_len = int(prompt_len if prompt_len is not None else 512)
            response_len = int(response_len if response_len is not None else 3584)

        if prompt_len < 0 or response_len <= 0:
            raise ValueError(f"Need prompt_len >= 0 and response_len > 0, got {prompt_len} / {response_len}.")

        self.prompt_len = prompt_len
        self.response_len = response_len
        self.seq_len = prompt_len + response_len

        max_length = int(config.get("max_length", 0) or 0)
        if max_length and self.seq_len > max_length:
            raise ValueError(
                f"SyntheticSFTDataset produces {self.seq_len}-token samples but data.max_length={max_length}; "
                "raise max_length, otherwise the rows would be silently truncated and the measured "
                "shape would not be the requested one."
            )

        vocab_size = config.get("synthetic_vocab_size", None)
        if vocab_size is None:
            vocab_size = getattr(tokenizer, "vocab_size", None) or 32000
        # Stay clear of the tail of the embedding table, where tokenizers park
        # special / reserved ids that the chat-aware paths treat differently.
        self.vocab_size = max(int(vocab_size) - 1024, 1024)
        self.seed = int(config.get("synthetic_seed", 1234))

        num_samples = int(config.get("synthetic_num_samples", 8192))
        if max_samples is not None and 0 < max_samples < num_samples:
            num_samples = max_samples
        self.num_samples = num_samples

        # Shapes are identical for every row, so the deterministic columns are
        # built once and copied out (a memcpy) instead of being recomputed.
        self._position_ids = torch.arange(self.seq_len, dtype=torch.long)
        self._loss_mask = torch.zeros(self.seq_len, dtype=torch.long)
        self._loss_mask[self.prompt_len :] = 1

        logger.info(
            "SyntheticSFTDataset: %d samples of %d tokens (prompt %d + response %d), %d per micro-batch of %d.",
            self.num_samples,
            self.seq_len,
            self.prompt_len,
            self.response_len,
            self.seq_len * micro_bsz,
            micro_bsz,
        )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, item):
        # Seeded per row, so the sweep is reproducible and independent of the
        # global RNG that the trainer also draws from. Content is irrelevant to
        # cost; only the shape is, and that is fixed by construction.
        generator = torch.Generator().manual_seed(self.seed + int(item))
        input_ids = torch.randint(0, self.vocab_size, (self.seq_len,), dtype=torch.long, generator=generator)
        return {
            "input_ids": input_ids,
            "position_ids": self._position_ids.clone(),
            "loss_mask": self._loss_mask.clone(),
        }
