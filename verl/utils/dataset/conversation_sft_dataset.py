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

"""Whole-conversation, thinking-aware SFT dataset.

``MultiTurnSFTDataset`` tokenizes every turn *in isolation* (``apply_chat_template``
on a single message at a time). That is incompatible with chat templates that
require at least one user turn -- notably the Qwen3.5 family, whose template
raises ``TemplateError: No user query found in messages`` for a lone ``system``
or ``assistant`` message, and which auto-injects a ``<think>\\n`` opener after the
assistant header. It is also brittle for "thinking" datasets where the
``<think>...</think>`` reasoning is embedded directly in the assistant content.

This dataset instead renders the **whole** conversation once (so the template is
always satisfied), and recovers the supervised assistant token spans by rendering
the cumulative prefix that ends right before each assistant turn (which always
includes the preceding user turn, so it is template-valid too). The assistant
role header (``<|im_start|>assistant\\n``) is masked out; everything the assistant
actually emits -- including the embedded ``<think>`` reasoning and the final
answer up to ``<|im_end|>`` -- is supervised. Thinking is controlled by the
tokenizer chat template's ``enable_thinking`` kwarg (there is no separate
reasoning parser): set ``data.enable_thinking_default`` globally or carry a
per-sample ``data.enable_thinking_key`` column.

Returns the packed (no-padding) layout consumed by the VeOmni / FSDP engines:
``input_ids`` / ``position_ids`` / ``loss_mask`` as 1-D tensors (the collator
turns them into jagged NestedTensors).
"""

import logging
import os
from typing import Any, Optional

import pandas as pd
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils import hf_tokenizer
from verl.utils.chat_template import apply_chat_template
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.fs import copy_local_path_from_hdfs
from verl.utils.py_functional import convert_nested_value_to_list_recursive

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _coerce_enable_thinking_default(value: Any) -> Optional[bool]:
    """Normalize the ``enable_thinking_default`` config (``none``/``null`` -> None)."""
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() in ("none", "null", ""):
            return None
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


class ConversationSFTDataset(Dataset):
    """Thinking-aware, whole-conversation SFT dataset (see module docstring).

    Config keys (read from ``data.*``):
        messages_key: column holding the conversation (default ``messages``).
        message_loss_mask_key: per-message field marking supervised turns
            (default ``loss_mask``; falls back to ``role == "assistant"``).
        assistant_header: text the template emits before assistant content; its
            tokens are masked out of the loss (default ``"<|im_start|>assistant\\n"``).
        enable_thinking_key / enable_thinking_default: thinking-mode controls,
            forwarded to the chat template's ``enable_thinking`` kwarg.
        apply_chat_template_kwargs: extra kwargs for ``apply_chat_template``.
        max_length / truncation: sequence cap and ``error`` / ``left`` / ``right``.
    """

    def __init__(
        self,
        parquet_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        config = config or {}
        self.pad_mode = config.get("pad_mode", DatasetPadMode.NO_PADDING)
        if self.pad_mode != DatasetPadMode.NO_PADDING:
            raise NotImplementedError(
                f"ConversationSFTDataset currently supports pad_mode='no_padding', got {self.pad_mode!r}."
            )
        self.max_length = config.get("max_length", 4096)
        self.truncation = config.get("truncation", "right")
        assert self.truncation in ("error", "left", "right")

        self.messages_key = config.get("messages_key", "messages")
        self.message_loss_mask_key = config.get("message_loss_mask_key", "loss_mask")
        self.assistant_header = config.get("assistant_header", "<|im_start|>assistant\n")
        self.enable_thinking_key = config.get("enable_thinking_key", "enable_thinking")
        self.enable_thinking_default = _coerce_enable_thinking_default(config.get("enable_thinking_default", None))
        self.apply_chat_template_kwargs = dict(config.get("apply_chat_template_kwargs", {}) or {})
        # Drop truncated / reasoning-only assistant turns: rollouts that hit the
        # generation max-length while still inside (or right at the end of) the
        # ``<think>`` block carry no real answer after ``</think>``. Training the
        # drafter on them teaches truncated distributions, so they are filtered out
        # at load. Set ``data.drop_truncated=False`` to keep them.
        self.drop_truncated = bool(config.get("drop_truncated", True))
        self.think_close_tag = config.get("think_close_tag", "</think>")
        self.max_samples = max_samples

        if not isinstance(parquet_files, list | ListConfig):
            parquet_files = [parquet_files]
        self.parquet_files = list(parquet_files)

        if isinstance(tokenizer, str):
            tokenizer = hf_tokenizer(tokenizer)
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.processor = processor

        # Mask the assistant role header tokens out of the loss.
        self._header_ids = list(self.tokenizer.encode(self.assistant_header, add_special_tokens=False))

        self._download()
        self._read_files()

    def _download(self):
        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_local_path_from_hdfs(parquet_file, verbose=True)

    def _read_files(self):
        # NOTE: default (numpy/object) backend rather than dtype_backend="pyarrow":
        # the latter overflows ("offset overflow while concatenating arrays") when
        # sub-selecting rows from these large string-column shards.
        frames = [pd.read_parquet(f) for f in self.parquet_files]
        df = pd.concat(frames, ignore_index=True)
        total = len(df)
        # Drop truncated / reasoning-only rows BEFORE the max_samples cut, so
        # max_samples counts usable (answer-bearing) rows.
        if self.drop_truncated:
            keep = df[self.messages_key].map(self._row_has_answer)
            n_drop = int((~keep).sum())
            if n_drop:
                df = df[keep].reset_index(drop=True)
                logger.warning(
                    "ConversationSFTDataset: dropped %d/%d (%.1f%%) truncated/reasoning-only rows "
                    "with no answer after %r.",
                    n_drop,
                    total,
                    100.0 * n_drop / max(total, 1),
                    self.think_close_tag,
                )
        if self.max_samples is not None and self.max_samples > 0 and self.max_samples < len(df):
            logger.info("ConversationSFTDataset: using %d of %d samples.", self.max_samples, len(df))
            df = df.iloc[: self.max_samples].reset_index(drop=True)
        self.dataframe = df
        print(f"ConversationSFTDataset len: {len(self.dataframe)}")

    def _row_has_answer(self, raw_messages) -> bool:
        """True if the row's last supervised assistant turn emits a real answer.

        A turn is answer-bearing when, after its reasoning block, there is some
        non-empty content: text after the final ``</think>`` close tag (the normal
        case), or plain content with no think block at all. A turn that opened
        ``<think>`` but never closed it, or closed it with nothing after, is a
        max-length-truncated reasoning-only rollout and the row is dropped.
        """
        messages = convert_nested_value_to_list_recursive(raw_messages)
        supervised = [
            m
            for m in messages
            if isinstance(m, dict)
            and m.get("role") == "assistant"
            and int(m.get(self.message_loss_mask_key, 1)) == 1
        ]
        if not supervised:
            return False
        content = supervised[-1].get("content") or ""
        close = self.think_close_tag
        if close in content:
            return content.rsplit(close, 1)[-1].strip() != ""
        # No close tag: an opened-but-unclosed think block is truncated reasoning;
        # otherwise treat plain non-empty content as a valid answer.
        if "<think>" in content:
            return False
        return content.strip() != ""

    def __len__(self):
        return len(self.dataframe)

    def _resolve_enable_thinking(self, row: dict) -> Optional[bool]:
        if self.enable_thinking_key in row and row[self.enable_thinking_key] is not None:
            return bool(row[self.enable_thinking_key])
        return self.enable_thinking_default

    def _render(self, messages: list[dict], add_generation_prompt: bool, enable_thinking: Optional[bool]) -> list[int]:
        kwargs = dict(self.apply_chat_template_kwargs)
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        # Always render through the tokenizer: this is a text-only SFT path, and a
        # multimodal Processor's apply_chat_template requires list-of-dict content
        # (it iterates ``message["content"]`` looking for image/video items), which
        # would reject the plain-string content carried by conversation datasets.
        out = apply_chat_template(
            self.tokenizer,
            messages=messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            **kwargs,
        )
        ids = out["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    def _build(self, messages: list[dict], enable_thinking: Optional[bool]) -> tuple[list[int], list[int]]:
        """Render the conversation and build the per-token supervision mask."""
        full = self._render(messages, add_generation_prompt=False, enable_thinking=enable_thinking)
        loss_mask = [0] * len(full)
        hlen = len(self._header_ids)

        for i, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            supervised = int(message.get(self.message_loss_mask_key, 1))
            if supervised != 1:
                continue
            # Prefix that ends right before this assistant turn (always contains a
            # user turn for well-formed data, so the template renders it cleanly).
            try:
                start = 0 if i == 0 else len(self._render(messages[:i], False, enable_thinking))
                upto = len(self._render(messages[: i + 1], False, enable_thinking))
            except Exception as exc:  # pragma: no cover - template edge cases
                logger.warning_once(f"ConversationSFTDataset: skipping a turn whose prefix render failed: {exc}")
                continue
            # The cumulative renders must be prefixes of the full render; otherwise
            # the template is not append-only here (e.g. cross-turn think stripping)
            # and we conservatively skip this turn rather than mislabel tokens.
            if full[:upto] != self._render(messages[: i + 1], False, enable_thinking):
                continue
            body_start = start + hlen if full[start : start + hlen] == self._header_ids else start
            for j in range(body_start, upto):
                loss_mask[j] = 1

        return full, loss_mask

    def _truncate(self, ids: list[int], loss_mask: list[int]) -> tuple[list[int], list[int]]:
        if len(ids) <= self.max_length:
            return ids, loss_mask
        if self.truncation == "error":
            raise ValueError(f"sequence length {len(ids)} exceeds max_length {self.max_length}")
        if self.truncation == "left":
            return ids[-self.max_length :], loss_mask[-self.max_length :]
        return ids[: self.max_length], loss_mask[: self.max_length]

    def __getitem__(self, item):
        row: dict = self.dataframe.iloc[item].to_dict()
        messages = convert_nested_value_to_list_recursive(row[self.messages_key])
        messages = [dict(m) for m in messages]
        enable_thinking = self._resolve_enable_thinking(row)

        ids, loss_mask = self._build(messages, enable_thinking)
        ids, loss_mask = self._truncate(ids, loss_mask)

        input_ids = torch.tensor(ids, dtype=torch.long)
        loss_mask_t = torch.tensor(loss_mask, dtype=torch.long)
        position_ids = torch.arange(len(ids), dtype=torch.long)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "loss_mask": loss_mask_t,
        }
