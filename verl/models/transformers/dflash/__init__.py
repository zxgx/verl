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

"""DFlash speculative-decoding draft integration, implemented as a base-model patch."""

from .builder import (
    build_draft_config,
    build_draft_transformer,
    export_dflash_checkpoint,
    get_num_speculative_tokens,
)
from ..draft_loss import (
    DRAFT_LOSS_TYPES,
    ce_loss,
    compute_token_loss,
    kl_loss,
    tv_loss,
)
from .dflash_model import DFlashDraftModel, DFlashDraftTransformer
from .monkey_patch import apply_dflash_monkey_patch
from .online import (
    build_rmpad_advantages,
    build_rmpad_block_grid,
    build_rmpad_loss_mask,
    build_rmpad_response_layout,
    dflash_needs_advantages,
    dflash_needs_entropy,
    dflash_needs_spec_accept,
    dflash_train_forward,
    unpack_response_blocks,
)

__all__ = [
    "DFlashDraftModel",
    "DFlashDraftTransformer",
    "apply_dflash_monkey_patch",
    "build_draft_config",
    "build_draft_transformer",
    "export_dflash_checkpoint",
    "get_num_speculative_tokens",
    "build_rmpad_loss_mask",
    "build_rmpad_response_layout",
    "build_rmpad_advantages",
    "build_rmpad_block_grid",
    "unpack_response_blocks",
    "dflash_needs_advantages",
    "dflash_needs_entropy",
    "dflash_needs_spec_accept",
    "dflash_train_forward",
    "DRAFT_LOSS_TYPES",
    "compute_token_loss",
    "ce_loss",
    "kl_loss",
    "tv_loss",
]
