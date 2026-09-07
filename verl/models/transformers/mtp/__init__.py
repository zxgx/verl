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

"""Trainable native MTP (Multi-Token Prediction) speculative head (VeOmni/FSDP).

This is the MTP analogue of ``verl/models/transformers/dflash``: it attaches the
checkpoint's native ``mtp.*`` head as a gradient-isolated, FSDP-shardable
submodule and co-trains it with the base policy during RL, streaming its weights
to the vLLM MTP drafter for speculative-decoding rollout acceleration.
"""

from .builder import MTP_WEIGHT_PREFIX, build_mtp_module
from .monkey_patch import apply_mtp_monkey_patch
from .online import mtp_train_forward

__all__ = [
    "MTP_WEIGHT_PREFIX",
    "apply_mtp_monkey_patch",
    "build_mtp_module",
    "mtp_train_forward",
]
