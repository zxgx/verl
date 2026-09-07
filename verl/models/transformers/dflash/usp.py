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

"""Ulysses (all-to-all) sequence parallelism for the DFlash draft attention.

The default DFlash SP scheme is *communication-free* (CFP): the sampled anchor
blocks are partitioned across the SP group while the packed context is
all-gathered, so every rank re-projects the full ``(total_nnz, H)`` context into
key/value and no collective runs inside the draft forward/backward. That trades
communication for redundant compute -- the context K/V projections and the
context all-gather are paid ``sp_size`` times over.

This module implements the standard Ulysses alternative (USP) so the two can be
measured against each other:

* the packed context stays **sequence-sharded** exactly as the base model
  produced it (no all-gather), and the draft blocks are sharded over the same
  group, so every per-token op (fc / norms / q,k,v projections / MLP / loss)
  runs on ``1 / sp_size`` of the tokens;
* right before the attention an all-to-all switches the shard dimension from
  sequence to attention head, so each rank holds the **full** sequence for
  ``num_heads / sp_size`` heads and computes a local, unmodified DFlash
  attention against the full mask;
* a second all-to-all switches the shard dimension back from head to sequence.

The context provided here is intentionally duck-typed: ``dflash_model.py`` is
copied verbatim into exported checkpoints and must not import verl, so it only
calls the methods below on whatever object it is handed (``None`` disables the
whole path and restores the single-rank / CFP behaviour bit-for-bit).
"""

import math
from typing import Optional

import torch
import torch.distributed as dist

from verl.utils.ulysses import gather_heads_scatter_seq, gather_seq_scatter_heads

__all__ = ["DFlashUlyssesContext", "usp_block_partition"]


def usp_block_partition(n_total: int, sp_size: int, sp_rank: int, align: int = 1) -> tuple[int, int, int]:
    """Round the draft-block count up and split it evenly across the SP group.

    Ulysses needs every all-to-all dimension to divide by the group size, so the
    block set is padded before being handed out as equal contiguous chunks. The
    pad blocks sit at the tail of the (globally identical) block list, so a rank's
    chunk holds its real blocks first and the loss simply drops the tail.

    ``align`` lets a caller request a coarser multiple than ``sp_size`` (the FA4
    flex kernel wants a bounded set of static query shapes); the effective
    alignment is ``lcm(sp_size, align)``. Returns ``(n_padded, own_start,
    own_end)``.
    """
    step = math.lcm(int(sp_size), max(int(align), 1))
    n_padded = -(-max(int(n_total), 1) // step) * step
    per_rank = n_padded // sp_size
    own_start = sp_rank * per_rank
    return n_padded, own_start, own_start + per_rank


class DFlashUlyssesContext:
    """All-to-all helper handed to the draft attention under ``sp_mode="usp"``.

    One instance is created per draft forward and threaded down to every
    :class:`~verl.models.transformers.dflash.dflash_model.Qwen3DFlashAttention`.
    It is stateless apart from the process group / sizes, so it is safe to reuse
    across layers within a forward.
    """

    def __init__(self, group: dist.ProcessGroup, sp_size: int, sp_rank: int):
        self.group = group
        self.sp_size = int(sp_size)
        self.sp_rank = int(sp_rank)

    # ------------------------------------------------------------------ #
    # shard-dim switches                                                  #
    # ------------------------------------------------------------------ #

    def scatter_heads(self, x: torch.Tensor, num_q_heads: Optional[int] = None) -> torch.Tensor:
        """``(B, S/sp, H, D) -> (B, S, H/sp, D)``: gather sequence, scatter heads.

        When the head count does not divide the group size -- the usual GQA case
        where ``num_key_value_heads < sp_size`` -- the key/value heads are first
        replicated up to ``num_q_heads`` so the scatter is well defined. The
        caller then sees as many KV heads as query heads and must run the
        attention as plain MHA.
        """
        heads = x.size(2)
        if heads % self.sp_size != 0:
            if num_q_heads is None or num_q_heads % self.sp_size != 0 or num_q_heads % heads != 0:
                raise ValueError(
                    f"DFlash USP: cannot shard {heads} attention heads over sp_size={self.sp_size}. "
                    f"Either num_heads or num_key_value_heads must be divisible by the Ulysses size "
                    f"(num_q_heads={num_q_heads})."
                )
            x = x.repeat_interleave(num_q_heads // heads, dim=2)
        return gather_seq_scatter_heads(x, seq_dim=1, head_dim=2, group=self.group)

    def gather_heads(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, S, H/sp, D) -> (B, S/sp, H, D)``: gather heads, scatter sequence."""
        return gather_heads_scatter_seq(x, head_dim=2, seq_dim=1, group=self.group)
