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
"""The anchor allocators must be bitwise reproducible (1 GPU).

Every SP rank samples the anchor set independently and is required to reach the same
answer: the block list is compacted per rank, and under ``sp_mode="split_kv"`` it also
prices the context re-deal, whose ``all_to_all_v`` sizes each rank derives locally with
no agreement round. A single block of disagreement therefore does not degrade the result,
it deadlocks the group -- with a rank sitting in ``ALLTOALL_BASE`` while the rest of its
group has moved on to the drafter's query all-gather.

Nothing about that is visible from one rank, which is what makes it worth pinning here
rather than only in the multi-GPU suites: the requirement is simply that an allocator be a
deterministic function of the packed batch. It stopped being one because the per-sample
reductions used ``scatter_add_``, which on CUDA is an atomicAdd and so re-orders its float
summation from call to call. The weighted allocators feed that sum into a sampling *key*,
where the last bits decide near-ties at the budget boundary; measured on a DAPO-shaped
batch it moved the chosen set on roughly 1 call in 600.
"""

import pytest
import torch

from verl.models.transformers.dflash.online import (
    _advantage_anchor_budget,
    _entropy_anchor_position_weight,
    _sample_anchor_blocks,
    _spec_reject_position_weight,
)
from verl.utils.spec_accept import SPEC_TOKEN_ACCEPTED

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

BLOCK_SIZE = 16
NUM_ANCHORS = 512
N_SAMPLES = 2
SAMPLE_LEN = 20480  # a DAPO micro-batch: the boundary is dense enough for ties to matter


def _batch(device, seed=0):
    """A packed prompt-then-response batch with entropy, advantages and accept codes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = N_SAMPLES * SAMPLE_LEN
    cu_seqlens = torch.arange(0, total + 1, SAMPLE_LEN, dtype=torch.long, device=device)
    loss_mask = torch.zeros(total, device=device)
    entropy = torch.zeros(total, device=device)
    advantages = torch.zeros(total, device=device)
    codes = torch.zeros(total, dtype=torch.int8, device=device)
    for s in range(N_SAMPLES):
        lo = s * SAMPLE_LEN
        r0, r1 = lo + SAMPLE_LEN // 8, lo + SAMPLE_LEN
        loss_mask[r0:r1] = 1.0
        # Lognormal, mean ~0.4, as the live runs log for candidate_entropy_mean.
        entropy[r0:r1] = torch.randn(r1 - r0, generator=gen).mul(0.8).sub(1.2).exp().to(device)
        advantages[r0:r1] = torch.randn((), generator=gen).item()
        accepted = torch.rand(r1 - r0, generator=gen).to(device) > 0.25
        codes[r0:r1] = torch.where(accepted, SPEC_TOKEN_ACCEPTED, 0).to(torch.int8)

    lens = cu_seqlens.diff()
    seg_start = torch.repeat_interleave(cu_seqlens[:-1], lens)
    rel = torch.arange(total, device=device) - seg_start
    valid = (loss_mask > 0.5) & (rel < torch.repeat_interleave(lens, lens) - 1)
    return {
        "cu_seqlens": cu_seqlens,
        "loss_mask": loss_mask,
        "entropy": entropy,
        "advantages": advantages,
        "codes": codes,
        "valid": valid,
        "response": loss_mask > 0.5,
    }


def _hash(tensor):
    return tensor.detach().float().cpu().numpy().tobytes()


def _entropy_weight(b):
    weight, _, _ = _entropy_anchor_position_weight(
        entropy=b["entropy"],
        loss_mask=b["loss_mask"],
        cu_seqlens=b["cu_seqlens"],
        valid=b["valid"],
        block_size=BLOCK_SIZE,
        loss_decay_gamma=7.0,
        alpha=0.5,
    )
    return weight


def _reject_weight(b):
    weight, _ = _spec_reject_position_weight(
        spec_accept_codes=b["codes"],
        cu_seqlens=b["cu_seqlens"],
        response=b["response"],
        valid=b["valid"],
        kappa=4.0,
        tau=2.0,
        baseline=0.3,
    )
    return weight


@pytest.mark.parametrize("weight_fn", [_entropy_weight, _reject_weight], ids=["entropy_anchor", "spec_reject"])
def test_position_weight_is_bitwise_reproducible(weight_fn):
    device = torch.device("cuda", 0)
    b = _batch(device)
    reference = _hash(weight_fn(b))
    for _ in range(12):
        assert _hash(weight_fn(b)) == reference


def test_advantage_anchor_budget_is_bitwise_reproducible():
    device = torch.device("cuda", 0)
    b = _batch(device)

    def budget():
        out, dispersion = _advantage_anchor_budget(
            advantages=b["advantages"],
            loss_mask=b["loss_mask"],
            cu_seqlens=b["cu_seqlens"],
            device=device,
            num_anchors=NUM_ANCHORS,
            lam=1.0,
            min_anchors=1,
            length_proportional=False,
            dispersion_kappa=None,
            global_norm=False,
        )
        return _hash(out), _hash(dispersion)

    reference = budget()
    for _ in range(12):
        assert budget() == reference


@pytest.mark.parametrize(
    "weight_fn",
    [None, _entropy_weight, _reject_weight],
    ids=["uniform", "entropy_anchor", "spec_reject"],
)
def test_sampled_anchor_set_is_bitwise_reproducible(weight_fn):
    """The property the SP group actually depends on: same batch, same blocks, every time.

    The uniform case draws straight from the seeded generator and was never at risk; it is
    parametrized alongside the weighted ones so the two paths are held to one standard.
    """
    device = torch.device("cuda", 0)
    b = _batch(device)

    def sample():
        weight = None if weight_fn is None else weight_fn(b)
        anchor, start, end, keep = _sample_anchor_blocks(
            b["cu_seqlens"],
            b["loss_mask"],
            BLOCK_SIZE,
            NUM_ANCHORS,
            device,
            generator=torch.Generator(device=device).manual_seed(1234),
            position_weight=weight,
        )
        # Compacted exactly as dflash_train_forward does before the block partition.
        return tuple(_hash(t[keep]) for t in (anchor, start, end))

    reference = sample()
    for _ in range(12):
        assert sample() == reference
