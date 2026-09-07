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
"""Derive reproducible per-item seeds from a single base seed.

RL needs *reproducible* randomness rather than *fixed* randomness: two runs of the
same config should draw the same samples, while every prompt / rollout / anchor set
within a run must still draw independently. Reusing one seed for a whole group would
be actively harmful -- giving the ``rollout.n`` responses of a prompt the same seed
makes them identical, which collapses the GRPO group std and zeroes the advantage.

So each call site mixes a base seed with the coordinates that identify the item
(training step, prompt, rollout index, ...) through :func:`mix_seed`. The mixing is a
pure integer function, so it agrees across processes, hosts and Python versions --
unlike :func:`hash`, which is salted per process for ``str`` inputs.
"""

import numpy as np

_MASK64 = (1 << 64) - 1
_MASK63 = (1 << 63) - 1

# Domain separators, so the same coordinates used by different consumers do not
# derive the same seed.
_DOMAIN_ROLLOUT_REQUEST = 0x1
_DOMAIN_DFLASH_ANCHOR = 0x2

__all__ = ["mix_seed", "rollout_request_seed", "rollout_request_seed_array", "dflash_anchor_seed"]


def _splitmix64(x: int) -> int:
    """One round of SplitMix64 finalization (the reference constants)."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def mix_seed(*values: int) -> int:
    """Mix integer coordinates into a seed in ``[0, 2**63)``.

    Deterministic across processes and Python versions, and avalanching in every
    input, so neighbouring coordinates (step ``s`` vs ``s + 1``) give unrelated
    seeds. Negative inputs are folded through two's complement, so sentinels like
    ``global_step=-1`` are accepted.

    Args:
        *values: coordinates identifying the item to seed. Order is significant.

    Returns:
        A seed in ``[0, 2**63)``, safe for ``torch.Generator.manual_seed`` and for
        vLLM's per-request ``SamplingParams.seed``.
    """
    acc = 0x243F6A8885A308D3
    for value in values:
        acc = _splitmix64(acc ^ (int(value) & _MASK64))
    return acc & _MASK63


def rollout_request_seed(
    base_seed: int,
    *,
    global_step: int,
    prompt_index: int,
    rollout_index: int,
    validate: bool = False,
) -> int:
    """Seed for one rollout request (one generated sequence).

    ``rollout_index`` must distinguish the ``rollout.n`` responses of a prompt from
    each other, or those responses come back identical and the prompt contributes no
    GRPO gradient. ``global_step`` must be included so a prompt revisited in a later
    epoch is not re-sampled along the same path.

    Args:
        base_seed: run-level base seed (``actor_rollout_ref.rollout.seed``).
        global_step: trainer global step this batch was generated for.
        prompt_index: position of the prompt within the step's generation batch.
        rollout_index: which of the prompt's ``rollout.n`` responses this is.
        validate: whether this is a validation rollout, so validation does not reuse
            the seeds of the training batch generated at the same step.
    """
    return mix_seed(_DOMAIN_ROLLOUT_REQUEST, base_seed, global_step, prompt_index, rollout_index, int(validate))


def rollout_request_seed_array(
    base_seed: int,
    *,
    global_step: int,
    num_prompts: int,
    num_rollouts: int,
    validate: bool = False,
    prompt_offset: int = 0,
    rollout_offset: int = 0,
) -> np.ndarray:
    """Seeds for a generation batch laid out by ``DataProto.repeat(interleave=True)``.

    That layout puts a prompt's responses in consecutive rows, so row ``i`` is
    response ``i % num_rollouts`` of prompt ``i // num_rollouts``.

    Args:
        base_seed: run-level base seed (``actor_rollout_ref.rollout.seed``).
        global_step: trainer global step this batch is generated for.
        num_prompts: number of distinct prompts, before the repeat.
        num_rollouts: responses per prompt (the repeat factor).
        validate: whether this is a validation rollout.
        prompt_offset: added to every prompt index. Lets a caller that generates in
            several batches per step (the validation loop) keep prompt indices unique.
        rollout_offset: added to every rollout index. Lets a caller that generates
            extra responses per prompt in a separate batch (the REMAX greedy baseline)
            stay disjoint from the sampled responses.

    Returns:
        ``(num_prompts * num_rollouts,)`` int64 array of seeds, in row order.
    """
    return np.array(
        [
            rollout_request_seed(
                base_seed,
                global_step=global_step,
                prompt_index=prompt_offset + i // num_rollouts,
                rollout_index=rollout_offset + i % num_rollouts,
                validate=validate,
            )
            for i in range(num_prompts * num_rollouts)
        ],
        dtype=np.int64,
    )


def dflash_anchor_seed(
    base_seed: int,
    *,
    global_step: int,
    data_parallel_rank: int,
    micro_batch_index: int,
) -> int:
    """Seed for one DFlash anchor-sampling draw.

    The draft is supervised at ``num_anchors`` positions sampled per micro-batch, so
    the seed varies per micro-batch (otherwise every micro-batch would reuse one
    random-key sequence, correlating which positions get supervised) and per data
    parallel rank (which hold different samples). It must *not* vary within a
    Ulysses SP group: every SP rank re-derives this same value so all of them select
    an identical anchor set, which is what the SP seed broadcast otherwise ensures.

    Args:
        base_seed: run-level base seed (``model.dflash.anchor_seed``).
        global_step: trainer global step being optimized.
        data_parallel_rank: DP rank (excluding the SP dimension).
        micro_batch_index: index of this micro-batch within the step, counted across
            all mini-batch passes.
    """
    return mix_seed(_DOMAIN_DFLASH_ANCHOR, base_seed, global_step, data_parallel_rank, micro_batch_index)
