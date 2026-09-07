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
"""Per-token speculative-decoding outcomes, as observed during rollout.

The rollout engine verifies the drafter against the target model on every decode step
and knows exactly which proposals survived, but vLLM only reports that engine-wide.
The ``vllm-spec-rounds-per-request`` patch keeps the per-request
``(num_draft_tokens, num_accepted_tokens)`` rounds and exposes them as
``CompletionOutput.spec_rounds``; this module turns them into a per-response-token
labelling that lines up with ``responses`` and rides the batch into training.

Why bother: the drafter is trained teacher-forced on anchors we pick, but it is judged
on acceptance at serving time, and those two disagree by ~25% acceptance length. The
rounds are the only signal that says *where the drafter actually failed* under its own
conditioning, which is what the allocator needs to target.

The codes partition the response. Exactly one token per round carries a non-accepted
code, so ``code != SPEC_TOKEN_ACCEPTED`` marks the last token of a round -- equivalently
the state the next round drafted from, which is the training anchor that corresponds to
a serving round.
"""

import numpy as np

__all__ = [
    "SPEC_TOKEN_ACCEPTED",
    "SPEC_TOKEN_BONUS",
    "SPEC_TOKEN_NONE",
    "SPEC_TOKEN_REJECTED",
    "expand_spec_rounds",
]

# Emitted without speculation: the prefill step's first token, or a decode step that was
# scheduled without a draft (e.g. right after preemption). Also the padding value.
SPEC_TOKEN_NONE = 0
# A drafted token the target model accepted.
SPEC_TOKEN_ACCEPTED = 1
# The target model's correction at the point where the drafter's proposal first diverged.
# This is the position that cost acceptance length.
SPEC_TOKEN_REJECTED = 2
# The bonus token, emitted when every drafted token in the round was accepted. The round
# ended because the drafter ran out of proposals, not because it was wrong.
SPEC_TOKEN_BONUS = 3


def expand_spec_rounds(spec_rounds, num_tokens: int) -> np.ndarray:
    """Expand ``CompletionOutput.spec_rounds`` into one code per response token.

    ``spec_rounds`` is a sequence of ``(num_draft_tokens, num_accepted_tokens)`` in
    emission order. Each round emits its accepted draft tokens followed by exactly one
    token from the target model, so round ``i`` occupies ``num_accepted_tokens + 1``
    positions and the rounds tile the response.

    Returns an ``int8`` array of length ``num_tokens``. Rounds are laid out from
    position 0; any tail the rounds do not cover stays :data:`SPEC_TOKEN_NONE`, which is
    also what a caller gets for a request that never ran speculative decoding.
    """
    codes = np.full(num_tokens, SPEC_TOKEN_NONE, dtype=np.int8)
    if num_tokens <= 0 or spec_rounds is None or len(spec_rounds) == 0:
        return codes

    rounds = np.asarray(spec_rounds, dtype=np.int64).reshape(-1, 2)
    num_draft, num_accepted = rounds[:, 0], rounds[:, 1]

    # Index of each round's final (target-model) token. The accepted tokens are
    # everything in between, so start from all-accepted and overwrite the round ends.
    ends = np.cumsum(num_accepted + 1) - 1
    covered = int(ends[-1]) + 1
    codes[: min(covered, num_tokens)] = SPEC_TOKEN_ACCEPTED

    end_codes = np.where(
        num_draft <= 0,
        SPEC_TOKEN_NONE,
        np.where(num_accepted >= num_draft, SPEC_TOKEN_BONUS, SPEC_TOKEN_REJECTED),
    )
    # A response truncated to the configured length can end mid-round.
    in_range = ends < num_tokens
    codes[ends[in_range]] = end_codes[in_range].astype(np.int8)
    return codes
