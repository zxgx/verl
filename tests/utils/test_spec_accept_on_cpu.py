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
"""Expansion of vLLM's per-request speculative-decoding rounds into per-token codes."""

import numpy as np

from verl.utils.spec_accept import (
    SPEC_TOKEN_ACCEPTED,
    SPEC_TOKEN_BONUS,
    SPEC_TOKEN_NONE,
    SPEC_TOKEN_REJECTED,
    expand_spec_rounds,
)


def test_rounds_tile_the_response():
    """A prefill token, a fully accepted round and a rejected round lay out end to end."""
    # (0, 0): prefill, 1 token. (3, 3): all drafts accepted -> 3 accepted + bonus.
    # (3, 1): rejected after 1 -> 1 accepted + correction.
    codes = expand_spec_rounds([(0, 0), (3, 3), (3, 1)], num_tokens=1 + 4 + 2)
    expected = [
        SPEC_TOKEN_NONE,  # prefill token, no speculation
        SPEC_TOKEN_ACCEPTED,
        SPEC_TOKEN_ACCEPTED,
        SPEC_TOKEN_ACCEPTED,
        SPEC_TOKEN_BONUS,  # every draft survived, the round ran out of proposals
        SPEC_TOKEN_ACCEPTED,
        SPEC_TOKEN_REJECTED,  # the drafter's second proposal was wrong
    ]
    assert codes.tolist() == expected
    assert codes.dtype == np.int8


def test_round_ends_are_the_serving_anchors():
    """Exactly one non-accepted code per round, so the allocator can read round ends off
    the codes alone -- that is the invariant the drafter's spec_reject weight relies on."""
    rounds = [(0, 0), (4, 0), (4, 4), (4, 2), (4, 1)]
    num_tokens = sum(a + 1 for _, a in rounds)
    codes = expand_spec_rounds(rounds, num_tokens)

    ends = np.flatnonzero(codes != SPEC_TOKEN_ACCEPTED)
    assert ends.tolist() == (np.cumsum([a + 1 for _, a in rounds]) - 1).tolist()
    # The gap between consecutive ends recovers the accepted length of the later round.
    assert np.diff(ends).tolist() == [a + 1 for _, a in rounds[1:]]


def test_truncated_response_stops_mid_round():
    """A response clipped to the configured length can end inside a round; the codes are
    clipped with it rather than running past the end."""
    codes = expand_spec_rounds([(0, 0), (7, 7)], num_tokens=4)
    assert codes.tolist() == [SPEC_TOKEN_NONE] + [SPEC_TOKEN_ACCEPTED] * 3


def test_uncovered_tail_and_empty_rounds_are_none():
    """Tokens the rounds do not describe stay unlabelled instead of defaulting to
    accepted, which would invent serving evidence that was never reported."""
    codes = expand_spec_rounds([(2, 1)], num_tokens=5)
    assert codes.tolist() == [SPEC_TOKEN_ACCEPTED, SPEC_TOKEN_REJECTED] + [SPEC_TOKEN_NONE] * 3

    assert expand_spec_rounds([], num_tokens=3).tolist() == [SPEC_TOKEN_NONE] * 3
    assert expand_spec_rounds(None, num_tokens=3).tolist() == [SPEC_TOKEN_NONE] * 3
    assert expand_spec_rounds([(1, 1)], num_tokens=0).tolist() == []
