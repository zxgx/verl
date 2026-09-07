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
"""Reproducible per-item seed derivation (verl.utils.seed)."""

import os

os.environ.setdefault("VERL_FORCE_DEVICE", "cpu")  # ensure CPU for tests

import types

import numpy as np
from tensordict import TensorDict

from verl.utils.seed import dflash_anchor_seed, mix_seed, rollout_request_seed, rollout_request_seed_array
from verl.utils.tensordict_utils import assign_non_tensor

MAX_SEED = 1 << 63


# --------------------------------------------------------------------------- #
# mix_seed                                                                     #
# --------------------------------------------------------------------------- #


def test_mix_seed_is_deterministic_and_in_range():
    for values in [(0,), (1, 2, 3), (42, -1, 7), (2**62, 2**63 + 5)]:
        first = mix_seed(*values)
        assert first == mix_seed(*values)
        assert 0 <= first < MAX_SEED


def test_mix_seed_pins_known_values():
    # Guards against an accidental change to the mixing function: the whole point is
    # that a given config replays the same draws, including across verl versions.
    assert mix_seed(0) == 3220344897584144929
    assert mix_seed(1, 2, 3) == 5588246242633272993


def test_mix_seed_is_order_sensitive():
    assert mix_seed(1, 2) != mix_seed(2, 1)


def test_mix_seed_avalanches_on_neighbouring_inputs():
    # Adjacent steps must not give adjacent seeds, or consecutive steps would sample
    # along correlated paths.
    seeds = [mix_seed(42, step) for step in range(64)]
    assert len(set(seeds)) == len(seeds)
    assert all(abs(seeds[i + 1] - seeds[i]) > 2**40 for i in range(len(seeds) - 1))


def test_mix_seed_accepts_negative_sentinels():
    assert 0 <= mix_seed(42, -1, 0) < MAX_SEED
    assert mix_seed(42, -1) != mix_seed(42, 1)


# --------------------------------------------------------------------------- #
# rollout_request_seed                                                         #
# --------------------------------------------------------------------------- #


def test_rollout_seed_differs_across_rollout_index():
    # The load-bearing property: the n responses of one prompt must draw
    # independently, otherwise they come back identical, the GRPO group std is 0 and
    # the prompt contributes no gradient.
    seeds = {rollout_request_seed(42, global_step=3, prompt_index=7, rollout_index=r, validate=False) for r in range(8)}
    assert len(seeds) == 8


def test_rollout_seed_differs_across_prompt_step_and_split():
    base = dict(global_step=3, prompt_index=7, rollout_index=2, validate=False)
    reference = rollout_request_seed(42, **base)

    assert reference != rollout_request_seed(42, **{**base, "prompt_index": 8})
    assert reference != rollout_request_seed(42, **{**base, "global_step": 4})
    assert reference != rollout_request_seed(42, **{**base, "validate": True})
    assert reference != rollout_request_seed(43, **base)


def test_rollout_seed_repeats_for_identical_coordinates():
    # Two runs of the same config must replay the same draws.
    args = dict(global_step=11, prompt_index=5, rollout_index=3, validate=False)
    assert rollout_request_seed(42, **args) == rollout_request_seed(42, **args)


# --------------------------------------------------------------------------- #
# rollout_request_seed_array                                                   #
# --------------------------------------------------------------------------- #


def test_seed_array_matches_interleaved_repeat_layout():
    num_prompts, num_rollouts = 4, 8
    seeds = rollout_request_seed_array(42, global_step=9, num_prompts=num_prompts, num_rollouts=num_rollouts)

    assert seeds.shape == (num_prompts * num_rollouts,)
    assert seeds.dtype == np.int64
    # DataProto.repeat(interleave=True) puts a prompt's responses in consecutive rows.
    for i in range(num_prompts * num_rollouts):
        assert seeds[i] == rollout_request_seed(
            42,
            global_step=9,
            prompt_index=i // num_rollouts,
            rollout_index=i % num_rollouts,
            validate=False,
        )


def test_seed_array_is_collision_free_within_a_batch():
    seeds = rollout_request_seed_array(42, global_step=0, num_prompts=128, num_rollouts=8)
    assert len(np.unique(seeds)) == seeds.size


def test_seed_array_offsets_keep_batches_disjoint():
    # The REMAX greedy baseline is generated as a separate batch of one response per
    # prompt; rollout_offset keeps it clear of the sampled responses.
    sampled = rollout_request_seed_array(42, global_step=1, num_prompts=4, num_rollouts=8)
    baseline = rollout_request_seed_array(42, global_step=1, num_prompts=4, num_rollouts=1, rollout_offset=8)
    assert not set(sampled.tolist()) & set(baseline.tolist())

    # Validation generates over several dataloader batches within one pass.
    first = rollout_request_seed_array(42, global_step=1, num_prompts=4, num_rollouts=2, validate=True)
    second = rollout_request_seed_array(
        42, global_step=1, num_prompts=4, num_rollouts=2, validate=True, prompt_offset=4
    )
    assert not set(first.tolist()) & set(second.tolist())


def test_seed_array_train_and_validation_are_disjoint_at_the_same_step():
    train = rollout_request_seed_array(42, global_step=10, num_prompts=8, num_rollouts=4)
    val = rollout_request_seed_array(42, global_step=10, num_prompts=8, num_rollouts=4, validate=True)
    assert not set(train.tolist()) & set(val.tolist())


# --------------------------------------------------------------------------- #
# dflash_anchor_seed                                                           #
# --------------------------------------------------------------------------- #


def test_anchor_seed_differs_across_step_rank_and_micro_batch():
    base = dict(global_step=5, data_parallel_rank=1, micro_batch_index=2)
    reference = dflash_anchor_seed(42, **base)

    assert reference != dflash_anchor_seed(42, **{**base, "global_step": 6})
    assert reference != dflash_anchor_seed(42, **{**base, "data_parallel_rank": 2})
    assert reference != dflash_anchor_seed(42, **{**base, "micro_batch_index": 3})
    assert reference != dflash_anchor_seed(43, **base)


def test_anchor_seed_repeats_for_identical_coordinates():
    # Every Ulysses SP rank re-derives this value and must agree, or the ranks would
    # select different anchor sets and desync.
    args = dict(global_step=5, data_parallel_rank=1, micro_batch_index=2)
    assert dflash_anchor_seed(42, **args) == dflash_anchor_seed(42, **args)


def test_anchor_seed_is_collision_free_over_a_run():
    seeds = {
        dflash_anchor_seed(42, global_step=step, data_parallel_rank=rank, micro_batch_index=micro)
        for step in range(20)
        for rank in range(8)
        for micro in range(16)
    }
    assert len(seeds) == 20 * 8 * 16


def test_rollout_and_anchor_domains_do_not_collide():
    # Same coordinates, different consumers.
    rollout = rollout_request_seed(42, global_step=1, prompt_index=2, rollout_index=3, validate=False)
    anchor = dflash_anchor_seed(42, global_step=1, data_parallel_rank=2, micro_batch_index=3)
    assert rollout != anchor


# --------------------------------------------------------------------------- #
# Engine-side anchor seed counter                                              #
# --------------------------------------------------------------------------- #


class _FakeDFlashEngine:
    """Minimal stand-in for the engine state ``_next_dflash_anchor_seed`` reads."""

    def __init__(self, anchor_seed, dp_rank=0):
        self.module = types.SimpleNamespace(_dflash_cfg=types.SimpleNamespace(anchor_seed=anchor_seed))
        self._dp_rank = dp_rank

    def get_data_parallel_rank(self):
        return self._dp_rank

    def next_seed(self, step):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        micro_batch = TensorDict({}, batch_size=[])
        assign_non_tensor(micro_batch, dflash_anchor_seed_step=step)
        return FSDPEngineWithLMHead._next_dflash_anchor_seed(self, micro_batch)


def test_engine_anchor_seed_is_none_when_unconfigured():
    # Default config must keep the pre-existing unseeded broadcast path.
    assert _FakeDFlashEngine(anchor_seed=None).next_seed(step=1) is None


def test_engine_anchor_seed_walks_micro_batches_within_a_step():
    engine = _FakeDFlashEngine(anchor_seed=42)
    step_1 = [engine.next_seed(step=1) for _ in range(6)]
    assert len(set(step_1)) == 6

    # The counter spans every mini-batch pass of a step, then restarts on the next.
    step_2 = [engine.next_seed(step=2) for _ in range(6)]
    assert not set(step_1) & set(step_2)


def test_engine_anchor_seed_replays_across_runs_and_splits_across_ranks():
    def run(dp_rank):
        engine = _FakeDFlashEngine(anchor_seed=42, dp_rank=dp_rank)
        return [engine.next_seed(step=step) for step in (1, 1, 2, 2)]

    # Two runs of the same config supervise the same draft positions.
    assert run(dp_rank=0) == run(dp_rank=0)
    # Different DP ranks hold different samples, so they must not share a draw.
    assert not set(run(dp_rank=0)) & set(run(dp_rank=1))
