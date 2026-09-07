## Launch scripts
- drafter SFT  
  - `examples/rl_spec/collect_sft_dataset/run_sft_regeneration.sh`: reproduce SFT dataset following DFlash paper.
  - `examples/rl_spec/*.sh`: SFT MTP/DFlash drafters from scratch
  - `merge_model.sh`: convert ckpt shards into hf safetensors.
- geo3k
  - `examples/rl_spec/geo3k/run_*.sh`: sync trainer, reference: `examples/grpo_trainer/run_qwen3_5_35b_a3b_veomni.sh`
  - `examples/rl_spec/geo3k/fully_async_run_*.sh`: fully async trainer, reference: `verl/experimental/fully_async_policy/shell/geo3k_qwen3vl_30b_a3b_fsdp2_32_32.sh` 
- DAPO w/o dynamic sampling  
  - `examples/rl_spec/dapo/run_*.sh`: sync trainer, reference `examples/ascend_extras/grpo_trainer/run_qwen3_next_80b_fsdp.sh`

## Drafter sequence parallelism (`dflash_sp_mode`)

Every recipe above takes `dflash_sp_mode` (`DFLASH_SP_MODE` in the DAPO and `examples/sft/dflash`
scripts), which selects how the draft attention is parallelized inside the Ulysses group. It only
has an effect when the drafter trains (`dflash_train=True`) under `ulysses_parallel_size > 1`; the
four modes are numerically equivalent and need no other config, since the drafter already runs on
FlexAttention. They trade communication against redundant per-rank compute and memory:

| mode | context | draft queries | pays |
| --- | --- | --- | --- |
| `cfp` (default) | all-gathered up front | partitioned over the group | the context gather, and every rank's key projection over the whole sequence |
| `usp` | stays sharded | all-to-all to head-sharded | 8x the elementwise key work (the GQA ratio) and the largest wire volume |
| `ring` | rotates hop by hop | held by every rank | `t-1` context hops, and a load skew that follows where the anchors sit |
| `split_kv` | stays put | all-gathered, then reduce-scattered | `t-1` query hops -- cheap exactly when the queries are few |

**Which to pick is decided by one ratio:** `r = (context tokens per GPU) / (draft queries in the
micro-batch)`, where the query count is `micro_batch_size * num_anchors * block_size`. Measured on
8 GPUs with the 9B drafter's geometry, drafter forward+backward in ms and peak GiB:

| `r` | ctx/GPU | `Q` | `cfp` | `usp` | `split_kv` |
| --- | --- | --- | --- | --- | --- |
| 0.16 | 10k | 65536 | **1443** / 15.2 | 1573 / 17.0 | 2223 / 22.8 |
| 0.5 | 8k | 16384 | 636 / 8.2 | **584** / 8.1 | 1018 / 7.7 |
| 1 | 16k | 16384 | 1065 / 13.5 | **988** / 12.5 | 1088 / 9.6 |
| 2 | 32k | 16384 | 1895 / 24.0 | 1631 / 21.3 | **1324** / 13.3 |
| 16 | 32k | 2048 | 1929 / 22.4 | 1118 / 19.0 | **758** / 9.3 |

So `split_kv` crosses over between `r = 1` and `r = 2` and then pulls away -- 19% under `usp` at
`r = 2`, 32% at `r = 16`, and 55% on 32 GPUs at `r = 32` -- while below `r = 1` it is the worst
choice, because it gathers queries that outnumber the context it holds. It is also the lowest peak
allocation at every point, which is often the reason to use it. `ring` is worth trying only when
even that does not fit: it holds one hop's keys rather than a gathered set, and was the only mode
to fit 64k tokens/GPU on 8-way groups.

The two recipe families sit on opposite sides of the crossover, which is why the default stays
`cfp` everywhere:

- **RL co-train** (`geo3k/`, `dapo/`): a 2k prompt plus an 8k response with 512 anchors makes
  nearly every response token a draft query, so `r ~ 0.16` at `mbs=8, sp=8`. Keep `cfp`.
- **Drafter warmup SFT** (`run_qwen3_5_35b_a3b_dflash_warmup_veomni.sh`): 64k-token samples at
  `mbs=8, sp=4` give 131k tokens/GPU against the same 65536 queries, so `r = 2` -- `split_kv` is
  ~19% faster there and roughly halves the draft-side peak. Not the default only because it has
  not yet run a full warmup job end to end.

`examples/rl_spec/profiling/README.md` has the cost model behind this, and
`bench_draft_sp.py --modes cfp,usp,ring,split_kv` reproduces the table for another geometry.
