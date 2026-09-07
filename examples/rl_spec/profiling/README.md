# DFlash drafter: sequence-parallelism benchmark

Measures what each of the DFlash drafter's four sequence-parallel patterns actually
costs, on 32 GPUs (4 nodes x 8), across Ulysses sizes 2 / 4 / 8 / 16, packed lengths from
64k to 1M tokens per micro-batch, and micro-batch sizes 1 / 2 / 4. Each point is a 25-step
run whose last fifteen steps are measured. See [Which pattern should win, and
when](#which-pattern-should-win-and-when) for what the cost model predicts and
[Results](#results) for what the sweep found.

**CFP** (`model.dflash.sp_mode=cfp`, the default) all-gathers the packed context so
every rank holds the full sequence and only the draft blocks are partitioned. No
collective runs inside the draft forward/backward, but the context all-gather and
the context K/V projection are paid once per rank.

**USP** (`model.dflash.sp_mode=usp`) leaves the context sequence-sharded as the base
model produced it and shards the blocks the same way, so every per-token op costs
`1/sp`. Two all-to-alls inside the draft attention switch the shard dimension
between sequence and attention head. The trade is communication against the
redundant per-rank context K/V projection, which is why the winner is expected to
depend on both the sequence length and the group size.

**Ring** (`model.dflash.sp_mode=ring`) keeps the context shard where the base model left
it and rotates the K/V around the group, merging each hop's partial attention by
log-sum-exp. Per-layer traffic is one shard per hop, and it never holds more than one
hop's keys -- the lowest peak of the four -- but it pays launch and P2P latency `sp`
times per layer. It is here as the baseline the other sharded patterns are measured
against.

**Split-KV** (`model.dflash.sp_mode=split_kv`) moves the queries instead: it all-gathers
the draft hidden states so every rank holds all queries, attends them against its own
key shard, and merges the partials once. Per-layer traffic is set by the query count,
which is `num_anchors * block_size` and independent of the context length, so it is the
pattern whose cost grows slowest as the context does. `sp_patterns.rebalance_split_kv_context`
redeals the shards by attention cost first, because anchors only sit on response tokens
and a rank holding prompt is read by every query while one holding the tail is read by
almost none.

All four are numerically equivalent -- `tests/models/test_dflash_sp_patterns.py` pins
that the SP-reduced gradients and metrics match CFP, and the full-model check in
`local_4b_sp_check.sh` reproduces the same first-step loss to four decimals across the
four modes -- so this is purely a performance question.

## Which pattern should win, and when

The drafter's attention couples `Q` draft queries to `S` context keys, where
`Q = mbs * num_anchors * block_size` is fixed by the sampling budget and `S` is the packed
context. `Q` does not grow with `S`, and that asymmetry is the whole argument: the patterns
differ in which of the two they move, and in how many ranks pay for it.

Per draft layer, per rank, for the 35B drafter (8 layers, hidden 2048, 32 query heads x 128,
4 key/value heads) on a group of `t` ranks:

| | bytes moved per layer | collective | attention FLOPs | key norm + RoPE `(row x head)` | replicated compute |
| --- | --- | --- | --- | --- | --- |
| `usp` | `16384 * (Q + S) / t` | all-to-all | `Q * S / t` | `(S + Q) * 32/t` | none |
| `ring` | `2048 * S * (t-1) / t` | point-to-point ring | `Q * S / t` | `(S + Q)/t * 4` | none |
| `split_kv` | `12544 * Q * (t-1) / t` | all-gather + reduce-scatter | `Q * S / t` | `(S + Q)/t * 4` | `o_proj` over all `Q` |

The attention itself costs the same on all three: each rank sees every query against `1/t`
of the keys (split-KV, ring) or every key on `1/t` of the heads (Ulysses). So the ranking is
decided entirely by the other three columns, and each of them scales with `S` for Ulysses
and with `Q` for split-KV. **That is the whole result: the ratio**

```
r = (S / t) / Q        # context tokens per GPU, per draft query
```

**is the axis, and split-KV's advantage grows monotonically along it.**

**Bytes.** Split-KV crosses Ulysses at `16384 * (Q + S) / t > 12544 * Q * (t-1) / t`, i.e.
`S > Q * (0.77 * t - 1.77)` -- `r > 0.6` at `t=8`, `r > 0.33` at `t=4`, always at `t=2`.
Ulysses' factor of `16384` is why the crossover is this early: 4 key/value heads do not
divide the group size, so `usp.py` replicates K/V up to the 32 query heads before the
all-to-all and moves eight times more key/value bytes than the model has. Ring moves the
least of the three at `t=8` and about twice Ulysses at `t=16`, and its keys stay compact
because it never needs a head-sharded layout.

**Elementwise work, which is the term that actually decides it inside one host.** Over
NVLink Ulysses' extra volume is nearly free, so the byte crossover above is not what one
measures. The `key norm + RoPE` column is: Ulysses switches to head-sharding *after* the key
projection, so every rank runs k_norm and RoPE over the **whole** packed sequence, at
`32/t` heads because that is its shard; ring and split-KV run them over `1/t` of the sequence
but at the model's own 4 key/value heads. The `1/t` and the `32/t` cancel, and what is left is
the GQA ratio: **Ulysses does `n_heads / n_kv = 8` times the elementwise key work, at every
group size.** `draft_kv_elem_rows_m` measures exactly this, and the first arms of run 28 read
8.42M against 1.05M per step at `sp=8`, `S=256k` -- 8.00x, as predicted. It is pure memory
traffic that no collective overlaps, and it is why Ulysses' step time barely responds to `Q`:
from `Q = 8192` down to `Q = 1024` at a 32k-per-GPU context the drafter goes 2834 -> 1393 ms
for Ulysses but 2580 -> 829 ms for split-KV.

**Balance, which is the one thing that favours Ulysses.** Sharding by head is inherently even
-- every head sees every key -- while sharding by sequence is not, because anchors only sit on
response tokens: the rank holding the prompt is read by nearly every query and the rank holding
the tail by almost none. `draft_attn_tiles_m_imbalance_pct` prices that, as the busiest rank's
score tiles over the group mean, and the first arms of run 28 read 2.4% for Ulysses against
46.8% for ring at the same point. Split-KV is the pattern that can do something about it, and
does: `rebalance_split_kv_context` redeals the context shards by attention cost rather than by
length, which is why it carries ring's byte profile without ring's skew.

**What split-KV pays, and why it is now small.** Everything beyond its collectives is
proportional to `Q`, because a rank touches all `Q` queries while owning `Q/t`. Three of the
four such terms have been removed: q_proj/q_norm/RoPE now run before the gather (once per
query in the group instead of once per rank, at the cost of the wider gather in the table --
`n_heads * head_dim` instead of `hidden_size`, a trade that wins by ~4x inside a host and
would lose across hosts), the merge epilogue is one fused pass in each direction instead of
five and eight (`merge_kernels.py`), and the masks, RoPE rows and key descriptors are built
once per step rather than once per layer. What remains is `o_proj`, applied to each rank's
weighted partial before the reduce-scatter so the reduction moves `h` per token instead of
`n_heads * head_dim`; at `Q = 8192` that is ~1.1e12 replicated FLOPs per step, single-digit
milliseconds.

Measured on one node at `t=8` with the 35B drafter geometry
(`local_splitkv_ab.sh`, drafter forward+backward, ten iterations):

| `S/t` | `Q` | `r` | usp | ring | split_kv | split_kv vs usp |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 8192 | 4 | 2834 ms | 3816 ms | 2580 ms | **-9%** |
| 32768 | 2048 | 16 | 1535 ms | 2207 ms | 1135 ms | **-26%** |
| 32768 | 1024 | 32 | 1393 ms | 1925 ms | 829 ms | **-41%** |
| 49152 | 1024 | 48 | 2265 ms | 2094 ms | 1010 ms | **-55%** |

So split-KV wins inside a single host from about `r = 4` and reaches 2.2x by `r = 48`, and
the honest reading of the two knobs is that they are the same knob: doubling the context per
GPU and halving the query count move `r` identically.

Run 28 confirmed this on 32 GPUs, and beat it -- the cluster's exposed FSDP and expert-parallel
collectives contend with Ulysses' all-to-all for the same links, which the bare drafter does
not show. Drafter forward+backward at `t=8`, 32k tokens/GPU, moving only `num_anchors`:

| `r` | `Q` | usp | ring | split_kv | split_kv vs usp | step |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 8192 | 1112 ms | 1502 ms | 948 ms | **-14.7%** | -1.7% |
| 8 | 4096 | 775 ms | 948 ms | 544 ms | **-29.9%** | -2.5% |
| 16 | 2048 | 596 ms | 643 ms | 336 ms | **-43.6%** | -3.4% |
| 32 | 1024 | 537 ms | 533 ms | 241 ms | **-55.1%** | -3.5% |

The step column is small because the frozen base model's forward is 88-95% of the step at these
lengths; where the drafter is a larger share the same win is worth proportionally more.

**The group size cuts the other way from what one would guess.** At a fixed `r = 16` the win is
-43.6% at `t=8`, -13.5% at `t=4` and -10.2% at `t=2`. Ulysses keeps `32/t` attention heads per
rank, and a 4-head kernel over a 256k sequence is much less efficient than a 16-head one over
64k -- so the single-host group size that was expected to protect Ulysses is where it loses
most, and split-KV's advantage does not depend on crossing a host boundary after all.

**Memory sets the ceiling, and it is a `S/t` ceiling.** Peak allocation is dominated by the
base model's activations, which scale with context tokens per GPU: ~34 GiB at 32k/GPU and
~51 GiB at 64k/GPU of the 80 GiB card, with the remainder going to parameters -- and veomni
shards those over `world_size / t`, so a *larger* Ulysses size leaves *less* room, which is
why runs 27 and 28 fit 64k/GPU at `t=4` but OOMed at `t=8`. Among the patterns split-KV has
much the lowest *draft-side* peak (4.6-6.6 GiB against Ulysses' 14.5-21.2 in the table above,
since Ulysses holds all `Q` queries at full heads plus the whole sequence's keys), and the
fused epilogue cut it a further 8-23% by never materialising the intermediate weighted
partial. That does not carry straight through to the step, because the base model dominates:
run 28 measured split-KV 10-17% under Ulysses at `t=8` but within 3% of it at `t=4` and `t=2`,
and at 64k/GPU on `t=8` **ring is the only pattern that fits at all** -- it holds one hop's
keys where the others hold a gathered set, and there NCCL could not get its own buffers.
So the draft-side saving buys headroom at the group size where headroom is scarcest, and the
absolute ceiling still belongs to ring.

**Under eager masks the ceiling mattered more than the ranking**, which is history now but
explains runs 13-25. The mask was a transient dense `(query, key)` grid at 9.3 bytes per
pair, and Ulysses' was `t` times larger than split-KV's and `t²` larger than ring's, because
its all-to-all leaves every rank holding every query and so every rank masks the whole
context: 20.9 GiB at `Q = 16384` against 128k, 39.5 GiB against 256k, not shrinking with the
group size. `flex_mask_arith` removes it (18 MiB, 2.6 ms, no compile), so the patterns are
now priced against each other with nothing subsidising the sharded ones.

## Running

`run_sp_sweep.sh` runs the whole matrix as one job and prints the comparison table.
It pairs each point's CFP and USP arms back to back, so a slow node or a noisy
neighbour perturbs both arms instead of biasing one, and it orders points cheapest
first so rows land early and the memory-hungry ones come last. A point that fails
(OOM, at long sequence x small Ulysses size) is recorded and the sweep continues.

```bash
# the default cross product: usp/ring/split_kv x sp {8,4,2,16} x {32,64,128,256}k
bash examples/rl_spec/profiling/run_sp_sweep.sh

# an explicit, ordered grid of sp:packed_len:micro_batch points
points="16:262144:2 16:262144:1 8:131072:2" bash examples/rl_spec/profiling/run_sp_sweep.sh

# a slice of the cross product
seq_lens="131072 262144" usp_sizes="8 4" mbs_list="1 2" bash examples/rl_spec/profiling/run_sp_sweep.sh
```

Prefer `points` when the grid is not a full cross product. It runs in the order given, which
matters on a managed cluster: three consecutive runs of this sweep were ended by a platform
restart three to four hours in, and a restart begins the grid again, so the arms that decide
the question have to come first.

A point is three numbers, and they set the two quantities the comparison turns on:

* `total_seq_len / usp_size` is the **context a rank holds**. `total_seq_len` is the
  **packed** length of a micro-batch, which the dataset divides into
  `micro_batch_size_per_gpu` samples whose position ids each restart at zero.
* `micro_batch_size_per_gpu * num_anchors * block_size` is the **drafter's query count**.
  Anchors are per sample, so with `num_anchors` held at 512 the micro-batch is the only knob
  that moves it -- and it moves nothing else, since context tokens per GPU stay
  `total_seq_len / usp_size` however the micro-batch is divided.

So holding `(usp_size, total_seq_len)` and halving the micro-batch halves the query count and
changes nothing about the base model's work, which is the cleanest available test of the
ratio between the two. `run_dflash_sp_profiling.sh` refuses a point whose samples outrun the
base model's position range (262144 for Qwen3.5), because RoPE is computed from the position
ids rather than looked up and would otherwise extrapolate silently -- which caps a
single-sample micro-batch at 256k.

`usp_sizes` reaches 16, which is a group of two hosts rather than one: inside a node NVLink
hides the difference between Ulysses moving `O(context/sp)` per layer over an all-to-all and
split-KV moving `O(queries)` over an all-gather, and crossing the boundary is what exposes
it. It is also the shape with the fewest FSDP shards, since veomni shards parameters over
`world_size / ulysses_size`.

**Every arm builds the attention mask eagerly**, and deliberately so.
`model.dflash.flex_mask_compile` builds the identical BlockMask under `torch.compile` without
materializing the dense grid, but it needs one compile per `(query, key)` shape -- and an RL
rollout has no fixed one, since its packed lengths vary batch to batch. Measuring the
compiled build would therefore rank the patterns under a condition the target workload cannot
supply. The dense grid is part of the cost here, and it is not evenly shared; see the mask row
of the table below.

Each `sp{N}_seq{L}k_{mode}.sh` is a single point, for running one configuration on its
own. They all delegate to `run_dflash_sp_profiling.sh`, which holds the shared
configuration.

```bash
bash examples/rl_spec/profiling/sp4_seq64k_usp.sh
model_path=/path/to/model total_training_steps=30 bash examples/rl_spec/profiling/sp4_seq64k_cfp.sh
```

Compare a pair with the same `sp{N}_seq{L}k` prefix; everything except `sp_mode` is
held fixed between them. `summarize_sweep.py <results_dir>` rebuilds the table from
the logs at any time, including while the sweep is still running.

### How the job is launched (`launcher=auto`)

The trainer is an SPMD program, so it needs a launcher on **every** node. Which
mechanism supplies that depends on the job:

| `launcher` | when | what happens |
| --- | --- | --- |
| `torchrun` | this script is started on every node (`examples/sft/*` style jobs, single-node dev box) | plain `torchrun`, rendezvous from `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT` with `ARNOLD_*` fallbacks |
| `ray` | the trial owns a Ray cluster (Ray-on-Arnold) | `ray_torchrun.py` reserves whole nodes and runs one `torchrun` on each |

`auto` picks `ray` when a Ray cluster answers, else `torchrun`.

The `ray` path exists because a Ray-enabled trial runs the submitted entrypoint **once**,
as the Ray job driver: it executes on one pod while the others only host raylets. A bare
`torchrun --nnodes=4 --node_rank=$ARNOLD_ID` there starts 8 of the 32 ranks and hangs in
rendezvous. `ARNOLD_ID` is also the wrong rank source, because Ray-on-Arnold splits the
allocation into a `head` role and a `worker` role and `ARNOLD_ID` restarts at 0 in each,
so the head pod and worker-0 would both claim `node_rank=0`.

`ray_torchrun.py` uses Ray only as a fan-out fabric:

* a `STRICT_SPREAD` placement group holding every GPU of each node, which both guarantees
  one bundle per distinct node and stops another Ray task from taking GPUs mid-measurement;
* a probe task per bundle reports its node id, address and Arnold env, so ranks and the
  master address come from the real placement rather than from assumptions;
* `node_rank` is the bundle index and `MASTER_ADDR` is bundle 0's Ray-reported address --
  the address Ray already uses for cross-node traffic here, so it is routable by
  construction, with no dependency on pod DNS or on `ARNOLD_WORKER_*_HOST` (which does not
  span roles);
* `CUDA_VISIBLE_DEVICES` is dropped from the child environment. Ray would otherwise
  renumber the devices it assigned, changing the `LOCAL_RANK -> device` mapping and NCCL's
  topology view; clearing it keeps the measured configuration identical to a bare
  `torchrun`, which is what makes the two launch paths comparable.

The training processes are ordinary `torchrun` children, so Ray is not in the data path.

Two failure modes are worth knowing about. `MASTER_PORT` must be one the trial actually
opened: 29500 and the range around it are reserved in the Arnold pod netns, where a bind
either fails outright or succeeds locally while staying unreachable from peers -- which
surfaces as a rendezvous timeout, not an error. The launcher prefers an Arnold-allocated
port, logs which one it took, and warns when it has to guess. And because loading a 35B MoE
takes minutes before the first collective, the sweep runs `rendezvous_smoke_test.py` first:
32 ranks, one all-reduce, about a minute, so a launch problem costs a minute instead of a
model load. The sweep refuses to start if it fails.

## What is held fixed

Real corpora have long-tailed sequence lengths, so per-step cost would mix the
thing being measured with whichever rows the shuffler drew. These runs use
`SyntheticSFTDataset` instead: every step processes exactly `total_seq_len` tokens
per DP rank as a single sample, with a 25% prompt / 75% response split. The rows are
otherwise indistinguishable from real ones -- same keys, dtypes and packed layout -- so
the measured cost is the real cost.

`num_anchors` stays at the production 512 and `block_size` at 16, which is what makes the
micro-batch a clean axis for the drafter's query count rather than a confound. Raising the
micro-batch does raise the drafter's workload -- that is the point of varying it -- but it
costs no base-model work: context tokens per GPU are `total_seq_len / sp` regardless of how
the micro-batch is divided, so the base forward is the control that should not move.

The query count also sets a memory ceiling, because the eager mask build materializes the
whole `(q_len, kv_len)` grid at 9.3 bytes per pair, and under USP that lands on every rank:
its all-to-all leaves each rank holding every query, and the mask spans the global block list
rather than a shard. A micro-batch of 8 at 512 anchors asked for 40 GiB and OOMed at every
Ulysses size while CFP survived on its `1/sp` slice. This is the wall discussed above, and it
is why the grid treats "does Ulysses fit at all" as one of the measurements.

The batch size is derived so that each DP rank runs exactly one micro-batch per
step (`train_batch_size = 32 / sp`), which keeps the step-level and
micro-batch-level numbers describing the same unit of work at every Ulysses size.

## What is reported

`trainer.perf_profile_steps=[10..19]` arms the probe in `verl/utils/perf_profiler.py` on
the last ten steps of a 20-step run. Kernel autotuning, `torch.compile` and JIT shape
specialization all settle over the first steps, so a step-0 measurement is not the steady
state; the sequence length is fixed by construction here, so nothing should recompile
after those first steps and a spike inside the window is a signal that something is wrong.
Ten steps rather than three because a single step cannot tell a steady state from a stall
-- `summarize_sweep.py` takes the median and reports the spread as the run's noise floor.

The metrics form a partition of the step, so the parts can be trusted to add up:

| metric | meaning |
| --- | --- |
| `perf/step_time_ms` | whole optimizer step: zero_grad + every micro-batch fwd/bwd + optimizer |
| `perf/base_forward_time_ms` | the base policy forward, drafter branch excluded |
| `perf/drafter_forward_time_ms` | the drafter branch: context gather, draft forward, loss |
| `perf/base_backward_time_ms` | the base backward (~0 under `freeze_base=True`) |
| `perf/drafter_backward_time_ms` | the drafter's backward subgraph |
| `perf/optimizer_time_ms` | optimizer step alone |
| `perf/unattributed_time_ms` | whatever the step contains beyond the five above |
| `perf/drafter_time_ms`, `perf/drafter_share_pct` | drafter fwd + bwd, and its share of the step |
| `perf/mem_peak_allocated_gb` / `perf/mem_peak_reserved_gb` | peak GPU memory over the step, worst rank |
| `perf/step_imbalance_pct` | how far the slowest rank is ahead of the average |

Four properties make these numbers comparable across configurations:

* **Device time.** Every region brackets itself with `torch.cuda.synchronize()`, so a
  region's time is work done rather than kernels enqueued. The drafter's *backward* cannot
  be bracketed -- it is a subgraph inside one opaque `loss.backward()` -- so it is timed
  with a pair of CUDA events: one on the draft loss, one on the last draft parameter to
  receive a gradient.
* **The drafter's collectives count as the drafter's.** The timed drafter region opens
  before CFP's context all-gather, not at the draft forward. That gather is what CFP buys
  its collective-free draft attention with; leaving it in the base forward would make the
  two schemes look identical where they differ most.
* **Rank-aligned regions.** Region boundaries are barriers (on a CPU/gloo group, so they
  never reorder the model's own NCCL traffic). Without them, ranks drift across step
  boundaries and whichever region holds the next collective absorbs the wait -- a rank that
  entered the step early reports both a longer step *and* a longer drafter region. That
  artifact is large (it produced 3-6x phantom spikes in the drafter forward at three points
  of an earlier sweep, on steps whose real wall clock was unchanged) and it is easy to
  misread as a late recompile.
* **One rank's breakdown.** Timers are reduced by finding the rank with the largest step
  time and reporting *its* whole vector, so the parts belong to one rank and sum to the
  step. Reducing each timer independently with MAX -- the obvious thing to do -- yields a
  breakdown that belongs to no rank and whose parts can exceed the whole. Memory peaks are
  still MAX-reduced, since there the worst rank is the binding constraint.

When the probe is not armed it costs one module-global read and a branch per
instrumentation site, so it is safe to leave the config knob in a production run.

### Why a step here is ~2 s and a production SFT step is ~15 s

Both, deliberately: a step in this sweep is **one micro-batch per rank**
(`train_batch_size = 32 / sp`) and `freeze_base=True` means the base model **only
forwards** -- there is no base backward, which a production run pays at roughly twice its
forward. A real run also accumulates several micro-batches per step. So a step here is one
unit of drafter work with nothing amortized over it, which is what makes the drafter share
of the step an upper bound rather than a number that shrinks with the batch size.

`profile=1` additionally turns on `torch.profiler` chrome traces, but tracing
perturbs the step times this sweep exists to measure; use it only to explain a
number kernel by kernel, not to produce one.

## Results

Qwen3.5-35B-A3B on 4x8 A100-80GB, four samples per micro-batch of 128 anchors each,
medians over the fifteen measured steps, **with the mask built eagerly** -- see the last
finding below, which is why. `draft ms` is the drafter's forward plus backward, the only phase
these patterns govern; `Δ` is against USP at the same point. OOM means the point did not fit.

| point | tok/GPU | USP draft | ring draft | split-KV draft | Δ split-KV | USP GiB | split-KV GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sp8·128k | 16k | 358.8 | 466.2 (+29.9%) | **287.0** | **-20.0%** | 26.8 | 21.9 (-18.0%) |
| sp4·128k | 32k | 452.3 | 536.4 (+18.6%) | 457.6 | +1.2% | 35.0 | 32.4 (-7.4%) |
| sp2·128k | 64k | 805.4 | 812.1 (+0.8%) | **786.7** | **-2.3%** | 56.5 | 51.8 (-8.3%) |
| sp8·256k | 32k | OOM | 678.0 | **423.8** | — | OOM | 31.6 |
| sp4·256k | 64k | OOM | 805.4 | **712.7** | — | OOM | 51.2 |
| sp8·512k | 64k | OOM | **1101.4** | OOM | — | OOM | OOM |

Everything at 1M, every sp=2 point past 128k, and the rest of 512k ran out of memory in all
three patterns.

**Split-KV is the pattern to use, and its advantage is a function of the group size.** At
sp=8 it takes 20% off the drafter and 18% off peak memory, which is a 2.5% end-to-end step
win and drops the drafter from 13.3% of the step to 10.9%; most of the gain is in the forward
pass (99.6 ms against USP's 158.5), where the avoided all-to-all lives. At sp=4 and sp=2 the
two are within noise, because a rank there already holds most of the context and there was
little communication to avoid. The redeal is what makes this hold: without it the same point
spread flex attention 144 ms to 21 ms across the eight ranks, and a step ends when its
slowest rank does.

**Ring is correct and slower, but it has the lowest ceiling of anything here.** Its penalty
tracks the hop count -- 29.9% at sp=8, 18.6% at sp=4, 0.8% at sp=2 -- and it is the only
pattern that fits sp8·512k, because it holds one hop's keys at a time while split-KV holds a
whole shard plus every query's partials.

**USP's ceiling is the mask, and only a static shape can remove it.** `create_block_mask`
evaluates the mask over the whole query x context grid before reducing it to the per-block
occupancy FlexAttention consumes, at 9.3 bytes per query-key pair. USP pays it hardest -- its
all-to-all leaves every rank holding every query, so every rank builds over the *global*
context -- and at 8192 draft query rows the transient is 10.6 GiB at a 128k context and 20.6
GiB at 256k, for a block mask that occupies under 0.01 GiB once built.

`model.dflash.flex_mask_compile` builds it under `torch.compile` instead, which fuses the two
and never writes the grid. The BlockMask is bitwise identical
(`tests/models/test_dflash_sp_patterns.py`) and costs about 2 MiB, and with it USP becomes the
fastest and leanest pattern over most of this grid: in the 8-GPU drafter benchmark at 16384
query rows it went from 13.30 to 1.99 GiB and 287.6 to 173.4 ms at a 64k context, and at 256k
from OOM to 403.3 ms at 4.61 GiB against split-KV's 540.9 ms.

That is a real option for a fixed-shape workload such as packed SFT, and it is not one for RL.
Compilation is per `(query, key)` shape, and an RL rollout's packed lengths vary batch to
batch: every new shape pays a compile, and `torch._dynamo` gives up after `recompile_limit`.
That is why runs 13-25 measured the eager build only.

**`model.dflash.flex_mask_arith` removes the grid without compiling anything**, which makes it
the option RL can actually use. The mask is structured -- a draft block attends a contiguous
*absolute* range `[start, anchor)` of the context plus its own draft keys -- so a 128x128
tile's occupancy is an intersection of intervals, and the whole BlockMask follows from
arithmetic over `n_query_blocks x n_kv_tiles` instead of an evaluation over `Q x S` pairs. The
result is bitwise identical, on every key layout the patterns produce
(`tests/models/test_dflash_sp_patterns.py`).

Measured per build at 8192 draft queries against a 128k context, each arm in a fresh process
with private inductor and Triton caches, one build per step as `_masks` reuses it across
layers:

| build | compiles | compile time | steady build | peak |
|---|---|---|---|---|
| eager | - | - | 38.7 ms | 10.86 GiB |
| compiled, bucketed to 4096, `dynamic=False` | 2 | 23.8 s | 3.67 ms | 0.002 GiB |
| compiled, `dynamic=True` | 1 | 6.7 s | 19.9 ms | 0.002 GiB |
| arithmetic | 0 | 0 | 2.58 ms | 0.018 GiB |

Compiling removes the *materialization* but keeps the per-pair *evaluation*, which is why the
`dynamic=True` build still scales as `Q*S` at roughly half eager's constant. The arithmetic
build removes the pairs, so it is flat in the shape: 2.5-2.7 ms across `Q` 8192-16384 and
contexts 16k-131k, where eager runs 11.2-76.4 ms and 2.1-22.8 GiB. Runs after 25 use it, and
the sweep can price a point both ways with `flex_mask_arith=0`.

## Where results go

`run_sp_sweep.sh` writes to `results_dir`, a timestamped directory that defaults to node-local
disk under `/opt/tiger/dflash_sp_profiling/`. Each point leaves a `dflash_prof_*.log` and a
`*_nodes/` directory with one log per node; the sweep leaves `sweep_status.tsv` (per-point
ok/FAILED and wall-clock) plus `summary.txt`.

Durability comes from **the trial log**, not from that directory. Arnold wipes node-local disk
when the trial stops, so the sweep prints everything worth keeping to stdout, which the platform
retains: the per-point status, one line per measured step with the step / drafter / memory
metrics, and the full comparison table at the end. The full per-point logs stay local because
they are tens of thousands of lines each.

After the summary is printed, the results are copied to
`/mnt/hdfs/__MERLIN_USER_DIR__/dflash_sp_profiling/<timestamp>/` on a best-effort basis, in the
background and never waited on. This ordering is deliberate. That mount previously *was* the
default `results_dir`, which put a network filesystem on the critical path: when it wedged, the
`mkdir -p` at sweep start blocked in an uninterruptible wait -- no signal could clear it, the
stuck process outlived the run that spawned it, and the trial log said nothing at all because
every point's output was being redirected into that unreachable directory. Set `results_dir=`
to override (including back to an HDFS path) or `mirror_to_hdfs=0` to skip the copy.

Note that `model_path` / `dflash_draft_path` still default to the same mount, so a sweep cannot
run while it is unavailable regardless of where results go; point them at a healthy path if that
happens. Per-step metrics also go to wandb under project `dflash_sp_profiling`, one run per
point.
