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
"""Time the draft-attention SP patterns on one node, without the base model.

The cluster sweep measures the drafter inside a real training step, which makes a
surprising number hard to trust: the base forward dominates the step, the ranks have to be
barriered to be comparable, and a suspicious result costs a multi-hour rerun to re-examine.
The drafter is small enough to stand alone -- it only needs the base model's hidden states,
which are just an input tensor -- so this runs *only* the drafter, at the sweep's real
shapes, on however many local GPUs are given to ``torchrun``.

That makes two things possible that the sweep cannot do. Timings come from CUDA events
around the forward and the backward separately, with no base model to hide behind. And the
same total context can be run at several Ulysses sizes, which is the measurement that
decides whether a pattern actually divides its work: a strategy that shards the context
should halve its per-rank time when the group doubles.

Usage:

    # one point
    torchrun --nproc_per_node=8 examples/rl_spec/profiling/bench_draft_sp.py --ctx 32768

    # where the time goes, per CUDA kernel category
    torchrun --nproc_per_node=8 examples/rl_spec/profiling/bench_draft_sp.py --ctx 32768 --profile
"""

import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

# verl is not installed into site-packages, and running this by path puts the script's own
# directory on sys.path rather than the checkout root -- so a launcher that does not export
# PYTHONPATH (ray_torchrun's per-node fan-out, for one) would fail on the next two imports.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from verl.models.transformers.dflash.dflash_model import DFlashDraftTransformer  # noqa: E402
from verl.models.transformers.dflash.online import dflash_train_forward  # noqa: E402

MASK_TOKEN_ID = 3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ctx", type=int, default=32768, help="total context tokens across the SP group")
    # A real job's width is set by the cluster and its SP size is a knob turned inside that
    # width, so the two are independent and dp_shard = world / sp is greater than one. Running
    # sp = world instead makes the drafter's FSDP shard group grow with the SP group, which
    # moves per-GPU weight memory and the all-gather's topology along the very axis the study
    # sweeps. Passing --sp separates them; 0 keeps the old behaviour for ad-hoc single-group runs.
    p.add_argument("--sp", type=int, default=0, help="ulysses/SP group size (0 = the whole world)")
    p.add_argument(
        "--modes",
        default="usp,ring,zigzag_ring,ringx1,split_kv_nobal,split_kv_zigzag,split_kv_dcp,split_kv",
        help="comma-separated dflash sp_modes; see verl/models/transformers/dflash/sp_patterns.py",
    )
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=4, help="also fills the mask cache and autotunes flex")
    # Defaults follow the sweep and the 35B drafter: 512 anchors of 16 tokens is 8192 draft
    # queries, which is the query count every pattern has to move or replicate.
    p.add_argument("--num-anchors", type=int, default=512)
    p.add_argument("--prompt-ratio", type=float, default=0.25, help="the sweep's synthetic_prompt_ratio")
    p.add_argument("--query-chunks", type=int, default=0, help="split_kv query groups (0 = library default)")
    p.add_argument("--samples", type=int, default=1, help="samples packed into --ctx (the sweep's micro-batch size)")
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--draft-layers", type=int, default=1)
    p.add_argument("--target-layers", type=int, default=2)
    # The MLP is the same in every mode, so getting it wrong only mis-sizes a constant
    # shared by all three -- but that constant sits in the denominator of every percentage
    # this benchmark reports, so it should be the real drafter's 6144 rather than 4x hidden.
    p.add_argument("--intermediate", type=int, default=0, help="MLP width (0 = 4x hidden)")
    # Small on purpose: the vocabulary projection and the cross-entropy are identical in
    # every mode, so a realistic vocabulary would only add a shared constant and shrink the
    # differences this benchmark exists to resolve.
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--profile", action="store_true", help="report CUDA time by kernel category")
    p.add_argument(
        "--breakdown",
        action="store_true",
        help="record the per-mode CUDA category split (attention/comm/gemm/...) into --json",
    )
    p.add_argument("--trace-dir", default="", help="with --profile, write rank 0's chrome trace here")
    p.add_argument(
        "--fsdp",
        default="off",
        choices=("off", "per_layer", "whole", "no_reshard"),
        help="FSDP2-shard the drafter as the trainer does (per_layer) or as proposed",
    )
    p.add_argument(
        "--veomni",
        action="store_true",
        help="run under a VeOmni parallel state, and take the SP group from its mesh",
    )
    p.add_argument(
        "--random-anchors",
        action="store_true",
        help="draw a fresh anchor set every iteration, as the trainer does",
    )
    p.add_argument(
        "--reserve-gb",
        type=float,
        default=0.0,
        help="hold this much resident memory, standing in for the base model and its optimizer",
    )
    p.add_argument(
        "--mask-compile",
        action="store_true",
        help="build the flex BlockMask under torch.compile (model.dflash.flex_mask_compile)",
    )
    p.add_argument(
        "--mask-arith",
        action="store_true",
        help="build the flex BlockMask by interval arithmetic (model.dflash.flex_mask_arith)",
    )
    p.add_argument("--json", default="", help="append one json line per (mode, sp) here")
    p.add_argument("--tag", default="", help="free-form label carried into the json (e.g. the sweep axis)")
    return p.parse_args()


def build_draft(args, device, dtype, fsdp_mesh=None):
    from transformers import Qwen3Config

    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=args.hidden,
        num_hidden_layers=args.draft_layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        intermediate_size=args.intermediate or 4 * args.hidden,
        vocab_size=args.vocab,
        max_position_embeddings=max(args.ctx, 4096),
        head_dim=args.head_dim,
        attention_dropout=0.0,
    )
    config.dflash_config = {"target_layer_ids": list(range(args.target_layers)), "mask_token_id": MASK_TOKEN_ID}
    config.num_target_layers = args.target_layers
    config.block_size = args.block_size
    config._attn_implementation = "flex_attention"
    config.flex_kernel_backend = "triton"
    draft = DFlashDraftTransformer(config).to(device=device, dtype=dtype)
    return shard_draft(draft, args, fsdp_mesh) if args.fsdp != "off" else draft


def shard_draft(draft, args, fsdp_mesh=None):
    """Wrap the drafter as the real trainer does, so its collectives interleave the same way.

    ``VeOmniEngine._dflash_shard_fn`` makes every draft *layer* its own FSDP2 unit over the
    combined shard-and-sequence mesh, resharding after the forward. That puts a parameter
    all-gather inside each layer -- between the layer's own SP collectives -- and a second one
    plus a gradient reduce-scatter in the backward. A drafter benchmark without it measures a
    pattern's collectives against an empty fabric, which is the one thing the cluster never
    offers. ``per_layer`` reproduces the trainer; ``whole`` and ``no_reshard`` are the two
    candidate fixes.
    """
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

    kwargs = {
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        ),
        "reshard_after_forward": args.fsdp != "no_reshard",
    }
    if fsdp_mesh is not None:
        kwargs["mesh"] = fsdp_mesh
    draft = draft.float()
    if args.fsdp in ("per_layer", "no_reshard"):
        for layer in draft.layers:
            fully_shard(layer, **kwargs)
    fully_shard(draft, **kwargs)
    return draft


def build_inputs(args, device, dtype, sp_size, sp_rank):
    """One packed sample of ``--ctx`` tokens, with the tail supervised.

    ``target_hidden`` is the only trace of the base model: the drafter consumes its hidden
    states, so a random tensor of the right shape exercises exactly the same code paths.
    """
    torch.manual_seed(1)
    nnz = args.ctx
    input_ids = torch.randint(0, args.vocab - 1, (nnz,), device=device)
    loss_mask = torch.zeros(nnz, dtype=torch.float32, device=device)
    if args.samples > 1:
        # Packing S samples into the same token budget makes every sample's prompt a fresh
        # "hot" region, because a block only ever reads its own sample's prefix. That turns
        # the context's cost profile from one ramp into S of them, which is what decides how
        # evenly a contiguous shard slices it -- so it is the knob the balance question turns
        # on. ``num_anchors`` is per sample, so pass ``--num-anchors`` divided by S to hold the
        # query count (and hence the replicated query-side work) fixed while it varies.
        seg = nnz // args.samples
        cu_seqlens = torch.arange(0, seg * args.samples + 1, seg, dtype=torch.long, device=device)
        for s in range(args.samples):
            loss_mask[s * seg + int(round(seg * args.prompt_ratio)) : (s + 1) * seg] = 1.0
        full, shard = _context(args, device, dtype, sp_size, sp_rank, nnz)
        return input_ids, loss_mask, cu_seqlens, full, shard
    # The sweep's SyntheticSFTDataset gives a prompt of ``prompt_ratio`` and supervises the
    # rest. The split matters to the sharded patterns, not just to the loss: anchors only land
    # on response tokens, so it decides how much of the context each query reads and therefore
    # how evenly the context shards out.
    loss_mask[int(round(nnz * args.prompt_ratio)) :] = 1.0
    cu_seqlens = torch.tensor([0, nnz], dtype=torch.long, device=device)

    full, shard = _context(args, device, dtype, sp_size, sp_rank, nnz)
    return input_ids, loss_mask, cu_seqlens, full, shard


def _context(args, device, dtype, sp_size, sp_rank, nnz):
    """The base model's hidden states: this rank's slice, and the whole thing only if asked.

    The sharded patterns consume the slice the base model's own SP forward would leave them,
    so only CFP needs the global tensor -- and at a 1M context that tensor is 20 GiB, which
    would decide the benchmark's memory before any pattern got to. Build it only when a
    non-sharded mode is in play, and generate each rank's slice from a rank-offset seed so the
    slices are still distinct without ever existing together.
    """
    width = args.target_layers * args.hidden
    if any(m == "cfp" for m in args.modes.split(",")):
        full = torch.randn(nnz, width, device=device, dtype=dtype)
        pad = (-nnz) % sp_size
        padded = F.pad(full, (0, 0, 0, pad)) if pad else full
        return full, padded.chunk(sp_size, dim=0)[sp_rank].contiguous()
    rows = (nnz + sp_size - 1) // sp_size
    gen = torch.Generator(device=device).manual_seed(1000 + sp_rank)
    return None, torch.randn(rows, width, device=device, dtype=dtype, generator=gen)


def timed_step(run, device):
    """One forward and one backward, timed separately on the device."""
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    ev[0].record()
    loss = run()
    ev[1].record()
    loss.backward()
    ev[2].record()
    torch.cuda.synchronize(device)
    return ev[0].elapsed_time(ev[1]), ev[1].elapsed_time(ev[2]), loss.detach()


def group_max(values, device, group=None):
    """Report the straggler: a step ends when its slowest rank ends.

    Left on the default group: with data parallelism the optimizer joins every rank, so the
    step a job actually waits for is the slowest of all of them, not the slowest of one SP
    group.
    """
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.tolist()


def group_imbalance_pct(value, device, group=None):
    """How far the slowest rank is above the average one, in percent.

    The number a load-balancing change is judged by, and the reason it has to be measured
    rather than derived: the group waits for its worst rank, so a pattern that hands one
    rank 60% more attention than its peers pays that 60% in full however fast its kernels
    are. Taken over measured time rather than over a cost model, so it includes whatever
    the model does not -- collective skew, allocator stalls, a straggling peer.

    Scoped to the SP group, because that is the partition the balancer decides. Reducing over
    the launch instead would fold in the spread *between* SP groups, which is not something
    any of these patterns controls.
    """
    n = dist.get_world_size(group=group)
    t = torch.tensor([value], dtype=torch.float64, device=device)
    worst = t.clone()
    dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group)
    total = t.clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
    mean = total.item() / n
    return (worst.item() / mean - 1.0) * 100.0 if mean > 0 else 0.0


def work_counters(run, device):
    """One instrumented iteration, for the analytic per-rank work counters.

    Runs the drafter once under :mod:`verl.utils.perf_profiler`, which is the same
    instrumentation the cluster sweep reads, so the tile counts, the wire volume, the
    balancer's planning time and the tile imbalance come out in the units the two harnesses
    share. Analytic rather than timed, hence noise-free: it says how much work a rank was
    *given*, which is what attributes a slow step to a skewed partition rather than to a
    slow kernel. Collective -- every rank must call it.
    """
    from verl.utils import perf_profiler

    perf_profiler.configure(steps=[0])
    perf_profiler.begin_step(0)
    try:
        loss = run()
        loss.backward()
    finally:
        del loss
        metrics = perf_profiler.collect(prefix="w")
        perf_profiler.configure(steps=None)
    keep = ("draft_attn_tiles_m", "draft_attn_tiles_m_imbalance_pct", "draft_plan_ms", "draft_comm_mb")
    return {k: metrics.get(f"w/{k}", 0.0) for k in keep}


CATEGORIES = (
    # (label, substrings) -- first match wins, so order matters.
    ("comm", ("nccl", "c10d")),
    ("attention", ("flex", "triton_", "attn", "attention")),
    ("gemm", ("gemm", "cutlass", "nvjet", "s16816", "wgrad", "dgrad", "sgemm", "ampere", "sm80", "sm90")),
    ("elementwise", ("elementwise", "vectorized_", "copy", "cat", "fill", "reduce", "index", "unrolled")),
)


def bucket(name):
    low = name.lower()
    for label, keys in CATEGORIES:
        if any(k in low for k in keys):
            return label
    return "other"


def profile_once(run, device, iters=2, trace_path=None):
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        # Shapes tell apart a pattern's identically-named collectives, and cost little.
        # Python stacks are left off deliberately: they add enough CPU time per event to
        # change what the trace measures -- a peer delayed in its own Python inflates this
        # rank's P2P wait, which is exactly the quantity ring is being judged on.
        record_shapes=trace_path is not None,
    ) as prof:
        for _ in range(iters):
            loss = run()
            loss.backward()
        torch.cuda.synchronize(device)

    if trace_path:
        os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
        prof.export_chrome_trace(trace_path)
        print(f"    trace -> {trace_path} ({os.path.getsize(trace_path) / 1e6:.1f} MB)", flush=True)

    totals, ops = {}, []
    for e in prof.key_averages():
        self_us = getattr(e, "self_device_time_total", 0.0) or 0.0
        if self_us <= 0:
            continue
        totals[bucket(e.key)] = totals.get(bucket(e.key), 0.0) + self_us
        ops.append((self_us, e.key))
    scale = 1000.0 * iters  # us over iters -> ms per iteration
    # "other" is where a pattern's incidental cost hides -- copies, casts, reshapes -- so it is
    # worth naming rather than lumping: report its own top kernels alongside the global ones.
    rest = sorted((us, k) for us, k in ops if bucket(k) == "other")[::-1][:8]
    return ({k: v / scale for k, v in totals.items()}, sorted(ops, reverse=True)[:12], scale, rest)


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    # LOCAL_RANK, not RANK: on a multi-node launch the global rank exceeds the node's device
    # count, and binding by it fails on every node but the first.
    local_rank = int(os.environ.get("LOCAL_RANK", rank % max(torch.cuda.device_count(), 1)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dtype = torch.bfloat16
    dist.init_process_group(backend="nccl")

    # The two widths the run has: the launch, and the SP group inside it. Everything the
    # patterns are measured on is indexed by the second; everything FSDP does is indexed by
    # the first. Keeping them apart is what makes the SP axis mean only the SP group.
    sp_size = args.sp or world
    if world % sp_size:
        raise SystemExit(f"world={world} is not a multiple of sp={sp_size}")
    dp_shard = world // sp_size
    # VeOmni lays the mesh out as (dp_shard, ulysses) with ulysses innermost, so consecutive
    # ranks fill an SP group before starting the next one. The manual fallback below has to
    # agree with that, or the two paths would shard the context differently.
    sp_rank = rank % sp_size

    if args.query_chunks:
        # Not a config knob, so reach into the context to sweep it.
        from verl.models.transformers.dflash import sp_patterns as _spp

        _init = _spp.DFlashSplitKVContext.__init__
        _spp.DFlashSplitKVContext.__init__ = lambda s, *a, **k: _init(
            s, *a, **{**k, "n_query_chunks": args.query_chunks}
        )

    # The cluster runs the drafter inside VeOmni: its ops patch is applied at import, and the
    # group handed to the draft attention comes from VeOmni's mesh rather than WORLD. Both are
    # absent from a bare benchmark, so a pattern's collectives are measured on a communicator
    # nothing else shares -- which is not the communicator the trainer gives them.
    sp_group = dist.group.WORLD if sp_size == world else None
    fsdp_mesh = None
    if args.veomni:
        from veomni.distributed import parallel_state

        parallel_state.init_parallel_state(
            dp_size=dp_shard,
            dp_replicate_size=1,
            dp_shard_size=dp_shard,
            extra_parallel_sizes=(1,),
            ulysses_size=sp_size,
            dp_mode="fsdp2",
        )
        ps = parallel_state.get_parallel_state()
        sp_group = ps.device_mesh["sp"].get_group()
        # ``fsdp_mesh`` is the flattened (dp_shard, sp) mesh, and it is what
        # ``VeOmniEngine._dflash_shard_fn`` hands to ``fully_shard``: the drafter's parameters
        # are split across the sequence group as well as the data-parallel one, so the shard
        # group is the whole launch whatever ``--sp`` is. That is the point of fixing the world
        # -- per-GPU weight memory and the reach of the parameter all-gather stop moving with
        # the SP axis, and the axis comes to mean only what the SP group does.
        fsdp_mesh = ps.fsdp_mesh
    elif sp_group is None:
        # Without VeOmni there is no mesh to take the group from, so build the same partition
        # by hand. Every rank must call new_group for every group, not only for its own.
        for base in range(0, world, sp_size):
            g = dist.new_group(ranks=list(range(base, base + sp_size)))
            if base <= rank < base + sp_size:
                sp_group = g

    # In a real step the drafter runs on a card the base model has already filled: its
    # parameters, its optimizer state and whatever it kept for its own backward. A pattern
    # whose transients are large may find the allocator in a different state than it does on
    # an empty card, which is the difference between "measured in isolation" and "measured
    # where it runs".
    _ballast = None
    if args.reserve_gb:
        _ballast = torch.empty(int(args.reserve_gb * 2**30 // 2), dtype=torch.bfloat16, device=device)

    draft = build_draft(args, device, dtype, fsdp_mesh)
    input_ids, loss_mask, cu_seqlens, full, shard = build_inputs(args, device, dtype, sp_size, sp_rank)
    embed = torch.nn.Embedding(args.vocab, args.hidden).to(device=device, dtype=dtype)
    lm_weight = (torch.randn(args.vocab, args.hidden, device=device, dtype=dtype) * 0.02).requires_grad_(False)

    common = dict(
        input_ids=input_ids,
        loss_mask=loss_mask,
        cu_seqlens=cu_seqlens,
        embed_fn=lambda ids: embed(ids).detach(),
        logits_fn=lambda h: F.linear(h, lm_weight.to(h.dtype)),
        mask_token_id=MASK_TOKEN_ID,
        block_size=args.block_size,
        num_anchors=args.num_anchors,
        loss_decay_gamma=7.0,
        attention_backend="flex_attention",
        flex_kernel_backend="triton",
        flex_mask_compile=args.mask_compile,
        flex_mask_arith=args.mask_arith,
        # A pinned seed keeps the supervised rows identical across modes, which is what makes
        # the comparison fair. The trainer instead broadcasts a fresh seed every step, so the
        # anchor set -- and with it the cost profile the split-KV redeal prices -- changes
        # under it. ``--random-anchors`` reproduces that.
        **({} if args.random_anchors else {"anchor_seed": 1234}),
    )

    if rank == 0:
        q = args.samples * args.num_anchors * args.block_size
        print(
            f"sp={sp_size} world={world} dp_shard={dp_shard} "
            f"ctx={args.ctx} ({args.ctx // sp_size} per rank) draft_queries={q} "
            f"hidden={args.hidden} heads={args.heads}/{args.kv_heads} draft_layers={args.draft_layers} "
            f"prompt_ratio={args.prompt_ratio} samples={args.samples} "
            f"fsdp={args.fsdp} veomni={args.veomni} "
            f"mask_compile={args.mask_compile} mask_arith={args.mask_arith}",
            flush=True,
        )
        print(
            f"{'mode':<16} {'fwd ms':>8} {'bwd ms':>8} {'total ms':>9} {'attn ms':>8} {'CV%':>5} "
            f"{'imbal%':>8} {'peak GiB':>9} {'plan ms':>8} {'sp-mean loss':>12}",
            flush=True,
        )

    for mode in args.modes.split(","):
        def run(mode=mode):
            draft.zero_grad(set_to_none=True)
            loss, _ = dflash_train_forward(
                draft_transformer=draft,
                target_hidden=full if mode == "cfp" else shard,
                sp_size=sp_size,
                sp_rank=sp_rank,
                sp_group=sp_group,
                sp_mode=mode,
                **common,
            )
            return loss

        # A mode that cannot run this shape is a result, not an accident, and there are two
        # ways it happens. It can run out of room -- at the long end of the grid USP's mask
        # spans the *global* context and is the first to do so, while the sharded-key patterns
        # keep going. Or it can be inapplicable by construction: Ulysses shards attention
        # heads over the group, so it simply does not exist for sp > num_heads, which is a
        # ceiling the query-movement patterns do not have. Either way, report it and move on
        # -- but only in lockstep, since one rank continuing alone would hang the group in the
        # next collective.
        #
        # 0 = ran, 1 = out of memory, 2 = inapplicable at this geometry. Reduced with MAX so
        # every rank takes the same branch; the inapplicable case is a function of the config
        # alone, so it fires identically on all of them before anything is allocated.
        failed = torch.zeros(1, device=device)
        loss = None
        why = ""
        try:
            for _ in range(args.warmup):
                loss = run()
                loss.backward()
        except torch.OutOfMemoryError as exc:
            failed += 1
            # Which allocation failed is the whole content of an OOM here: it says whether the
            # pattern died on its mask, its collective buffers or its saved activations.
            why = " ".join(str(exc).split())[:120]
        except ValueError as exc:
            failed += 2
            why = " ".join(str(exc).split())[:120]
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        draft.zero_grad(set_to_none=True)
        if failed.item():
            status = "oom" if failed.item() == 1 else "unsupported"
            # The shape that did not fit is usually the first thing tried, so ``loss`` may
            # never have been bound; dropping the reference is what frees the graph when it
            # was.
            loss = None
            torch.cuda.empty_cache()
            if rank == 0:
                print(f"{mode:<16} {'OOM' if status == 'oom' else 'n/a':>8}   {why}", flush=True)
                if args.json:
                    # Both are data points: recorded so the summary can say "did not fit" or
                    # "does not apply" rather than leaving a hole that reads as an untried cell.
                    with open(args.json, "a") as fh:
                        fh.write(
                            json.dumps(
                                # Carries the same identifying fields as a successful record,
                                # `prompt_ratio` included: the summary groups an arm by them, so
                                # a record missing one lands in an arm of its own and the mode
                                # reads as absent from the real arm rather than as failed in it.
                                dict(sp=sp_size, world=world, dp_shard=dp_shard,
                                     ctx=args.ctx, mode=mode, status=status, why=why,
                                     ctx_per_gpu=args.ctx // sp_size, tag=args.tag,
                                     prompt_ratio=args.prompt_ratio, fsdp=args.fsdp,
                                     veomni=args.veomni,
                                     draft_queries=args.samples * args.num_anchors * args.block_size)
                            )
                            + "\n"
                        )
            continue
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        fwd, bwd = [], []
        for _ in range(args.iters):
            f, b, loss = timed_step(run, device)
            fwd.append(f)
            bwd.append(b)
        peak = torch.cuda.max_memory_allocated(device) / 1024**3

        # Per-rank losses are not comparable across modes or partitions -- a rank owns
        # different draft blocks -- but their mean over the group is the full-batch loss, so
        # that is the number that has to stay put when a pattern reshuffles who holds what.
        loss_sum = loss.detach().clone()
        dist.all_reduce(loss_sum, group=sp_group)
        loss_mean = (loss_sum / sp_size).item()

        # This rank's own median, before any cross-rank reduce: the imbalance is the spread
        # of these, so it has to be computed from the raw per-rank value.
        own_total = statistics.median([f + b for f, b in zip(fwd, bwd, strict=True)])
        imb = group_imbalance_pct(own_total, device, group=sp_group)
        work = work_counters(run, device)
        draft.zero_grad(set_to_none=True)

        # Where the time goes, per kernel category, when the platform will say. This needs
        # CUPTI, which needs a GPU-counter permission the training nodes do not grant
        # (CUPTI_ERROR_INSUFFICIENT_PRIVILEGES), and there it returns no device events at all
        # -- so the split is recorded only when it is real, never as a row of zeros that
        # would read as "no attention time" rather than "not measurable here".
        #
        # The platform-independent way to separate a pattern's own cost from the fabric's is
        # to run the grid a second time with --fsdp off. That is also the better split: it
        # keeps every SP collective, which a kernel-category breakdown files under `comm`
        # together with the FSDP traffic and so hides, and drops only the weight sharding.
        cats = {}
        if args.breakdown:
            totals, _, _, _ = profile_once(run, device)
            draft.zero_grad(set_to_none=True)
            keys = ("attention", "comm", "gemm", "elementwise", "other")
            worst = group_max([totals.get(k, 0.0) for k in keys], device)
            if any(worst):
                cats = {f"{k}_ms": v for k, v in zip(keys, worst, strict=True)}
            elif rank == 0:
                print("  note: profiler returned no CUDA events; category split omitted", flush=True)

        fwd_m, bwd_m = group_max([statistics.median(fwd), statistics.median(bwd)], device)
        totals = [f + b for f, b in zip(fwd, bwd, strict=True)]
        cv = 100 * statistics.pstdev(totals) / statistics.median(totals)
        cv, peak = group_max([cv, peak], device)
        if rank == 0:
            print(
                f"{mode:<16} {fwd_m:>8.1f} {bwd_m:>8.1f} {fwd_m + bwd_m:>9.1f} "
                f"{cats.get('attention_ms', 0.0):>8.1f} {cv:>4.1f}% "
                f"{imb:>7.1f}% {peak:>9.2f} {work['draft_plan_ms']:>8.2f} {loss_mean:>9.5f}",
                flush=True,
            )
            if args.json:
                with open(args.json, "a") as fh:
                    fh.write(
                        json.dumps(
                            dict(sp=sp_size, world=world, dp_shard=dp_shard,
                                 ctx=args.ctx, mode=mode, fwd_ms=fwd_m, bwd_ms=bwd_m,
                                 total_ms=fwd_m + bwd_m, cv=cv, imbalance_pct=imb, peak_gib=peak,
                                 loss_mean=loss_mean, ctx_per_gpu=args.ctx // sp_size,
                                 draft_queries=args.samples * args.num_anchors * args.block_size,
                                 prompt_ratio=args.prompt_ratio, samples=args.samples,
                                 hidden=args.hidden, heads=args.heads, kv_heads=args.kv_heads,
                                 head_dim=args.head_dim, draft_layers=args.draft_layers,
                                 tag=args.tag, fsdp=args.fsdp, veomni=args.veomni, **cats, **work)
                        )
                        + "\n"
                    )

        if args.profile:
            # One rank's trace only: the per-rank imbalance is already reported as the
            # category table below, and eight traces of an 8-layer drafter are gigabytes.
            trace_path = ""
            if args.trace_dir and rank == 0:
                trace_path = os.path.join(
                    args.trace_dir, f"{mode}_sp{sp_size}_ctx{args.ctx // 1024}k_rank0.json"
                )
            cats, top, _, rest = profile_once(run, device, trace_path=trace_path or None)
            # Every rank reports: a pattern that partitions the draft blocks gives its ranks
            # very different amounts of attention to do (a block's cost grows with its anchor
            # position), and that imbalance is only visible by comparing ranks. On the idle
            # ranks it hides inside whichever collective comes next, looking like slow comms.
            order = sorted(cats.items(), key=lambda kv: -kv[1])
            line = f"  rank {rank}: " + "  ".join(f"{k}={v:.1f}" for k, v in order)
            for r in range(world):
                dist.barrier()
                if r == rank:
                    print(line, flush=True)
            dist.barrier()
            if rank == 0:
                for us, name in top[:6]:
                    print(f"    {us / 1000 / 2:>8.1f} ms  {name[:80]}", flush=True)
                print("    -- inside 'other':", flush=True)
                for us, name in rest:
                    print(f"    {us / 1000 / 2:>8.1f} ms  {name[:80]}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
