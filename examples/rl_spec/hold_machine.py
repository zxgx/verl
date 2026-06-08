#!/usr/bin/env python
# Copyright 2025 ByteDance Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Pin every visible GPU at ~100% utilisation with an endless large matmul loop.

Designed for an 8x A100 box: one worker process per GPU, each one spinning a
``torch.matmul`` on two pre-allocated bf16 matrices forever. Useful for holding
a node while a queue scheduler decides what to schedule next, or as a smoke
test that the cluster's interconnect / nvidia-smi reporting is healthy.

Usage:
    python scripts/hold_gpus.py                       # use all visible GPUs
    python scripts/hold_gpus.py --gpus 0,3,5          # only these GPUs
    python scripts/hold_gpus.py --size 16384          # bigger matmul (more VRAM)
    python scripts/hold_gpus.py --dtype fp32          # default is bf16
    python scripts/hold_gpus.py --mem-fraction 0.9    # cap process memory frac

Stop with Ctrl-C; the parent will terminate all child workers cleanly.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback
from typing import List

import torch
import torch.multiprocessing as mp

_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "tf32": torch.float32,  # fp32 storage, tf32 matmul; toggled via cudnn flag
}


def _worker(gpu_id: int, size: int, dtype_key: str, mem_fraction: float, log_every_s: float) -> None:
    """Run a forever-loop of ``A @ B`` on ``cuda:gpu_id``.

    Each worker:

    1. Sets ``CUDA_VISIBLE_DEVICES`` indirectly via ``torch.cuda.set_device`` (the worker is forked
       with the parent's env so we just pin the device handle here).
    2. Allocates a single pair of ``size x size`` matrices and reuses them to avoid VRAM churn.
    3. Calls ``torch.matmul`` in a tight loop, only occasionally syncing to log throughput.
    """

    try:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")

        if mem_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(mem_fraction, device=device)

        dtype = _DTYPES[dtype_key]
        if dtype_key == "tf32":
            # Allow TF32 on Ampere+ A100s for matmul (~1.5x speedup vs strict fp32).
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        gen = torch.Generator(device=device).manual_seed(0xC0FFEE + gpu_id)
        a = torch.randn((size, size), device=device, dtype=dtype, generator=gen)
        b = torch.randn((size, size), device=device, dtype=dtype, generator=gen)
        c = torch.empty_like(a)

        # ``2 * N^3`` FLOPs per matmul (fma counts as 2). We log a rolling estimate so it's easy
        # to spot a GPU that's been throttled.
        flops_per_iter = 2.0 * (size**3)
        iters_since_log = 0
        last_log = time.time()
        sys.stdout.write(
            f"[gpu{gpu_id}] holding {size}x{size} {dtype_key} matmul "
            f"(~{a.numel() * a.element_size() * 3 / 1e9:.2f} GiB resident)\n"
        )
        sys.stdout.flush()

        while True:
            torch.matmul(a, b, out=c)
            # Feedback so successive iterations don't get fused away by the autograd engine /
            # algebraic simplifier: blend the result back into ``a``.
            a.copy_(c)
            iters_since_log += 1

            now = time.time()
            if now - last_log >= log_every_s:
                torch.cuda.synchronize(device)
                elapsed = now - last_log
                tflops = (flops_per_iter * iters_since_log) / elapsed / 1e12
                mem_alloc = torch.cuda.memory_allocated(device) / 1e9
                mem_resv = torch.cuda.memory_reserved(device) / 1e9
                sys.stdout.write(
                    f"[gpu{gpu_id}] {iters_since_log:>6d} iters in {elapsed:5.1f}s "
                    f"~ {tflops:6.1f} TFLOP/s | alloc {mem_alloc:5.2f} GiB resv {mem_resv:5.2f} GiB\n"
                )
                sys.stdout.flush()
                iters_since_log = 0
                last_log = now

    except KeyboardInterrupt:
        sys.stdout.write(f"[gpu{gpu_id}] received KeyboardInterrupt; exiting.\n")
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        sys.stderr.write(f"[gpu{gpu_id}] worker crashed:\n")
        traceback.print_exc()
        sys.stderr.flush()
        raise


def _parse_gpu_list(arg: str | None) -> List[int]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; nothing to hold.")
    visible = list(range(torch.cuda.device_count()))
    if arg is None:
        return visible
    out: List[int] = []
    for chunk in arg.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        idx = int(chunk)
        if idx < 0 or idx >= len(visible):
            raise ValueError(f"GPU index {idx} is out of range (have {len(visible)}).")
        out.append(idx)
    if not out:
        raise ValueError("--gpus parsed to an empty list.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU indices to hold. Defaults to all visible GPUs.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=int(os.environ.get("HOLD_GPU_SIZE", 65536)),
        help="Square matmul size N. 16384 ~ 1.6 GiB per bf16 matrix on A100. Default: 16384.",
    )
    parser.add_argument(
        "--dtype",
        choices=list(_DTYPES.keys()),
        default=os.environ.get("HOLD_GPU_DTYPE", "fp32"),
        help="Matmul dtype. bf16 maxes out A100 TensorCores; tf32 uses fp32 storage + TC math.",
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=float(os.environ.get("HOLD_GPU_MEM_FRACTION", 1.0)),
        help="Per-process memory cap (fraction of total VRAM). Leave at 1.0 unless co-locating.",
    )
    parser.add_argument(
        "--log-every",
        type=float,
        default=10.0,
        help="Seconds between throughput log lines per worker. Default: 10s.",
    )
    args = parser.parse_args()

    gpu_ids = _parse_gpu_list(args.gpus)
    print(
        f"[hold_gpus] Holding {len(gpu_ids)} GPU(s): {gpu_ids} | "
        f"size={args.size} dtype={args.dtype} mem_fraction={args.mem_fraction}"
    )

    # spawn (not fork) so each child gets a clean CUDA context.
    ctx = mp.get_context("spawn")
    procs: list[mp.process.BaseProcess] = []
    for gid in gpu_ids:
        p = ctx.Process(
            target=_worker,
            args=(gid, args.size, args.dtype, args.mem_fraction, args.log_every),
            daemon=False,
            name=f"hold-gpu{gid}",
        )
        p.start()
        procs.append(p)

    def _shutdown(signum, _frame):
        print(f"\n[hold_gpus] caught signal {signum}; terminating {len(procs)} worker(s)...")
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Block forever, but watch for any child that dies unexpectedly so we don't leak GPU holders.
    try:
        while True:
            for p in procs:
                p.join(timeout=1.0)
                if not p.is_alive() and p.exitcode != 0:
                    print(
                        f"[hold_gpus] worker {p.name} died (exitcode={p.exitcode}); "
                        f"tearing the rest down."
                    )
                    _shutdown(signal.SIGTERM, None)
    except KeyboardInterrupt:
        _shutdown(signal.SIGINT, None)


if __name__ == "__main__":
    main()
