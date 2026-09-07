#!/usr/bin/env python3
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
"""Prove that the launcher's rendezvous and NCCL work, in seconds rather than minutes.

Loading Qwen3.5-35B-A3B takes several minutes before the first collective runs, so a wrong
master address, a blocked rendezvous port or a broken NCCL fabric would only surface deep into
a sweep point. Run this first: it initializes the process group, does one all-reduce on each
rank's GPU and exits, so a launch problem costs a minute instead of a model load.

Launched exactly like the real workload, via ``ray_torchrun.py``, so it exercises the same
rank assignment and the same address/port choice.
"""

import datetime
import os
import socket

import torch
import torch.distributed as dist


def main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # Short timeout on purpose: the point is to fail fast on a bad rendezvous, whereas the
    # trainer's own 10h default would hang for the rest of the trial.
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=180))
    torch.cuda.set_device(local_rank)

    # Sums to world_size only if every rank actually joined and NCCL can carry data between them.
    probe = torch.ones(1, device=f"cuda:{local_rank}")
    dist.all_reduce(probe, op=dist.ReduceOp.SUM)
    total = int(probe.item())

    if rank == 0:
        print(
            f"[smoke] world_size={world_size} all_reduce={total} "
            f"master={os.environ.get('MASTER_ADDR')}:{os.environ.get('MASTER_PORT')}",
            flush=True,
        )
    # One line per node is enough to confirm the ranks spread the way the launcher intended.
    # The range comes from LOCAL_WORLD_SIZE, not the device count: they differ whenever the
    # launcher was told to use fewer processes than the node has GPUs, and a range that does
    # not match the actual ranks would defeat the point of printing it.
    if local_rank == 0:
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
        print(
            f"[smoke] node_rank={os.environ.get('NODE_RANK', '?')} host={socket.gethostname()} "
            f"ranks[{rank}..{rank + local_world_size - 1}] visible_gpus={torch.cuda.device_count()}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()

    if total != world_size:
        raise SystemExit(f"all_reduce returned {total}, expected {world_size}")
    if rank == 0:
        print("[smoke] OK", flush=True)


if __name__ == "__main__":
    main()
