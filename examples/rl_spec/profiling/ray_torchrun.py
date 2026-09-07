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
"""Run one ``torchrun`` per node of an existing Ray cluster.

Why this exists
---------------
``verl.trainer.sft_trainer`` is an SPMD program: it reads ``RANK`` / ``LOCAL_RANK`` /
``WORLD_SIZE`` / ``MASTER_ADDR`` / ``MASTER_PORT`` and calls ``init_process_group``, so it
needs a launcher started **on every node**. On a Ray-enabled Arnold trial the submitted
entrypoint is instead run as a single Ray *job driver*, i.e. it executes once, on one pod,
while the other pods only host raylets. A bare ``torchrun --nnodes=4 --node_rank=$ARNOLD_ID``
in that entrypoint therefore starts 8 of the 32 ranks and hangs in rendezvous forever.

``ARNOLD_ID`` is also the wrong rank source here: Ray-on-Arnold splits the allocation into a
``head`` role and a ``worker`` role, and ``ARNOLD_ID`` restarts from 0 in each role, so the
head pod and worker-0 would both claim ``node_rank=0``.

This module closes both gaps by using Ray purely as a fan-out fabric: it reserves whole
nodes, asks each one where it is, then runs a normal ``torchrun`` on each with a consistent
rank assignment. The training processes are ordinary ``torchrun`` children -- Ray does not
sit in the data path and the measured configuration is identical to a bare multi-node
``torchrun``, which is what makes profiling numbers comparable across launch paths.

Usage
-----
    python3 ray_torchrun.py --nproc-per-node 8 -- \
        -m verl.trainer.sft_trainer trainer.foo=bar

Everything after ``--`` is passed through to ``torchrun`` verbatim. Exit code is 0 only when
every node's ``torchrun`` exited 0.
"""

import argparse
import os
import pprint
import socket
import subprocess
import sys
import time

import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

# torchrun's own default (29500) and the surrounding range are reserved inside the Arnold pod
# network namespace: binding there fails with EADDRINUSE, or binds locally but is unreachable
# from the other pods, which shows up as a rendezvous timeout rather than an error. Only ports
# Arnold allocated to the pod are open pod-to-pod, so the fallback range is deliberately
# outside this window and a cluster-provided port is always preferred.
_RESERVED_PORT_LO = 29400
_RESERVED_PORT_HI = 29599

# Env vars through which Arnold advertises the ports it opened for a pod. The first hit that
# parses into a usable port wins; see `_pick_master_port`.
_ARNOLD_PORT_ENV_KEYS = ("ARNOLD_WORKER_0_PORT", "ARNOLD_PORT0", "ARNOLD_PORT", "PORT0", "PORT")


def _probe_payload() -> dict:
    """Collected on each reserved node so rank assignment uses facts, not assumptions."""
    ports = {k: v for k, v in os.environ.items() if "PORT" in k and k.startswith(("ARNOLD", "PORT"))}
    return {
        "node_id": ray.get_runtime_context().get_node_id(),
        "ip": ray.util.get_node_ip_address(),
        "hostname": socket.gethostname(),
        "arnold_role": os.environ.get("ARNOLD_ROLE", ""),
        "arnold_id": os.environ.get("ARNOLD_ID", ""),
        "arnold_worker_num": os.environ.get("ARNOLD_WORKER_NUM", ""),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "port_env": ports,
    }


def _run_torchrun(node_rank: int, env_overrides: dict, torchrun_args: list, log_path: str, cwd: str) -> int:
    """Run one ``torchrun`` for this node and stream its output to the driver.

    ``cwd`` is the driver's working directory, passed explicitly because a Ray worker starts in
    the session's ``runtime_resources/working_dir_files/_ray_pkg_*`` snapshot instead. That
    snapshot is taken when the Ray cluster starts, so on a long-lived cluster it is an older
    copy of the repo than the commit this run is supposed to measure -- and ``-m
    verl.trainer.sft_trainer`` resolved from there would silently import that stale tree.

    The child also inherits a *cleaned* environment: Ray sets ``CUDA_VISIBLE_DEVICES`` to the
    GPU ids it handed this task, which would renumber devices and make ``LOCAL_RANK -> device``
    differ from a bare torchrun run. Since the placement group already holds every GPU on the
    node, dropping the variable is both safe and what keeps NCCL's topology detection (and so
    the measurement) identical to the non-Ray launch path.
    """
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    # A Ray worker advertises itself to child processes through these; leaving them set makes
    # any ray.init() inside the trainer attach to this task's job instead of behaving like a
    # plain torchrun process.
    for key in ("RAY_ADDRESS", "RAY_JOB_ID", "RAY_NODE_ID"):
        env.pop(key, None)
    env.update({k: str(v) for k, v in env_overrides.items()})

    cmd = [sys.executable, "-m", "torch.distributed.run", *torchrun_args]
    prefix = f"[node{node_rank}]"
    print(f"{prefix} cwd={cwd}", flush=True)
    print(f"{prefix} exec: {' '.join(cmd)}", flush=True)

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with (
        open(log_path, "w") as log_file,
        subprocess.Popen(
            cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        ) as proc,
    ):
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            # Prefixing keeps 4 nodes' streams separable once Ray interleaves them on the driver.
            print(f"{prefix} {line.rstrip()}", flush=True)
        proc.wait()
    print(f"{prefix} torchrun exited {proc.returncode}", flush=True)
    return proc.returncode


def _pick_master_port(master_probe: dict) -> int:
    """Choose a rendezvous port that is actually reachable between pods.

    Preference order, most to least trustworthy:
      1. an explicit ``MASTER_PORT`` from the caller;
      2. a port Arnold allocated to the *master* pod (open pod-to-pod by construction);
      3. an ephemeral port, which works on a plain cluster but is a guess on Arnold.
    """
    explicit = os.environ.get("MASTER_PORT", "").strip()
    if explicit:
        return int(explicit)

    for key in _ARNOLD_PORT_ENV_KEYS:
        raw = master_probe["port_env"].get(key, "")
        # Some of these carry a comma-separated list rather than a single port.
        for candidate in str(raw).replace(";", ",").split(","):
            candidate = candidate.strip()
            if not candidate.isdigit():
                continue
            port = int(candidate)
            if 1024 < port < 65536 and not _RESERVED_PORT_LO <= port <= _RESERVED_PORT_HI:
                print(f"[driver] master port {port} taken from {key} on the master pod", flush=True)
                return port

    with socket.socket(socket.AF_INET6 if ":" in master_probe["ip"] else socket.AF_INET) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    print(
        f"[driver] WARNING: no Arnold-allocated port found in {sorted(master_probe['port_env'])}; "
        f"falling back to ephemeral port {port}. If rendezvous times out, pass MASTER_PORT "
        f"explicitly with a port this trial has opened.",
        flush=True,
    )
    return port


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nproc-per-node", type=int, default=int(os.environ.get("N_GPUS_PER_NODE", 8)))
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=None,
        help="GPUs to reserve per node; defaults to --nproc-per-node. Set it higher to hold the "
        "whole node while running fewer processes on it (e.g. one process that drives all 8 GPUs "
        "itself), so Ray cannot hand the spare GPUs to something else.",
    )
    parser.add_argument(
        "--nnodes",
        type=int,
        default=int(os.environ.get("NNODES", 0)) or None,
        help="Defaults to every GPU node Ray can see.",
    )
    parser.add_argument("--log-dir", default=os.environ.get("RAY_TORCHRUN_LOG_DIR", "logs/ray_torchrun"))
    parser.add_argument(
        "--cwd",
        default=os.getcwd(),
        help="Working directory for every node's torchrun; defaults to the driver's, which is "
        "what makes `-m verl...` resolve to this checkout rather than Ray's working_dir snapshot.",
    )
    parser.add_argument("--pg-timeout", type=int, default=600, help="Seconds to wait for whole-node reservations.")
    parser.add_argument("torchrun_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    torchrun_args = args.torchrun_args[1:] if args.torchrun_args[:1] == ["--"] else args.torchrun_args
    if not torchrun_args:
        parser.error("nothing to launch: pass the torchrun arguments after `--`")
    gpus_per_node = args.gpus_per_node if args.gpus_per_node is not None else args.nproc_per_node
    if gpus_per_node < args.nproc_per_node:
        parser.error(f"--gpus-per-node ({gpus_per_node}) is below --nproc-per-node ({args.nproc_per_node})")

    ray.init(address=os.environ.get("RAY_ADDRESS", "auto"))

    gpu_nodes = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]
    nnodes = args.nnodes or len(gpu_nodes)
    if nnodes <= 0:
        print("[driver] no alive GPU nodes in the Ray cluster", file=sys.stderr)
        return 1
    if nnodes > len(gpu_nodes):
        print(f"[driver] asked for {nnodes} nodes, Ray sees {len(gpu_nodes)}", file=sys.stderr)
        return 1
    print(
        f"[driver] {len(gpu_nodes)} GPU node(s) visible, launching {nnodes} x {args.nproc_per_node} "
        f"process(es), reserving {gpus_per_node} GPU(s) per node",
        flush=True,
    )

    # One bundle per node holding all the GPUs we asked for. STRICT_SPREAD is what guarantees the
    # bundles land on distinct nodes; reserving whole nodes is what stops any other Ray task in
    # this cluster from taking GPUs out from under the benchmark mid-measurement.
    bundles = [{"GPU": float(gpus_per_node), "CPU": 1.0} for _ in range(nnodes)]
    pg = placement_group(bundles, strategy="STRICT_SPREAD")
    try:
        try:
            ray.get(pg.ready(), timeout=args.pg_timeout)
        except ray.exceptions.GetTimeoutError:
            print(
                f"[driver] could not reserve {nnodes} x {gpus_per_node} GPUs within "
                f"{args.pg_timeout}s -- is another job still holding them?",
                file=sys.stderr,
            )
            return 1

        def _pinned(bundle_index: int, num_gpus: float):
            return {
                "scheduling_strategy": PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=bundle_index
                ),
                "num_gpus": num_gpus,
                "num_cpus": 1,
            }

        # Ask each reserved node who it is before launching anything, so the rank assignment and
        # the master address are derived from the real placement rather than guessed.
        probe = ray.remote(_probe_payload)
        probes = ray.get([probe.options(**_pinned(i, 0)).remote() for i in range(nnodes)])
        print("[driver] reserved nodes:", flush=True)
        for i, p in enumerate(probes):
            print(f"[driver]   bundle {i}: {pprint.pformat(p)}", flush=True)

        if len({p["node_id"] for p in probes}) != nnodes:
            print("[driver] bundles collapsed onto fewer nodes than requested", file=sys.stderr)
            return 1

        # Rank 0 lives on bundle 0. Its Ray-reported IP is the address Ray already uses for
        # cross-node traffic in this cluster, so it is routable by construction -- no dependency
        # on pod DNS or on the ARNOLD_WORKER_*_HOST layout, which does not span roles.
        master_addr = probes[0]["ip"]
        master_port = _pick_master_port(probes[0])
        print(f"[driver] rendezvous {master_addr}:{master_port} (world {nnodes * args.nproc_per_node})", flush=True)

        common = [
            f"--nnodes={nnodes}",
            f"--nproc_per_node={args.nproc_per_node}",
            f"--master_addr={master_addr}",
            f"--master_port={master_port}",
        ]
        runner = ray.remote(_run_torchrun)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        futures = [
            runner.options(**_pinned(i, float(gpus_per_node))).remote(
                i,
                {
                    "MASTER_ADDR": master_addr,
                    "MASTER_PORT": master_port,
                    "NODE_RANK": i,
                    "NNODES": nnodes,
                    "WORLD_SIZE": nnodes * args.nproc_per_node,
                },
                [f"--node_rank={i}", *common, *torchrun_args],
                os.path.abspath(os.path.join(args.log_dir, f"{stamp}_node{i}.log")),
                args.cwd,
            )
            for i in range(nnodes)
        ]

        codes = ray.get(futures)
    finally:
        remove_placement_group(pg)

    failed = {i: c for i, c in enumerate(codes) if c != 0}
    if failed:
        print(f"[driver] FAILED: node_rank -> exit code {failed}", file=sys.stderr)
        return next(iter(failed.values()))
    print("[driver] all nodes exited 0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
