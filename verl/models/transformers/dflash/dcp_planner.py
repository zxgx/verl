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
"""DCP's planner, as the balance baseline for the split-KV context deal.

DCP (Jiang et al., *Addressing Input Dynamism in Long-Context Training via Dynamic Context
Parallelism*, SOSP'25) plans context parallelism per iteration: it cuts the attention's
inputs and outputs into fine-grained data blocks along the sequence dimension, creates a
computation block for every (query block, key block) pair the mask leaves non-empty, and
places all of them by solving a balanced hypergraph partitioning problem. Its objective is
the connectivity metric ``sum_e s_e (lambda_e - 1)``, which is the communication volume a
placement implies; its constraint is a tolerance ``epsilon`` on load imbalance. The paper
solves it with KaHyPar, hierarchically (machines first, then the devices inside one), with
``epsilon = 0.4`` between machines and ``0.1`` within, and replans every iteration.

This module runs that planner, with that solver, on the placement question the split-KV
transport exposes, so the balance ablation compares the closed-form deal against a solver
rather than against a re-labelling of itself.

What is DCP's, unchanged
------------------------
The fine-grained blockwise decomposition; a cost model read off the real attention mask
rather than inferred from sequence length; a hypergraph whose nets are data blocks weighted
by their size; the connectivity objective; the ``epsilon``-balance constraint; KaHyPar
itself, under the ``km1`` preset the paper cites; and replanning from scratch every step,
charged to that step.

Where it is run outside the paper's defaults -- a flat rather than machine-then-device
partition (:data:`_HIERARCHICAL`), a tighter tolerance (:data:`_EPS_DEVICE`), and no memory
term in the vertex weight (:data:`_DATA_WEIGHT_FRACTION`) -- it is because the default costs
the baseline balance on this workload without buying it the communication it was trading
for. Each of those three constants carries the measurement that decided it.

What the transport pins
-----------------------
Split-KV replicates the draft queries and leaves the keys where they are, so a computation
block cannot move on its own: it runs wherever its key block lives. That is expressed by
fusing each computation block into the key block it reads, which leaves the key blocks as
the vertices and the query blocks as the nets over them. The connectivity term is then the
transport's real traffic -- a device holding a key block that query block ``q`` reads must
be sent ``q`` and must contribute to ``q``'s output -- so the planner still minimises
communication under a balance constraint, over the decision the executor can carry out.
Letting the computation blocks move freely would plan a placement the executor cannot
honour, and reading a key placement out of it would measure our restriction rather than
DCP's planner.

The one substitution
--------------------
DCP gives each vertex a two-dimensional weight, computation and memory. KaHyPar's interface
takes one integer weight per vertex, so the two are folded together with the data dimension
scaled to :data:`_DATA_WEIGHT_FRACTION` of the computation total: the paper makes
``epsilon`` a *computation* imbalance tolerance and keeps data blocks as balanced as it can,
so computation stays dominant while the data term still stops one device from collecting an
unbounded number of rows.
"""

import os

__all__ = ["plan_context_placement", "kahypar_available", "dcp_block_rows", "DCP_BLOCK"]

#: The relative size of the memory dimension inside the fused vertex weight, as a fraction
#: of the computation total, and the free parameter the two-into-one substitution creates.
#: Zero, which drops it. With a single-weight solver the two dimensions trade directly
#: against each other: at 0.25 the planner leaves 12.5% computation imbalance and at 0 it
#: leaves 0.09%, and computation balance is the quantity this baseline exists to compare.
#: It costs the baseline little else -- swept end to end at 256k over 8 ranks, whole-step
#: time runs 235.3 ms at 0, 239.2 at 0.25, 224.7 at 1.0, 239.8 at 4.0 and 248.2 at 16.0, so
#: the setting that balances best is within 5% of the setting that runs fastest. What it
#: leaves unconstrained is the row count per device, which comes out up to 2.9x the mean;
#: that is measured and reported rather than hidden, and it is why DCP's own constraint is
#: two-dimensional.
_DATA_WEIGHT_FRACTION = float(os.environ.get("DFLASH_DCP_DATA_WEIGHT", "0.0"))

#: Imbalance tolerance. The paper uses 0.4 across machines and 0.1 within one, and treats
#: it as the knob on a communication/imbalance trade-off (its Fig. 20). Here the trade-off
#: is empty -- see :data:`_HIERARCHICAL` -- so the tolerance only ever costs balance, and
#: the baseline is run well inside it. Measured on the study's grid, imbalance against
#: tolerance: 0.1 leaves 0.04% at sp=16 but 9.9% at sp=32 and 5.4% at sp=64, while 0.01
#: leaves 0.01% / 0.66% / 0.05%, for 3% more planning time. The tighter value is the
#: stronger reading of the baseline on the quantity being compared, so it is the one used.
_EPS_MACHINE = 0.4
_EPS_DEVICE = float(os.environ.get("DFLASH_DCP_EPSILON", "0.01"))

#: Whether to place across machines first and then within one, as the paper does. Off.
#: That level exists to keep traffic off the slow links by trading balance for locality
#: under the looser inter-node tolerance, and this transport gives it nothing to trade for:
#: its traffic is a group-wide query all-gather and output reduce-scatter, which every
#: device takes part in however the blocks are placed. Running it anyway costs the baseline
#: 31.3% imbalance at sp=16, 35.5% at sp=32 and 17.2% at sp=64 -- the tolerance spent on
#: nothing -- against 0.01% / 0.66% / 0.05% flat, at the same planning cost.
_HIERARCHICAL = False

#: Sequence-dimension block size. DCP searches 512/1024/2048/4096 and reports whichever
#: performs best; finer blocks balance better and plan slower. 1024 gives the planner a
#: decomposition several times finer than the one the closed-form deal prices, which is the
#: generous choice for the baseline.
DCP_BLOCK = 1024

#: Devices per machine, which is what makes the partitioning hierarchical.
_GPUS_PER_MACHINE = 8

_CONFIG = os.path.join(os.path.dirname(__file__), "kahypar_km1_sea20.ini")


def kahypar_available() -> bool:
    try:
        import kahypar  # noqa: F401
    except ImportError:
        return False
    return True


def _context(k: int, epsilon: float):
    """A configured KaHyPar context.

    Built fresh per solve: ``kahypar.partition`` writes the run's state back into the
    context it was handed, and a context that has already been used asks on stdin whether
    to keep the block weights it is carrying. Parsing the preset is part of what planning
    costs, so it is charged rather than cached away.
    """
    import kahypar

    ctx = kahypar.Context()
    ctx.loadINIconfiguration(_CONFIG)
    ctx.setK(k)
    ctx.setEpsilon(epsilon)
    # Fixed seed: every rank plans the same input independently and they have to reach the
    # same placement, or the all-to-all they build from it disagrees.
    ctx.setSeed(0)
    ctx.suppressOutput(True)
    return ctx


def _solve(nets, net_weights, node_weights, k: int, epsilon: float) -> list[int]:
    """Partition the vertices into ``k`` parts, minimising connectivity under ``epsilon``."""
    if k <= 1:
        return [0] * len(node_weights)

    import kahypar

    # KaHyPar takes the nets CSR-style: every net's pins concatenated, plus the boundaries.
    index, pins, weights = [0], [], []
    for net, w in zip(nets, net_weights, strict=True):
        if len(net) < 2:
            # A net with one pin can never be cut, so it only slows the solve.
            continue
        pins.extend(net)
        index.append(len(pins))
        weights.append(w)
    if not weights:
        # An edgeless hypergraph has nothing to minimise; the constraint is the whole
        # problem, so satisfy it directly rather than asking the solver.
        return _balance_only(node_weights, k)
    hg = kahypar.Hypergraph(len(node_weights), len(weights), index, pins, k, weights, node_weights)
    kahypar.partition(hg, _context(k, epsilon))
    return [hg.blockID(v) for v in range(len(node_weights))]


def _balance_only(weights: list[int], k: int) -> list[int]:
    import heapq

    heap = [(0, r) for r in range(k)]
    heapq.heapify(heap)
    part = [0] * len(weights)
    for v in sorted(range(len(weights)), key=lambda v: -weights[v]):
        load, r = heapq.heappop(heap)
        part[v] = r
        heapq.heappush(heap, (load + weights[v], r))
    return part


def plan_context_placement(
    cost_matrix: list[list[int]],
    sp_size: int,
    *,
    query_block_rows: int = 1,
    gpus_per_machine: int = _GPUS_PER_MACHINE,
) -> list[list[int]]:
    """Place the context blocks on ``sp_size`` devices. Returns the blocks each rank holds.

    ``cost_matrix[q][i]`` is the attention work query block ``q`` does against context block
    ``i`` -- the (query, row) pairs the mask lets through -- and is zero exactly where the
    mask removes the dependency, which is where DCP would not create a computation block.
    ``query_block_rows`` sizes a query block, and so weights the net it contributes.
    """
    n = len(cost_matrix[0]) if cost_matrix else 0
    if sp_size <= 1 or n == 0:
        return [list(range(n))] + [[] for _ in range(max(0, sp_size - 1))]

    # Integer weights. Computation is scaled to a fixed budget so the solver sees the same
    # numeric range whatever the context length, and the memory dimension is a constant per
    # vertex because every context block holds the same number of rows.
    costs = [sum(row[i] for row in cost_matrix) for i in range(n)]
    scale = max(1.0, (sum(costs) or 1) / 1e6)
    comp = [max(1, int(c / scale)) for c in costs]
    data_unit = max(1, int(_DATA_WEIGHT_FRACTION * sum(comp) / n))
    node_weights = [c + data_unit for c in comp]

    nets, net_weights = [], []
    for row in cost_matrix:
        members = [i for i in range(n) if row[i] > 0]
        if len(members) > 1:
            nets.append(members)
            net_weights.append(max(1, int(query_block_rows)))

    machines = -(-sp_size // gpus_per_machine) if _HIERARCHICAL else 1
    if machines <= 1:
        return _spread(_solve(nets, net_weights, node_weights, sp_size, _EPS_DEVICE), sp_size, n)

    # Machines first, under the looser inter-node tolerance, then the devices inside each.
    top = _solve(nets, net_weights, node_weights, machines, _EPS_MACHINE)
    assign: list[list[int]] = [[] for _ in range(sp_size)]
    for m in range(machines):
        members = [v for v in range(n) if top[v] == m]
        if not members:
            continue
        local = {v: i for i, v in enumerate(members)}
        sub_nets, sub_weights = [], []
        for net, w in zip(nets, net_weights, strict=True):
            inside = [local[v] for v in net if v in local]
            if len(inside) > 1:
                sub_nets.append(inside)
                sub_weights.append(w)
        sub = _solve(
            sub_nets, sub_weights, [node_weights[v] for v in members], gpus_per_machine, _EPS_DEVICE
        )
        for i, v in enumerate(members):
            assign[m * gpus_per_machine + sub[i]].append(v)
    return [sorted(b) for b in assign]


def _spread(part: list[int], sp_size: int, n: int) -> list[list[int]]:
    assign: list[list[int]] = [[] for _ in range(sp_size)]
    for v in range(n):
        assign[part[v]].append(v)
    return [sorted(b) for b in assign]


def dcp_block_rows(local_nnz: int) -> int:
    """How many rows one context block holds, given what a rank's shard divides by.

    The block size is a property of the planner rather than of the group, so it stays at
    :data:`DCP_BLOCK` wherever that divides the shard and otherwise falls back to the
    coarsest power-of-two divisor below it: a ragged block would break the equal-size
    assumption the exchange is laid out from. Returns 0 when nothing above 1 divides.
    """
    b = int(DCP_BLOCK)
    while b > 1 and local_nnz % b != 0:
        b //= 2
    return b if b > 1 else 0
