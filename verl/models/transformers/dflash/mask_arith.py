"""Build the DFlash draft BlockMask arithmetically, never touching a (query, key) grid.

``create_block_mask`` evaluates the mask predicate at every (query, key) pair and then reduces
the result to 128x128 block occupancy. The DFlash predicate does not need that: a draft block
attends a contiguous *absolute* range ``[start, anchor)`` of the context, plus its own
intra-block draft keys, so the occupancy of a 128x128 tile follows from interval arithmetic.

The key set is described exactly as the production code already describes it -- ``kv_abs_pos``
(the absolute context index of each key, or a sentinel for a draft key) and ``kv_block_of``
(the draft block a key belongs to, or -1). Since ``[start, anchor)`` is an interval in
*absolute* space, and a rank's local rows are a concatenation of contiguous absolute runs
(one run under ``usp`` and ``ring``, ``chunks_per_rank * sp`` runs after
``rebalance_split_kv_context``), each query block's unmasked key set is a union of a few
contiguous *local* intervals. Intersecting intervals with tiles is arithmetic.

Cost: ``O(n_query_blocks * n_intervals * n_kv_tiles)``, i.e. ``Q*S/(block_size*128)`` rather than
``Q*S``, and the largest tensor is the block occupancy itself. Nothing is compiled, so there is
no shape guard, no bucket and no warmup -- which is the point for RL, where the packed length
moves every step.

Both production mask builders reduce to this one:
  * ``online._dflash_block_mask_from_indices`` (usp / cfp) -- one context run at absolute 0,
    then the draft keys.
  * ``sp_patterns._chunk_block_mask`` (ring / split_kv) -- the same, with a lookup table for
    absolute positions and a query-block offset.
"""

import torch
from torch.nn.attention.flex_attention import BlockMask

TILE = 128  # FlexAttention's default block size, both axes
# Matches ``sp_patterns._NOT_CONTEXT``: larger than any anchor, so a key carrying it fails the
# ``kv < anchor`` half of the context predicate without needing a separate range test.
NOT_CONTEXT = torch.iinfo(torch.int32).max // 2



def _dense_to_ordered(dense: torch.Tensor):
    """(n_q_tiles, n_kv_tiles) bool -> (counts, indices), matching torch's own convention."""
    num_blocks = dense.sum(dim=-1).to(torch.int32)
    indices = torch.argsort(dense.to(torch.int8), dim=-1, descending=True, stable=True)
    return num_blocks[None, None], indices.to(torch.int32)[None, None]


def _context_runs(kv_abs_pos: torch.Tensor, is_ctx: torch.Tensor):
    """Maximal runs of keys whose local *and* absolute indices both advance by one.

    One O(kv_len) pass over the key descriptors -- linear in the keys a rank holds, not in
    (query, key) pairs, so it is off the critical scaling path.
    """
    loc = is_ctx.nonzero(as_tuple=True)[0]
    if loc.numel() == 0:
        empty = loc.new_zeros(0)
        return empty, empty, empty
    abs_pos = kv_abs_pos[loc]
    step = (loc[1:] - loc[:-1] == 1) & (abs_pos[1:] - abs_pos[:-1] == 1)
    starts = torch.cat([torch.ones(1, dtype=torch.bool, device=loc.device), ~step])
    idx = starts.nonzero(as_tuple=True)[0]
    run_loc = loc[idx]
    run_abs = abs_pos[idx]
    ends = torch.cat([idx[1:], torch.tensor([loc.numel()], device=loc.device)])
    return run_loc, run_abs, ends - idx


def _draft_region(kv_block_of: torch.Tensor, is_ctx: torch.Tensor, block_size: int):
    """``(local_start, first_block_id, n_blocks)`` for the draft keys, or ``None``.

    Both call sites lay the draft keys out as ``block_size`` consecutive rows per block with
    ascending block ids; that is asserted rather than assumed, so a future layout change fails
    loudly instead of silently producing a wrong mask.
    """
    loc = (~is_ctx).nonzero(as_tuple=True)[0]
    if loc.numel() == 0:
        return None
    n = loc.numel()
    assert n % block_size == 0, n
    assert bool((loc[1:] - loc[:-1] == 1).all()), "draft keys are not contiguous"
    blocks = kv_block_of[loc].view(-1, block_size)
    assert bool((blocks == blocks[:, :1]).all()), "draft block ids are not constant per block"
    first = blocks[:, 0]
    assert bool((first[1:] - first[:-1] == 1).all()), "draft block ids are not ascending by one"
    return int(loc[0]), int(first[0]), n // block_size


def build_dflash_block_mask_arith(
    anchor_all: torch.Tensor,
    start_all: torch.Tensor,
    keep_all: torch.Tensor,
    kv_abs_pos: torch.Tensor,
    kv_block_of: torch.Tensor,
    q_block_offset: int,
    q_len: int,
    block_size: int,
    device,
) -> BlockMask:
    """Drop-in replacement for ``sp_patterns._chunk_block_mask`` with no dense grid."""
    assert q_len % TILE == 0, f"q_len {q_len} must be a multiple of {TILE}"
    assert TILE % block_size == 0, f"block_size {block_size} must divide {TILE}"
    kv_len = int(kv_abs_pos.shape[0])
    n_q_blocks = q_len // block_size
    n_q_tiles = q_len // TILE
    per_tile = TILE // block_size
    n_kv_tiles = (kv_len + TILE - 1) // TILE

    g = torch.arange(n_q_blocks, device=device) + q_block_offset
    anchor = anchor_all[g].to(torch.int64)
    start = start_all[g].to(torch.int64)
    keep = keep_all[g].to(torch.bool)

    is_ctx = kv_block_of < 0
    run_loc, run_abs, run_len = _context_runs(kv_abs_pos, is_ctx)
    draft = _draft_region(kv_block_of, is_ctx, block_size)

    # Each query block's unmasked keys, as local intervals [lo, hi).
    los, his = [], []
    for r in range(run_loc.numel()):
        loc0, abs0, length = run_loc[r], run_abs[r], run_len[r]
        # A run covers absolute [abs0, abs0+length); intersect it with [start, anchor) and
        # translate the result into local index space.
        los.append(loc0 + (start - abs0).clamp(0, length))
        his.append(loc0 + (anchor - abs0).clamp(0, length))
    if draft is not None:
        d_loc0, d_first, d_n = draft
        # Block ``g`` owns draft rows only if this rank holds that block's draft keys.
        off = g - d_first
        inside = (off >= 0) & (off < d_n)
        lo = torch.where(inside, d_loc0 + off * block_size, torch.zeros_like(off))
        los.append(lo)
        his.append(torch.where(inside, lo + block_size, torch.zeros_like(off)))

    tile_lo = torch.arange(n_kv_tiles, device=device, dtype=torch.int64) * TILE
    tile_hi = tile_lo + TILE
    count = torch.zeros(n_q_blocks, n_kv_tiles, dtype=torch.int64, device=device)
    for lo, hi in zip(los, his):
        # Overlap of each interval with each tile. Accumulated in place so the peak is the
        # occupancy matrix rather than an (interval, block, tile) product.
        count += (torch.minimum(hi[:, None], tile_hi[None, :])
                  - torch.maximum(lo[:, None], tile_lo[None, :])).clamp_min(0)

    # A tile is full only if every one of its ``per_tile`` query blocks reaches all 128
    # columns. The final tile is short when kv_len is not a multiple of 128, so it can never
    # be full -- which is exactly how torch treats it, since it pads the dense mask with False.
    full_b = keep[:, None] & (count == TILE)
    any_b = keep[:, None] & (count > 0)
    full = full_b.view(n_q_tiles, per_tile, n_kv_tiles).all(dim=1)
    partial = any_b.view(n_q_tiles, per_tile, n_kv_tiles).any(dim=1) & ~full

    kv_num_blocks, kv_indices = _dense_to_ordered(partial)
    full_kv_num_blocks, full_kv_indices = _dense_to_ordered(full)

    def dflash_chunk_mask(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size + q_block_offset
        anchor_pos = anchor_all[q_block_id]
        start_pos = start_all[q_block_id]
        abs_kv = kv_abs_pos[kv_idx]
        mask_context = (abs_kv >= start_pos) & (abs_kv < anchor_pos)
        mask_draft = kv_block_of[kv_idx] == q_block_id
        return (mask_context | mask_draft) & keep_all[q_block_id]

    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=TILE,
        mask_mod=dflash_chunk_mask,
        seq_lengths=(q_len, kv_len),
    )
