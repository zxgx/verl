#!/usr/bin/env python3
"""Table the drafter-only sweep written by ``local_sp_sweep.sh``, USP as the baseline.

Every number is the drafter's own forward + backward, so a delta here is the pattern's whole
effect rather than the fraction of a step it happens to occupy. A blank delta means USP itself
did not fit at that point, which is a result about USP: its mask spans the global context.
"""

import json
import sys
from collections import defaultdict

BASE = "usp"
ORDER = ["cfp", "usp", "ring", "split_kv"]


def main(path):
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    by_point = defaultdict(dict)
    for r in rows:
        by_point[(r["sp"], r["ctx"])][r["mode"]] = r

    print(
        f"{'point':>13} {'tok/GPU':>8} {'mode':>9} | {'fwd ms':>8} {'bwd ms':>9} {'total ms':>9} "
        f"{'vs usp':>8} | {'peak GiB':>9} {'vs usp':>8} | {'loss':>9}"
    )
    print("-" * 104)
    for (sp, ctx) in sorted(by_point, key=lambda k: (k[1], -k[0])):
        modes = by_point[(sp, ctx)]
        base = modes.get(BASE)
        for mode in ORDER:
            r = modes.get(mode)
            if r is None:
                continue
            d_t = d_m = ""
            if base is not None and mode != BASE:
                d_t = f"{100 * (r['total_ms'] / base['total_ms'] - 1):+.1f}%"
                d_m = f"{100 * (r['peak_gib'] / base['peak_gib'] - 1):+.1f}%"
            print(
                f"{f'sp{sp}·{ctx // 1024}k':>13} {f'{ctx // sp // 1024}k':>8} {mode:>9} | "
                f"{r['fwd_ms']:>8.1f} {r['bwd_ms']:>9.1f} {r['total_ms']:>9.1f} {d_t:>8} | "
                f"{r['peak_gib']:>9.2f} {d_m:>8} | {r['loss_mean']:>9.5f}"
            )
        # Losses must agree across whichever modes ran: the patterns only move work around.
        losses = [r["loss_mean"] for r in modes.values()]
        if losses and max(losses) - min(losses) > 1e-3:
            print(f"{'':>13} {'':>8} {'WARNING':>9} | losses disagree across modes: {losses}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/local_sp_sweep/results.jsonl")
