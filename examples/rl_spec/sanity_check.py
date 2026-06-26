# Sanity-check two reproduced DFlash datasets for index equality.
#
# Each dataset dir holds parquet shards (e.g. data-00000-of-000NN.parquet)
# produced by build_dflash_dataset.py. Every sample carries a unique "index"
# field. Two deterministic runs should produce, *under the same shard file*,
# the exact same list of indices (same values, same order).
#
# Usage:
#   python scripts/sanity_check.py <dataset_dir_a> <dataset_dir_b>
#   python scripts/sanity_check.py <dir_a> <dir_b> --ignore-order
import argparse
import glob
import os
import sys
from typing import Dict, List

import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check that two datasets hold the same indices per shard file."
    )
    parser.add_argument("dataset_a", type=str, help="First dataset directory.")
    parser.add_argument("dataset_b", type=str, help="Second dataset directory.")
    parser.add_argument(
        "--index-column",
        type=str,
        default="index",
        help="Name of the per-sample index column (default: index).",
    )
    parser.add_argument(
        "--ignore-order",
        action="store_true",
        help="Compare indices as sets instead of ordered lists.",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=10,
        help="Max number of differing indices to print per shard (default: 10).",
    )
    return parser.parse_args()


def list_shards(dataset_dir: str) -> Dict[str, str]:
    """Map shard filename -> absolute path for every parquet file in `dataset_dir`."""
    if not os.path.isdir(dataset_dir):
        raise NotADirectoryError(f"Not a directory: {dataset_dir}")
    paths = sorted(glob.glob(os.path.join(dataset_dir, "*.parquet")))
    if not paths:
        raise FileNotFoundError(f"No .parquet files found under {dataset_dir}")
    return {os.path.basename(p): p for p in paths}


def read_indices(path: str, index_column: str) -> List[str]:
    table = pq.read_table(path, columns=[index_column])
    return table.column(index_column).to_pylist()


def _summarize_diff(a: List[str], b: List[str], show: int) -> List[str]:
    set_a, set_b = set(a), set(b)
    lines: List[str] = []
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    if only_a:
        lines.append(
            f"    {len(only_a)} index(es) only in A, e.g. {only_a[:show]}"
        )
    if only_b:
        lines.append(
            f"    {len(only_b)} index(es) only in B, e.g. {only_b[:show]}"
        )
    return lines


def main() -> int:
    args = parse_args()

    shards_a = list_shards(args.dataset_a)
    shards_b = list_shards(args.dataset_b)

    names_a, names_b = set(shards_a), set(shards_b)
    common = sorted(names_a & names_b)

    ok = True

    only_a = sorted(names_a - names_b)
    only_b = sorted(names_b - names_a)
    if only_a:
        ok = False
        print(f"[FAIL] {len(only_a)} shard file(s) only in A: {only_a}")
    if only_b:
        ok = False
        print(f"[FAIL] {len(only_b)} shard file(s) only in B: {only_b}")

    if not common:
        print("[FAIL] No shard files with matching names between the two dirs.")
        return 1

    total_samples = 0
    mismatched_shards = 0
    for name in common:
        idx_a = read_indices(shards_a[name], args.index_column)
        idx_b = read_indices(shards_b[name], args.index_column)
        total_samples += len(idx_a)

        if args.ignore_order:
            equal = set(idx_a) == set(idx_b)
        else:
            equal = idx_a == idx_b

        if equal:
            print(f"[OK]   {name}: {len(idx_a)} indices match")
            continue

        ok = False
        mismatched_shards += 1
        print(f"[FAIL] {name}: indices differ (A={len(idx_a)}, B={len(idx_b)})")
        for line in _summarize_diff(idx_a, idx_b, args.show):
            print(line)
        if not args.ignore_order and set(idx_a) == set(idx_b):
            print("    same index set but different ordering")

    print("-" * 60)
    print(
        f"Compared {len(common)} shard(s), {total_samples} samples in A. "
        f"Mismatched shards: {mismatched_shards}."
    )
    if ok:
        print("RESULT: PASS - both datasets hold the same indices.")
        return 0
    print("RESULT: FAIL - datasets differ (see above).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
