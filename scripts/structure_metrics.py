"""Full spmatkit structure metrics on min60 for ORIGIN and the five paper reorderings.

Resumable: rows already in the output CSV are skipped.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd
import spmatkit
from fast_reuse import reuse_distance

HASH = {
    "ORIGIN": None,
    "acc": "5c9e3da11c1e",
    "dtc-tca": "48301ddacf3a",
    "groot-py": "94e0ab87c116",
    "clusterwise-hier": "d4e368685f0d",
    "sporder-csg": "a609629886c6",
}
COLS = ["matrix", "reorder_method", "reorder_hash", *spmatkit.STRUCTURE_METRIC_COLUMNS, "compute_s", "error"]
# reuse_distance comes from fast_reuse (same value, O(nnz log nnz) instead of near-quadratic).
FAST_METRICS = [c for c in spmatkit.STRUCTURE_METRIC_COLUMNS if c != "reuse_distance"]
MIN60 = "/cnic/work/lis/projects/sparse_matrix_kit/matrices/datasets/min60.txt"


def work(task):
    mat, order = task
    t0 = time.time()
    try:
        A = spmatkit.load_matrix(mat, load_mode="pattern").tocsr()
        perm = None if HASH[order] is None else spmatkit._load_row_perm(mat, order, HASH[order])
        if perm is not None:
            A = spmatkit._apply_row_perm(A, perm)
        m = spmatkit.compute_structure_metrics(A, metrics=FAST_METRICS)
        m["reuse_distance"] = reuse_distance(A)
        m.update(matrix=mat, reorder_method=order, reorder_hash=HASH[order] or "ORIGIN",
                 compute_s=time.time() - t0, error="")
    except Exception as e:  # noqa: BLE001
        m = dict(matrix=mat, reorder_method=order, reorder_hash=HASH[order] or "ORIGIN",
                 compute_s=time.time() - t0, error=repr(e)[:200])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()
    mats = open(MIN60).read().split()
    done = set()
    if os.path.exists(args.out):
        d = pd.read_csv(args.out)
        done = set(zip(d[d.error.isna()].matrix, d[d.error.isna()].reorder_method))
    tasks = [(m, o) for m in mats for o in HASH if (m, o) not in done]
    print(f"{len(tasks)} tasks", flush=True)
    header = not os.path.exists(args.out)
    with Pool(args.jobs, maxtasksperchild=4) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks), 1):
            pd.DataFrame([r]).reindex(columns=COLS).to_csv(args.out, mode="a", header=header, index=False)
            header = False
            print(i, r["matrix"], r["reorder_method"], round(r["compute_s"], 1), r["error"], flush=True)


if __name__ == "__main__":
    sys.exit(main())
