"""End-to-end PageRank (power iteration) with SpMV kernels on reordered graphs.

x <- d * A D^-1 x + (1 - d) / n, D = column sums of the 0/1 pattern A.
Total time = reorder + GPU permutation + kernel format preprocessing + I iterations.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import spmatkit
import torch
from e2e_gcn import REORDER_CSV, gpu_permute, order_hashes, sync_ms
from spmv_bench.base import SpMVMethod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrices", nargs="+", required=True)
    ap.add_argument("--kernels", nargs="+", default=["cusparse-spmv"])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--out", default="e2e_pagerank.csv")
    ap.add_argument("--orders", nargs="+", default=None, help="Orderings besides ORIGIN (default: paper methods)")
    args = ap.parse_args()

    rb = pd.read_csv(REORDER_CSV)
    rb = rb[rb.success == 1]
    rows = []
    for kname in args.kernels:
        kern = SpMVMethod.create(kname)
        kern.build()
        dt = kern.value_dtype
        for mat in args.matrices:
            A0 = spmatkit.load_matrix(mat, load_mode="pattern").tocsr()
            A0.sort_indices()
            n = A0.shape[0]
            ip0 = torch.tensor(A0.indptr, dtype=torch.int64, device="cuda")
            ix0 = torch.tensor(A0.indices, dtype=torch.int32, device="cuda")
            gpu_permute(ip0, ix0, torch.arange(n, device="cuda"))
            kern.prepare(A0.astype(np.float32 if dt == torch.float32 else np.float64))
            torch.cuda.synchronize()
            for order, h in order_hashes(args.orders).items():
                if order == "ORIGIN":
                    t_r, perm = 0.0, None
                else:
                    sel = rb[(rb.matrix == mat) & (rb.reorder_method == order) & (rb.reorder_hash == h)]
                    if sel.empty:
                        continue
                    t_r = float(sel.reorder_time_ms.iloc[-1])
                    perm = torch.tensor(spmatkit._load_row_perm(mat, order, h), dtype=torch.int64, device="cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ip, ix = (ip0, ix0) if perm is None else gpu_permute(ip0, ix0, perm)
                t_perm = sync_ms(t0) if perm is not None else 0.0

                vals = np.ones(ix.numel(), dtype=np.float32 if dt == torch.float32 else np.float64)
                A = sp.csr_matrix((vals, ix.cpu().numpy(), ip.cpu().numpy()), shape=(n, n))
                t0 = time.perf_counter()
                P = kern.prepare(A)
                # DASP returns y in its internal row order: y_dasp[i] == y_csr[order_rid[i]].
                rid = None
                if hasattr(kern, "order_rid"):
                    rid = torch.as_tensor(np.asarray(kern.order_rid(P)), dtype=torch.int64, device="cuda")
                t_prep = sync_ms(t0)

                outdeg = torch.tensor(np.asarray(A.sum(0)).ravel(), device="cuda", dtype=dt).clamp_min(1)
                inv = 1.0 / outdeg
                tele = (1 - args.damping) / n
                spmv_ms = [0.0]

                def step(x):
                    y, ms = kern.run(P, (x * inv).contiguous())
                    spmv_ms[0] += ms
                    if rid is not None:
                        y = torch.empty_like(y).index_copy_(0, rid, y)
                    return args.damping * y + tele

                x = torch.full((n,), 1.0 / n, device="cuda", dtype=dt)
                for _ in range(3):
                    step(x)
                spmv_ms[0] = 0.0
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(args.iters):
                    x_new = step(x)
                    x = x_new
                t_iter = sync_ms(t0)
                rows.append(dict(
                    matrix=mat, kernel=kname, order=order, n=n, nnz=A.nnz,
                    reorder_ms=t_r, perm_ms=t_perm, prep_ms=t_prep,
                    iter_ms=t_iter / args.iters, spmv_ms_per_iter=spmv_ms[0] / args.iters,
                    solve_ms=t_iter, rank_sum=float(x.sum()),
                ))
                print(rows[-1], flush=True)
                del P
                torch.cuda.empty_cache()
    exists = os.path.exists(args.out)
    pd.DataFrame(rows).to_csv(args.out, index=False, mode="a" if exists else "w", header=not exists)


if __name__ == "__main__":
    main()
