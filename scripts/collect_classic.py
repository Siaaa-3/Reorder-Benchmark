"""Classic orderings on min60: reorder time and SpMM (N=128) compared with the five paper methods.

Only matrices for which every classic method has an SpMM result are compared, so the
modern methods are summarized on the same subset.

    python scripts/collect_classic.py
"""
import os

import numpy as np
import pandas as pd

from collect import D, MIN60, P, SPMM_K, gm, out

CLASSIC = ["random", "degree", "rcm", "gray", "amd", "gp", "slashburn", "nd"]
MODERN = ["acc", "dtc-tca", "groot-py", "clusterwise-hier", "sporder-csg"]
# RCM results before the SparseBase fix (reordering-bench e7c2d36) are invalid; timestamps are UTC.
RCM_FIXED_AT = "2026-10-14T18:00"
TC_K = SPMM_K[1:]


def classic_reorder_time():
    r = pd.read_csv(os.path.join(P, "reordering-bench/results/reorder_bench.csv"), low_memory=False)
    r = r[r.matrix.isin(MIN60) & r.reorder_method.isin(CLASSIC) & (r.success == 1)]
    r = r[(r.reorder_method != "rcm") | (r.timestamp >= RCM_FIXED_AT)]
    r = r.sort_values("timestamp").groupby(["matrix", "reorder_method"]).tail(1)
    cols = ["matrix", "reorder_method", "reorder_hash", "reorder_time_ms", "prep_ms", "bandwidth", "profile",
            "tc_num", "tc_fill_rate"]
    out(r[cols].sort_values(["matrix", "reorder_method"]), "classic", "classic_reorder_time_min60.csv")
    return r.set_index(["matrix", "reorder_method"])


def classic_spmm(rt):
    d = pd.read_csv(os.path.join(P, "spmm-bench/results/spmm_bench.csv"), low_memory=False)
    d = d[d.matrix.isin(MIN60) & d.spmm_method.isin(SPMM_K) & (d.feature_dim == 128)
          & d.reorder_method.isin(CLASSIC) & (d.success == 1) & (d.warmup == 30) & (d.iterations == 100)]
    h = rt.reorder_hash.rename("saved_hash").reset_index()
    d = d.merge(h, on=["matrix", "reorder_method"])
    d = d[d.reorder_hash == d.saved_hash]
    d = d.drop_duplicates(["matrix", "reorder_method", "spmm_method"], keep="last").rename(columns={"spmm_method": "kernel"})
    base = pd.read_csv(os.path.join(D, "spmm/spmm_time_min60.csv"))
    base = base[base.feature_dim == 128]
    o = base[base.reorder_method == "ORIGIN"].set_index(["matrix", "kernel"]).time_ms.rename("time_ms_orig")
    c = d[["matrix", "reorder_method", "kernel", "time_ms"]].join(o, on=["matrix", "kernel"]).dropna()
    c["reorder_time_ms"] = [rt.loc[(m, k), "reorder_time_ms"] for m, k in zip(c.matrix, c.reorder_method)]
    sp = pd.read_csv(os.path.join(D, "spmm/spmm_speedup_min60.csv"))
    sp = sp[sp.feature_dim == 128][["matrix", "reorder_method", "kernel", "time_ms", "time_ms_orig", "reorder_time_ms"]]
    allm = pd.concat([c, sp], ignore_index=True)
    allm["speedup"] = allm.time_ms_orig / allm.time_ms
    saved = allm.time_ms_orig - allm.time_ms
    allm["breakeven_calls"] = np.where(saved > 0, allm.reorder_time_ms / saved, np.inf)
    out(allm, "classic", "spmm_n128_all_methods.csv")

    full = c.groupby("matrix").apply(lambda g: len(g) == len(CLASSIC) * len(SPMM_K), include_groups=False)
    common = set(full[full].index)
    x = allm[allm.matrix.isin(common)]
    rows = []
    for m in CLASSIC + MODERN:
        g = x[x.reorder_method == m]
        if g.empty:
            continue
        be = g.breakeven_calls
        rows.append(dict(method=m, kind="classic" if m in CLASSIC else "modern", n_matrices=g.matrix.nunique(),
                         speedup_gm=gm(g.speedup), speedup_gm_tc=gm(g[g.kernel.isin(TC_K)].speedup),
                         speedup_gm_cusparse=gm(g[g.kernel == "cusparse-spmm"].speedup),
                         win_rate=(g.speedup > 1).mean(), loss_rate_5pct=(g.speedup < 0.95).mean(),
                         reorder_ms_median=g.drop_duplicates("matrix").reorder_time_ms.median(),
                         breakeven_median_finite=be[np.isfinite(be)].median(),
                         paid_off_within_1e4=(be <= 1e4).mean()))
    cols = ["method", "kind", "n_matrices", "speedup_gm", "speedup_gm_tc", "speedup_gm_cusparse", "win_rate",
            "loss_rate_5pct", "reorder_ms_median", "breakeven_median_finite", "paid_off_within_1e4"]
    out(pd.DataFrame(rows, columns=cols), "classic", "classic_vs_modern_n128.csv")
    k = x.groupby(["reorder_method", "kernel"]).speedup.apply(gm).unstack()
    out(k.reset_index(), "classic", "classic_vs_modern_n128_by_kernel.csv")
    return x


if __name__ == "__main__":
    rt = classic_reorder_time()
    classic_spmm(rt)
