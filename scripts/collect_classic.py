"""Classic orderings on min60 compared with the five paper methods: reorder time, SpMM (all dense
widths), SpMV and GCN/PageRank end-to-end.

The N=128 headline table uses only matrices for which every classic method has an SpMM result, so the
modern methods are summarized on the same subset.

    python scripts/collect_classic.py
"""
import os

import numpy as np
import pandas as pd

from collect import D, MIN60, P, SPMM_K, SPMV_K, e2e_derive, e2e_summary, gm, out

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


def classic_kernel(rt, kind):
    """All dense widths (SpMM) or SpMV: classic rows joined with the paper's ORIGIN baseline, plus modern rows."""
    if kind == "spmm":
        f, kcol, kernels = "spmm-bench/results/spmm_bench.csv", "spmm_method", SPMM_K
    else:
        f, kcol, kernels = "spmv-bench/results/spmv_bench.csv", "spmv_method", SPMV_K
    d = pd.read_csv(os.path.join(P, f), low_memory=False)
    d = d[d.matrix.isin(MIN60) & d[kcol].isin(kernels) & d.reorder_method.isin(CLASSIC) & (d.success == 1)
          & (d.warmup == 30) & (d.iterations == 100)]
    h = rt.reorder_hash.rename("saved_hash").reset_index()
    d = d.merge(h, on=["matrix", "reorder_method"])
    d = d[d.reorder_hash == d.saved_hash].rename(columns={kcol: "kernel"})
    d = d.drop_duplicates(["matrix", "reorder_method", "kernel", "feature_dim"], keep="last")
    base = pd.read_csv(os.path.join(D, kind, f"{kind}_time_min60.csv"))
    o = base[base.reorder_method == "ORIGIN"].set_index(["matrix", "kernel", "feature_dim"]).time_ms.rename("time_ms_orig")
    c = d[["matrix", "reorder_method", "kernel", "feature_dim", "time_ms"]].join(
        o, on=["matrix", "kernel", "feature_dim"]).dropna()
    c["reorder_time_ms"] = [rt.loc[(m, k), "reorder_time_ms"] for m, k in zip(c.matrix, c.reorder_method)]
    sp = pd.read_csv(os.path.join(D, kind, f"{kind}_speedup_min60.csv"))
    sp = sp[["matrix", "reorder_method", "kernel", "feature_dim", "time_ms", "time_ms_orig", "reorder_time_ms"]]
    allm = pd.concat([c, sp], ignore_index=True)
    allm["speedup"] = allm.time_ms_orig / allm.time_ms
    saved = allm.time_ms_orig - allm.time_ms
    allm["breakeven_calls"] = np.where(saved > 0, allm.reorder_time_ms / saved, np.inf)
    out(allm, "classic", f"{kind}_all_methods_all_dims.csv")
    rows = []
    for (m, dim), g in allm.groupby(["reorder_method", "feature_dim"]):
        be = g.breakeven_calls
        rows.append(dict(method=m, kind="classic" if m in CLASSIC else "modern", feature_dim=dim,
                         n_matrices=g.matrix.nunique(), n=len(g), speedup_gm=gm(g.speedup),
                         win_rate=(g.speedup > 1).mean(), loss_rate_5pct=(g.speedup < 0.95).mean(),
                         breakeven_median_finite=be[np.isfinite(be)].median(),
                         paid_off_within_1e4=(be <= 1e4).mean()))
    out(pd.DataFrame(rows), "classic", f"{kind}_classic_vs_modern_by_dim.csv")
    k = allm.groupby(["reorder_method", "feature_dim", "kernel"]).speedup.apply(gm).unstack().reset_index()
    out(k, "classic", f"{kind}_classic_vs_modern_by_kernel_dim.csv")


def classic_e2e():
    """GCN / PageRank end-to-end for classic orderings (each run carries its own ORIGIN baseline)."""
    for app, step, n_steps in [("gcn", "epoch_ms", 200), ("pagerank", "iter_ms", 100)]:
        fs = [os.path.join(D, "classic", f"e2e_{app}_classic{s}.csv") for s in ("", "_rest")]
        frames = [pd.read_csv(f) for f in fs if os.path.exists(f)]
        if not frames:
            continue
        d = pd.concat(frames).drop_duplicates(["matrix", "kernel", "order"], keep="last")
        d["total_ms"] = d.reorder_ms + d.perm_ms + d.prep_ms + n_steps * d[step]
        d = e2e_derive(d, step, "total_ms")
        out(d, "classic", f"e2e_{app}_classic_derived.csv")
        out(e2e_summary(d, step.split("_")[0], n_steps), "classic", f"e2e_{app}_classic_summary.csv")


if __name__ == "__main__":
    rt = classic_reorder_time()
    classic_spmm(rt)
    classic_kernel(rt, "spmm")
    classic_kernel(rt, "spmv")
    classic_e2e()
