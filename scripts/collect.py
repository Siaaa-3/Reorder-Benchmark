"""Build the paper-facing data tables of Reorder-Benchmark from the raw benchmark CSVs.

Scope: min60 (300 SuiteSparse matrices), ORIGIN + five reorderings at their paper hashes.
Re-runnable; every output is overwritten.

    python scripts/collect.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

P = "/cnic/work/lis/projects"
ROOT = os.path.join(P, "Reorder-Benchmark")
D = os.path.join(ROOT, "data")
HASH = {
    "acc": "5c9e3da11c1e",
    "dtc-tca": "48301ddacf3a",
    "groot-py": "94e0ab87c116",
    "clusterwise-hier": "d4e368685f0d",
    "sporder-csg": "a609629886c6",
}
METHODS = list(HASH)
SPMM_K = ["cusparse-spmm", "acc-spmm", "acc-spmm-balance", "dtc-spmm", "flashsparse", "voltrix"]
SPMV_K = ["cusparse-spmv", "cusparse-spmv-alg1", "cusparse-spmv-alg2", "dasp-f64"]
DIMS = [32, 64, 128, 256, 512]
CALLS = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
MIN60 = sorted(open(os.path.join(D, "datasets", "min60.txt")).read().split())


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def out(df, *path):
    f = os.path.join(D, *path)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    df.to_csv(f, index=False)
    print(f"wrote {os.path.relpath(f, ROOT)}  {df.shape}")


def is_main(df):
    return df.reorder_method.map(HASH).eq(df.reorder_hash) | df.reorder_method.eq("ORIGIN")


# ---------------------------------------------------------------- datasets
def datasets():
    st = pd.read_csv(os.path.join(D, "datasets", "suitesparse_all_stats.csv"))
    st = st.drop_duplicates("name").set_index("name")
    t = st.loc[MIN60, ["id", "group", "kind", "category", "rows", "cols", "nnz", "nnz_per_row",
                       "is_symmetric", "psym", "nsym"]].reset_index(names="matrix")
    t["in_graph_set"] = t.matrix.isin(open(os.path.join(D, "datasets", "graph_set.txt")).read().split())
    out(t, "datasets", "min60_matrix_info.csv")
    q = t[["rows", "nnz", "nnz_per_row"]].describe(percentiles=[.25, .5, .75]).T.reset_index(names="stat")
    out(q, "datasets", "min60_size_summary.csv")
    k = t.groupby("kind").agg(n=("matrix", "size"), rows_median=("rows", "median"),
                             nnz_median=("nnz", "median")).sort_values("n", ascending=False).reset_index()
    out(k, "datasets", "min60_by_kind.csv")
    return t


# ---------------------------------------------------------------- reorder
def reorder_time():
    r = pd.read_csv(os.path.join(P, "reordering-bench/results/reorder_bench.csv"), low_memory=False)
    r = r[r.matrix.isin(MIN60) & r.reorder_method.isin(METHODS)]
    r = r[r.reorder_method.map(HASH).eq(r.reorder_hash)]
    ok = r[r.success == 1].sort_values("timestamp").groupby(["matrix", "reorder_method"]).tail(1)
    cols = ["matrix", "reorder_method", "reorder_hash", "reorder_time_ms", "load_matrix_ms", "prep_ms",
            "perm_trans_ms", "bandwidth", "profile", "tc_num", "tc_fill_rate", "params_json"]
    out(ok[cols].sort_values(["matrix", "reorder_method"]), "reorder", "reorder_time_min60.csv")
    rows = []
    for m in METHODS:
        x = ok[ok.reorder_method == m].reorder_time_ms
        rows.append(dict(method=m, n=len(x), median_ms=x.median(), geomean_ms=gm(x), mean_ms=x.mean(),
                         p25_ms=x.quantile(.25), p75_ms=x.quantile(.75), max_ms=x.max(),
                         params=ok[ok.reorder_method == m].params_json.iloc[0] if len(x) else ""))
    out(pd.DataFrame(rows), "reorder", "reorder_time_summary.csv")
    return ok.set_index(["matrix", "reorder_method"]).reorder_time_ms


# ---------------------------------------------------------------- kernels
def kernel_tables(kind, rt):
    if kind == "spmm":
        f, kcol, kernels, dims = "spmm-bench/results/spmm_bench.csv", "spmm_method", SPMM_K, DIMS
    else:
        f, kcol, kernels, dims = "spmv-bench/results/spmv_bench.csv", "spmv_method", SPMV_K, [1]
    d = pd.read_csv(os.path.join(P, f), low_memory=False)
    d = d[d.matrix.isin(MIN60) & d[kcol].isin(kernels) & d.feature_dim.isin(dims) & is_main(d)
          & (d.success == 1) & (d.warmup == 30) & (d.iterations == 100)]
    key = ["matrix", "reorder_method", kcol, "feature_dim"]
    d = d.drop_duplicates(key, keep="last").rename(columns={kcol: "kernel"})
    raw = d[["matrix", "reorder_method", "reorder_hash", "kernel", "feature_dim", "num_rows", "nnz",
             "time_ms", "prepare_time_ms"]].sort_values(["matrix", "reorder_method", "kernel", "feature_dim"])
    out(raw, kind, f"{kind}_time_min60.csv")

    o = raw[raw.reorder_method == "ORIGIN"].set_index(["matrix", "kernel", "feature_dim"])
    r = raw[raw.reorder_method != "ORIGIN"].join(
        o[["time_ms", "prepare_time_ms"]].add_suffix("_orig"), on=["matrix", "kernel", "feature_dim"]).dropna(
        subset=["time_ms_orig"])
    r["reorder_time_ms"] = [rt.get((m, k), np.nan) for m, k in zip(r.matrix, r.reorder_method)]
    r["speedup"] = r.time_ms_orig / r.time_ms
    r["saved_ms_per_call"] = r.time_ms_orig - r.time_ms
    r["breakeven_calls"] = np.where(r.saved_ms_per_call > 0, r.reorder_time_ms / r.saved_ms_per_call, np.inf)
    out(r.drop(columns=["reorder_hash"]), kind, f"{kind}_speedup_min60.csv")

    def summ(g):
        be = g.breakeven_calls
        s = dict(n=len(g), n_matrices=g.matrix.nunique(), speedup_geomean=gm(g.speedup),
                 speedup_median=g.speedup.median(), speedup_p25=g.speedup.quantile(.25),
                 speedup_p75=g.speedup.quantile(.75), speedup_max=g.speedup.max(),
                 win_rate=(g.speedup > 1).mean(), win_rate_5pct=(g.speedup > 1.05).mean(),
                 loss_rate_5pct=(g.speedup < 0.95).mean(),
                 breakeven_finite_frac=np.isfinite(be).mean(),
                 breakeven_median_finite=be[np.isfinite(be)].median())
        for c in CALLS:
            s[f"paid_off_within_{int(c):d}"] = (be <= c).mean()
        return pd.Series(s)

    groups = {"by_method": ["reorder_method"], "by_method_kernel": ["reorder_method", "kernel"],
              "by_kernel": ["kernel"]}
    if kind == "spmm":
        groups.update(by_method_dim=["reorder_method", "feature_dim"],
                      by_method_kernel_dim=["reorder_method", "kernel", "feature_dim"])
    for name, g in groups.items():
        s = r.groupby(g).apply(summ, include_groups=False).reset_index()
        out(s, kind, f"{kind}_summary_{name}.csv")

    cov = raw.groupby(["kernel", "feature_dim", "reorder_method"]).matrix.nunique().unstack().reset_index()
    out(cov, kind, f"{kind}_coverage.csv")
    return r


def total_time_choice(r, kind):
    """Best method per (matrix, kernel, dim) when the operator is called N times (incl. ORIGIN)."""
    rows = []
    for c in CALLS:
        x = r.assign(total=r.reorder_time_ms + c * r.time_ms)
        base = x.drop_duplicates(["matrix", "kernel", "feature_dim"]).assign(
            reorder_method="ORIGIN", total=lambda z: c * z.time_ms_orig)
        y = pd.concat([x, base], ignore_index=True)
        best = y.loc[y.groupby(["matrix", "kernel", "feature_dim"]).total.idxmin()]
        v = best.reorder_method.value_counts(normalize=True)
        rows.append(dict(calls=int(c), **{m: v.get(m, 0.0) for m in ["ORIGIN", *METHODS]}))
    out(pd.DataFrame(rows), kind, f"{kind}_best_choice_by_calls.csv")


# ---------------------------------------------------------------- structure
def structure(spmm):
    f = os.path.join(D, "structure", "structure_metrics_min60.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    s = s[s.error.isna()].drop_duplicates(["matrix", "reorder_method"], keep="last")
    num = ["bandwidth", "profile", "tc_num", "tc_fill_rate", "window_n_col", "col_spread_norm",
           "row_spread_norm", "reuse_distance", "window_col_spread_norm", "window_row_spread_norm"]
    o = s[s.reorder_method == "ORIGIN"].set_index("matrix")[num]
    r = s[s.reorder_method != "ORIGIN"].set_index("matrix")
    ratio = (r[num] / o.reindex(r.index)[num]).add_suffix("_ratio")
    ratio["reorder_method"] = r.reorder_method
    ratio = ratio.reset_index()
    out(ratio, "structure", "structure_ratio_vs_origin_min60.csv")
    agg = ratio.groupby("reorder_method").agg(
        n=("matrix", "size"), **{f"{c}_geomean": (f"{c}_ratio", gm) for c in num},
        **{f"{c}_improved_frac": (f"{c}_ratio", lambda v, c=c: (v < 1).mean() if c != "tc_fill_rate"
                                  else (v > 1).mean()) for c in num}).reset_index()
    out(agg, "structure", "structure_ratio_summary.csv")
    sp = spmm.groupby(["matrix", "reorder_method", "kernel"]).speedup.apply(gm).reset_index()
    m = sp.merge(ratio, on=["matrix", "reorder_method"])
    rows = []
    for k, g in m.groupby("kernel"):
        for c in num:
            rows.append(dict(kernel=k, metric=f"{c}_ratio", n=len(g),
                             spearman_with_speedup=g[f"{c}_ratio"].corr(g.speedup, method="spearman")))
    out(pd.DataFrame(rows), "structure", "structure_speedup_correlation.csv")


# ---------------------------------------------------------------- selection rules
def selection_rules(spmm, info):
    sp = spmm.groupby(["matrix", "reorder_method"]).speedup.apply(gm).unstack()
    best = sp.idxmax(1).rename("best_method")
    t = info.set_index("matrix")[["rows", "nnz", "nnz_per_row", "kind"]].join(sp).join(best)
    t["best_speedup"] = sp.max(1)
    sm = os.path.join(D, "structure", "structure_metrics_min60.csv")
    if os.path.exists(sm):
        s = pd.read_csv(sm)
        s = s[(s.reorder_method == "ORIGIN") & s.error.isna()].drop_duplicates("matrix").set_index("matrix")
        t = t.join(s[["row_len_gini", "row_len_cv", "tc_fill_rate", "bandwidth"]])
        t["bandwidth_norm"] = t.bandwidth / t.rows
    out(t.reset_index(names="matrix"), "selection", "per_matrix_best_method_spmm.csv")
    feats = [c for c in ["rows", "nnz_per_row", "row_len_gini", "tc_fill_rate", "bandwidth_norm"] if c in t]
    rows = []
    for f in feats:
        t[f"{f}_bin"] = pd.qcut(t[f], 3, labels=["low", "mid", "high"], duplicates="drop")
        for b, g in t.groupby(f"{f}_bin", observed=True):
            row = dict(feature=f, bin=str(b), n=len(g), range=f"[{g[f].min():.4g}, {g[f].max():.4g}]",
                       reorder_helps_frac=(g.best_speedup > 1.05).mean())
            row.update({f"gm_{m}": gm(g[m]) for m in METHODS if m in g})
            row.update({f"best_{m}": (g.best_method == m).mean() for m in METHODS})
            rows.append(row)
    out(pd.DataFrame(rows), "selection", "selection_by_feature_tercile.csv")


# ---------------------------------------------------------------- e2e
def e2e():
    e = os.path.join(D, "e2e")
    frames = [pd.read_csv(os.path.join(e, f)) for f in ["e2e_gcn_dtc_voltrix.csv", "e2e_gcn_more_kernels.csv"]
              if os.path.exists(os.path.join(e, f))]
    E = 200
    if frames:
        d = pd.concat(frames).drop_duplicates(["matrix", "kernel", "order"], keep="last")
        pt = pd.read_csv(os.path.join(e, "perm_time_sporder.csv")).set_index("matrix").perm_ms_sporder
        d["perm_ms"] = np.where(d.order == "ORIGIN", 0.0, d.matrix.map(pt).fillna(d.perm_ms))
        d["total_ms"] = d.reorder_ms + d.perm_ms + d.prep_ms + E * d.epoch_ms
        d = e2e_derive(d, "epoch_ms", "total_ms")
        out(d, "e2e", "e2e_gcn_all_derived.csv")
        out(e2e_summary(d, "epoch", E), "e2e", "e2e_gcn_summary.csv")
    f = os.path.join(e, "e2e_pagerank.csv")
    if os.path.exists(f):
        d = pd.read_csv(f).drop_duplicates(["matrix", "kernel", "order"], keep="last")
        Iters = 100
        d["total_ms"] = d.reorder_ms + d.perm_ms + d.prep_ms + Iters * d.iter_ms
        d = e2e_derive(d, "iter_ms", "total_ms")
        out(d, "e2e", "e2e_pagerank_derived.csv")
        out(e2e_summary(d, "iter", Iters), "e2e", "e2e_pagerank_summary.csv")


def e2e_derive(d, step, total):
    o = d[d.order == "ORIGIN"].set_index(["matrix", "kernel"])
    d = d.join(o[[total, step]].add_suffix("_orig"), on=["matrix", "kernel"])
    d["e2e_speedup"] = d[f"{total}_orig"] / d[total]
    d["step_speedup"] = d[f"{step}_orig"] / d[step]
    gain = d[f"{step}_orig"] - d[step]
    d["breakeven_steps"] = np.where(gain > 0, (d.reorder_ms + d.perm_ms) / gain, np.inf)
    return d


def e2e_summary(d, step, n_steps):
    rows = []
    for (k, m), x in d[d.order != "ORIGIN"].groupby(["kernel", "order"]):
        be = x.breakeven_steps[np.isfinite(x.breakeven_steps)]
        rows.append(dict(kernel=k, method=m, n=len(x), **{f"{step}_speedup_gm": gm(x.step_speedup)},
                         e2e_speedup_gm=gm(x.e2e_speedup), e2e_faster_frac=(x.e2e_speedup > 1).mean(),
                         **{f"breakeven_within_{n_steps}": (x.breakeven_steps <= n_steps).mean()},
                         breakeven_median_finite=float(np.median(be)) if len(be) else np.inf,
                         reorder_ms_median=x.reorder_ms.median(), perm_ms_median=x.perm_ms.median(),
                         prep_ms_median=x.prep_ms.median()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- stability
def stability():
    s = os.path.join(D, "stability")
    out_rows = []
    for kind, kcol in [("spmm", "spmm_method"), ("spmv", "spmv_method")]:
        reps = [f for f in sorted(os.listdir(s)) if f.startswith(f"{kind}_rep")] if os.path.isdir(s) else []
        if len(reps) < 2:
            continue
        d = pd.concat([pd.read_csv(os.path.join(s, f)).assign(rep=f) for f in reps])
        d = d[d.success == 1]
        g = d.groupby(["matrix", "reorder_method", kcol, "feature_dim"]).time_ms
        c = pd.DataFrame({"n_reps": g.size(), "mean_ms": g.mean(), "std_ms": g.std(),
                          "cv": g.std() / g.mean()}).reset_index().rename(columns={kcol: "kernel"})
        out(c, "stability", f"{kind}_cv_per_case.csv")
        for k, x in c.groupby("kernel"):
            out_rows.append(dict(kind=kind, kernel=k, n=len(x), cv_median=x.cv.median(),
                                 cv_p90=x.cv.quantile(.9), cv_max=x.cv.max(), frac_cv_below_2pct=(x.cv < .02).mean()))
        sp = d.pivot_table(index=["matrix", kcol, "feature_dim", "rep"], columns="reorder_method",
                           values="time_ms").dropna()
        if "sporder-csg" in sp:
            v = (sp.ORIGIN / sp["sporder-csg"]).groupby(level=[0, 1, 2])
            sv = pd.DataFrame({"speedup_mean": v.mean(), "speedup_std": v.std(),
                               "sign_consistent": v.apply(lambda z: (z > 1).all() or (z <= 1).all())}).reset_index()
            out(sv, "stability", f"{kind}_speedup_variation.csv")
    if out_rows:
        out(pd.DataFrame(out_rows), "stability", "stability_summary.csv")


def main():
    info = datasets()
    rt = reorder_time()
    spmm = kernel_tables("spmm", rt)
    total_time_choice(spmm, "spmm")
    spmv = kernel_tables("spmv", rt)
    total_time_choice(spmv, "spmv")
    a = spmm.groupby("reorder_method").speedup.apply(gm).rename("spmm_speedup_geomean")
    b = spmv.groupby("reorder_method").speedup.apply(gm).rename("spmv_speedup_geomean")
    w1 = spmm.groupby("reorder_method").speedup.apply(lambda v: (v > 1).mean()).rename("spmm_win_rate")
    w2 = spmv.groupby("reorder_method").speedup.apply(lambda v: (v > 1).mean()).rename("spmv_win_rate")
    out(pd.concat([a, w1, b, w2], axis=1).reset_index(), "spmv", "spmm_vs_spmv_by_method.csv")
    structure(spmm)
    selection_rules(spmm, info)
    e2e()
    stability()
    json.dump({"hash": HASH, "spmm_kernels": SPMM_K, "spmv_kernels": SPMV_K, "dims": DIMS,
               "warmup": 30, "iterations": 100, "matrices": "min60 (300)"},
              open(os.path.join(D, "config.json"), "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
