"""Generate all paper figures (bilingual axis labels, 300 dpi PNG + TIFF-free JPG)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

for f in ["NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"]:
    p = Path.home() / ".fonts" / f
    if p.exists():
        fm.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "savefig.dpi": 300,
})

METHODS = ["acc", "dtc-tca", "groot-py", "clusterwise-hier", "sporder-csg"]
MNAME = {"ORIGIN": "原始顺序 Original", "acc": "ACC", "dtc-tca": "DTC-TCA", "groot-py": "Groot",
         "clusterwise-hier": "Clusterwise", "sporder-csg": "SpOrder-CSG"}
MCOLOR = {"ORIGIN": "#7f7f7f", "acc": "#1f77b4", "dtc-tca": "#ff7f0e", "groot-py": "#2ca02c",
          "clusterwise-hier": "#9467bd", "sporder-csg": "#d62728"}
KERNELS = ["cusparse-spmm", "acc-spmm", "acc-spmm-balance", "dtc-spmm", "flashsparse", "voltrix"]
KNAME = {"cusparse-spmm": "cuSPARSE", "acc-spmm": "Acc-SpMM", "acc-spmm-balance": "Acc-SpMM-B",
         "dtc-spmm": "DTC-SpMM", "flashsparse": "FlashSparse", "voltrix": "Voltrix",
         "cusparse-spmv": "cuSPARSE", "dasp-f64": "DASP"}
TC_KERNELS = KERNELS[1:]


def gmean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def save(fig, name):
    from matplotlib.ticker import NullFormatter
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == "log":
            ax.yaxis.set_minor_formatter(NullFormatter())
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.jpg", bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    print("saved", name)


spmm = pd.read_csv(D / "spmm/spmm_speedup_min60.csv")
spmv = pd.read_csv(D / "spmv/spmv_speedup_min60.csv")
stime = pd.read_csv(D / "spmm/spmm_time_min60.csv")
vtime = pd.read_csv(D / "spmv/spmv_time_min60.csv")
rtime = pd.read_csv(D / "reorder/reorder_time_min60.csv")
struct = pd.read_csv(D / "structure/structure_metrics_min60.csv")


# Figure 1: density maps of three representative matrices under every ordering
def fig_cases():
    cases = [("vsp_bcsstk30_500sep_10in_1Kout", "a"), ("rgg_n_2_17_s0", "b"), ("loc-Gowalla", "c")]
    short = {"vsp_bcsstk30_500sep_10in_1Kout": "vsp_bcsstk30"}
    orders = ["ORIGIN"] + METHODS
    sp = spmm[(spmm.kernel == "acc-spmm-balance") & (spmm.feature_dim == 128)].set_index(["matrix", "reorder_method"]).speedup
    fig, axes = plt.subplots(len(cases), len(orders), figsize=(7.2, 3.9))
    for i, (m, tag) in enumerate(cases):
        z = np.load(D / "cases" / f"{m}.density.npz")
        for j, o in enumerate(orders):
            ax = axes[i, j]
            g = z[o].astype(float)
            g[g <= 0] = np.nan
            ax.imshow(g, cmap="viridis", norm=LogNorm(vmin=1, vmax=np.nanmax(g)), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(MNAME[o].replace("原始顺序 Original", "原始 Original"))
            if j == 0:
                ax.set_ylabel(f"({tag}) {short.get(m, m)}", fontsize=7)
            if o != "ORIGIN":
                s = sp.get((m, o), np.nan)
                ax.text(0.97, 0.03, f"{s:.2f}×", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7, color="white", bbox=dict(fc="black", alpha=0.55, pad=1, lw=0))
    fig.subplots_adjust(wspace=0.04, hspace=0.08)
    save(fig, "fig1_cases")


# Figure 2: speedup landscape (geomean / win-rate heatmap + ECDF)
def fig_speedup():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    gm = np.zeros((len(METHODS), len(KERNELS))); wr = np.zeros_like(gm)
    for i, m in enumerate(METHODS):
        for j, k in enumerate(KERNELS):
            s = spmm[(spmm.reorder_method == m) & (spmm.kernel == k)].speedup
            gm[i, j] = gmean(s); wr[i, j] = (s > 1).mean()
    im = a.imshow(gm, cmap="RdBu_r", vmin=0.8, vmax=1.2)
    for i in range(len(METHODS)):
        for j in range(len(KERNELS)):
            a.text(j, i, f"{gm[i, j]:.2f}\n{wr[i, j]*100:.0f}%", ha="center", va="center", fontsize=6.5)
    a.set_xticks(range(len(KERNELS)), [KNAME[k] for k in KERNELS], rotation=30, ha="right")
    a.set_yticks(range(len(METHODS)), [MNAME[m] for m in METHODS])
    a.set_title("(a) 几何平均加速比与加速占比\nGeomean speedup and win rate")
    fig.colorbar(im, ax=a, fraction=0.04, pad=0.02).set_label("加速比 Speedup")
    for m in METHODS:
        s = np.sort(spmm[spmm.reorder_method == m].speedup.values)
        b.plot(s, np.arange(1, len(s) + 1) / len(s), color=MCOLOR[m], label=MNAME[m], lw=1.2)
    b.axvline(1, color="k", lw=0.6, ls="--")
    b.set_xscale("log"); b.set_xlim(0.25, 4)
    b.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    b.set_xlabel("加速比 Speedup (×)"); b.set_ylabel("累积比例 Cumulative fraction")
    b.set_title("(b) 加速比累积分布\nECDF of speedup (45 000 cases)")
    b.legend(frameon=False, loc="upper left"); b.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig2_speedup")


# Figure 3: reorder cost versus kernel benefit
def fig_cost_benefit():
    s = spmm[spmm.kernel.isin(TC_KERNELS) & (spmm.feature_dim == 128)]
    per = s.groupby(["matrix", "reorder_method"]).agg(sp=("speedup", gmean), rt=("reorder_time_ms", "first")).reset_index()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for m in METHODS:
        x = per[per.reorder_method == m]
        a.scatter(x.rt / 1e3, x.sp, s=4, alpha=0.35, color=MCOLOR[m], lw=0)
        a.scatter(np.median(x.rt) / 1e3, gmean(x.sp), s=70, color=MCOLOR[m], edgecolor="k", lw=0.8,
                  marker="D", label=MNAME[m], zorder=5)
    a.axhline(1, color="k", lw=0.6, ls="--")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.3, 4)
    a.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    a.set_xlabel("重排耗时 Reordering time (s)"); a.set_ylabel("加速比 Speedup (×)")
    a.set_title("(a) 重排开销与收益\nCost versus benefit (TC kernels, N=128)")
    a.legend(frameon=False, fontsize=6.5, loc="upper left"); a.grid(alpha=0.3, which="both", lw=0.3)
    for m in METHODS:
        be = spmm[spmm.reorder_method == m].breakeven_calls.replace(np.inf, np.nan).dropna().sort_values().values
        n = (spmm.reorder_method == m).sum()
        b.plot(be, np.arange(1, len(be) + 1) / n, color=MCOLOR[m], lw=1.2, label=MNAME[m])
    for v, t in [(200, "GCN 200 轮\n200 epochs"), (1e4, "迭代求解\n1e4 iters")]:
        b.axvline(v, color="gray", lw=0.6, ls=":"); b.text(v * 1.15, 0.9, t, fontsize=6, color="gray", va="top")
    b.set_xscale("log"); b.set_xlim(1, 1e10); b.set_ylim(0, 1)
    b.set_xlabel("回本调用次数 Break-even calls"); b.set_ylabel("已回本比例 Fraction paid off")
    b.set_title("(b) 回本调用次数累积分布\nECDF of break-even calls")
    b.grid(alpha=0.3, lw=0.3)
    fig.tight_layout()
    save(fig, "fig3_cost_benefit")


def best_share(time_df, rt, calls, keys):
    t = time_df.merge(rt[["matrix", "reorder_method", "reorder_time_ms"]], on=["matrix", "reorder_method"], how="left")
    t["reorder_time_ms"] = t.reorder_time_ms.fillna(0.0)
    t = t[t.reorder_method.isin(["ORIGIN"] + METHODS)]
    piv_t = t.pivot_table(index=keys, columns="reorder_method", values="time_ms")
    piv_r = t.pivot_table(index=keys, columns="reorder_method", values="reorder_time_ms").fillna(0.0)
    piv_t = piv_t.dropna(); piv_r = piv_r.loc[piv_t.index, piv_t.columns]
    out = []
    for c in calls:
        tot = piv_r + c * piv_t
        out.append(tot.idxmin(axis=1).value_counts(normalize=True).reindex(["ORIGIN"] + METHODS).fillna(0))
    return pd.DataFrame(out, index=calls)


# Figure 4: which ordering minimises total time as the number of calls grows
def fig_best_vs_calls():
    calls = np.logspace(0, 9, 55)
    rt = rtime[rtime.reorder_method.isin(METHODS)]
    s_m = best_share(stime, rt, calls, ["matrix", "kernel", "feature_dim"])
    s_v = best_share(vtime, rt, calls, ["matrix", "kernel"])
    s_m.to_csv(OUT / "fig4_spmm_best_share.csv"); s_v.to_csv(OUT / "fig4_spmv_best_share.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, sh, t in [(axes[0], s_m, "(a) SpMM"), (axes[1], s_v, "(b) SpMV")]:
        ax.stackplot(calls, *[sh[o].values for o in sh.columns], colors=[MCOLOR[o] for o in sh.columns],
                     labels=[MNAME[o] for o in sh.columns], alpha=0.9, lw=0)
        ax.set_xscale("log"); ax.set_xlim(1, 1e9); ax.set_ylim(0, 1)
        ax.set_xlabel("算子调用次数 Number of kernel calls")
        ax.set_title(f"{t} 总耗时最优的排序占比\nShare of orderings with minimum total time")
    axes[0].set_ylabel("占比 Fraction of cases")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    save(fig, "fig4_best_vs_calls")


# Figure 5: structural change explains the speedup
def fig_structure():
    o = struct[struct.reorder_method == "ORIGIN"].set_index("matrix")
    r = struct[struct.reorder_method.isin(METHODS)].copy()
    r["tc_ratio"] = r.tc_num.values / o.loc[r.matrix, "tc_num"].values
    s = spmm[(spmm.kernel == "acc-spmm-balance") & (spmm.feature_dim == 128)]
    x = r.merge(s[["matrix", "reorder_method", "speedup"]], on=["matrix", "reorder_method"])
    corr = pd.read_csv(D / "structure/structure_speedup_correlation.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.1]})
    for m in METHODS:
        y = x[x.reorder_method == m]
        a.scatter(y.tc_ratio, y.speedup, s=5, alpha=0.5, color=MCOLOR[m], label=MNAME[m], lw=0)
    a.set_xscale("log"); a.set_yscale("log")
    a.axhline(1, color="k", lw=0.5, ls="--"); a.axvline(1, color="k", lw=0.5, ls="--")
    a.set_xlim(0.1, 3); a.set_ylim(0.2, 6)
    a.set_xticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"]); a.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    a.set_xlabel("TC块数比值 TC-block count ratio"); a.set_ylabel("加速比 Speedup (×)")
    a.set_title("(a) TC块数变化与加速比（Acc-SpMM-B，N=128）\nTC-block ratio vs. speedup")
    a.legend(frameon=False, markerscale=3, fontsize=6.5); a.grid(alpha=0.3, lw=0.3, which="both")
    metrics = ["tc_num_ratio", "window_n_col_ratio", "reuse_distance_ratio", "profile_ratio", "bandwidth_ratio", "tc_fill_rate_ratio"]
    mlabel = ["TC块数 TC blocks", "窗口列数 Window cols", "重用距离 Reuse dist.", "轮廓 Profile", "带宽 Bandwidth", "TC填充率 TC fill rate"]
    mat = corr.pivot(index="kernel", columns="metric", values="spearman_with_speedup").loc[KERNELS, metrics]
    im = b.imshow(mat.values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            b.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    b.set_xticks(range(len(metrics)), mlabel, fontsize=6.3, rotation=30, ha="right"); b.set_yticks(range(len(KERNELS)), [KNAME[k] for k in KERNELS])
    b.set_title("(b) 结构指标比值与加速比的Spearman相关\nSpearman correlation with speedup")
    fig.colorbar(im, ax=b, fraction=0.04, pad=0.02).set_label("相关系数 Coefficient")
    fig.tight_layout()
    save(fig, "fig5_structure")


# Figure 6: decision regions learned from original-matrix features
def fig_decision():
    f = pd.read_csv(D / "selection/matrix_features_labels.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    sc = ax.scatter(f.reuse_norm, f.bandwidth_norm, c=f.best_speedup, cmap="RdYlBu_r",
                    norm=LogNorm(vmin=0.9, vmax=3), s=np.where(f.helps == 1, 14, 10),
                    marker="o", edgecolor=np.where(f.helps == 1, "k", "none"), lw=0.3)
    t1, t2 = 0.000646, 0.0292
    ax.axvline(t1, color="k", lw=0.9); ax.plot([t1, 10], [t2, t2], color="k", lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(f.reuse_norm.min() / 2, f.reuse_norm.max() * 2); ax.set_ylim(f.bandwidth_norm.min() / 2, 1.5)
    dt = pd.read_csv(D / "selection/decision_table.csv").set_index("leaf")
    for leaf, (x, y) in {1: (t1 / 30, 0.3), 3: (t1 * 8, t2 / 12), 4: (0.03, 0.034)}.items():
        ax.text(x, y, f"区域{'ABC'[[1, 3, 4].index(leaf)]} Region {'ABC'[[1, 3, 4].index(leaf)]}\n"
                      f"n={int(dt.loc[leaf, 'n'])}, 有益 {dt.loc[leaf, 'helps_frac']*100:.0f}%",
                fontsize=6.5, ha="left", bbox=dict(fc="white", alpha=0.8, lw=0.3))
    ax.set_xlabel("归一化重用距离 Normalized reuse distance")
    ax.set_ylabel("归一化带宽 Normalized bandwidth")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("最优加速比 Best speedup (×)")
    cb.set_ticks([1, 1.5, 2, 3], labels=["1", "1.5", "2", "3"]); cb.ax.minorticks_off()
    fig.tight_layout()
    save(fig, "fig9_decision")


# Figure 7: end-to-end GCN training and PageRank
def fig_e2e():
    g = pd.read_csv(D / "e2e/e2e_gcn_summary.csv")
    p = pd.read_csv(D / "e2e/e2e_pagerank_summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})
    w = 0.13
    for i, m in enumerate(METHODS):
        y = g[g.method == m].set_index("kernel").reindex(KERNELS)
        a.bar(np.arange(len(KERNELS)) + (i - 2) * w, y.e2e_speedup_gm, w, color=MCOLOR[m], label=MNAME[m])
    a.axhline(1, color="k", lw=0.6, ls="--")
    a.set_yscale("log"); a.set_ylim(5e-4, 3)
    a.set_xticks(range(len(KERNELS)), [KNAME[k] for k in KERNELS], rotation=20)
    a.set_ylabel("端到端加速比 End-to-end speedup (×)")
    a.set_title("(a) GCN训练200轮（含重排开销）\nGCN training, 200 epochs incl. reordering")
    a.legend(frameon=False, ncol=5, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ks = [k for k in ["cusparse-spmv", "dasp-f64"] if k in set(p.kernel)]
    w2 = 0.8 / len(ks)
    for j, k in enumerate(ks):
        y = p[p.kernel == k].set_index("method").reindex(METHODS)
        b.bar(np.arange(len(METHODS)) + (j - (len(ks) - 1) / 2) * w2, y.e2e_speedup_gm, w2,
              color=[MCOLOR[m] for m in METHODS], hatch=["", "///"][j], edgecolor="k", lw=0.3, label=KNAME[k])
    b.axhline(1, color="k", lw=0.6, ls="--")
    b.set_yscale("log"); b.set_ylim(1e-5, 3)
    b.set_xticks(range(len(METHODS)), [MNAME[m] for m in METHODS], rotation=25, ha="right")
    b.set_title("(b) PageRank 100次迭代\nPageRank, 100 iterations")
    b.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig6_e2e")


# Figure 8: feature width and operator type
def fig_dim_spmv():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    dims = sorted(spmm.feature_dim.unique())
    for m in METHODS:
        y = [gmean(spmm[(spmm.reorder_method == m) & (spmm.feature_dim == d)].speedup) for d in dims]
        a.plot(dims, y, "o-", color=MCOLOR[m], label=MNAME[m], ms=3.5, lw=1.2)
    a.axhline(1, color="k", lw=0.6, ls="--")
    a.set_xscale("log", base=2); a.set_xticks(dims, [str(d) for d in dims])
    a.set_xlabel("稠密矩阵列数 Dense columns N"); a.set_ylabel("几何平均加速比 Geomean speedup (×)")
    a.set_title("(a) SpMM加速比随列数变化\nSpMM speedup versus N")
    a.set_ylim(0.86, 1.22)
    a.legend(frameon=False, fontsize=6.3, ncol=3, loc="lower left"); a.grid(alpha=0.3, lw=0.3)
    pm = spmm[spmm.kernel == "cusparse-spmm"].groupby(["matrix", "reorder_method"]).speedup.apply(gmean)
    pv = spmv[spmv.kernel == "cusparse-spmv"].set_index(["matrix", "reorder_method"]).speedup
    x = pd.concat([pm.rename("m"), pv.rename("v")], axis=1).dropna().reset_index()
    for m in METHODS:
        y = x[x.reorder_method == m]
        b.scatter(y.m, y.v, s=5, alpha=0.5, color=MCOLOR[m], lw=0, label=MNAME[m])
    b.plot([0.2, 5], [0.2, 5], color="k", lw=0.6, ls="--")
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(0.4, 2.5); b.set_ylim(0.4, 2.5)
    for ax in (b,):
        ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"]); ax.set_yticks([0.5, 1, 2], ["0.5", "1", "2"])
    b.set_xlabel("SpMM加速比 SpMM speedup (×)"); b.set_ylabel("SpMV加速比 SpMV speedup (×)")
    b.set_title("(b) 同一矩阵在SpMM与SpMV上的加速（cuSPARSE）\nSpMM vs. SpMV per matrix")
    b.grid(alpha=0.3, lw=0.3, which="both")
    print("spearman spmm-vs-spmv:", x[["m", "v"]].corr("spearman").iloc[0, 1])
    fig.tight_layout()
    save(fig, "fig7_dim_spmv")


# Figure 9: parameter sensitivity (cost-benefit trade-off of parameter settings)
def fig_sensitivity():
    S = D / "sensitivity"
    a = pd.read_csv(S / "csg/reorder_spmm_amortization_csg_tuning.csv")
    lab = pd.read_csv(S / "csg/csg_tuning_stats_by_hash_spmm_dim.csv")[["reorder_hash", "k_ov_cs"]].drop_duplicates()
    full = a.groupby("reorder_hash").matrix.nunique()
    a = a[a.reorder_hash.isin(full[full >= 300].index)]
    a = a[np.isfinite(a.spmm_orig_ms) & (a.spmm_reord_ms > 0)]
    a["sp"] = a.spmm_orig_ms / a.spmm_reord_ms
    agg = a.groupby("reorder_hash").agg(sp=("sp", gmean), rt=("reorder_time_ms", "median")).reset_index().merge(lab, on="reorder_hash")
    agg[["k", "ov", "cs"]] = agg.k_ov_cs.str.split("/", expand=True).astype(int)
    agg.to_csv(OUT / "fig8_csg_configs.csv", index=False)
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    fx = agg[agg.cs > 0]; au = agg[agg.cs == 0]
    sc = l.scatter(fx.rt, fx.sp, c=np.log2(fx.cs), cmap="viridis", vmin=7, vmax=12, s=18 + 6 * fx.ov, edgecolor="k", lw=0.3)
    l.scatter(au.rt, au.sp, color="lightgray", s=18 + 6 * au.ov, edgecolor="k", lw=0.3, label="自动分段 Auto chunk")
    d = agg[agg.reorder_hash == "a609629886c6"]
    l.scatter(d.rt, d.sp, s=150, facecolor="none", edgecolor="#d62728", lw=1.5, label="默认参数 Default")
    l.set_xlabel("重排耗时中位数 Median reordering time (ms)"); l.set_ylabel("几何平均加速比 Geomean speedup (×)")
    l.set_title("(a) SpOrder-CSG 24组参数（300个矩阵）\n24 SpOrder-CSG settings on 300 matrices")
    cb = fig.colorbar(sc, ax=l, fraction=0.05, pad=0.02)
    cb.set_ticks(np.log2([128, 256, 512, 1024, 2048, 4096]), labels=["128", "256", "512", "1024", "2048", "4096"])
    cb.set_label("分段大小 Chunk size"); cb.ax.minorticks_off()
    l.legend(frameon=False, loc="lower right"); l.grid(alpha=0.3, lw=0.3)
    t = pd.read_csv(S / "dtc-tca_groot/tune_res.csv")
    t = pd.concat([t, pd.read_csv(S / "dtc-tca_groot/reorder_bench_tca_tunning.csv")])
    t = t[(t.success == 1) & (t.matrix == "DD")].copy()
    t["ratio"] = t.tc_num_reord / t.tc_num_orig
    t = t.drop_duplicates(["reorder_method", "reorder_hash", "tc_h", "tc_w"])
    for m, mk in [("dtc-tca", "o"), ("groot-py", "s")]:
        x = t[t.reorder_method == m]
        r.scatter(x.reorder_time_ms / 1e3, x.ratio, s=14, marker=mk, color=MCOLOR[m], alpha=0.7, label=f"{MNAME[m]}（{len(x)}组）", lw=0)
        dflt = x[x.reorder_hash == {"dtc-tca": "48301ddacf3a", "groot-py": "94e0ab87c116"}[m]]
        r.scatter(dflt.reorder_time_ms / 1e3, dflt.ratio, s=110, facecolor="none", edgecolor=MCOLOR[m], lw=1.5)
    r.axhline(1, color="k", lw=0.6, ls="--")
    r.set_xscale("log")
    r.set_xlabel("重排耗时 Reordering time (s)"); r.set_ylabel("TC块数比值 TC-block count ratio")
    r.set_title("(b) DTC-TCA与Groot参数扫描（矩阵DD）\nParameter sweeps of DTC-TCA and Groot on DD")
    r.legend(frameon=False, loc="best"); r.grid(alpha=0.3, lw=0.3)
    fig.tight_layout()
    save(fig, "fig8_sensitivity")
    print(agg.sort_values("sp").to_string())
    print(t.groupby("reorder_method").agg(n=("ratio", "size"), rmin=("ratio", "min"), rmax=("ratio", "max"),
                                         tmin=("reorder_time_ms", "min"), tmax=("reorder_time_ms", "max")))


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["cases", "speedup", "cost_benefit", "best_vs_calls", "structure", "decision", "e2e", "dim_spmv"]
    for t in todo:
        globals()[f"fig_{t}"]()
