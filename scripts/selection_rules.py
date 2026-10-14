"""T5 selection rules from ORIGIN-only matrix features (no reordering needed to evaluate).

Outputs in data/selection/:
  matrix_features_labels.csv   per-matrix ORIGIN features + per-method TC-kernel geomean speedup
  feature_auc.csv              single-feature AUC for "reordering helps"
  tree_cv.csv                  depth-1..3 decision tree CV accuracy vs majority baseline
  tree_rules.txt               the depth-2 tree as text
  decision_table.csv           per leaf: share helped, geomean speedup per method, best method by call count
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

R = os.path.join(os.path.dirname(__file__), "..", "data")
METHODS = ["acc", "dtc-tca", "groot-py", "clusterwise-hier", "sporder-csg"]
TC_KERNELS = ["acc-spmm", "acc-spmm-balance", "dtc-spmm", "flashsparse", "voltrix"]
HELP = 1.05
CALLS = [1e3, 1e5, 1e7]
FEATURES = {
    "tc_fill_rate": "Tensor Core 块填充率",
    "row_len_gini": "行长基尼系数",
    "bandwidth_norm": "归一化带宽",
    "reuse_norm": "归一化复用距离",
    "nnz_per_row": "平均每行非零元",
    "log10_rows": "规模(log10 行数)",
}


def gmean(x):
    return float(np.exp(np.log(x).mean()))


def features():
    s = pd.read_csv(os.path.join(R, "structure", "structure_metrics_min60.csv"))
    o = s[s.reorder_method == "ORIGIN"].drop_duplicates("matrix").set_index("matrix")
    f = pd.DataFrame(index=o.index)
    f["tc_fill_rate"] = o.tc_fill_rate
    f["row_len_gini"] = o.row_len_gini
    f["bandwidth_norm"] = o.bandwidth / o.rows
    f["reuse_norm"] = o.reuse_distance / o.nnz / o.rows
    f["nnz_per_row"] = o.nnz / o.rows
    f["log10_rows"] = np.log10(o.rows)
    return f


def labels(sp):
    tc = sp[sp.kernel.isin(TC_KERNELS)]
    g = tc.groupby(["matrix", "reorder_method"]).speedup.apply(gmean).unstack()[METHODS]
    g["best_method"] = g[METHODS].idxmax(axis=1)
    g["best_speedup"] = g[METHODS].max(axis=1)
    g["helps"] = (g.best_speedup >= HELP).astype(int)
    cu = sp[sp.kernel == "cusparse-spmm"].groupby("matrix").speedup.apply(gmean)
    g["cusparse_best_method_gm"] = cu
    return g


def best_by_calls(sp, calls):
    """Per (matrix, kernel, dim) choose min total time incl. ORIGIN; return per-matrix majority choice."""
    x = sp.assign(total=sp.reorder_time_ms + calls * sp.time_ms)
    base = x.drop_duplicates(["matrix", "kernel", "feature_dim"]).assign(
        reorder_method="ORIGIN", total=lambda z: calls * z.time_ms_orig)
    y = pd.concat([x, base], ignore_index=True)
    best = y.loc[y.groupby(["matrix", "kernel", "feature_dim"]).total.idxmin()]
    return best


def main():
    sp = pd.read_csv(os.path.join(R, "spmm", "spmm_speedup_min60.csv"))
    f = features()
    lab = labels(sp)
    t = f.join(lab, how="inner")
    t.reset_index(names="matrix").to_csv(os.path.join(R, "selection", "matrix_features_labels.csv"), index=False)

    auc = []
    for c in FEATURES:
        a = roc_auc_score(t.helps, t[c])
        auc.append(dict(feature=c, name_zh=FEATURES[c], auc=a, auc_abs=max(a, 1 - a),
                        direction="higher→helps" if a >= .5 else "lower→helps"))
    auc = pd.DataFrame(auc).sort_values("auc_abs", ascending=False)
    auc.to_csv(os.path.join(R, "selection", "feature_auc.csv"), index=False)

    X, y = t[list(FEATURES)].values, t.helps.values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    rows = [dict(model="majority", depth=0, acc_mean=max(y.mean(), 1 - y.mean()), acc_std=0.0)]
    for d in (1, 2, 3):
        clf = DecisionTreeClassifier(max_depth=d, min_samples_leaf=15, random_state=0)
        s = cross_val_score(clf, X, y, cv=cv)
        rows.append(dict(model="tree", depth=d, acc_mean=s.mean(), acc_std=s.std()))
    pd.DataFrame(rows).to_csv(os.path.join(R, "selection", "tree_cv.csv"), index=False)

    clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=15, random_state=0).fit(X, y)
    with open(os.path.join(R, "selection", "tree_rules.txt"), "w") as fh:
        fh.write(export_text(clf, feature_names=list(FEATURES), decimals=3))
    t["leaf"] = clf.apply(X)

    choice = {c: best_by_calls(sp, c) for c in CALLS}
    out = []
    for leaf, g in t.groupby("leaf"):
        rule = describe_leaf(clf, leaf)
        r = dict(leaf=int(leaf), rule=rule, n=len(g), helps_frac=g.helps.mean(),
                 best_speedup_gm=gmean(g.best_speedup))
        for m in METHODS:
            r[f"gm_{m}"] = gmean(g[m])
        for c, b in choice.items():
            v = b[b.matrix.isin(g.index) & b.kernel.isin(TC_KERNELS)].reorder_method.value_counts(normalize=True)
            r[f"best_at_{int(c):.0e}"] = v.index[0]
            r[f"best_at_{int(c):.0e}_share"] = v.iloc[0]
        out.append(r)
    pd.DataFrame(out).to_csv(os.path.join(R, "selection", "decision_table.csv"), index=False)
    print(auc.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(open(os.path.join(R, "selection", "tree_rules.txt")).read())
    print(pd.DataFrame(out).round(3).to_string(index=False))


def describe_leaf(clf, leaf):
    tr = clf.tree_
    names = list(FEATURES)
    path = []

    def walk(node, conds):
        if node == leaf:
            path.extend(conds)
            return True
        if tr.children_left[node] == -1:
            return False
        f, th = names[tr.feature[node]], tr.threshold[node]
        return (walk(tr.children_left[node], conds + [f"{f}<={th:.3g}"])
                or walk(tr.children_right[node], conds + [f"{f}>{th:.3g}"]))

    walk(0, [])
    return " & ".join(path)


if __name__ == "__main__":
    main()
