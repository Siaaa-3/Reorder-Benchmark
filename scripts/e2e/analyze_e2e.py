import sys

import numpy as np
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "e2e_gcn.csv"
dst = src.replace(".csv", "_derived.csv")
E = 200
ORDER = ["sporder-csg", "clusterwise-hier", "acc", "dtc-tca", "groot-py"]
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))

d = pd.read_csv(src)
if len(sys.argv) > 2:
    pt = pd.read_csv(sys.argv[2]).set_index("matrix").perm_ms_sporder
    d["perm_ms"] = np.where(d.order == "ORIGIN", 0.0, d.matrix.map(pt))
d["total_ms"] = d.reorder_ms + d.perm_ms + d.prep_ms + E * d.epoch_ms
o = d[d.order == "ORIGIN"].set_index(["matrix", "kernel"])
d = d.join(o[["total_ms", "epoch_ms", "spmm_ms_per_epoch"]].add_suffix("_orig"), on=["matrix", "kernel"])
d["e2e_speedup"] = d.total_ms_orig / d.total_ms
d["epoch_speedup"] = d.epoch_ms_orig / d.epoch_ms
d["spmm_speedup"] = d.spmm_ms_per_epoch_orig / d.spmm_ms_per_epoch
gain = d.epoch_ms_orig - d.epoch_ms
d["breakeven_epochs"] = np.where(gain > 0, (d.reorder_ms + d.perm_ms) / gain, np.inf)
d.to_csv(dst, index=False)

rows = []
for (k, m), x in d[d.order != "ORIGIN"].groupby(["kernel", "order"]):
    be = x.breakeven_epochs[np.isfinite(x.breakeven_epochs)]
    rows.append(dict(
        kernel=k, method=m, n=len(x),
        epoch_speedup_gm=gm(x.epoch_speedup), e2e_speedup_gm=gm(x.e2e_speedup),
        e2e_faster_frac=(x.e2e_speedup > 1).mean(),
        breakeven_within_200=(x.breakeven_epochs <= E).mean(),
        breakeven_median=float(np.median(be)) if len(be) else np.inf,
        reorder_ms_median=x.reorder_ms.median(), perm_ms_median=x.perm_ms.median(),
    ))
S = pd.DataFrame(rows)
S["method"] = pd.Categorical(S.method, ORDER)
S = S.sort_values(["kernel", "method"])
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False))
S.to_csv(src.replace(".csv", "_summary.csv"), index=False)
print("SpMM share of epoch (ORIGIN):", d[d.order == "ORIGIN"].groupby("kernel").apply(
    lambda x: (x.spmm_ms_per_epoch / x.epoch_ms).median(), include_groups=False).round(2).to_dict())
