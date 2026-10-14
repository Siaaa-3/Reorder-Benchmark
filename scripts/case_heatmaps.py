"""Sparsity-pattern density grids (npz, redrawable) and PNG heatmaps for case-study matrices."""
import os
import sys

import numpy as np
import spmatkit
from spmatkit_plot.heatmap import build_density_grid, plot_heatmap

sys.path.insert(0, os.path.dirname(__file__))
from structure_metrics import HASH  # noqa: E402

CASES = ["vsp_bcsstk30_500sep_10in_1Kout", "sme3Db", "rgg_n_2_17_s0", "loc-Gowalla", "pkustk04"]
OUT = sys.argv[1]
RES = 1000

os.makedirs(OUT, exist_ok=True)
for mat in CASES:
    A = spmatkit.load_matrix(mat, load_mode="pattern").tocsr()
    grids = {}
    for order, h in HASH.items():
        B = A if h is None else spmatkit._apply_row_perm(A, spmatkit._load_row_perm(mat, order, h))
        dens, scale = build_density_grid(B, max_resolution=RES)
        grids[order] = dens
        plot_heatmap(dens, f"{mat} ({order})", os.path.join(OUT, f"{mat}.{order}.png"),
                     original_shape=B.shape, scale_factor=scale, dpi=150)
        print(mat, order, dens.shape, scale, flush=True)
    np.savez_compressed(os.path.join(OUT, f"{mat}.density.npz"), scale=scale, n=A.shape[0], nnz=A.nnz, **grids)
