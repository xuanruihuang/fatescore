"""Inputs for Palantir and VIA (122_palantir_via.py, own environment without scVelo): the walk's
principal components, annotations and sampling days, built exactly as in 120_cytotrace_kernel.py
(LARRY as 29_expression_kernel.py, CellTag-multi as 96_conn_kernel.py).

Usage: 121_traj_prep.py <h5ad> <featdir> --kind larry|ctmulti <out.npz>
"""
import argparse
import json
import os

import numpy as np
import scipy.sparse as sp

for _cls in (sp.csr_array, sp.csc_array):
    if not hasattr(_cls, "getnnz"):
        _cls.getnnz = _cls._getnnz
import anndata as ad  # noqa: E402
import scanpy as sc  # noqa: E402
import scvelo as scv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("h5ad")
ap.add_argument("featdir")
ap.add_argument("--kind", choices=["larry", "ctmulti"], required=True)
ap.add_argument("out")
a = ap.parse_args()
hvg = json.load(open(os.path.join(a.featdir, "hvg.json")))
early = json.load(open(os.path.join(a.featdir, "d2_names.json")))
A = ad.read_h5ad(a.h5ad)
if a.kind == "larry":
    scv.pp.filter_genes(A, min_shared_counts=20)
    scv.pp.normalize_per_cell(A)
    tcol = "time_info"
else:
    sc.pp.normalize_total(A)
    tcol = "day"
sc.pp.log1p(A)
B = A[:, [g for g in hvg if g in A.var_names]].copy()
sc.tl.pca(B, n_comps=50, svd_solver="arpack")
np.savez(a.out, X_pca=B.obsm["X_pca"].astype(np.float32), state=B.obs["state_info"].astype(str).values,
         day=B.obs[tcol].astype(float).values, obs_names=np.asarray(B.obs_names),
         early_idx=np.array([B.obs_names.get_loc(n) for n in early]))
print("wrote", a.out, B.shape)
