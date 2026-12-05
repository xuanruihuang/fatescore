"""VeloVAE (Gu et al., ICML 2022; velovae 0.1.2) on the shared velocity object of 149_velocity_prep.py
(added 2026-12-05). Settings of its README: VAE with tmax = 20 and a 5-dimensional cell state, default
training configuration (learning rate from data sparsity, early stopping), velocities from save_anndata
(layer vae_velocity, computed on the moments). Two shims for current libraries: matplotlib's removed
cbook.mplDeprecation alias and SciPy's removed sparse .A attribute, both restored to what they were.
Writes <out.npz> for 150_velocity_fate.py.

Usage: 153_velovae.py <prep.h5ad> <out.npz> <workdir> [--seed 0]
"""
import argparse
import json
import os
import time

import matplotlib
import matplotlib.cbook
import numpy as np
import scipy.sparse as sp

if not hasattr(matplotlib.cbook, "mplDeprecation"):
    matplotlib.cbook.mplDeprecation = matplotlib.MatplotlibDeprecationWarning
for _cls in (sp.csr_matrix, sp.csc_matrix):
    if not hasattr(_cls, "A"):
        _cls.A = property(lambda self: self.toarray())
for _cls in (sp.csr_array, sp.csc_array):
    if not hasattr(_cls, "getnnz"):
        _cls.getnnz = _cls._getnnz
import anndata as ad  # noqa: E402
import torch  # noqa: E402
import velovae as vv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prep")
ap.add_argument("out")
ap.add_argument("workdir")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
t0 = time.time()
B = ad.read_h5ad(a.prep)
W = ad.AnnData(X=B.X, obs=B.obs[["state_info"]].copy(), var=B.var[[]].copy(),
               layers={"spliced": sp.csr_matrix(B.layers["spliced"]), "unspliced": sp.csr_matrix(B.layers["unspliced"]),
                       "Ms": np.asarray(B.layers["Ms"]), "Mu": np.asarray(B.layers["Mu"])},
               obsm={"X_pca": B.obsm["X_pca"]})
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
vae = vv.VAE(W, tmax=20, dim_z=5, device=dev)
vae.train(W, config={}, plot=False, cluster_key="state_info", figure_path=a.workdir, embed="pca")
vae.save_anndata(W, "vae", a.workdir)
V = np.asarray(W.layers["vae_velocity"], dtype=np.float32)
ok = np.isfinite(V).all(0) & (np.abs(np.nan_to_num(V)).sum(0) > 0)
np.savez(a.out, V=V[:, ok], genes=np.array(W.var_names[ok], dtype=object), cells=np.array(W.obs_names, dtype=object))
log = dict(method="VeloVAE 0.1.2", device=dev, genes=int(ok.sum()), seconds=round(time.time() - t0),
           train_time=float(W.uns.get("vae_run_time", np.nan)))
json.dump(log, open(a.out + ".log.json", "w"), indent=1)
print(json.dumps(log))
