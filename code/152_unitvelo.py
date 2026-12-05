"""UniTVelo (Gao et al., Nat Commun 2022; unitvelo 0.2.5.2, TensorFlow) on the shared velocity object of
149_velocity_prep.py (added 2026-12-05). Its documented defaults: unified latent time (FIT_OPTION '1'),
R2_ADJUST, 2,000 genes, one run; normalize=False so that it fits the object's own moments (it otherwise
re-runs scVelo's filtering and moments with the same settings) and keeps its neighbour graph. Cluster label: the annotation. Writes
<out.npz> for 150_velocity_fate.py (its velocity genes only).

Usage: 152_unitvelo.py <prep.h5ad> <out.npz> <workdir> [--gpu -1]
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

for _cls in (sp.csr_array, sp.csc_array):
    if not hasattr(_cls, "getnnz"):
        _cls.getnnz = _cls._getnnz
import anndata as ad  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prep")
ap.add_argument("out")
ap.add_argument("workdir")
ap.add_argument("--gpu", type=int, default=-1)
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
os.chdir(a.workdir)
os.environ["TF_USE_LEGACY_KERAS"] = "1"   # UniTVelo uses tf.keras.optimizers.legacy (Keras 2, from tf_keras)
import unitvelo as utv  # noqa: E402
import tensorflow as tf  # noqa: E402

t0 = time.time()
B = ad.read_h5ad(a.prep)
U = ad.AnnData(X=B.X, obs=B.obs[["state_info"]].copy(), var=B.var[[]].copy(),
               layers={k: B.layers[k] for k in ("spliced", "unspliced", "Ms", "Mu")},
               obsm={"X_pca": B.obsm["X_pca"]}, obsp=dict(B.obsp), uns={"neighbors": B.uns["neighbors"]})


def _keep_graph(adata, *args, **kwargs):
    """With normalize=False UniTVelo rebuilds scVelo's default neighbour graph, whose approximate (umap)
    search fails in this environment; the object already carries the exact 30-neighbour graph on the same
    30 components that every method here uses, so it is kept."""
    assert "connectivities" in adata.obsp


utv.utils.scv.pp.neighbors = _keep_graph
cfg = utv.config.Configuration()
cfg.R2_ADJUST = True
cfg.IROOT = None
cfg.FIT_OPTION = "1"
cfg.AGENES_R2 = 1
cfg.GPU = a.gpu
U = utv.run_model(U, "state_info", config_file=cfg, normalize=False)
vg = np.asarray(U.var["velocity_genes"]).astype(bool)
V = np.asarray(U.layers["velocity"], dtype=np.float32)[:, vg]
np.savez(a.out, V=V, genes=np.array(U.var_names[vg], dtype=object), cells=np.array(U.obs_names, dtype=object))
log = dict(method="UniTVelo 0.2.5.2", tensorflow=tf.__version__, gpu=a.gpu, velocity_genes=int(vg.sum()),
           loss=float(U.uns["loss"]) if "loss" in U.uns else None, seconds=round(time.time() - t0))
json.dump(log, open(a.out + ".log.json", "w"), indent=1)
print(json.dumps(log))
