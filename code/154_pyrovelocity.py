"""Pyro-Velocity (Qin et al.; pyrovelocity 0.4.5) on the shared velocity object of 149_velocity_prep.py
(added 2026-12-05). Settings of its LARRY workflow (workflows/main_configuration.py, larry_train_model2_args
with the full-run constants): model 2 (package defaults: auto guide, offset, Poisson likelihood, library-size
correction, raw counts as input), at most 3,000 epochs with its early stopping, learning rate 0.01, full
batch, 30 posterior samples, seed 42. Input: the raw spliced and unspliced counts of the shared genes, with
library sizes over all genes (as its copy_raw_counts takes them). Velocity and expression state as its
compute_mean_vector_field (spliced_pyro branch, its formula applied directly): the posterior mean of
ut * beta / u_scale - st * gamma, and the posterior mean of st, which it passes to scVelo's velocity graph as
xkey. Writes <out.npz> for
150_velocity_fate.py.

--seed (default 42, the workflow's) was added on 2026-12-06 for the seed check of 158_pyro_check.py.

Usage: 154_pyrovelocity.py <prep.h5ad> <out.npz> <workdir> [--seed 42]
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
import torch  # noqa: E402
from pyrovelocity.tasks.train import train_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prep")
ap.add_argument("out")
ap.add_argument("workdir")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
t0 = time.time()
B = ad.read_h5ad(a.prep)
P = ad.AnnData(X=B.X, obs=B.obs[["state_info", "u_lib_size_raw", "s_lib_size_raw"]].copy(), var=B.var[[]].copy(),
               layers={k: B.layers[k] for k in ("raw_spliced", "raw_unspliced", "spliced", "unspliced", "Ms", "Mu")},
               obsm={"X_pca": B.obsm["X_pca"]})
P, model, post = train_model(P, use_gpu="auto", random_seed=a.seed, max_epochs=3000, num_samples=30,
                             learning_rate=0.01, batch_size=-1,
                             loss_plot_path=os.path.join(a.workdir, "loss.png"),
                             loss_csv_path=os.path.join(a.workdir, "loss.csv"))
# compute_mean_vector_field's own lines for these quantities (spliced_pyro branch, raw=False); the function
# itself first rebuilds an approximate neighbour graph, which fails in this environment and is not needed here
ut, st = post["ut"], post["st"]
if "u_scale" in post:
    V = (ut * post["beta"] / post["u_scale"] - st * post["gamma"]).mean(0)
elif "beta_k" in post:
    V = (ut * post["beta_k"] - st * post["gamma_k"]).mean(0).squeeze()
else:
    V = (ut * post["beta"] - st * post["gamma"]).mean(0)
V = np.asarray(V, dtype=np.float32)
X = np.asarray(st.mean(0).squeeze(), dtype=np.float32)
ok = np.isfinite(V).all(0) & (np.abs(np.nan_to_num(V)).sum(0) > 0)
np.savez(a.out, V=V[:, ok], X=X[:, ok], genes=np.array(P.var_names[ok], dtype=object),
         cells=np.array(P.obs_names, dtype=object))
loss = np.loadtxt(os.path.join(a.workdir, "loss.csv"), delimiter=",", skiprows=1)
log = dict(method="Pyro-Velocity 0.4.5, model 2", seed=a.seed, genes=int(ok.sum()), epochs=int(loss.shape[0]),
           neg_elbo_last=float(loss[-1, 1]), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           posterior_keys=sorted(post.keys()), seconds=round(time.time() - t0))
json.dump(log, open(a.out + ".log.json", "w"), indent=1)
print(json.dumps(log))
