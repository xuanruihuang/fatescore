"""cellDancer (Li et al., Nat Biotechnol 2023; celldancer 1.1.7) on the shared velocity object of
149_velocity_prep.py (added 2026-12-05). Its documented pipeline: adata_to_df_with_embed on the moments
(us_para Mu, Ms; the first two principal components as the embedding it carries along), then velocity() with
its defaults (permutation ratio 0.125, speed_up, per-gene normalisation of u and s, 200 epochs) on all shared
genes. Gene-space velocity as its export_velocity_to_dynamo forms it: splice_predict - splice, with splice as
the expression state; its per-gene normalisation is internal, and splice comes back equal to the moments Ms it
was given (checked 2026-12-06: ratio 1 to 1e-7 on LARRY), so the expression state is the shared one. Writes <out.npz> for 150_velocity_fate.py.

Usage: 155_celldancer.py <prep.h5ad> <out.npz> <workdir> [--n-jobs 48]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

ap = argparse.ArgumentParser()
ap.add_argument("prep")
ap.add_argument("out")
ap.add_argument("workdir")
ap.add_argument("--n-jobs", type=int, default=48)
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
import celldancer as cd  # noqa: E402
import celldancer.utilities as cdutil  # noqa: E402

t0 = time.time()
B = ad.read_h5ad(a.prep)
C = ad.AnnData(X=np.asarray(B.layers["Ms"], dtype=np.float32), obs=pd.DataFrame({"clusters": B.obs["state_info"].astype(str).values}, index=B.obs_names),
               var=pd.DataFrame(index=B.var_names),
               layers={"Ms": np.asarray(B.layers["Ms"], dtype=np.float32), "Mu": np.asarray(B.layers["Mu"], dtype=np.float32)},
               obsm={"X_pc2": np.asarray(B.obsm["X_pca"][:, :2], dtype=np.float32)})
df = cdutil.adata_to_df_with_embed(C, us_para=["Mu", "Ms"], cell_type_para="clusters", embed_para="X_pc2",
                                   save_path=os.path.join(a.workdir, "input.csv"))
loss_df, res = cd.velocity(df, n_jobs=a.n_jobs, save_path=a.workdir)
res = res.copy()
res["v"] = res["splice_predict"] - res["splice"]
cells = list(B.obs_names)
genes = sorted(set(res["gene_name"]), key=list(B.var_names).index)
V = res.pivot(index="cellIndex", columns="gene_name", values="v").reindex(index=range(len(cells)), columns=genes)
X = res.pivot(index="cellIndex", columns="gene_name", values="splice").reindex(index=range(len(cells)), columns=genes)
V, X = V.to_numpy(np.float32), X.to_numpy(np.float32)
ok = np.isfinite(V).all(0) & (np.abs(np.nan_to_num(V)).sum(0) > 0)
np.savez(a.out, V=V[:, ok], X=X[:, ok], genes=np.array(np.array(genes)[ok], dtype=object), cells=np.array(cells, dtype=object))
log = dict(method="cellDancer 1.1.7", genes=int(ok.sum()), genes_returned=len(genes), n_jobs=a.n_jobs,
           seconds=round(time.time() - t0))
json.dump(log, open(a.out + ".log.json", "w"), indent=1)
print(json.dumps(log))
