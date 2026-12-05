"""dynamo (Qiu et al., Cell 2022; dynamo-release 1.5.3), conventional splicing mode, on the shared velocity
object of 149_velocity_prep.py (added 2026-12-05). Its documented pipeline for droplet data without labelling:
the monocle preprocessing recipe (Preprocessor, config_monocle_recipe) on the raw counts of the shared genes
(X = spliced counts, as in a velocyto loom), with its cell filter off so that every cell is kept, then dynamics() with its defaults (smoothed data,
steady-state assumption and model chosen automatically for splicing data). Velocity: its velocity_S layer;
expression state: its smoothed spliced layer M_s, the pair its cell_velocities() projects. Writes <out.npz> for
150_velocity_fate.py.

Usage: 156_dynamo.py <prep.h5ad> <out.npz> <workdir>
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
import statsmodels.sandbox.stats.multicomp as _mc  # noqa: E402
import statsmodels.stats.multitest as _mt  # noqa: E402

if not hasattr(_mc, "multipletests"):  # moved in current statsmodels; dynamo still imports the old path
    _mc.multipletests = _mt.multipletests
import anndata as ad  # noqa: E402
import dynamo as dyn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prep")
ap.add_argument("out")
ap.add_argument("workdir")
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
os.chdir(a.workdir)
t0 = time.time()
B = ad.read_h5ad(a.prep)
D = ad.AnnData(X=sp.csr_matrix(B.layers["raw_spliced"]).astype(np.float32), obs=B.obs[["state_info"]].copy(),
               var=B.var[[]].copy(),
               layers={"spliced": sp.csr_matrix(B.layers["raw_spliced"]).astype(np.float32),
                       "unspliced": sp.csr_matrix(B.layers["raw_unspliced"]).astype(np.float32)})
pp = dyn.pp.Preprocessor()
pp.config_monocle_recipe(D)
# its cell filter (at least 1% of the genes detected in spliced and in unspliced counts) would drop cells with
# few detected genes among the 2,000 shared ones; every method here scores every cell, so that filter is off
for k in ("min_expr_genes_s", "min_expr_genes_u", "min_expr_genes_p"):
    pp.filter_cells_by_outliers_kwargs[k] = 0
pp.preprocess_adata_monocle(D)
assert D.n_obs == B.n_obs, "dynamo dropped cells"
dyn.tl.dynamics(D, cores=16)
V = D.layers["velocity_S"]
V = np.asarray(V.toarray() if sp.issparse(V) else V, dtype=np.float32)
Ms = D.layers["M_s"]
Ms = np.asarray(Ms.toarray() if sp.issparse(Ms) else Ms, dtype=np.float32)
ok = np.isfinite(V).all(0) & (np.abs(np.nan_to_num(V)).sum(0) > 0)
if "use_for_dynamics" in D.var:
    ok &= np.asarray(D.var["use_for_dynamics"]).astype(bool)
np.savez(a.out, V=V[:, ok], X=Ms[:, ok], genes=np.array(D.var_names[ok], dtype=object),
         cells=np.array(D.obs_names, dtype=object))
log = dict(method="dynamo 1.5.3 (conventional splicing)", genes=int(ok.sum()),
           dynamics=str(D.uns.get("dynamics", {}).get("model", "")) if isinstance(D.uns.get("dynamics"), dict) else None,
           seconds=round(time.time() - t0))
json.dump(log, open(a.out + ".log.json", "w"), indent=1, default=str)
print(json.dumps(log, default=str))
