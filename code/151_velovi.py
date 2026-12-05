"""veloVI (Gayoso et al., Nat Methods 2024; velovi 0.3.1, scvi-tools) on the shared velocity object of
149_velocity_prep.py (added 2026-12-05). Recipe of its tutorial, as 02_features.py already ran it on LARRY:
preprocess_data on the moments (min-max scaling, genes with a positive steady-state fit), 500 epochs with
early stopping, velocity = mean of 25 posterior samples. Writes <out.npz> for 150_velocity_fate.py with the
scaled moments as the expression state (the space the velocities are in, as in its tutorial).

Usage: 151_velovi.py <prep.h5ad> <out.npz> [--seed 0]
"""
import argparse
import json
import time

import numpy as np
import numpy.testing as npt
import scipy.sparse as sp

_orig = npt.assert_array_equal


def _compat(*x, **k):
    if "x" in k:
        k["actual"] = k.pop("x")
    if "y" in k:
        k["desired"] = k.pop("y")
    return _orig(*x, **k)


npt.assert_array_equal = _compat
for _cls in (sp.csr_array, sp.csc_array):
    if not hasattr(_cls, "getnnz"):
        _cls.getnnz = _cls._getnnz
import anndata as ad  # noqa: E402
import scvi  # noqa: E402
import torch  # noqa: E402
from velovi import VELOVI, preprocess_data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("prep")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
scvi.settings.seed = a.seed
t0 = time.time()
B = ad.read_h5ad(a.prep)
V = ad.AnnData(X=B.X, obs=B.obs[[]].copy(), var=B.var[[]].copy(),
               layers={"Ms": np.asarray(B.layers["Ms"]).copy(), "Mu": np.asarray(B.layers["Mu"]).copy()})
V = preprocess_data(V, spliced_layer="Ms", unspliced_layer="Mu")
VELOVI.setup_anndata(V, spliced_layer="Ms", unspliced_layer="Mu")
m = VELOVI(V)
m.train(max_epochs=500, early_stopping=True, enable_progress_bar=False)
hist = m.history
vv = np.asarray(m.get_velocity(n_samples=25, velo_statistic="mean"), dtype=np.float32)
np.savez(a.out, V=vv, X=np.asarray(V.layers["Ms"], dtype=np.float32), genes=np.array(V.var_names, dtype=object),
         cells=np.array(V.obs_names, dtype=object))
log = dict(method="veloVI 0.3.1", genes=int(V.n_vars), epochs=int(len(hist["elbo_train"])),
           elbo_train_last=float(np.asarray(hist["elbo_train"]).ravel()[-1]),
           elbo_validation_last=float(np.asarray(hist["elbo_validation"]).ravel()[-1]) if "elbo_validation" in hist else None,
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, seconds=round(time.time() - t0))
json.dump(log, open(a.out + ".log.json", "w"), indent=1)
print(json.dumps(log))
