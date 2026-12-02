"""Does the velocity kernel's softmax cost the walk in the simulation when the scale is raised?

Added 2026-12-02 with 134_kernel_cost.py. On LARRY a field without fate information (zero-mean noise)
takes CellRank's velocity kernel below the walk, by an amount that grows with the softmax scale and
vanishes with uniform weights; in the simulation (133) the same kind of field stays level at CellRank's
own scale. This runs 98's bifurcation (priming 0.2, delta 0 and 0.5, 3 seeds) with three fields
(isotropic noise, permuted true velocities, the true velocity) at 0.25, 1, 2 and 4 times CellRank's
automatic scale (inverse median absolute correlation), and records the gain over the connectivity
kernel and the mean largest transition probability of the scored cells, to compare with LARRY.

Usage: 135_sim_softmax.py <out.csv> [--seeds 3]
"""
import argparse
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import numpy.testing as npt
import anndata as ad
import scanpy as sc
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsTransformer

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
import scvelo as scv  # noqa: E402
import cellrank as cr  # noqa: E402


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def simulate(rng, priming, delta, n_prog=3000, n_branch=3000, n_genes=50,
             pos_sd=0.25, vel_sd=0.3, gene_sd=0.3):
    fate = rng.integers(0, 2, size=n_prog + n_branch)          # 1 = branch A
    s = np.where(fate == 1, 1.0, -1.0)
    tau = np.concatenate([rng.uniform(0, 0.5, n_prog), rng.uniform(0.5, 1, n_branch)])
    prog = tau < 0.5
    L = np.zeros((tau.size, 2))
    L[prog, 0] = 2 * tau[prog]
    L[prog, 1] = priming * s[prog]
    L[~prog, 0] = 1 + 2 * (tau[~prog] - 0.5)
    L[~prog, 1] = s[~prog] * (priming + (1 - priming) * 2 * (tau[~prog] - 0.5))
    L += pos_sd * rng.standard_normal(L.shape)
    V = np.zeros_like(L)
    V[prog, 0] = 1.0
    V[prog, 1] = delta * s[prog]
    V[~prog, 0] = 1.0
    V[~prog, 1] = s[~prog]
    V += vel_sd * rng.standard_normal(V.shape)
    G = rng.standard_normal((2, n_genes)) / np.sqrt(2)
    X = L @ G + gene_sd * rng.standard_normal((tau.size, n_genes)) + 5.0
    Vg = V @ G + gene_sd * 0.5 * rng.standard_normal((tau.size, n_genes))
    term = (~prog) & (tau > 0.85)
    return X, Vg, fate, tau, prog, term


def absorb(T, masks):
    is_term = np.any(masks, axis=0)
    trans = ~is_term
    Q = T[trans][:, trans].tocsr()
    R = np.column_stack([np.asarray(T[trans][:, m].sum(1)).ravel() for m in masks])
    X = np.zeros_like(R)
    for it in range(200000):
        X = Q @ X + R
        if it % 50 == 0 and np.abs(1.0 - X.sum(1)).max() < 1e-8:
            break
    F = np.zeros((T.shape[0], len(masks)))
    F[trans] = X / np.where(X.sum(1, keepdims=True) == 0, 1, X.sum(1, keepdims=True))
    for j, m in enumerate(masks):
        F[m, j] = 1.0
    return F


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()


def unit_norm(V, ref):
    return V * (np.linalg.norm(ref, axis=1).mean() / np.linalg.norm(V, axis=1).mean())


rows = []
for delta in (0.0, 0.5):
    for seed in range(a.seeds):
        rng = np.random.default_rng(9800 + seed)          # as 98 and 133
        X, Vg, fate, tau, prog, term = simulate(rng, 0.2, delta)
        frng = np.random.default_rng(13500 + seed)
        fields = {"noise": unit_norm(frng.standard_normal(X.shape), Vg),
                  "permuted": Vg[frng.permutation(Vg.shape[0])],
                  "true": Vg}
        B = ad.AnnData(X=X.astype(np.float32))
        B.layers["Ms"] = X.astype(np.float32)
        B.var["velocity_genes"] = True
        sc.tl.pca(B, n_comps=30, svd_solver="arpack")
        sc.pp.neighbors(B, n_neighbors=30, use_rep="X_pca",
                        transformer=KNeighborsTransformer(n_neighbors=30, metric="euclidean",
                                                          algorithm="brute"))
        masks = [term & (fate == 1), term & (fate == 0)]
        ck = cr.kernels.ConnectivityKernel(B)
        ck.compute_transition_matrix()
        C = sp.csr_matrix(ck.transition_matrix)
        Fc = absorb(C, masks)[:, 0]
        ev = prog & (tau < 0.4)
        y = fate[ev]
        ac = roc_auc_score(y, Fc[ev])
        bi = rng.integers(0, ev.sum(), size=(1000, ev.sum()))
        walk_max = float(np.asarray(C.max(1).todense()).ravel()[ev].mean())
        for name, V in fields.items():
            B.layers["velocity"] = np.asarray(V, dtype=np.float32)
            auto = None
            for m in (1.0, 0.25, 2.0, 4.0):
                vk = cr.kernels.VelocityKernel(B, vkey="velocity", xkey="Ms")
                vk.compute_transition_matrix(softmax_scale=None if m == 1.0 else m * auto)
                if m == 1.0:
                    auto = float(vk.params["softmax_scale"])
                Tm = sp.csr_matrix(vk.transition_matrix)
                Fv = absorb(Tm, masks)[:, 0]
                av = roc_auc_score(y, Fv[ev])
                d = np.array([roc_auc_score(y[b], Fv[ev][b]) - roc_auc_score(y[b], Fc[ev][b]) for b in bi])
                rec = dict(delta=delta, seed=seed, field=name, scale_multiple=m, softmax_scale=m * auto,
                           auroc_velocity_kernel=av, auroc_connectivity_kernel=ac, vk_minus_ck=av - ac,
                           lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                           mean_max_transition=float(np.asarray(Tm.max(1).todense()).ravel()[ev].mean()),
                           walk_mean_max_transition=walk_max,
                           mean_neighbours=float(np.diff(Tm.indptr)[ev].mean()))
                rows.append(rec)
                say({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})
                pd.DataFrame(rows).round(4).to_csv(a.out, index=False)
R = pd.DataFrame(rows)
print(R.groupby(["delta", "field", "scale_multiple"], sort=False)[["vk_minus_ck", "lo", "hi", "mean_max_transition",
      "softmax_scale"]].mean().round(3).to_string())
