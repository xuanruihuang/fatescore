"""Does a field with no forward component take the velocity kernel below the walk in the simulation?

Added 2026-12-02 with 132_below_walk.py. In 98_mechanism_sim.py every perturbed field kept the true
velocity's forward component: shuffling permutes true velocities, which all point along the stem, and
the decay term is added to the true velocity. The decay-only and shuffled-unspliced fields of the LARRY
ladder have no forward component. Here the same simulation (98's simulate(), graph, terminal cells and
scoring: AUROC of P(branch A) for progenitors with tau < 0.4, paired bootstrap over cells, 1,000
resamples) gives the velocity kernel, in turn,
  true             the true velocity
  permuted         true velocities permuted across cells (98, noise 1)
  true_plus_decay  true velocity plus twice the decay term (98, decay 2)
  forward_only     one direction shared by every cell, along the stem (the stem axis mapped to genes)
  reversed         minus the true velocity
  decay_only       the decay term alone, -(x - min x)
  pull_to_centre   -(x - mean x), towards the centre of all cells
  noise            isotropic Gaussian noise
all scaled to the true velocity's mean norm (true_plus_decay: the decay term at twice it), and the
gain over the connectivity kernel. Drift: mean over scored cells of (T tau)_i - (C tau)_i, the one-step
change in tau under the field's transition matrix T minus the walk's C (negative: backwards).

Usage: 133_sim_no_forward.py <out.csv> [--primings 0.1,0.2 --deltas 0,0.5 --seeds 3]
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
ap.add_argument("--primings", default="0.1,0.2")
ap.add_argument("--deltas", default="0,0.5")
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()


def unit_norm(V, ref):
    return V * (np.linalg.norm(ref, axis=1).mean() / np.linalg.norm(V, axis=1).mean())


rows = []
for priming in (float(x) for x in a.primings.split(",")):
    for delta in (float(x) for x in a.deltas.split(",")):
        for seed in range(a.seeds):
            rng = np.random.default_rng(9800 + seed)          # as 98
            X, Vg, fate, tau, prog, term = simulate(rng, priming, delta)
            frng = np.random.default_rng(13300 + seed)
            # the stem axis in gene space: the slope of expression on tau
            G_stem = np.linalg.lstsq(np.column_stack([tau, np.ones_like(tau)]), X, rcond=None)[0][0]
            Dg = unit_norm(-(X - X.min(0)), Vg)
            fields = {"true": Vg,
                      "permuted": Vg[frng.permutation(Vg.shape[0])],
                      "true_plus_decay": Vg + 2.0 * Dg,
                      "forward_only": unit_norm(np.broadcast_to(G_stem, X.shape).copy(), Vg),
                      "reversed": -Vg,
                      "decay_only": Dg,
                      "pull_to_centre": unit_norm(-(X - X.mean(0)), Vg),
                      "noise": unit_norm(frng.standard_normal(X.shape), Vg)}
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
            Ctau = C @ tau
            for name, V in fields.items():
                B.layers["velocity"] = np.asarray(V, dtype=np.float32)
                vk = cr.kernels.VelocityKernel(B, vkey="velocity", xkey="Ms")
                vk.compute_transition_matrix()
                Tm = sp.csr_matrix(vk.transition_matrix)
                Fv = absorb(Tm, masks)[:, 0]
                av = roc_auc_score(y, Fv[ev])
                d = np.array([roc_auc_score(y[b], Fv[ev][b]) - roc_auc_score(y[b], Fc[ev][b]) for b in bi])
                rec = dict(priming=priming, delta=delta, seed=seed, field=name, auroc_velocity_kernel=av,
                           auroc_connectivity_kernel=ac, vk_minus_ck=av - ac,
                           lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                           tau_drift=float((Tm @ tau - Ctau)[ev].mean()))
                rows.append(rec)
                say({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})
                pd.DataFrame(rows).round(4).to_csv(a.out, index=False)
R = pd.DataFrame(rows)
print(R.groupby(["priming", "delta", "field"], sort=False)[["vk_minus_ck", "lo", "hi", "tau_drift"]]
      .mean().round(3).to_string())
