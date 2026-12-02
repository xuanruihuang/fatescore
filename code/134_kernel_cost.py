"""Where does the velocity kernel lose to the walk on LARRY when its field carries no dynamics?

Added 2026-12-02 after 132_below_walk.py: on LARRY every field without dynamics, zero-mean noise
included (five seeds, and their average), takes CellRank's velocity kernel below the walk, while in the
simulation (133_sim_no_forward.py) noise stays level. The velocity kernel keeps the walk's neighbours
but replaces their weights by a softmax over the correlation between the field and the displacement to
each neighbour, and drops the density normalisation. This separates the two: the velocity kernel with
a softmax scale near zero (uniform weights over the same neighbours, whatever the field), and the noise
field U[perm] - Ubar (seeds 31-33, as 132) and the steady-state field at 0.25, 0.5, 1 and 2 times the
automatically chosen scale. Object, terminal states, absorption and scoring as 132.

Usage: 134_kernel_cost.py <raw h5ad> <featdir> <labels.tsv> <out.csv>
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import numpy.testing as npt
import anndata as ad
from sklearn.metrics import roc_auc_score

_orig = npt.assert_array_equal


def _compat(*x, **k):
    if "x" in k:
        k["actual"] = k.pop("x")
    if "y" in k:
        k["desired"] = k.pop("y")
    return _orig(*x, **k)


npt.assert_array_equal = _compat
for cls in (sp.csr_array, sp.csc_array):
    if not hasattr(cls, "getnnz"):
        cls.getnnz = cls._getnnz
import scvelo as scv  # noqa: E402
import scanpy as sc  # noqa: E402
import cellrank as cr  # noqa: E402
from sklearn.neighbors import KNeighborsTransformer  # noqa: E402

RAW, FD, LAB, OUT = sys.argv[1:5]


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


B = ad.read_h5ad(RAW)
hvg = json.load(open(os.path.join(FD, "hvg.json")))
scv.pp.filter_genes(B, min_shared_counts=20)
scv.pp.normalize_per_cell(B)
sc.pp.log1p(B)
B = B[:, hvg].copy()
sc.tl.pca(B, n_comps=30, svd_solver="arpack")
sc.pp.neighbors(B, n_neighbors=30, n_pcs=30, use_rep="X_pca",
                transformer=KNeighborsTransformer(n_neighbors=30, metric="euclidean",
                                                  algorithm="brute", n_jobs=8))
scv.pp.moments(B, n_pcs=30, n_neighbors=30)
scv.tl.velocity(B, mode="deterministic", vkey="vel_det")
say("pipeline rebuilt %s" % (B.shape,))

Ms, Mu = np.asarray(B.layers["Ms"], dtype=np.float64), np.asarray(B.layers["Mu"], dtype=np.float64)
gam = np.nan_to_num(np.asarray(B.var["vel_det_gamma"], dtype=np.float64))
vg = np.asarray(B.var["vel_det_genes"]).astype(bool)
Sbar, Ubar = Ms.mean(0), Mu.mean(0)
day = B.obs["time_info"].astype(float).values

d2 = np.array([B.obs_names.get_loc(n) for n in json.load(open(os.path.join(FD, "d2_names.json")))])
present = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
state = B.obs["state_info"].values
masks = [np.asarray(state == s) for s in present]
is_term = np.any(masks, axis=0)
trans = ~is_term
ineu, imono = present.index("Neutrophil"), present.index("Monocyte")

T = pd.read_csv(LAB, sep="\t")
task = ((T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])).values
it = np.where(task)[0]
ucl, inv = np.unique(T.loc[task, "clone"].values, return_inverse=True)
ydom = (T.loc[task].groupby("clone")["dom"].first().reindex(ucl).values == "Neutrophil").astype(int)
cell_neu = ydom[inv] == 1
gi = d2[it]                      # task cells, as rows of B


def absorb(Tm):
    Q = Tm[trans][:, trans].tocsr()
    R = np.column_stack([np.asarray(Tm[trans][:, m].sum(1)).ravel() for m in masks])
    X = np.zeros_like(R)
    for k in range(200000):
        X = Q @ X + R
        if k % 50 == 49 and np.abs(1.0 - X.sum(1)).max() < 1e-8:
            break
    rs = X.sum(1, keepdims=True)
    X = X / np.where(rs == 0, 1, rs)
    F = np.zeros((B.n_obs, len(present)))
    F[trans] = X
    for j, m in enumerate(masks):
        F[m, j] = 1.0
    return F


def neu_share(F):
    s = F[:, ineu] + F[:, imono]
    return np.where(s > 0, F[:, ineu] / np.where(s > 0, s, 1.0), 0.5)


def clone_mean(p_all):
    return np.bincount(inv, weights=p_all[gi], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))


ck = cr.kernels.ConnectivityKernel(B)
ck.compute_transition_matrix()
C = sp.csr_matrix(ck.transition_matrix)
F0 = absorb(C)
f0 = neu_share(F0)
c0 = clone_mean(f0)
Cd, Cf = C @ day, C @ f0
rng = np.random.default_rng(97)
BS = rng.integers(0, len(ucl), size=(2000, len(ucl)))
auc0 = roc_auc_score(ydom, c0)
rows = [dict(field="walk", auroc=auc0, gain=0.0, mass_neu_mono=float((F0[gi, ineu] + F0[gi, imono]).mean()))]
say("walk %.4f" % auc0)


def score(name, c, extra):
    d = [roc_auc_score(ydom[b], c[b]) - roc_auc_score(ydom[b], c0[b]) for b in BS
         if ydom[b].min() != ydom[b].max()]
    lo, hi = np.percentile(d, [2.5, 97.5])
    auc = roc_auc_score(ydom, c)
    rows.append(dict(field=name, auroc=auc, gain=auc - auc0, lo=lo, hi=hi, **extra))
    say("%s: AUROC %.4f, gain %+.4f [%.4f, %.4f] %s" % (name, auc, auc - auc0, lo, hi,
        " ".join("%s=%.4g" % kv for kv in extra.items())))
    pd.DataFrame(rows).round(6).to_csv(OUT, index=False)


def run(name, V, scale):
    Vx = np.where(vg, V, 0.0)
    key = "f_" + name.split("@")[0]
    B.layers[key] = Vx
    B.var[key + "_genes"] = vg
    vk = cr.kernels.VelocityKernel(B, vkey=key, xkey="Ms")
    vk.compute_transition_matrix(softmax_scale=scale)
    used = vk.params.get("softmax_scale", scale)
    Tm = sp.csr_matrix(vk.transition_matrix)
    del B.layers[key]
    F = absorb(Tm)
    f = neu_share(F)
    rowmax = np.asarray(Tm.max(1).todense()).ravel()[gi]
    nnz = np.diff(Tm.indptr)[gi]
    extra = dict(softmax_scale=float(used) if used is not None else np.nan,
                 mean_max_transition=float(rowmax.mean()), mean_neighbours=float(nnz.mean()),
                 mass_neu_mono=float((F[gi, ineu] + F[gi, imono]).mean()))
    score(name, clone_mean(f), extra)
    return used


steady = Mu - gam * Ms
auto = run("steady@auto", steady, None)
for m in (0.25, 0.5, 2.0):
    run("steady@x%g" % m, steady, m * auto)
run("uniform_weights", steady, 1e-6)
for seed in (31, 32, 33):
    perm = np.random.default_rng(seed).permutation(B.n_obs)
    noise = Mu[perm] - Ubar
    a = run("noise_s%d@auto" % seed, noise, None)
    for m in (0.25, 0.5, 2.0):
        run("noise_s%d@x%g" % (seed, m), noise, m * a)
cr_rows = np.diff(C.indptr)[gi]
say("walk: mean neighbours %.1f, mean max transition %.3f"
    % (cr_rows.mean(), np.asarray(C.max(1).todense()).ravel()[gi].mean()))
say("done")
