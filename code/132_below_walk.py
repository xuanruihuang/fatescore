"""What takes the fields without dynamics below the walk on LARRY?

Added 2026-12-02. 130_ladder_axis.py showed that removing the neutrophil-minus-monocyte axis does not
lift the decay-only or shuffled-unspliced fields to the walk, so a global wrong-fate direction does not
explain them. In the simulation (98_mechanism_sim.py) every perturbed field kept the true velocity's
forward component (shuffling permutes true velocities; the decay term is added to them). The two
LARRY controls have no forward component: with S, U the smoothed spliced and unspliced counts,
gamma the steady-state ratio and bars means over cells,
  decay only        -gamma S        = -gamma (S - Sbar)  +  (-gamma Sbar)
  shuffled          U[perm] - gamma S = (U[perm] - Ubar) + (Ubar - gamma Sbar) + (-gamma (S - Sbar))
i.e. a pull towards the population centre, a direction shared by every cell, and (shuffled only)
zero-mean noise. This scores each part alone with CellRank's velocity kernel, as 130 (same object,
terminal states, absorption, clone-level AUROC, gain over the connectivity kernel with a paired
bootstrap over clones, 2,000 resamples, seed 97), plus the reverse of the pull, the steady-state field
without its pull, and five shuffling seeds with their average (random error shrinks when averaged,
systematic error does not).

Per field, over the task cells: one-step drift in sampling day relative to the walk, mean over cells
of (T d)_i - (C d)_i with T the field's and C the walk's transition matrix and d the day (negative:
the field moves cells towards earlier cells than the walk does); one-step drift in the walk's own
neutrophil share f, (T f)_i - (C f)_i, averaged over cells of neutrophil-dominated clones minus
monocyte-dominated ones (negative: locally towards the wrong fate); Spearman correlation of the
field's neutrophil share with the walk's; mean absorbed mass in neutrophils plus monocytes.

Usage: 132_below_walk.py <raw h5ad> <featdir> <labels.tsv> <out.csv>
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


def run(name, V):
    Vx = np.where(vg, V, 0.0)
    key = "f_" + name
    B.layers[key] = Vx
    B.var[key + "_genes"] = vg
    vk = cr.kernels.VelocityKernel(B, vkey=key, xkey="Ms")
    vk.compute_transition_matrix()
    Tm = sp.csr_matrix(vk.transition_matrix)
    del B.layers[key]
    F = absorb(Tm)
    f = neu_share(F)
    dd = (Tm @ day - Cd)[gi]
    df = (Tm @ f0 - Cf)[gi]
    extra = dict(day_drift=float(dd.mean()),
                 fate_drift_wrong=float(df[cell_neu].mean() - df[~cell_neu].mean()),
                 spearman_with_walk=float(pd.Series(f[gi]).corr(pd.Series(f0[gi]), method="spearman")),
                 mass_neu_mono=float((F[gi, ineu] + F[gi, imono]).mean()))
    score(name, clone_mean(f), extra)
    return f


pull = -gam * (Ms - Sbar)
run("decay", -gam * Ms)
run("pull_to_centre", pull)
run("shared_decay", np.broadcast_to(-gam * Sbar, Ms.shape).copy())
run("push_from_centre", -pull)
run("steady", Mu - gam * Ms)
run("steady_without_pull", Mu - gam * Sbar)
fs, fn = [], []
for seed in (31, 32, 33, 34, 35):            # 31 as 92 and 130
    perm = np.random.default_rng(seed).permutation(B.n_obs)
    fs.append(run("shuffled_s%d" % seed, Mu[perm] - gam * Ms))
    fn.append(run("shuffled_noise_s%d" % seed, Mu[perm] - Ubar))
run("shuffled_without_noise", Ubar - gam * Ms)
score("shuffled_mean_of_5_seeds", clone_mean(np.mean(fs, 0)), {})
score("shuffled_noise_mean_of_5_seeds", clone_mean(np.mean(fn, 0)), {})
say("done")
