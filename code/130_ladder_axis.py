"""Do the fields without dynamics fall below the walk because they lean between the fates?

Added 2026-12-01 after a reviewer pointed out a tension: in the simulation (98_mechanism_sim.py) a
uniform decay term or shuffled velocities only shrink the gain over the walk, yet on LARRY the
decay-only and shuffled-unspliced fields of the ladder (92_ladder_kernel.py) fall below it. The
paper's account is that falling below the walk takes directions that favour the wrong fate. This
tests it the way 111_mix_velocity.py tests the velocity kernel: remove from each field its component
along the neutrophil-minus-monocyte axis and see whether the field returns to the walk.

Object and fields exactly as 92 (same genes, 30-component PCA, exact 30-neighbour graph, moments,
scVelo steady-state fit; decay only -gamma s, shuffled unspliced u_perm - gamma s with the same
permutation seed, steady-state velocity u - gamma s), terminal states and Neumann-series absorption
as 92 and 111. Axis: mean smoothed spliced expression of the annotated neutrophils minus monocytes over
the velocity genes, unit length (as 111). For each field: the share of its norm along the axis, the
mean projection for task cells of neutrophil- and of monocyte-dominated clones (a field that favours
the wrong fate points towards neutrophils in monocyte-fated cells or the reverse), and the clone-level
AUROC of the velocity kernel with and without the axis component, as a gain over the connectivity
kernel on the same object (paired bootstrap over clones, 2,000 resamples, seed 97).

Usage: 130_ladder_axis.py <raw h5ad> <featdir> <labels.tsv> <out.csv>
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

Ms, Mu = np.asarray(B.layers["Ms"]), np.asarray(B.layers["Mu"])
gam = np.nan_to_num(np.asarray(B.var["vel_det_gamma"], dtype=np.float64))
vg = np.asarray(B.var["vel_det_genes"]).astype(bool)
perm = np.random.default_rng(31).permutation(B.n_obs)   # as 92
fields = {"steady": np.where(vg, Mu - gam * Ms, 0.0),
          "shuffled": np.where(vg, Mu[perm] - gam * Ms, 0.0),
          "decay": np.where(vg, -gam * Ms, 0.0)}

d2 = np.array([B.obs_names.get_loc(n) for n in json.load(open(os.path.join(FD, "d2_names.json")))])
present = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
state = B.obs["state_info"].values
masks = [np.asarray(state == s) for s in present]
is_term = np.any(masks, axis=0)
trans = ~is_term
ineu, imono = present.index("Neutrophil"), present.index("Monocyte")
a = Ms[masks[ineu]][:, vg].mean(0) - Ms[masks[imono]][:, vg].mean(0)
a = a / np.linalg.norm(a)

T = pd.read_csv(LAB, sep="\t")
task = ((T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])).values
it = np.where(task)[0]
ucl, inv = np.unique(T.loc[task, "clone"].values, return_inverse=True)
ydom = (T.loc[task].groupby("clone")["dom"].first().reindex(ucl).values == "Neutrophil").astype(int)
cell_neu = ydom[inv] == 1


def share(Tm):
    Tm = sp.csr_matrix(Tm)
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
    F = F[d2]
    s = F[:, ineu] + F[:, imono]
    return np.where(s > 0, F[:, ineu] / np.where(s > 0, s, 1.0), 0.5)


def clone_mean(p):
    return np.bincount(inv, weights=p[it], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))


ck = cr.kernels.ConnectivityKernel(B)
ck.compute_transition_matrix()
c0 = clone_mean(share(ck.transition_matrix))
rng = np.random.default_rng(97)
BS = rng.integers(0, len(ucl), size=(2000, len(ucl)))
rows = [dict(field="walk", debiased=False, auroc=roc_auc_score(ydom, c0))]
say("walk %.4f" % rows[0]["auroc"])
for name, V in fields.items():
    proj = V[:, vg] @ a
    nrm = np.linalg.norm(V[:, vg], axis=1) + 1e-12
    pt = proj[d2][it]
    info = dict(axis_share=float(np.mean(np.abs(proj) / nrm)),
                proj_neu_fated=float(pt[cell_neu].mean() / nrm[d2][it].mean()),
                proj_mono_fated=float(pt[~cell_neu].mean() / nrm[d2][it].mean()))
    for deb in (False, True):
        Vx = V.copy()
        if deb:
            Vx[:, vg] = V[:, vg] - proj[:, None] * a[None, :]
        key = "f_%s_%d" % (name, int(deb))
        B.layers[key] = Vx
        B.var[key + "_genes"] = vg
        vk = cr.kernels.VelocityKernel(B, vkey=key, xkey="Ms")
        vk.compute_transition_matrix()
        c = clone_mean(share(vk.transition_matrix))
        d = [roc_auc_score(ydom[b], c[b]) - roc_auc_score(ydom[b], c0[b]) for b in BS
             if ydom[b].min() != ydom[b].max()]
        lo, hi = np.percentile(d, [2.5, 97.5])
        auc = roc_auc_score(ydom, c)
        rows.append(dict(field=name, debiased=deb, auroc=auc, gain=auc - rows[0]["auroc"], lo=lo, hi=hi, **info))
        say("%s debiased=%s: AUROC %.4f, gain %+.4f [%.4f, %.4f]; axis share %.3f; projection neu-fated %+.3f, "
            "mono-fated %+.3f" % (name, deb, auc, auc - rows[0]["auroc"], lo, hi, info["axis_share"],
                                  info["proj_neu_fated"], info["proj_mono_fated"]))
        pd.DataFrame(rows).round(6).to_csv(OUT, index=False)
say("done")
