"""CellRank's CytoTRACE kernel against clonal fate, with its controls (registered before computing;
paper Appendix D).

The object, the 30-neighbour graph on 30 principal components, the annotated terminal
populations and the absorption solver are those of the walk (LARRY: 29_expression_kernel.py;
CellTag-multi: 96_conn_kernel.py), so the transition matrix is the only difference. The walk is
recomputed here and checked against the stored array.

CytoTRACE follows CellRank's documented example: genes expressed in >= 10 cells, normalised and
log transformed as the walk's object; genes per cell counted on them; the 200 genes most
positively correlated with genes per cell; the mean of their neighbour-averaged expression
(scVelo's moments: binarised connectivities with self-loops, row-normalised) on the same graph.
Transition matrix: soft scheme, nu = 0.5 (tutorial); hard scheme (CellRank's default) as a
secondary arm. Controls on the same graph, scheme and solver:
  cr_ct_shuffled  CytoTRACE pseudotime permuted across cells (5 seeds, probabilities averaged)
  cr_ct_gec       genes per cell alone as the ordering
  cr_ct_day       the sampling day as the pseudotime
Writes <featdir>/<name>.npy (early cells x terminal populations, the directory's column order)
with <name>_log.json, and <featdir>/cytotrace_log.json.

Usage: 120_cytotrace_kernel.py <h5ad> <featdir> --kind larry|ctmulti
"""
import argparse
import json
import os
import time

import numpy as np
import numpy.testing as npt
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr

_orig = npt.assert_array_equal


def _compat(*a, **k):  # cellrank 2.0.7 with numpy 2 (as 02c_cellrank.py)
    if "x" in k:
        k["actual"] = k.pop("x")
    if "y" in k:
        k["desired"] = k.pop("y")
    return _orig(*a, **k)


npt.assert_array_equal = _compat
for _cls in (sp.csr_array, sp.csc_array):
    if not hasattr(_cls, "getnnz"):
        _cls.getnnz = _cls._getnnz
import anndata as ad  # noqa: E402
import scanpy as sc  # noqa: E402
import scvelo as scv  # noqa: E402
import cellrank as cr  # noqa: E402
from sklearn.neighbors import KNeighborsTransformer  # noqa: E402


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("h5ad")
ap.add_argument("featdir")
ap.add_argument("--kind", choices=["larry", "ctmulti"], required=True)
ap.add_argument("--jobs", type=int, default=8)
a = ap.parse_args()
FD = a.featdir
hvg = json.load(open(os.path.join(FD, "hvg.json")))
early = json.load(open(os.path.join(FD, "d2_names.json")))
pops = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())

A = ad.read_h5ad(a.h5ad)
if a.kind == "larry":  # as 29_expression_kernel.py
    scv.pp.filter_genes(A, min_shared_counts=20)
    scv.pp.normalize_per_cell(A)
    tcol = "time_info"
    ref_name = "cr_conn_n30_p30_d1"
else:  # as 96_conn_kernel.py
    sc.pp.normalize_total(A)
    tcol = "day"
    ref_name = "cr_conn_all_n30_p30_d1"
for k in list(A.layers.keys()):
    del A.layers[k]
counts_pos = (A.X > 0)  # expressed genes (normalisation keeps zeros)
sc.pp.log1p(A)
B = A[:, [g for g in hvg if g in A.var_names]].copy()
assert B.n_vars == len(hvg) or a.kind == "ctmulti", (B.n_vars, len(hvg))
sc.tl.pca(B, n_comps=50, svd_solver="arpack")
sc.pp.neighbors(B, n_neighbors=30, n_pcs=30, use_rep="X_pca",
                transformer=KNeighborsTransformer(n_neighbors=30, metric="euclidean",
                                                  algorithm="brute", n_jobs=a.jobs))
say("object %s, graph built" % (B.shape,))

state = B.obs["state_info"].astype(str).values
if a.kind == "larry":
    present = [s for s in pops if (state == s).sum() >= 30]
else:
    present = [p for p in pops if (state == p).sum() > 0]
masks = [state == p for p in present]
is_term = np.any(masks, axis=0)
trans = ~is_term
idx = np.array([B.obs_names.get_loc(n) for n in early])


def absorb(T, tol=1e-8, max_iter=200000):
    T = sp.csr_matrix(T)
    Q = T[trans][:, trans].tocsr()
    R = np.column_stack([np.asarray(T[trans][:, m].sum(1)).ravel() for m in masks])
    X = np.zeros_like(R)
    it = 0
    while it < max_iter:
        X = Q @ X + R
        it += 1
        if it % 50 == 0 and np.abs(1.0 - X.sum(1)).max() < tol:
            break
    rs = X.sum(1, keepdims=True)
    X = X / np.where(rs == 0, 1, rs)
    full = np.zeros((B.n_obs, len(present)))
    full[trans] = X
    for j, m in enumerate(masks):
        full[m, j] = 1.0
    F = np.zeros((B.n_obs, len(pops)), dtype=np.float32)
    for j, p in enumerate(present):
        F[:, pops.index(p)] = full[:, j]
    return F[idx], it


def save(name, F, extra=None):
    np.save(os.path.join(FD, name + ".npy"), F)
    d = dict(populations=pops)
    if extra:
        d.update(extra)
    json.dump(d, open(os.path.join(FD, name + "_log.json"), "w"))


log = dict(terminal=present, n_cells=int(B.n_obs), n_transient=int(trans.sum()))
# 1. the walk, recomputed and checked
ck = cr.kernels.ConnectivityKernel(B)
ck.compute_transition_matrix(density_normalize=True)
Fck, it = absorb(ck.transition_matrix)
stored = np.load(os.path.join(FD, ref_name + ".npy"))
dmax = float(np.abs(Fck - stored).max())
log["walk_check_maxabs"] = dmax
# the stored CellTag-multi haematopoiesis walk was built on scanpy's approximate neighbours (the
# first version of 96); the same-graph walk is kept so every arm here can also be compared with it
save("cr_walk_exact", Fck)
say("walk recomputed: max |diff| with stored %s = %.3g (%d iterations)" % (ref_name, dmax, it))

# 2. CytoTRACE on all genes expressed in >= 10 cells, on the walk's graph
keep = np.asarray(counts_pos.sum(0)).ravel() >= 10
C = ad.AnnData(X=A.X[:, keep].tocsr() if sp.issparse(A.X) else sp.csr_matrix(A.X[:, keep]),
               obs=B.obs.copy(), var=A.var.iloc[np.where(keep)[0]].copy())
C.obsm["X_pca"] = B.obsm["X_pca"]
C.obsp["connectivities"] = B.obsp["connectivities"]
C.obsp["distances"] = B.obsp["distances"]
C.uns["neighbors"] = B.uns["neighbors"]
gec = np.asarray((C.X > 0).sum(1)).ravel()
# neighbour averaging only for the genes CytoTRACE can pick: rank genes by their Pearson
# correlation with genes per cell, keep the top 1,000, check CellRank's choice lies inside
Xc = C.X.tocsc()
n = C.n_obs
mx = np.asarray(Xc.mean(0)).ravel()
sx = np.sqrt(np.maximum(np.asarray(Xc.multiply(Xc).mean(0)).ravel() - mx ** 2, 1e-12))
g = (gec - gec.mean()) / gec.std()
corr = np.asarray(Xc.T @ g).ravel() / n / sx
cand = np.argsort(-corr)[:1000]
W = sp.csr_matrix(C.obsp["connectivities"] > 0).astype(np.float32)
W.setdiag(1)
W = sp.csr_matrix(W.multiply(1.0 / np.asarray(W.sum(1))))
Ms_c = W @ Xc[:, cand].toarray()
P = sp.csr_matrix((np.ones(len(cand), dtype=np.float32), (np.arange(len(cand)), cand)),
                  shape=(len(cand), C.n_vars))
C.layers["Ms"] = sp.csr_matrix(sp.csr_matrix(Ms_c.astype(np.float32)) @ P)
ctk = cr.kernels.CytoTRACEKernel(C).compute_cytotrace(layer="Ms", n_genes=200)
chosen = np.where(C.var["ct_correlates"].values)[0]
assert set(chosen) <= set(cand), "CellRank chose genes outside the averaged set"
ctp = C.obs["ct_pseudotime"].values.astype(float)
day = np.asarray(B.obs[tcol].astype(float).values)
log["genes_used"] = int(C.n_vars)
log["spearman_ct_pseudotime_vs_day"] = float(spearmanr(ctp, day)[0])
log["spearman_ct_score_vs_gec"] = float(spearmanr(1 - ctp, gec)[0])
log["spearman_ct_pseudotime_vs_day_early_vs_rest"] = float(
    np.mean(ctp[day == day.min()]) - np.mean(ctp[day != day.min()]))
log["mean_ct_pseudotime_terminal_minus_transient"] = float(ctp[is_term].mean() - ctp[trans].mean())
say("CytoTRACE: Spearman with day %.3f, score with genes per cell %.3f, terminal minus transient %.3f"
    % (log["spearman_ct_pseudotime_vs_day"], log["spearman_ct_score_vs_gec"],
       log["mean_ct_pseudotime_terminal_minus_transient"]))

for scheme, name in (("soft", "cr_cytotrace"), ("hard", "cr_cytotrace_hard")):
    k = cr.kernels.CytoTRACEKernel(C)
    if scheme == "soft":
        k.compute_transition_matrix(threshold_scheme="soft", nu=0.5)
    else:
        k.compute_transition_matrix(threshold_scheme="hard")
    F, it = absorb(k.transition_matrix)
    save(name, F, dict(scheme=scheme))
    say("%s: %d iterations" % (name, it))


def pk_fate(pt):
    C.obs["pt_ctl"] = pt
    k = cr.kernels.PseudotimeKernel(C, time_key="pt_ctl")
    k.compute_transition_matrix(threshold_scheme="soft", nu=0.5)
    return absorb(k.transition_matrix)[0]


Fs = []
for s in range(5):
    rng = np.random.default_rng(s)
    Fs.append(pk_fate(rng.permutation(ctp)))
save("cr_ct_shuffled", np.mean(Fs, 0).astype(np.float32), dict(seeds=5))
for s, F in enumerate(Fs):
    save("cr_ct_shuffled_s%d" % s, F.astype(np.float32), dict(seed=s))
say("shuffled CytoTRACE pseudotime: 5 seeds")
pt_gec = 1.0 - (rankdata(gec) - 1) / (n - 1)
save("cr_ct_gec", pk_fate(pt_gec))
pt_day = (day - day.min()) / (day.max() - day.min())
save("cr_ct_day", pk_fate(pt_day))
say("genes-per-cell and sampling-day orderings done")
json.dump(log, open(os.path.join(FD, "cytotrace_log.json"), "w"), indent=1)
say("done")
