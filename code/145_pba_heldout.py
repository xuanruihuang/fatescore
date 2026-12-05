"""Two more rows for Figure 2 (added 2026-12-03; user: "能跑完的就自己跑了。实在不行再留空。"):
population balance analysis (PBA), one of the three methods of the published LARRY benchmark, run here
on every data set, and the held-out clonal estimate (called an upper bound by the benchmark), computed here on
every data set.

Inputs as Palantir and VIA (122_palantir_via.py): the walk's principal components, annotations and
sampling days (121_traj_prep.py) and the feature directory's terminal populations; the clone labels of
the task (LARRY: d2_labels.tsv; CellTag-multi: <featdir>/labels.tsv).

PBA (Weinreb et al. 2018, PNAS; github.com/AllonKleinLab/PBA at commit ad85593, which has no licence
file and is not redistributed). The repository's scripts are Python 2 and use dense N x N matrices,
which do not fit 50,000 cells; this reproduces their arithmetic with sparse matrices:
  graph      k = 10 nearest neighbours (the repository's default) on the first 50 components
             (its default PCA dimension), made symmetric (make_adjacency_matrix)
  potential  V = pinv(L) R with L = I - D^-1 A (compute_Linv.py, compute_potential.py): R is projected
             onto the range of L (orthogonal to the degree vector in each connected component) and the
             minimum-norm solution of the consistent system is taken (zero mean in each component),
             which is what the pseudo-inverse returns
  R, S       a uniform source of 0.05 on every cell outside the terminal populations (the value of the
             repository's haematopoiesis example, 0.0497 per cell) and equal sinks on the cells of the
             annotated terminal populations, so that R sums to zero (as in the example); S[i, f] = -R[i]
             for a terminal cell i of population f
  fate       P = (A + I) * exp(min(V_i - V_j, 400)) with D = 1, [P S] row-normalised, B = (I - Q)^-1 RR
             (compute_fate_probabilities.py), solved with a sparse LU factorisation; cells in a component
             without a sink get 0
Fate = B on the early cells, columns the directory's terminal populations.

Held-out clonal estimate (called the upper bound in the published benchmark, Weinreb et al. 2020; it is a reference that uses the clonal labels, not a bound: smoothed clonal
fate of held-out cells): each early cell's prediction is the mean observed fate share of the clones of
its k nearest early task cells (first 30 components, as Palantir and VIA), taken only from clones in
other folds (5 folds over clones, 10 repetitions, predictions averaged); k from {5, 10, 20, 50} by an
inner 4-fold split over the training clones (squared error). The observed share is the target of the
Pearson task (LARRY: neutrophils among neutrophil and monocyte sisters; CellTag-multi: the positive
population among the mature sisters); training cells are the task cells (at least three such sisters).
It uses the clonal labels and is a reference, not a method.

Writes <featdir>/snap_pba.npy and <featdir>/ref_heldout.npy (early cells x populations) with _log.json
files; for LARRY also the nm_ copies (neutrophil, monocyte) that 101, 126 and 137 read.

Usage: 145_pba_heldout.py <in.npz> <featdir> <labels.tsv> --pos <population> [--methods pba,heldout]
       [--source 0.05 --tag _s0.005]   (another source scale, written as snap_pba<tag>; 145b scores it)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, spsolve
from sklearn.neighbors import NearestNeighbors


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("featdir")
ap.add_argument("labels")
ap.add_argument("--pos", required=True)
ap.add_argument("--methods", default="pba,heldout")
ap.add_argument("--source", type=float, default=0.05)
ap.add_argument("--tag", default="", help="suffix of the PBA output (scale sensitivity, 145b)")
a = ap.parse_args()
Z = np.load(a.npz, allow_pickle=True)
state, day, eidx = Z["state"], Z["day"], Z["early_idx"]
FD = a.featdir
pops = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
larry = "Neutrophil" in pops
present = [p for p in pops if (state == p).sum() >= (30 if larry else 1)]
log = dict(present=present, n_cells=int(len(state)), n_early=int(len(eidx)))
say("%d cells, %d early; terminal %s" % (len(state), len(eidx), present))


def save(name, P, extra):
    np.save(os.path.join(FD, name + ".npy"), P.astype(np.float32))
    d = dict(populations=pops)
    d.update(extra)
    json.dump(d, open(os.path.join(FD, name + "_log.json"), "w"), default=str, indent=1)
    if larry:                                       # 101, 126 and 137 read nm_ copies on LARRY: [neutrophil, monocyte]
        np.save(os.path.join(FD, "nm_" + name + ".npy"),
                P[:, [pops.index("Neutrophil"), pops.index("Monocyte")]].astype(np.float32))


methods = a.methods.split(",")

if "pba" in methods:
    t0 = time.time()
    X = Z["X_pca"][:, :50].astype(np.float64)
    N, k = len(X), 10
    _, nb = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    nb = np.array([[j for j in row if j != i][:k] for i, row in enumerate(nb)])
    A = sp.csr_matrix((np.ones(N * k), (np.repeat(np.arange(N), k), nb.ravel())), shape=(N, N))
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    term = np.isin(state, present)
    R = np.where(term, 0.0, a.source)
    R[term] = -R.sum() / term.sum()
    d = np.asarray(A.sum(1)).ravel()
    ncomp, comp = connected_components(A, directed=False)
    V, Rproj = np.zeros(N), np.zeros(N)
    K = (sp.diags(d) - A).tocsr()                   # L = D^-1 K; L V = R'  <=>  K V = D R'
    for c in range(ncomp):
        ii = np.where(comp == c)[0]
        if len(ii) == 1:
            continue
        Rc, dc = R[ii], d[ii]
        Rp = Rc - (dc @ Rc) / (dc @ dc) * dc        # projection onto the range of L in this component
        Rproj[ii] = Rp
        Kc = K[ii][:, ii].tocsc()
        v = np.zeros(len(ii))
        v[1:] = spsolve(Kc[1:, 1:], (dc * Rp)[1:])  # ground one node; consistent system
        V[ii] = v - v.mean()                        # minimum-norm solution: zero mean
    resid = float(np.abs(K @ V - d * Rproj).max())  # check of the solve
    Ap = (A + sp.identity(N, format="csr")).tocoo()
    w = np.exp(np.minimum(V[Ap.row] - V[Ap.col], 400.0))
    P = sp.csr_matrix((w, (Ap.row, Ap.col)), shape=(N, N))
    S = np.zeros((N, len(pops)))
    for p in present:
        S[state == p, pops.index(p)] = -R[state == p]
    rs = np.asarray(P.sum(1)).ravel() + S.sum(1)
    Q = sp.diags(1.0 / rs) @ P
    RR = S / rs[:, None]
    B = np.zeros((N, len(pops)))
    for c in range(ncomp):
        ii = np.where(comp == c)[0]
        if not term[ii].any():
            continue
        M = (sp.identity(len(ii), format="csc") - Q[ii][:, ii]).tocsc()
        lu = splu(M)
        B[ii] = np.column_stack([lu.solve(RR[ii, j]) for j in range(len(pops))])
    Pe = B[eidx]
    log["pba"] = dict(k=k, n_pcs=50, solve_residual=resid, projection_share=float(np.abs(R - Rproj).sum() / np.abs(R).sum()), source=a.source, sink=float(R[term][0]), n_components=int(ncomp),
                      largest_component=int(np.bincount(comp).max()),
                      early_cells_without_sink=int((Pe.sum(1) == 0).sum()),
                      V_range=[float(V.min()), float(V.max())],
                      mean_V_terminal=float(V[term].mean()), mean_V_early=float(V[eidx].mean()),
                      row_sum_B_early=[float(Pe.sum(1).min()), float(Pe.sum(1).max())],
                      own_population_prob={p: float(B[state == p, pops.index(p)].mean()) for p in present},
                      seconds=time.time() - t0)
    save("snap_pba" + a.tag, Pe, dict(method="PBA (sparse reproduction of AllonKleinLab/PBA ad85593)", **log["pba"]))
    say("pba: %s; mean probability %s" % ({kk: v for kk, v in log["pba"].items() if kk != "own_population_prob"},
                                          dict(zip(pops, Pe.mean(0).round(3)))))

if "heldout" in methods:
    t0 = time.time()
    L = pd.read_csv(a.labels, sep="\t")
    assert len(L) == len(eidx), (len(L), len(eidx))
    if larry:
        q = L["f_neu"].values.astype(float)
        train = (L["n_sis"].values >= 3) & np.isfinite(q)
    else:
        q = L["f_" + a.pos.lower()].values.astype(float)
        train = (L["n_mature"].values >= 3) & np.isfinite(q)
    clone = L["clone"].astype(str).values
    Xe = Z["X_pca"][eidx, :30].astype(np.float64)
    KS = (5, 10, 20, 50)
    pred = np.zeros(len(eidx))
    chosen = []
    ucl, cinv = np.unique(clone, return_inverse=True)
    for rep in range(10):
        rng = np.random.default_rng(500 + rep)
        fold = rng.integers(0, 5, size=len(ucl))[cinv]
        for f in range(5):
            pool = np.where(train & (fold != f))[0]
            query = np.where(fold == f)[0]
            # inner split over the pool's clones to choose k
            ifold = np.random.default_rng(900 + 10 * rep + f).integers(0, 4, size=len(ucl))[cinv[pool]]
            err = np.zeros(len(KS))
            for g in range(4):
                tr, te = pool[ifold != g], pool[ifold == g]
                _, nbi = NearestNeighbors(n_neighbors=max(KS)).fit(Xe[tr]).kneighbors(Xe[te])
                for ki, kk in enumerate(KS):
                    err[ki] += ((q[tr][nbi[:, :kk]].mean(1) - q[te]) ** 2).sum()
            kbest = KS[int(np.argmin(err))]
            chosen.append(kbest)
            _, nbq = NearestNeighbors(n_neighbors=kbest).fit(Xe[pool]).kneighbors(Xe[query])
            pred[query] += q[pool][nbq].mean(1)
    pred /= 10
    other = [p for p in pops if p != a.pos][0]
    P = np.zeros((len(eidx), len(pops)))
    P[:, pops.index(a.pos)] = pred
    P[:, pops.index(other)] = 1 - pred
    r = float(np.corrcoef(pred[train], q[train])[0, 1])
    log["heldout"] = dict(k_choices=KS, k_chosen={int(kk): int(c) for kk, c in zip(*np.unique(chosen, return_counts=True))},
                          n_train_cells=int(train.sum()), n_train_clones=int(len(np.unique(clone[train]))),
                          r_train_cells=r, seconds=time.time() - t0)
    save("ref_heldout", P, dict(method="held-out clonal estimate", positive=a.pos, other_column=other,
                                **log["heldout"]))
    say("held-out clonal estimate: %s" % log["heldout"])
json.dump(log, open(os.path.join(FD, "pba_heldout_log_%s.json" % a.methods.replace(",", "_")), "w"), indent=1,
          default=str)
say("done")
