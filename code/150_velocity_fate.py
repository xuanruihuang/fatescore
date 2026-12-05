"""Fate probabilities from any velocity method, the way CellRank turns velocities into fate (added 2026-12-05).

Every velocity method is scored through the same step as scVelo's velocities in this analysis
(148_ctm_velocity.py, 70_combined_kernel.py): CellRank's VelocityKernel on the object of
149_velocity_prep.py (its moments Ms as the expression state, its 30-neighbour graph, the walk's
terminal populations), with the method's velocities in place of scVelo's, then absorption into the
terminal populations with the walk's solver. This is also how the methods' own tutorials pass from
velocity to fate or to a transition graph (velocities against Ms on the neighbour graph). Genes the
method did not fit (non-finite velocity) are left out of the kernel, as scVelo's velocity genes are.

Source: either a layer of the prep object (layer:vel_sto) or an .npz written by a method script with
  V      cells x genes, float32, in the prep object's cell order; NaN where a gene was not fitted
  genes  the gene names of V's columns (a subset of the prep object's genes)
  cells  the cell names of V's rows (must equal the prep object's)
  X      optional, cells x genes as V: the expression state the method's own tutorial compares velocities
         with (e.g. veloVI's min-max scaled moments); default the prep object's Ms
Writes <featdir>/<name>.npy (scored early cells x the walk's terminal populations) and <name>_log.json.

Usage: 150_velocity_fate.py <prep.h5ad> <featdir> <name> <layer:KEY | velocity.npz> "<description>"
"""
import json
import os
import sys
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
import cellrank as cr  # noqa: E402


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


PREP, FD, NAME, SRC, DESC = sys.argv[1:6]
B = ad.read_h5ad(PREP)
pops = [str(p) for p in B.uns["fate_populations"]]
early = [str(n) for n in B.uns["fate_early"]]
log = dict(populations=pops, kernel="CellRank VelocityKernel on the velocities of: " + DESC, source=SRC)
if SRC.startswith("layer:"):
    key = SRC.split(":", 1)[1]
    V = np.asarray(B.layers[key], dtype=np.float32)
    fitted = np.asarray(B.var[key + "_genes"]).astype(bool) if key + "_genes" in B.var else np.ones(B.n_vars, bool)
    V = np.where(fitted[None, :], V, np.nan)
else:
    Z = np.load(SRC, allow_pickle=True)
    cells = [str(c) for c in Z["cells"]]
    assert cells == list(B.obs_names), "cell order differs from the prep object"
    genes = [str(g) for g in Z["genes"]]
    pos = {g: j for j, g in enumerate(B.var_names)}
    assert all(g in pos for g in genes), "genes outside the prep object"
    V = np.full((B.n_obs, B.n_vars), np.nan, dtype=np.float32)
    V[:, [pos[g] for g in genes]] = np.asarray(Z["V"], dtype=np.float32)
    if "X" in Z.files:
        Xs = np.asarray(B.layers["Ms"], dtype=np.float32).copy()
        Xs[:, [pos[g] for g in genes]] = np.asarray(Z["X"], dtype=np.float32)
        B.layers["Ms"] = Xs
        log["expression_state"] = "the method's own (npz X)"
ok = np.isfinite(V).all(0) & (np.abs(np.nan_to_num(V)).sum(0) > 0)
log["velocity_genes"] = int(ok.sum())
assert ok.sum() >= 10, "fewer than 10 genes with velocities"
B.layers["v_method"] = np.where(ok[None, :], np.nan_to_num(V), 0.0).astype(np.float32)
B.var["v_method_genes"] = ok
# agreement with scVelo's steady-state velocities on the shared genes (descriptive)
vs = np.asarray(B.layers["vel_det"])
both = ok & np.asarray(B.var["vel_det_genes"]).astype(bool)
if both.sum() > 1:
    a, b = B.layers["v_method"][:, both], np.nan_to_num(vs[:, both])
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    log["cosine_with_steady_state_median"] = float(np.median(cos))
    log["genes_shared_with_steady_state"] = int(both.sum())
say("%s: %d velocity genes" % (NAME, ok.sum()))

state = B.obs["state_info"].astype(str).values
masks = [state == p for p in pops]
keep_pops = [p for p, m in zip(pops, masks) if m.sum() > 0]
masks = [m for m in masks if m.sum() > 0]
trans = ~np.any(masks, axis=0)
idx = np.array([B.obs_names.get_loc(n) for n in early])

vk = cr.kernels.VelocityKernel(B, vkey="v_method", xkey="Ms", gene_subset=B.var_names[ok])
vk.compute_transition_matrix()
T = sp.csr_matrix(vk.transition_matrix)
Q = T[trans][:, trans].tocsr()
R = np.column_stack([np.asarray(T[trans][:, m].sum(1)).ravel() for m in masks])
X = np.zeros_like(R)
it = 0
while it < 200000:
    X = Q @ X + R
    it += 1
    if it % 50 == 0 and np.abs(1.0 - X.sum(1)).max() < 1e-8:
        break
gap = float(np.abs(1.0 - X.sum(1)).max())
rs = X.sum(1, keepdims=True)
X = X / np.where(rs == 0, 1, rs)
full = np.zeros((B.n_obs, len(keep_pops)))
full[trans] = X
for j, m in enumerate(masks):
    full[m, j] = 1.0
F = np.zeros((B.n_obs, len(pops)), dtype=np.float32)
for j, p in enumerate(keep_pops):
    F[:, pops.index(p)] = full[:, j]
np.save(os.path.join(FD, NAME + ".npy"), F[idx])
log.update(iterations=it, max_rowsum_gap=gap, mean_probability=dict(zip(pops, F[idx].mean(0).round(4).tolist())))
json.dump(log, open(os.path.join(FD, NAME + "_log.json"), "w"), indent=1, default=str)
say("%s: %d iterations, gap %.2g, mean probability %s" % (NAME, it, gap, log["mean_probability"]))
