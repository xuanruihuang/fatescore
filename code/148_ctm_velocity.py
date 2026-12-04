"""CellRank's three velocity kernels on the two CellTag-multi data sets, the last cells of Figure 2 without a
result (added 2026-12-04; user: "可以补").

The deposited matrices carry no splicing layer. 147_ctm_splice_quant.sh re-quantified the authors' raw reads
(SRA, BioProject PRJNA894147) with STARsolo (Gene and Velocyto features) on the matrices' own genome and genes,
and 147a_solo_extract.py kept the authors' cells. This attaches the spliced and unspliced counts to the object
every other method reads (95_ctmulti_build.py, 95b_ctmulti_reprog_build.py), matching cells by the names those
scripts gave them and genes by the matrices' gene ids, and runs the velocity pipeline as on LARRY
(70_combined_kernel.py, 92_ladder_kernel.py): scVelo's gene filter (20 shared counts), per-cell normalisation,
log1p, the data set's 2,000 highly variable genes (hvg.json, as the walk), 30 principal components, the exact
30-neighbour graph, moments, the dynamical model on all genes and the steady-state (deterministic) model. Then
  cr_velo              CellRank's velocity kernel on the dynamical velocities
  cr_vkck              0.8 x velocity kernel + 0.2 x connectivity kernel
  cr_lad_velocity_ss   the velocity kernel on the steady-state velocities
with the terminal populations and the absorption solver of the walk (96_conn_kernel.py). Writes
<featdir>/<name>.npy (early cells x the directory's terminal populations) with <name>_log.json, and
<featdir>/velocity_layers_log.json (matching and counting checks).

Usage: 148_ctm_velocity.py <h5ad> <featdir> <solo npz dir> <runs.tsv> <hsc|reprog> <GEO h5 dir>
"""
import glob
import json
import os
import sys
import time

import numpy as np
import numpy.testing as npt
import pandas as pd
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
import scanpy as sc  # noqa: E402
import scvelo as scv  # noqa: E402
import cellrank as cr  # noqa: E402
from sklearn.neighbors import KNeighborsTransformer  # noqa: E402


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


H5AD, FD, SOLO, RUNS, SET, GEO = sys.argv[1:7]
A = ad.read_h5ad(H5AD)
hvg = json.load(open(os.path.join(FD, "hvg.json")))
early = json.load(open(os.path.join(FD, "d2_names.json")))
pops = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
runs = pd.read_csv(RUNS, sep="\t", header=None, names=["run", "gsm", "set"])
runs = runs[runs["set"] == SET]
log = dict(n_cells=int(A.n_obs), n_genes=int(A.n_vars), libraries={})
say("object %s; %d libraries" % (A.shape, len(runs)))

# gene symbols of the object (made unique as 95/95b did) -> the matrices' gene ids
ref = sc.read_10x_h5(sorted(glob.glob(os.path.join(GEO, runs["gsm"].iloc[0] + "_*filtered_feature_bc_matrix.h5")))[0])
ref.var_names_make_unique()
sym2id = dict(zip(ref.var_names, ref.var["gene_ids"]))
missing_sym = [g for g in A.var_names if g not in sym2id]
assert not missing_sym, missing_sym[:5]
obs_pos = {n: i for i, n in enumerate(A.obs_names)}
layers = {k: [] for k in ("spliced", "unspliced", "ambiguous", "gene")}
rows = []
for _, r in runs.iterrows():
    Z = np.load(os.path.join(SOLO, r["gsm"] + ".npz"))
    shape = tuple(Z["shape"])
    bc = [str(b) for b in Z["barcodes"]]
    core = [b.rsplit("-", 1)[0] for b in bc]
    if SET == "reprog":
        f = os.path.basename(glob.glob(os.path.join(GEO, r["gsm"] + "_*filtered_feature_bc_matrix.h5"))[0])
        title = f[len(r["gsm"]) + 1:-len("_filtered_feature_bc_matrix.h5")]
        cands = {title: ["%s-%s" % (title, b) for b in bc]}
    elif r["gsm"] == "GSM6681127":
        cands = {"d2_5": ["d2_5-rna-%s-1" % b for b in core]}
    else:                                   # 95_ctmulti_build.py: replicate r, library index k, by overlap
        cands = {"d5r%d_%d" % (rr, k): ["d5r%d-rna-%s-%d" % (rr, b, k) for b in core]
                 for rr in (1, 2) for k in (1, 2, 3, 4, 5)}
    hits = {key: sum(n in obs_pos for n in v) for key, v in cands.items()}
    best = max(hits, key=hits.get)
    names = cands[best]
    keep = np.array([n in obs_pos for n in names])
    log["libraries"][r["gsm"]] = dict(run=r["run"], matched_as=best, cells_matched=int(keep.sum()),
                                      next_best=int(sorted(hits.values())[-2]) if len(hits) > 1 else None,
                                      solo_qc=json.loads(str(Z["qc"])))
    say("%s %s matched as %s: %d cells of the object" % (r["gsm"], r["run"], best, keep.sum()))
    gid = [str(g) for g in Z["gene_ids"]]
    for k in layers:
        M = sp.csr_matrix((Z[k + "_data"], Z[k + "_indices"], Z[k + "_indptr"]), shape=shape)
        layers[k].append(M[np.where(keep)[0]])
    rows += [obs_pos[n] for n, kk in zip(names, keep) if kk]
assert len(set(rows)) == len(rows)
log["cells_without_reads"] = int(A.n_obs - len(rows))
assert len(rows) == A.n_obs, "%d of %d cells matched" % (len(rows), A.n_obs)
order = np.argsort(rows)
gpos = {g: j for j, g in enumerate(gid)}
cols = np.array([gpos.get(sym2id[g], -1) for g in A.var_names])
log["object_genes_without_star_counts"] = [g for g, c in zip(A.var_names, cols) if c < 0]
for k in layers:
    M = sp.vstack(layers[k]).tocsr()[order]
    M = M[:, np.where(cols >= 0, cols, 0)].tocsc()
    M = M.multiply((cols >= 0)[None, :].astype(np.float32)).tocsr().astype(np.float32)
    layers[k] = M
X = sp.csr_matrix(A.X)
tot_x = np.asarray(X.sum(1)).ravel()
tot_g = np.asarray(layers["gene"].sum(1)).ravel()
tot_v = np.asarray((layers["spliced"] + layers["unspliced"] + layers["ambiguous"]).sum(1)).ravel()
ok = (tot_x > 0) & (tot_g > 0)
log["cell_total_star_over_geo_median"] = float(np.median(tot_g[ok] / tot_x[ok]))
log["cell_total_log_r"] = float(np.corrcoef(np.log(tot_g[ok]), np.log(tot_x[ok]))[0, 1])
log["velocyto_over_gene_median"] = float(np.median(tot_v[ok] / tot_g[ok]))
s, u = float(layers["spliced"].sum()), float(layers["unspliced"].sum())
log["unspliced_share"] = u / (s + u)
say("checks: STAR/GEO per-cell total median %.3f (log r %.3f); unspliced share %.3f; genes without counts %d"
    % (log["cell_total_star_over_geo_median"], log["cell_total_log_r"], log["unspliced_share"],
       len(log["object_genes_without_star_counts"])))
A.layers["spliced"] = layers["spliced"]
A.layers["unspliced"] = layers["unspliced"]

# the pipeline of 70_combined_kernel.py / 92_ladder_kernel.py
B = A
scv.pp.filter_genes(B, min_shared_counts=20)
scv.pp.normalize_per_cell(B)
sc.pp.log1p(B)
keep_hvg = [g for g in hvg if g in B.var_names]
log["hvg_kept"] = len(keep_hvg)
B = B[:, keep_hvg].copy()
sc.tl.pca(B, n_comps=30, svd_solver="arpack")
sc.pp.neighbors(B, n_neighbors=30, n_pcs=30, use_rep="X_pca",
                transformer=KNeighborsTransformer(n_neighbors=30, metric="euclidean", algorithm="brute",
                                                  n_jobs=8))
scv.pp.moments(B, n_pcs=30, n_neighbors=30)
say("moments done %s (highly variable genes kept %d of %d)" % (B.shape, len(keep_hvg), len(hvg)))
scv.tl.recover_dynamics(B, n_jobs=16, var_names="all")
scv.tl.velocity(B, mode="dynamical", vkey="vel_dyn")
scv.tl.velocity(B, mode="deterministic", vkey="vel_det")
log["velocity_genes_dynamical"] = int(np.asarray(B.var["vel_dyn_genes"]).sum())
log["velocity_genes_steady_state"] = int(np.asarray(B.var["vel_det_genes"]).sum())
say("velocities done: velocity genes dynamical %d, steady state %d"
    % (log["velocity_genes_dynamical"], log["velocity_genes_steady_state"]))
scv.tl.velocity_graph(B, vkey="vel_dyn", n_jobs=8)

state = B.obs["state_info"].astype(str).values
masks = [state == p for p in pops]
keep_pops = [p for p, m in zip(pops, masks) if m.sum() > 0]
masks = [m for m in masks if m.sum() > 0]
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
    gap = float(np.abs(1.0 - X.sum(1)).max())
    rs = X.sum(1, keepdims=True)
    return X / np.where(rs == 0, 1, rs), it, gap


def save(name, T, extra):
    X, it, gap = absorb(T)
    full = np.zeros((B.n_obs, len(keep_pops)))
    full[trans] = X
    for j, m in enumerate(masks):
        full[m, j] = 1.0
    F = np.zeros((B.n_obs, len(pops)), dtype=np.float32)
    for j, p in enumerate(keep_pops):
        F[:, pops.index(p)] = full[:, j]
    np.save(os.path.join(FD, name + ".npy"), F[idx])
    d = dict(populations=pops, iterations=it, max_rowsum_gap=gap,
             mean_probability=dict(zip(pops, F[idx].mean(0).round(4).tolist())), **extra)
    json.dump(d, open(os.path.join(FD, name + "_log.json"), "w"), indent=1, default=str)
    say("%s: %d iterations, gap %.2g, mean probability %s" % (name, it, gap, d["mean_probability"]))


vk = cr.kernels.VelocityKernel(B, vkey="vel_dyn")
vk.compute_transition_matrix()
save("cr_velo", vk.transition_matrix, dict(kernel="CellRank VelocityKernel, scVelo dynamical velocities"))
ck = cr.kernels.ConnectivityKernel(B)
ck.compute_transition_matrix()
comb = 0.8 * vk + 0.2 * ck
comb.compute_transition_matrix()
save("cr_vkck", comb.transition_matrix, dict(kernel="0.8 x VelocityKernel (dynamical) + 0.2 x ConnectivityKernel"))
vs = cr.kernels.VelocityKernel(B, vkey="vel_det")
vs.compute_transition_matrix()
save("cr_lad_velocity_ss", vs.transition_matrix,
     dict(kernel="CellRank VelocityKernel, scVelo steady-state (deterministic) velocities"))
json.dump(log, open(os.path.join(FD, "velocity_layers_log.json"), "w"), indent=1, default=str)
say("done")
