"""The object every added velocity method reads (added 2026-12-05, when reviewers asked for a broader
comparison): the cells, genes, moments and neighbour graph of CellRank's velocity kernels in this analysis
(70_combined_kernel.py and 92_ladder_kernel.py on LARRY, 148_ctm_velocity.py on CellTag-multi), with the raw
spliced and unspliced counts kept for methods that model counts.

Pipeline (unchanged from those scripts): splicing layers (LARRY: the deposited object; CellTag-multi: the
STARsolo counts of 147, attached as in 148), scVelo's gene filter (20 shared counts), per-cell normalisation,
log1p, the data set's 2,000 highly variable genes (hvg.json, as the walk), 30 principal components, the exact
30-neighbour graph, moments. Then scVelo's steady-state (deterministic) model, as a check against the
existing steady-state kernel, and its stochastic model, scored as a method of its own.

Writes <out.h5ad> with layers raw_spliced, raw_unspliced (counts), spliced, unspliced (normalised), Ms, Mu,
vel_det, vel_sto; obs state_info, time_info, u_lib_size_raw and s_lib_size_raw (raw totals over all genes); uns fate_early (the scored early cells) and fate_populations
(the walk's terminal populations); and <out.h5ad>.log.json.

Usage: 149_velocity_prep.py larry  <h5ad> <featdir> <out.h5ad>
       149_velocity_prep.py hsc    <h5ad> <featdir> <out.h5ad> <solo npz dir> <runs.tsv> <GEO h5 dir>
       149_velocity_prep.py reprog <h5ad> <featdir> <out.h5ad> <solo npz dir> <runs.tsv> <GEO h5 dir>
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
from sklearn.neighbors import KNeighborsTransformer  # noqa: E402


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def _patch_stochastic():
    """scVelo 0.3.4's stochastic fit assigns a length-1 array to a scalar (an error under NumPy 2); the same
    line with the scalar taken out, compiled into scVelo's own module, changes nothing else."""
    import inspect
    import importlib
    opt = importlib.import_module("scvelo.tools.optimization")
    # sys.modules, not "import ... as": scvelo.tools re-exports a function named velocity over the module
    vel = importlib.import_module("scvelo.tools.velocity")
    ssm = importlib.import_module("scvelo.tools._steady_state_model")
    src = inspect.getsource(opt.leastsq_generalized)
    bad = "\n            gamma[i] = np.linalg.pinv(A.T.dot(A)).dot(A.T.dot(y[:, i]))"   # the no-offset branch
    assert src.count(bad) == 1
    ns = dict(vars(opt))
    exec(compile(src.replace(bad, bad + "[0]"), opt.__file__, "exec"), ns)
    opt.leastsq_generalized = ns["leastsq_generalized"]
    for mod in (vel, ssm):
        assert hasattr(mod, "leastsq_generalized")
        mod.leastsq_generalized = ns["leastsq_generalized"]


_patch_stochastic()


SET, H5AD, FD, OUT = sys.argv[1:5]
A = ad.read_h5ad(H5AD)
hvg = json.load(open(os.path.join(FD, "hvg.json")))
early = json.load(open(os.path.join(FD, "d2_names.json")))
pops = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
log = dict(set=SET, n_cells=int(A.n_obs), n_genes=int(A.n_vars))
say("object %s" % (A.shape,))
if SET != "larry":
    SOLO, RUNS, GEO = sys.argv[5:8]
    runs = pd.read_csv(RUNS, sep="\t", header=None, names=["run", "gsm", "set"])
    runs = runs[runs["set"] == SET]
    log["libraries"] = {}
    # ---- as 148_ctm_velocity.py (copied unchanged) ----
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
    # ---- end of the part copied from 148 ----
else:
    for k in ("spliced", "unspliced"):
        A.layers[k] = sp.csr_matrix(A.layers[k]).astype(np.float32)
for k in ("spliced", "unspliced"):
    A.layers["raw_" + k] = A.layers[k].copy()
    # library sizes over all genes, as Pyro-Velocity's copy_raw_counts takes them before its gene filter
    A.obs[k[0] + "_lib_size_raw"] = np.asarray(A.layers[k].sum(1)).ravel().astype(np.float64)
for k in [k for k in A.layers if k not in ("spliced", "unspliced", "raw_spliced", "raw_unspliced")]:
    del A.layers[k]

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
raw = B.layers["raw_spliced"]
log["raw_layers_are_counts"] = bool(np.allclose(raw.data, np.round(raw.data)))
scv.tl.velocity(B, mode="deterministic", vkey="vel_det")
scv.tl.velocity(B, mode="stochastic", vkey="vel_sto")
log["velocity_genes_steady_state"] = int(np.asarray(B.var["vel_det_genes"]).sum())
log["velocity_genes_stochastic"] = int(np.asarray(B.var["vel_sto_genes"]).sum())
say("velocities: steady state %d genes, stochastic %d genes"
    % (log["velocity_genes_steady_state"], log["velocity_genes_stochastic"]))
for k in list(B.layers):
    if k in ("spliced", "unspliced", "raw_spliced", "raw_unspliced"):
        B.layers[k] = sp.csr_matrix(B.layers[k]).astype(np.float32)
    else:
        B.layers[k] = np.asarray(B.layers[k], dtype=np.float32)
missing = [n for n in early if n not in B.obs_names]
assert not missing, missing[:5]
B.uns["fate_early"] = np.array(early, dtype=object)
B.uns["fate_populations"] = np.array(pops, dtype=object)
B.obs["state_info"] = B.obs["state_info"].astype(str)
B.obs["time_info"] = B.obs["time_info"].astype(str)
keep_obs = ["state_info", "time_info", "u_lib_size_raw", "s_lib_size_raw"] + (["clone"] if "clone" in B.obs else [])
B.obs = B.obs[keep_obs]
B.var = B.var[[c for c in B.var.columns if not c.startswith("vel_") or c.endswith("_genes")
               or c.endswith("_gamma") or c.endswith("_r2")]]
for k in [k for k in B.uns if k not in ("fate_early", "fate_populations", "neighbors")]:   # pca params do not read in older anndata
    del B.uns[k]
log["layers"] = sorted(B.layers)
log["shape"] = list(B.shape)
B.write_h5ad(OUT)
json.dump(log, open(OUT + ".log.json", "w"), indent=1, default=str)
say("wrote %s" % OUT)
