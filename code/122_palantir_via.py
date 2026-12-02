"""Palantir and VIA (and StaVia) fate probabilities against clonal fate (registered before computing;
paper Appendix E).

Input: the walk's principal components, annotations and days (121_traj_prep.py). Each method runs
its documented pipeline on the first 30 components with its own neighbour graph.
- Palantir: diffusion maps (defaults), multiscale space, start cell from palantir.utils.early_cell on
  the earliest day's most common non-terminal annotation, one terminal cell per annotated terminal
  population from palantir.utils.find_terminal_states, run_palantir with its defaults; fate = its
  fate probabilities.
- VIA: defaults, knn 30, root = the Palantir start cell, terminal states = the annotated populations
  (user_defined_terminal_group: the modal cluster of each population's cells); fate = its row-normalised
  single-cell branch probabilities, columns mapped to populations through those clusters.
- StaVia: the same with time_series=True and the sampling days as time_series_labels.
Writes <featdir>/snap_palantir.npy, snap_via.npy, snap_stavia.npy (early cells x the directory's
terminal populations; populations a method could not separate get 0) with _log.json files.

Usage: 122_palantir_via.py <in.npz> <featdir> [--methods palantir,via,stavia]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2shim  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import anndata as ad  # noqa: E402
import scipy.sparse as sp  # noqa: E402

for _cls in (sp.csr_array, sp.csc_array):  # scanpy 1.11.5 with scipy 1.16, as in 96_conn_kernel.py
    if not hasattr(_cls, "getnnz"):
        _cls.getnnz = _cls._getnnz


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("featdir")
ap.add_argument("--methods", default="palantir,via,stavia")
ap.add_argument("--npcs", type=int, default=30)
a = ap.parse_args()
Z = np.load(a.npz, allow_pickle=True)
X = Z["X_pca"][:, :a.npcs]
state, day, names, eidx = Z["state"], Z["day"], Z["obs_names"], Z["early_idx"]
FD = a.featdir
pops = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
larry = "Neutrophil" in pops
present = [p for p in pops if (state == p).sum() >= (30 if larry else 1)]
is_term = np.isin(state, present)
first = day == np.nanmin(day)
lab_vals, lab_counts = np.unique(state[first & ~is_term], return_counts=True)
early_label = lab_vals[np.argmax(lab_counts)]
log = dict(present=present, early_label=str(early_label), n_cells=int(len(state)))
say("%d cells; terminal %s; start annotation %s" % (len(state), present, early_label))


def save(name, P, extra):
    np.save(os.path.join(FD, name + ".npy"), P.astype(np.float32))
    d = dict(populations=pops)
    d.update(extra)
    json.dump(d, open(os.path.join(FD, name + "_log.json"), "w"), default=str)
    # the run log so far (a later method that fails does not lose it)
    json.dump(log, open(os.path.join(FD, "palantir_via_log_%s.json" % a.methods.replace(",", "_")), "w"),
              indent=1, default=str)


import palantir  # noqa: E402

A = ad.AnnData(X=X.copy(), obs=pd.DataFrame(dict(state_info=state, day=day), index=names))
A.obsm["X_pca"] = X
palantir.utils.run_diffusion_maps(A)
palantir.utils.determine_multiscale_space(A)
# candidates restricted to the earliest day's cells of that annotation (pre-registered; early_cell
# alone searches every day, and on LARRY picked a day-6 cell)
A.obs["start_group"] = np.where(first & (state == early_label), "start", "other")
start = palantir.utils.early_cell(A, "start", celltype_column="start_group", fallback_seed=0)
start_i = int(A.obs_names.get_loc(start))
log["start_cell"], log["start_day"] = str(start), float(day[start_i])
say("start cell %s (day %g)" % (start, day[start_i]))
methods = a.methods.split(",")

if "palantir" in methods:
    t0 = time.time()
    ts = palantir.utils.find_terminal_states(A, present, celltype_column="state_info", fallback_seed=0)
    log["palantir_terminal_cells"] = {str(k): str(v) for k, v in ts.items()}
    palantir.core.run_palantir(A, start, terminal_states=ts)
    FP = A.obsm["palantir_fate_probabilities"]
    FP = FP if isinstance(FP, pd.DataFrame) else pd.DataFrame(FP, index=A.obs_names,
                                                               columns=A.uns.get("palantir_fate_probabilities_columns"))
    P = np.zeros((len(eidx), len(pops)))
    for c in FP.columns:
        P[:, pops.index(str(c))] = FP[c].values[eidx]
    log["palantir_seconds"] = time.time() - t0
    log["palantir_pt_corr_day"] = float(np.corrcoef(A.obs["palantir_pseudotime"].values, day)[0, 1])
    # coherence check: the mean fate probability of each annotated terminal population's own cells
    log["palantir_own_population_prob"] = {p: float(FP[p].values[state == p].mean()) for p in FP.columns}
    save("snap_palantir", P, dict(method="palantir", terminal_cells=log["palantir_terminal_cells"]))
    say("palantir: %.0f s; pseudotime r with day %.3f; mean probability %s"
        % (log["palantir_seconds"], log["palantir_pt_corr_day"], dict(zip(pops, P.mean(0).round(3)))))

if "palantir_auto" in methods:
    # sensitivity (logged deviation, 12-01): Palantir's own terminal states (terminal_states=None),
    # each mapped to the majority annotation of its 30 nearest cells; columns of one population summed
    from sklearn.neighbors import NearestNeighbors
    t0 = time.time()
    palantir.core.run_palantir(A, start, fate_prob_key="fp_auto", pseudo_time_key="pt_auto",
                               entropy_key="ent_auto", waypoints_key="wp_auto")
    FP = A.obsm["fp_auto"]
    FP = FP if isinstance(FP, pd.DataFrame) else pd.DataFrame(FP, index=A.obs_names, columns=A.uns["fp_auto_columns"])
    nn = NearestNeighbors(n_neighbors=30).fit(X)
    P = np.zeros((len(eidx), len(pops)))
    mapping = {}
    for c in FP.columns:
        _, nb = nn.kneighbors(X[[A.obs_names.get_loc(c)]])
        vals, cnt = np.unique(state[nb[0]], return_counts=True)
        lab = str(vals[np.argmax(cnt)])
        mapping[str(c)] = lab
        if lab in pops:
            P[:, pops.index(lab)] += FP[c].values[eidx]
    log["palantir_auto_terminal_map"] = mapping
    log["palantir_auto_seconds"] = time.time() - t0
    save("snap_palantir_auto", P, dict(method="palantir, own terminal states", terminal_map=mapping))
    say("palantir (own terminal states): %d terminal states -> %s; mean probability %s"
        % (len(mapping), sorted(set(mapping.values())), dict(zip(pops, P.mean(0).round(3)))))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.cm as _mcm  # noqa: E402

if not hasattr(_mcm, "get_cmap"):  # removed in matplotlib 3.9; pyVIA 0.2.4 still calls it while drawing
    _mcm.get_cmap = lambda name=None, lut=None: (matplotlib.colormaps[name] if lut is None
                                                 else matplotlib.colormaps[name].resampled(lut))
from pyVIA.core import VIA  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402


def _sparse_from_igraph(graph, weight_attr=None):
    """pyVIA 0.2.4's get_sparse_from_igraph passes a zip object as the index arrays, which
    scipy >= 1.15 rejects; the same matrix built from explicit arrays."""
    edges = graph.get_edgelist()
    weights = graph.es[weight_attr] if weight_attr else [1] * len(edges)
    if not graph.is_directed():
        edges.extend([(v, u) for u, v in edges])
        weights.extend(weights)
    nv = graph.vcount()
    if len(edges) > 0:
        r, c = zip(*edges)
        return csr_matrix((weights, (np.asarray(r), np.asarray(c))), shape=(nv, nv))
    return csr_matrix((nv, nv))


for _m in list(sys.modules.values()):
    if getattr(_m, "__name__", "").startswith("pyVIA") and hasattr(_m, "get_sparse_from_igraph"):
        _m.get_sparse_from_igraph = _sparse_from_igraph

VIA_TMP = os.path.join(os.path.dirname(os.path.abspath(FD)), "via_tmp", os.path.basename(os.path.abspath(FD))) + "/"
os.makedirs(VIA_TMP, exist_ok=True)  # VIA writes its working files here, not into the feature directory

for m in [x for x in methods if x in ("via", "stavia")]:
    t0 = time.time()
    kw = dict(true_label=list(state), knn=30, root_user=[start_i], random_seed=42,
              user_defined_terminal_group=present, num_threads=8, working_dir_fp=VIA_TMP)
    if m == "stavia":
        kw.update(time_series=True, time_series_labels=list(day))
    v = VIA(X, **kw)
    v.run_VIA()
    labels = np.asarray(v.labels)
    term = list(v.terminal_clusters)
    col_of = {}
    for p in present:
        vals, cnt = np.unique(labels[state == p], return_counts=True)
        c = vals[np.argmax(cnt)]
        if c in term and c not in col_of.values():
            col_of[p] = c
    BP = np.asarray(v.single_cell_bp_rownormed)
    log[m + "_own_population_prob"] = {p: float(np.nanmean(BP[state == p, term.index(c)])) for p, c in col_of.items()}
    P = np.zeros((len(eidx), len(pops)))
    for p, c in col_of.items():
        P[:, pops.index(p)] = BP[eidx, term.index(c)]
    P = np.nan_to_num(P)
    log[m + "_terminal_clusters"] = {p: int(c) for p, c in col_of.items()}
    log[m + "_unmapped"] = [p for p in present if p not in col_of]
    log[m + "_seconds"] = time.time() - t0
    save("snap_" + m, P, dict(method=m, terminal_clusters=log[m + "_terminal_clusters"],
                              unmapped=log[m + "_unmapped"]))
    say("%s: %.0f s; populations without their own terminal cluster %s; mean probability %s"
        % (m, log[m + "_seconds"], log[m + "_unmapped"], dict(zip(pops, P.mean(0).round(3)))))
json.dump(log, open(os.path.join(FD, "palantir_via_log_%s.json" % a.methods.replace(",", "_")), "w"), indent=1,
          default=str)
say("done")
