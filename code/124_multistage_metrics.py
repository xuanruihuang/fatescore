"""MultistageOT's metrics on our six-fate LARRY task (pre-registered arm D, a response to the
opposite claim of Tronstad et al., PNAS 2025: the connectivity kernel "showed low accuracy in
predicting fates of day 2 cells").

Clones and fates as 117_multifate.py (771 clones whose dominant fate among >= 3 mature sisters is
one of Neutrophil, Monocyte, Baso, Meg, Mast, Erythroid). Per clone: the predicted distribution over
the six fates (each method's probabilities restricted and renormalised, averaged over the clone's
day-2 cells) against the sisters' observed distribution over the same six fates. Metrics, as in
MultistageOT: dominant-fate accuracy (argmax equals the sisters' dominant fate) and total-variation
distance. (i) raw; (ii) after a cross-fitted multinomial recalibration over clones (logistic regression
on log probabilities, 5 folds, 20 repetitions, out-of-fold predictions averaged). Paired bootstrap
over clones (2,000 resamples, seed 97) of each method minus the walk.

Usage: 124_multistage_metrics.py <h5ad> <featdir> <labels.tsv> <out.csv>
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
H5, FD, LAB, OUT = sys.argv[1:5]
CLASSES = ["Neutrophil", "Monocyte", "Baso", "Meg", "Mast", "Erythroid"]
REF = "cr_conn_n30_p30_d1"
METHODS = {"snap_wot": "Waddington-OT", "snap_moscot": "moscot", "snap_statot": "StationaryOT",
           "snap_cospar_state": "CoSpar", "snap_rtk_ub": "CellRank real-time kernel",
           "snap_prescient": "PRESCIENT", "snap_otcfm_g50k": "OT-CFM", "snap_sbcfm_g50k": "SB-CFM",
           "snap_scnode": "scNODE", "snap_scimf": "scIMF", "snap_pisde": "PI-SDE",
           "snap_mioflow": "MIOFlow", "snap_usb": "USB", "snap_pace_fit": "PACE",
           "cr_velo": "CellRank velocity kernel (dynamical)",
           "cr_vkck": "CellRank velocity + connectivity kernel",
           "cr_pseudo": "CellRank pseudotime kernel", "cr_cytotrace": "CytoTRACE kernel",
           "snap_palantir": "Palantir", "snap_via": "VIA", "snap_stavia": "StaVia",
           REF: "Walk",
           "cr_velo_sto": "CellRank velocity kernel (stochastic)",
           "cr_velo_velovi": "veloVI",
           "cr_velo_pyro": "Pyro-Velocity",
           "cr_velo_unitvelo": "UniTVelo",
           "cr_velo_velovae": "VeloVAE",
           "cr_velo_celldancer": "cellDancer",
           "cr_velo_dynamo": "dynamo",
           "snap_scdiffeq": "scDiffEq"}  # last eight added 2026-12-05 (149-157)

order = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
cols = [order.index(c) for c in CLASSES]
T = pd.read_csv(LAB, sep="\t")
assert list(T["cell"]) == json.load(open(os.path.join(FD, "d2_names.json")))
sel = ((T["n_sis"] >= 3) & T["dom"].isin(CLASSES)).values
uc, inv = np.unique(T["clone"].values[sel], return_inverse=True)
dom = pd.Series(T["dom"].values[sel]).groupby(inv).first().values
ydom = np.array([CLASSES.index(d) for d in dom])

# the sisters' distribution over the six fates (later days, mature annotation), as 02b_labels.py
A = ad.read_h5ad(H5, backed="r")
obs = A.obs[["time_info", "state_info"]].copy()
Cl = A.obsm["X_clone"]
Cl = Cl if sp.issparse(Cl) else sp.csr_matrix(Cl)
obs["clone"] = np.asarray(Cl.argmax(1)).ravel()
late = obs[(obs["time_info"].astype(int) > 2) & obs["state_info"].isin(CLASSES)]
cnt = late.groupby(["clone", "state_info"], observed=True).size().unstack(fill_value=0)
cnt = cnt.reindex(index=uc, columns=CLASSES, fill_value=0).values.astype(float)
Q = cnt / cnt.sum(1, keepdims=True)
assert (Q.argmax(1) == ydom).mean() > 0.99, "sister distribution disagrees with the label table"


def clone_probs(block):
    P = np.load(os.path.join(FD, block + ".npy"))[sel][:, cols].astype(float)
    s = P.sum(1, keepdims=True)
    P = np.where(s > 0, P / np.where(s > 0, s, 1), 1.0 / len(CLASSES))
    return pd.DataFrame(P).groupby(inv).mean().values


def recal(P, reps=20):
    Xf = np.log(np.clip(P, 1e-4, 1))
    out = np.zeros_like(P)
    for r in range(reps):
        for tr, te in KFold(5, shuffle=True, random_state=r).split(Xf):
            m = LogisticRegression(max_iter=2000).fit(Xf[tr], ydom[tr])
            pr = np.zeros((len(te), len(CLASSES)))
            pr[:, m.classes_] = m.predict_proba(Xf[te])
            out[te] += pr / reps
    return out


def acc(P, idx):
    return (P[idx].argmax(1) == ydom[idx]).mean()


def tv(P, idx):
    return 0.5 * np.abs(P[idx] - Q[idx]).sum(1).mean()


present = [b for b in METHODS if os.path.exists(os.path.join(FD, b + ".npy"))]
P = {b: clone_probs(b) for b in present}
R = {b: recal(P[b]) for b in present}
rng = np.random.default_rng(97)
n = len(ydom)
B = [rng.integers(0, n, n) for _ in range(2000)]
allidx = np.arange(n)
rows = []
for b in present:
    rec = dict(method=METHODS[b], block=b)
    for tag, S in (("raw", P), ("recal", R)):
        for mname, f in (("acc", acc), ("tv", tv)):
            v, w = f(S[b], allidx), f(S[REF], allidx)
            d = np.array([f(S[b], i) - f(S[REF], i) for i in B])
            rec.update({"%s_%s" % (mname, tag): v, "%s_%s_minus_walk" % (mname, tag): v - w,
                        "%s_%s_lo" % (mname, tag): np.percentile(d, 2.5),
                        "%s_%s_hi" % (mname, tag): np.percentile(d, 97.5)})
    rec["mean_max_prob_raw"] = float(P[b].max(1).mean())
    rows.append(rec)
D = pd.DataFrame(rows)
D.round(4).to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print("clones %d; dominant fate shares %s" % (n, dict(zip(CLASSES, np.bincount(ydom, minlength=6)))))
print("majority-class accuracy %.3f" % (np.bincount(ydom).max() / n))
print(D[["method", "acc_raw", "acc_raw_minus_walk", "tv_raw", "tv_raw_minus_walk", "acc_recal",
         "acc_recal_minus_walk", "tv_recal", "tv_recal_minus_walk", "mean_max_prob_raw"]].round(3).to_string(index=False))
