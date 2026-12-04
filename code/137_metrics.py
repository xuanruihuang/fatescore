"""Every method against the walk on the metrics that published fate benchmarks use.

Added 2026-12-02 (user: one main metric is too few). The published works score clonal fate with
different metrics: Pearson r with the clone's fate share (Weinreb et al., PRESCIENT, Chreode, LIFT; computed
at the cell level in 126_pearson.py), the Brier score (LineageFlow), and dominant-fate accuracy and total
variation from the sisters' distribution (MultistageOT); ours is the clone-level AUROC. This scores the 54
method--data set pairs and the walk on the same clones as 99/109 with the four clone-level metrics:

  auroc     clone-level AUROC of the clone's mean prediction for its dominant fate (as 99)
  brier     mean squared error of the prediction against the dominant fate (0/1)
  accuracy  share of clones whose prediction is on the side of 0.5 of their dominant fate
  tv        total variation between the predicted and the sisters' distribution over the two scored
            fates, |p - q|, with q the clone's observed share of the positive fate among its scored
            sisters (LARRY: neutrophils among neutrophils and monocytes; CellTag-multi: the positive fate
            among all mature sisters)

Brier, accuracy and total variation depend on calibration, which differs between methods (they give
probabilities on different scales). Each is computed raw (prediction clipped to [0, 1]) and after the
cross-fitted recalibration of 109 (logistic regression of the dominant fate on the logit of the
prediction, 5 folds x 20 repetitions, out-of-fold); the recalibrated version is the main one. Every
difference is oriented so that positive means better than the walk, with a paired bootstrap over clones
(2,000 resamples, seed 97); above / below / not separated as in the paper. Pearson r is merged from
126_pearson.py's output (cell level, the published unit). Column `group`: panel (the 54 pairs; Holm
over these), further (CytoTRACE kernel, Palantir, VIA, StaVia; then PBA, FateID and the held-out clonal
estimate; added 2026-12-03), sanity (a second walk setting).

Usage: 137_metrics.py <larry_featdir_all> <larry_labels.tsv> <ctm_featdir> <ctr_featdir> <pearson_gain.csv> <out.csv>
"""
import ast
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FALL, LAB, CTM, CTR, PEARSON, OUT = sys.argv[1:7]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "99_calibrated_table.py"),
           encoding="utf-8").read()
NAMES = ast.literal_eval(src[src.index("NAMES = ") + 8: src.index("}", src.index("NAMES = ")) + 1])
SANITY = {"cr_conn_n15_p50_d0": "kernel, other setting (n15 p50 d0)"}
# the four further methods of Appendix E (added 2026-12-03 for Figure 2); kept out of the Holm correction,
# which stays over the 54 pairs
FURTHER = {"cr_cytotrace": "CytoTRACE kernel", "snap_palantir": "Palantir", "snap_via": "VIA",
           "snap_stavia": "StaVia", "snap_pba": "PBA", "snap_fateid": "FateID",
           "ref_heldout": "held-out clonal estimate"}   # last three: 145, 146 (added 2026-12-03)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recal(c, y, reps=20):       # as 109_brier.py
    X = logit(c)[:, None]
    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=1000 + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr])
            out[te] += m.predict_proba(X[te])[:, 1]
    return out / reps


# value(p, y, q, idx); sign +1 if higher is better
METRICS = {
    "auroc": (lambda p, y, q: roc_auc_score(y, p), +1),
    "brier": (lambda p, y, q: float(np.mean((p - y) ** 2)), -1),
    "accuracy": (lambda p, y, q: float(np.mean((p > 0.5) == (y == 1))), +1),
    "tv": (lambda p, y, q: float(np.mean(np.abs(p - q))), -1),
}


def score(ds, y, q, ref, preds):
    rng = np.random.default_rng(97)
    B = [b for b in rng.integers(0, len(y), size=(2000, len(y))) if y[b].min() != y[b].max()]
    versions = {"raw": lambda c: np.clip(c, 0, 1), "recal": lambda c: recal(c, y)}
    walk = {v: f(ref) for v, f in versions.items()}
    rows = []
    for lab, c in preds.items():
        for v, f in versions.items():
            p, w = f(c), walk[v]
            for name, (fn, sign) in METRICS.items():
                if name == "auroc" and v == "recal":
                    continue            # rank-based: recalibration changes nothing
                val, wal = fn(p, y, q), fn(w, y, q)
                d = np.array([sign * (fn(p[b], y[b], q[b]) - fn(w[b], y[b], q[b])) for b in B])
                lo, hi = np.percentile(d, [2.5, 97.5])
                # two-sided bootstrap p, at least 1 / number of resamples (as 117, 118, 126)
                pb = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / len(d))
                rows.append(dict(dataset=ds, method=lab, metric=name, version="raw" if name == "auroc" else v,
                                 value=val, walk=wal, gain=sign * (val - wal), lo=lo, hi=hi, p_boot=pb,
                                 separated="above" if lo > 0 else ("below" if hi < 0 else "not separated"),
                                 n_clones=len(y)))
    return rows


rows = []
# LARRY: the task of 99 (clones with >= 3 sisters, dominated by neutrophils or monocytes)
T = pd.read_csv(LAB, sep="\t")
m = (T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])
im = np.where(m.values)[0]
ucl, inv = np.unique(T.loc[m, "clone"].values, return_inverse=True)
g = T.loc[m].groupby("clone")
y = (g["dom"].first().reindex(ucl).values == "Neutrophil").astype(int)
q = g["f_neu"].first().reindex(ucl).values.astype(float)
# a clone dominated by neutrophils or monocytes with fewer than three of them has no neutrophil share
# in the label table; its share is then taken from the dominant fate
q = np.where(np.isnan(q), y.astype(float), q)
print("LARRY clones %d, share missing for %d" % (len(y), int(np.isnan(g["f_neu"].first().reindex(ucl).values).sum())))


def larry(name):
    M = np.load(os.path.join(FALL, "nm_" + name + ".npy"))
    if M.ndim == 2 and M.shape[1] > 1:
        s = M[:, 0] + M[:, 1]
        M = np.where(s > 0, M[:, 0] / np.where(s > 0, s, 1), 0.5)
    s = M.ravel()
    return np.bincount(inv, weights=s[im], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))


P = {lab: larry(k) for k, lab in {**NAMES, **SANITY, **FURTHER}.items()
     if os.path.exists(os.path.join(FALL, "nm_" + k + ".npy"))}
rows += score("LARRY", y, q, larry("cr_conn_n30_p30_d1"), P)
print("LARRY done", flush=True)

for ds, fd, pos in (("CellTag-multi haematopoiesis", CTM, "Mono"),
                    ("CellTag-multi reprogramming", CTR, "reprogramming")):
    L = pd.read_csv(os.path.join(fd, "labels.tsv"), sep="\t")
    task = (L["n_mature"] >= 3).values
    it = np.where(task)[0]
    uc, iv = np.unique(L.loc[task, "clone"].values, return_inverse=True)
    gg = L.loc[task].groupby("clone")
    yy = (gg["dom"].first().reindex(uc).values == pos).astype(int)
    qq = gg["f_" + pos.lower()].first().reindex(uc).values.astype(float)
    assert not np.isnan(qq).any()

    def ct(name):
        M = np.load(os.path.join(fd, name + ".npy"))
        pops = json.load(open(os.path.join(fd, name + "_log.json")))["populations"]
        tot = M.sum(1)
        s = np.where(tot > 0, M[:, pops.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
        return np.bincount(iv, weights=s[it], minlength=len(uc)) / np.bincount(iv, minlength=len(uc))

    sanity = {"cr_conn_all_n15_p50_d0": SANITY["cr_conn_n15_p50_d0"]}
    Q = {lab: ct(k) for k, lab in {**NAMES, **sanity, **FURTHER}.items()
         if os.path.exists(os.path.join(fd, k + ".npy")) and os.path.exists(os.path.join(fd, k + "_log.json"))}
    rows += score(ds, yy, qq, ct("cr_conn_all_n30_p30_d1"), Q)
    print(ds, "done", flush=True)

R = pd.DataFrame(rows)
# Pearson r at the cell level (126), the published unit
Pr = pd.read_csv(PEARSON)
Pr = Pr[Pr.group.isin(["panel", "further"])]
R = pd.concat([R, pd.DataFrame(dict(dataset=Pr.dataset, method=Pr.method, metric="pearson", version="raw",
                                    value=Pr.r, walk=Pr.walk_r, gain=Pr.gain, lo=Pr.lo, hi=Pr.hi,
                                    p_boot=Pr.p_boot, separated=Pr.separated, n_clones=Pr.n_clones))],
              ignore_index=True)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out


# Holm over the 54 panel pairs, separately for each metric and version (as 118 does for AUROC)
R["group"] = np.where(R.method.str.startswith("kernel, other"), "sanity",
                      np.where(R.method.isin(list(FURTHER.values())), "further", "panel"))
R["p_holm"] = np.nan
for (met, ver), idx in R[R.group == "panel"].groupby(["metric", "version"]).groups.items():
    R.loc[idx, "p_holm"] = holm(R.loc[idx, "p_boot"].values)
R.round(6).to_csv(OUT, index=False)

panel = R[R.group == "panel"]
main = panel[(panel.version == "recal") | panel.metric.isin(["auroc", "pearson"])]
print("\nPairs above / not separated / below the walk (main versions; Brier, accuracy, tv recalibrated):")
tab = main.groupby(["metric", "separated"]).size().unstack(fill_value=0)
print(tab.reindex(["auroc", "pearson", "brier", "accuracy", "tv"]).to_string())
print("\nby data set:")
print(main.groupby(["metric", "dataset", "separated"]).size().unstack(fill_value=0).to_string())
print("\nraw versions:")
print(panel[panel.version == "raw"].groupby(["metric", "separated"]).size().unstack(fill_value=0).to_string())
print("\nabove the walk anywhere:")
print(panel[panel.separated == "above"][["dataset", "method", "metric", "version", "gain", "lo", "hi", "p_boot",
                                         "p_holm"]].round(4).to_string(index=False))
print("\nafter Holm over the 54 pairs (main versions): above / below")
for met in ("auroc", "pearson", "brier", "accuracy", "tv"):
    x = main[main.metric == met]
    print("  %-8s above %d, below %d" % (met, ((x.separated == "above") & (x.p_holm < 0.05)).sum(),
                                         ((x.separated == "below") & (x.p_holm < 0.05)).sum()))
s = R[R.method.str.startswith("kernel, other")]
print("\nsecond walk setting (sanity):")
print(s[["dataset", "metric", "version", "gain", "lo", "hi"]].round(4).to_string(index=False))
