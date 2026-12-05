"""Squared error against the clone's fate share, a proper score for the share, beside total variation.

Added 2026-12-03. Total variation |p - q| (MultistageOT) is the absolute error between the predicted
probability p and the clone's observed fate share q. Absolute error is not a proper scoring rule: its
expectation is smallest at the conditional median of q, not at the conditional mean, so where most clones
are pure it can favour predictions pushed towards 0 or 1. The squared error (p - q)^2 is proper for the
share (its expectation is smallest at E[q]). This scores every method--data set pair of 137 on both, each
after two recalibrations of the prediction:

  dominant  logistic regression of the dominant fate on the logit of the prediction (as 109 and 137)
  share     the same regression fitted to the share itself (each clone entered twice, as positive with
            weight q and as negative with weight 1 - q), the recalibration that targets the share

Both are cross-fitted (5 folds x 20 repetitions, folds stratified on the dominant fate, out-of-fold).
Differences are oriented so that positive means better than the walk, with a paired bootstrap over clones
(2,000 resamples, seed 97, the resamples of 137) and Holm over the 78 pairs (54 until 2026-12-05) for each metric and
recalibration. Total variation after the dominant-fate recalibration reproduces 137. For every pair, it
also gives the number of the walk's 18 graph settings it beats (as 139), and splits the difference into
pure clones (q = 0 or 1) and mixed ones.

Usage: 140_share_score.py <larry_featdir_all> <larry_labels.tsv> <ctm_featdir> <ctr_featdir> <out.csv>
"""
import ast
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FALL, LAB, CTM, CTR, OUT = sys.argv[1:6]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "99_calibrated_table.py"),
           encoding="utf-8").read()
NAMES = ast.literal_eval(src[src.index("NAMES = ") + 8: src.index("}", src.index("NAMES = ")) + 1])
SANITY = {"cr_conn_n15_p50_d0": "kernel, other setting (n15 p50 d0)"}
TARGETS = ("dominant", "share")
METRICS = {"tv": lambda p, q: float(np.mean(np.abs(p - q))),
           "sq": lambda p, q: float(np.mean((p - q) ** 2))}     # both: lower is better


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recal(c, y, q, target, reps=20):
    X = logit(c)[:, None]
    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=1000 + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            if target == "dominant":
                m.fit(X[tr], y[tr])
            else:
                n = len(tr)
                m.fit(np.vstack([X[tr], X[tr]]), np.r_[np.ones(n), np.zeros(n)],
                      logisticregression__sample_weight=np.r_[q[tr], 1 - q[tr]])
            out[te] += m.predict_proba(X[te])[:, 1]
    return out / reps


def score(ds, y, q, ref, preds, walks):
    rng = np.random.default_rng(97)
    B = [b for b in rng.integers(0, len(y), size=(2000, len(y))) if y[b].min() != y[b].max()]
    pure = (q == 0) | (q == 1)
    rows = []
    for t in TARGETS:
        w = recal(ref, y, q, t)
        band = {k: np.array([fn(recal(c, y, q, t), q) for c in walks.values()]) for k, fn in METRICS.items()}
        for lab, c in preds.items():
            p = recal(c, y, q, t)
            for k, fn in METRICS.items():
                val, wal = fn(p, q), fn(w, q)
                d = np.array([wal_b - val_b for val_b, wal_b in
                              ((fn(p[b], q[b]), fn(w[b], q[b])) for b in B)])
                lo, hi = np.percentile(d, [2.5, 97.5])
                pb = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / len(d))
                rows.append(dict(dataset=ds, method=lab, metric=k, recal=t, value=val, walk=wal, gain=wal - val,
                                 lo=lo, hi=hi, p_boot=pb,
                                 separated="above" if lo > 0 else ("below" if hi < 0 else "not separated"),
                                 walk_settings_beaten=int((val < band[k]).sum()),
                                 margin_over_best_setting=float(band[k].min() - val),
                                 gain_pure=fn(w[pure], q[pure]) - fn(p[pure], q[pure]),
                                 gain_mixed=fn(w[~pure], q[~pure]) - fn(p[~pure], q[~pure]),
                                 share_pure=float(pure.mean()),
                                 sharpness=float(np.mean(np.abs(p - 0.5))),
                                 walk_sharpness=float(np.mean(np.abs(w - 0.5))),
                                 n_clones=len(y)))
        print(ds, t, "done", flush=True)
    return rows


rows = []
# LARRY: the task of 99 and 137
T = pd.read_csv(LAB, sep="\t")
m = (T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])
im = np.where(m.values)[0]
ucl, inv = np.unique(T.loc[m, "clone"].values, return_inverse=True)
g = T.loc[m].groupby("clone")
y = (g["dom"].first().reindex(ucl).values == "Neutrophil").astype(int)
q = g["f_neu"].first().reindex(ucl).values.astype(float)
q = np.where(np.isnan(q), y.astype(float), q)


def larry(name):
    M = np.load(os.path.join(FALL, "nm_" + name + ".npy"))
    if M.ndim == 2 and M.shape[1] > 1:
        s = M[:, 0] + M[:, 1]
        M = np.where(s > 0, M[:, 0] / np.where(s > 0, s, 1), 0.5)
    s = M.ravel()
    return np.bincount(inv, weights=s[im], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))


P = {lab: larry(k) for k, lab in {**NAMES, **SANITY}.items()
     if os.path.exists(os.path.join(FALL, "nm_" + k + ".npy"))}
W = {os.path.basename(f)[3:-4]: None for f in glob.glob(os.path.join(FALL, "nm_cr_conn_n*_p*_d*.npy"))}
W = {k: larry(k) for k in sorted(W)}
assert len(W) == 18, len(W)
rows += score("LARRY", y, q, larry("cr_conn_n30_p30_d1"), P, W)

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

    def ct(name, fd=fd, pos=pos, it=it, iv=iv, uc=uc):
        M = np.load(os.path.join(fd, name + ".npy"))
        pops = json.load(open(os.path.join(fd, name + "_log.json")))["populations"]
        tot = M.sum(1)
        s = np.where(tot > 0, M[:, pops.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
        return np.bincount(iv, weights=s[it], minlength=len(uc)) / np.bincount(iv, minlength=len(uc))

    sanity = {"cr_conn_all_n15_p50_d0": SANITY["cr_conn_n15_p50_d0"]}
    Q = {lab: ct(k) for k, lab in {**NAMES, **sanity}.items()
         if os.path.exists(os.path.join(fd, k + ".npy")) and os.path.exists(os.path.join(fd, k + "_log.json"))}
    Wc = {os.path.basename(f)[:-4]: ct(os.path.basename(f)[:-4])
          for f in sorted(glob.glob(os.path.join(fd, "cr_conn_all_n*_p*_d*.npy")))}
    assert len(Wc) == 18, (ds, len(Wc))
    rows += score(ds, yy, qq, ct("cr_conn_all_n30_p30_d1"), Q, Wc)

R = pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out


R["p_holm"] = np.nan
panel_mask = ~R.method.str.startswith("kernel, other")
for key, idx in R[panel_mask].groupby(["metric", "recal"]).groups.items():
    R.loc[idx, "p_holm"] = holm(R.loc[idx, "p_boot"].values)
R.round(6).to_csv(OUT, index=False)

pd.set_option("display.width", 250)
panel = R[panel_mask]
print("")
print("Pairs below / not separated / above the walk, by metric and recalibration:")
tab = panel.groupby(["metric", "recal", "separated"]).size().unstack(fill_value=0)
tab["above, Holm"] = panel.assign(h=(panel.separated == "above") & (panel.p_holm < 0.05)).groupby(
    ["metric", "recal"])["h"].sum()
print(tab.to_string())
print("")
print("Every pair above the walk on any of the four:")
cols = ["dataset", "method", "metric", "recal", "gain", "lo", "hi", "p_holm", "walk_settings_beaten",
        "margin_over_best_setting", "gain_pure", "gain_mixed", "sharpness", "walk_sharpness"]
ab = panel[panel.separated == "above"][["dataset", "method"]].drop_duplicates()
print(panel.merge(ab)[cols].sort_values(["dataset", "method", "metric", "recal"]).round(4).to_string(index=False))
print("")
print("share of pure clones:", R.groupby("dataset").share_pure.first().round(3).to_dict())
s = R[~panel_mask]
print("second walk setting (sanity):")
print(s[["dataset", "metric", "recal", "gain", "lo", "hi", "separated"]].round(4).to_string(index=False))
