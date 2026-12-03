"""The walk's own spread over its 18 graph settings on the five metrics, and the pairs above it.

Added 2026-12-02 with 137_metrics.py. On the calibration-sensitive metrics a second walk setting already
separates from the reference walk (total variation on LARRY and reprogramming), so a gain must be read
against the walk's band, as Fig. 2a does for Pearson r. For every data set this computes each metric (AUROC as
given; Brier score, accuracy and total variation recalibrated as in 137) for the walk at all 18 graph
settings, and for every method--data set pair that 137 finds above the reference walk, the number of the
18 settings its point estimate exceeds and its margin over the best setting.

Usage: 139_metrics_band.py <larry_featdir_all> <larry_labels.tsv> <ctm_featdir> <ctr_featdir> <metrics137.csv> <out.csv>
"""
import ast
import glob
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

FALL, LAB, CTM, CTR, M137, OUT = sys.argv[1:7]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "99_calibrated_table.py"),
           encoding="utf-8").read()
NAMES = ast.literal_eval(src[src.index("NAMES = ") + 8: src.index("}", src.index("NAMES = ")) + 1])
LABEL2KEY = {v: k for k, v in NAMES.items()}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recal(c, y, reps=20):       # as 109 and 137
    X = logit(c)[:, None]
    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=1000 + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr])
            out[te] += m.predict_proba(X[te])[:, 1]
    return out / reps


def metrics(c, y, q):
    p = recal(c, y)
    return dict(auroc=roc_auc_score(y, c), brier=-float(np.mean((p - y) ** 2)),
                accuracy=float(np.mean((p > 0.5) == (y == 1))), tv=-float(np.mean(np.abs(p - q))))


above = pd.read_csv(M137)
if "group" in above:                      # the 48 pairs only (137 also scores the further methods)
    above = above[above.group == "panel"]
above = above[(above.separated == "above") & ((above.version == "recal") | above.metric.isin(["auroc", "pearson"]))
              & ~above.method.str.startswith("kernel, other")]
rows = []

# LARRY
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


sets = {"LARRY": (y, q, larry, sorted(os.path.basename(f)[3:-4] for f in
                                      glob.glob(os.path.join(FALL, "nm_cr_conn_n*_p*_d*.npy"))))}

for ds, fd, pos in (("CellTag-multi haematopoiesis", CTM, "Mono"),
                    ("CellTag-multi reprogramming", CTR, "reprogramming")):
    L = pd.read_csv(os.path.join(fd, "labels.tsv"), sep="\t")
    task = (L["n_mature"] >= 3).values
    it = np.where(task)[0]
    uc, iv = np.unique(L.loc[task, "clone"].values, return_inverse=True)
    gg = L.loc[task].groupby("clone")
    yy = (gg["dom"].first().reindex(uc).values == pos).astype(int)
    qq = gg["f_" + pos.lower()].first().reindex(uc).values.astype(float)

    def ct(name, fd=fd, pos=pos, it=it, iv=iv, uc=uc):
        M = np.load(os.path.join(fd, name + ".npy"))
        pops = json.load(open(os.path.join(fd, name + "_log.json")))["populations"]
        tot = M.sum(1)
        s = np.where(tot > 0, M[:, pops.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
        return np.bincount(iv, weights=s[it], minlength=len(uc)) / np.bincount(iv, minlength=len(uc))

    sets[ds] = (yy, qq, ct, sorted(os.path.basename(f)[:-4] for f in
                                   glob.glob(os.path.join(fd, "cr_conn_all_n*_p*_d*.npy"))))

for ds, (yv, qv, get, walks) in sets.items():
    assert len(walks) == 18, (ds, len(walks))
    band = pd.DataFrame([dict(setting=w, **metrics(get(w), yv, qv)) for w in walks])
    for met in ("auroc", "brier", "accuracy", "tv"):
        sgn = 1 if met in ("auroc", "accuracy") else -1
        rows.append(dict(dataset=ds, kind="walk band", method="walk, 18 settings", metric=met,
                         lo=sgn * band[met].min() if sgn > 0 else -band[met].max(),
                         hi=sgn * band[met].max() if sgn > 0 else -band[met].min()))
    for _, a in above[above.dataset == ds].iterrows():
        if a.metric == "pearson":
            continue
        val = metrics(get(LABEL2KEY[a.method]), yv, qv)[a.metric]
        n_ex = int((val > band[a.metric]).sum())
        margin = val - band[a.metric].max()
        sgn = 1 if a.metric in ("auroc", "accuracy") else -1
        rows.append(dict(dataset=ds, kind="pair above the reference", method=a.method, metric=a.metric,
                         value=sgn * val, gain=a.gain, gain_lo=a.lo, gain_hi=a.hi,
                         settings_exceeded=n_ex, margin_over_best_setting=margin))
    print(ds, "done", flush=True)

R = pd.DataFrame(rows)
R.round(5).to_csv(OUT, index=False)
pd.set_option("display.width", 220)
print(R.round(4).to_string(index=False))
