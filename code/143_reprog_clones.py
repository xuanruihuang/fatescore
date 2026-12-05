"""Which clones carry the binomial-likelihood gains on CellTag-multi reprogramming (142)?

Added 2026-12-03 (user: which large clones drive the reprogramming estimates). In 142 most methods have
point estimates above the walk on reprogramming (up to +0.15 nats per sister), none separated, and the
largest tenth of the clones hold 57% of the sisters. This takes the out-of-fold probabilities of 142
(same regressions, folds and seeds, so the same numbers) and

  1. splits each method's gain over the walk into per-clone contributions,
     (k log p_m + (n - k) log(1 - p_m)) - (k log p_w + (n - k) log(1 - p_w)), divided by all sisters;
  2. lists the largest clones: sisters, positive-fate count and share, the walk's and the methods'
     probabilities;
  3. recomputes the gain without the 1, 3 and 10 largest clones, with the probabilities unchanged and
     with the regressions refitted on the remaining clones.

Writes the per-clone table (one row per clone and method) to <out.csv>.

Usage: 143_reprog_clones.py <ctr_featdir> <out.csv>
"""
import ast
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CTR, OUT = sys.argv[1:3]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "99_calibrated_table.py"),
           encoding="utf-8").read()
NAMES = ast.literal_eval(src[src.index("NAMES = ") + 8: src.index("}", src.index("NAMES = ")) + 1])
LEARNED = ["PRESCIENT", "OT-CFM", "SB-CFM", "scNODE", "scIMF", "PI-SDE", "MIOFlow", "USB", "PACE",
           "scDiffEq"]   # scDiffEq added 2026-12-05


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def oof(X, y, k, n, reps=20):      # as 142
    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=1000 + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            m.fit(np.vstack([X[tr], X[tr]]), np.r_[np.ones(len(tr)), np.zeros(len(tr))],
                  logisticregression__sample_weight=np.r_[k[tr], n[tr] - k[tr]])
            out[te] += m.predict_proba(X[te])[:, 1]
    return out / reps


def contrib(p, k, n):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return k * np.log(p) + (n - k) * np.log(1 - p)


pos = "reprogramming"
L = pd.read_csv(os.path.join(CTR, "labels.tsv"), sep="\t")
task = (L["n_mature"] >= 3).values
it = np.where(task)[0]
uc, iv = np.unique(L.loc[task, "clone"].values, return_inverse=True)
gg = L.loc[task].groupby("clone")
y = (gg["dom"].first().reindex(uc).values == pos).astype(int)
dom = gg["dom"].first().reindex(uc).values
n = gg["n_mature"].first().reindex(uc).values.astype(float)
k = np.round(gg["f_" + pos].first().reindex(uc).values.astype(float) * n)
cells = np.bincount(iv, minlength=len(uc))


def ct(name):
    M = np.load(os.path.join(CTR, name + ".npy"))
    pops = json.load(open(os.path.join(CTR, name + "_log.json")))["populations"]
    tot = M.sum(1)
    s = np.where(tot > 0, M[:, pops.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
    return np.bincount(iv, weights=s[it], minlength=len(uc)) / np.bincount(iv, minlength=len(uc))


ref = ct("cr_conn_all_n30_p30_d1")
preds = {lab: ct(key) for key, lab in NAMES.items()
         if os.path.exists(os.path.join(CTR, key + ".npy")) and os.path.exists(os.path.join(CTR, key + "_log.json"))}
pw = oof(logit(ref)[:, None], y, k, n)
cw = contrib(pw, k, n)
order = np.argsort(-n)
N = n.sum()
print("%d clones, %d sisters; dominant fates %s" % (len(n), N, pd.Series(dom).value_counts().to_dict()))
print("positive fate share among all sisters %.3f; walk LL %.4f" % (k.sum() / N, cw.sum() / N))

rows, P, summ = [], {}, []
for lab, c in preds.items():
    pm = oof(logit(c)[:, None], y, k, n)
    P[lab] = pm
    d = contrib(pm, k, n) - cw
    for i in range(len(n)):
        rows.append(dict(method=lab, clone=uc[i], sisters=int(n[i]), positive=int(k[i]), share=k[i] / n[i],
                         dominant=dom[i], early_cells=int(cells[i]), p_walk=pw[i], p_method=pm[i],
                         contribution=d[i] / N, ll_walk=cw[i], raw_method=c[i], raw_walk=ref[i]))
    rec = dict(method=lab, gain=d.sum() / N)
    for t in (1, 3, 10):
        keep = np.ones(len(n), bool)
        keep[order[:t]] = False
        rec["fixed_wo_top%d" % t] = d[keep].sum() / n[keep].sum()
        yk, kk, nk = y[keep], k[keep], n[keep]
        pw2 = oof(logit(ref[keep])[:, None], yk, kk, nk)
        pm2 = oof(logit(c[keep])[:, None], yk, kk, nk)
        rec["refit_wo_top%d" % t] = (contrib(pm2, kk, nk) - contrib(pw2, kk, nk)).sum() / nk.sum()
    rec["share_of_gain_top10"] = d[order[:10]].sum() / d.sum() if d.sum() != 0 else np.nan
    summ.append(rec)
    print(lab, "done", flush=True)

pd.DataFrame(rows).round(6).to_csv(OUT, index=False)
S = pd.DataFrame(summ)
pd.set_option("display.width", 250)
print("")
print("Gain over the walk (nats per sister): all clones; without the 1, 3, 10 largest (probabilities fixed / refitted)")
print(S.round(4).to_string(index=False))
print("")
print("The 12 largest clones (walk and learned-model probabilities out of fold):")
top = order[:12]
T = pd.DataFrame(dict(clone=uc[top], sisters=n[top].astype(int), positive=k[top].astype(int),
                      share=(k[top] / n[top]).round(3), dominant=dom[top], early_cells=cells[top],
                      p_walk=pw[top].round(3),
                      p_learned_median=np.median([P[m][top] for m in LEARNED if m in P], axis=0).round(3),
                      contrib_learned_median=np.median([(contrib(P[m], k, n) - cw)[top] / N for m in LEARNED if m in P],
                                                       axis=0).round(4)))
print(T.to_string(index=False))
print("")
print("cumulative share of sisters in the largest clones:",
      {t: round(n[order[:t]].sum() / N, 3) for t in (1, 3, 5, 10, 30)})
