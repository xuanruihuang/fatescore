"""Binomial log-likelihood of the sisters' fate counts: the method against the walk, and on top of it.

Added 2026-12-03 (user: add the binomial likelihood to the increment analysis). AUROC uses only the
clone's dominant fate, and the squared error against the share (140) treats a clone of three sisters
like one of thirty. The binomial log-likelihood of the sisters' counts, k of n sisters in the positive
fate, is a proper score that uses the share and weighs each clone by its number of sisters:

  LL(p) = sum over clones of [k log p + (n - k) log(1 - p)], divided by the total number of sisters

(LARRY: k neutrophils among the n neutrophil and monocyte sisters; CellTag-multi: k sisters in the
positive fate among the n mature ones; clones and predictions as 99, 104 and 137). Probabilities come
from logistic regressions fitted to the counts (each clone entered as k positive and n - k negative
sisters), on standardised logits, L2 penalty C = 1, cross-fitted over clones (5 folds stratified on
the dominant fate, 20 repetitions, out-of-fold):

  walk     the walk's logit alone
  method   the method's logit alone          gain       = LL(method) - LL(walk)
  both     the walk's and the method's       increment  = LL(both) - LL(walk)    (as 104, with LL)

Paired bootstrap over clones (2,000 resamples, seed 97, the resamples of 137) and Holm over the 48
pairs for each of gain and increment. Positive means better than the walk alone. Sanity rows: the walk
at another graph setting in place of a method.

Usage: 142_binomial.py <larry_featdir_all> <larry_labels.tsv> <ctm_featdir> <ctr_featdir> <out.csv> [<resamples>]
  resamples: 2,000 by default, as everywhere in the paper; 20,000 was run as well, because one Holm-adjusted
  p-value lay at the resolution that 2,000 resamples give (minimum 1/2000 before adjustment)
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

FALL, LAB, CTM, CTR, OUT = sys.argv[1:6]
NB = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "99_calibrated_table.py"),
           encoding="utf-8").read()
NAMES = ast.literal_eval(src[src.index("NAMES = ") + 8: src.index("}", src.index("NAMES = ")) + 1])
SANITY = {"cr_conn_n15_p50_d0": "kernel, other setting (n15 p50 d0)"}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def oof(X, y, k, n, reps=20):
    out = np.zeros(len(y))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=1000 + r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            m.fit(np.vstack([X[tr], X[tr]]), np.r_[np.ones(len(tr)), np.zeros(len(tr))],
                  logisticregression__sample_weight=np.r_[k[tr], n[tr] - k[tr]])
            out[te] += m.predict_proba(X[te])[:, 1]
    return out / reps


def ll(p, k, n):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float((k * np.log(p) + (n - k) * np.log(1 - p)).sum() / n.sum())


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1.0)
    return out


def boot(fa, fb, B):
    d = np.array([fb(b) - fa(b) for b in B])
    lo, hi = np.percentile(d, [2.5, 97.5])
    pb = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / len(d))
    return lo, hi, pb


def score(ds, y, k, n, ref, preds):
    k, n = k.astype(float), n.astype(float)
    assert (k >= 0).all() and (k <= n).all() and (n > 0).all()
    rng = np.random.default_rng(97)
    B = [b for b in rng.integers(0, len(y), size=(NB, len(y))) if y[b].min() != y[b].max()]
    lr = logit(ref)[:, None]
    pw = oof(lr, y, k, n)
    big = np.sort(n)[::-1]
    print("%s: %d clones, %d sisters; sisters per clone median %d, max %d; largest 10%% of clones hold %.0f%% of sisters"
          % (ds, len(n), n.sum(), np.median(n), n.max(), 100 * big[: max(1, len(n) // 10)].sum() / n.sum()), flush=True)
    rows = []
    for lab, c in preds.items():
        lc = logit(c)[:, None]
        pm = oof(lc, y, k, n)
        pbth = oof(np.hstack([lr, lc]), y, k, n)
        w, m_, b_ = ll(pw, k, n), ll(pm, k, n), ll(pbth, k, n)
        g = boot(lambda i: ll(pw[i], k[i], n[i]), lambda i: ll(pm[i], k[i], n[i]), B)
        h = boot(lambda i: ll(pw[i], k[i], n[i]), lambda i: ll(pbth[i], k[i], n[i]), B)
        rows.append(dict(dataset=ds, method=lab, ll_walk=w, ll_method=m_, ll_both=b_,
                         gain=m_ - w, gain_lo=g[0], gain_hi=g[1], gain_p=g[2],
                         increment=b_ - w, inc_lo=h[0], inc_hi=h[1], inc_p=h[2],
                         n_clones=len(y), n_sisters=int(n.sum())))
    print(ds, "done", flush=True)
    return rows


rows = []
T = pd.read_csv(LAB, sep="\t")
m = (T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])
im = np.where(m.values)[0]
ucl, inv = np.unique(T.loc[m, "clone"].values, return_inverse=True)
g = T.loc[m].groupby("clone")
y = (g["dom"].first().reindex(ucl).values == "Neutrophil").astype(int)
kk = g["n_neu"].first().reindex(ucl).values
nn = kk + g["n_mono"].first().reindex(ucl).values


def larry(name):
    M = np.load(os.path.join(FALL, "nm_" + name + ".npy"))
    if M.ndim == 2 and M.shape[1] > 1:
        s = M[:, 0] + M[:, 1]
        M = np.where(s > 0, M[:, 0] / np.where(s > 0, s, 1), 0.5)
    s = M.ravel()
    return np.bincount(inv, weights=s[im], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))


P = {lab: larry(key) for key, lab in {**NAMES, **SANITY}.items()
     if os.path.exists(os.path.join(FALL, "nm_" + key + ".npy"))}
rows += score("LARRY", y, kk, nn, larry("cr_conn_n30_p30_d1"), P)

for ds, fd, pos in (("CellTag-multi haematopoiesis", CTM, "Mono"),
                    ("CellTag-multi reprogramming", CTR, "reprogramming")):
    L = pd.read_csv(os.path.join(fd, "labels.tsv"), sep="\t")
    task = (L["n_mature"] >= 3).values
    it = np.where(task)[0]
    uc, iv = np.unique(L.loc[task, "clone"].values, return_inverse=True)
    gg = L.loc[task].groupby("clone")
    yy = (gg["dom"].first().reindex(uc).values == pos).astype(int)
    n2 = gg["n_mature"].first().reindex(uc).values.astype(float)
    f2 = gg["f_" + pos.lower()].first().reindex(uc).values.astype(float)
    k2 = np.round(f2 * n2)
    assert np.abs(k2 - f2 * n2).max() < 1e-6

    def ct(name, fd=fd, pos=pos, it=it, iv=iv, uc=uc):
        M = np.load(os.path.join(fd, name + ".npy"))
        pops = json.load(open(os.path.join(fd, name + "_log.json")))["populations"]
        tot = M.sum(1)
        s = np.where(tot > 0, M[:, pops.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
        return np.bincount(iv, weights=s[it], minlength=len(uc)) / np.bincount(iv, minlength=len(uc))

    sanity = {"cr_conn_all_n15_p50_d0": SANITY["cr_conn_n15_p50_d0"]}
    Q = {lab: ct(key) for key, lab in {**NAMES, **sanity}.items()
         if os.path.exists(os.path.join(fd, key + ".npy")) and os.path.exists(os.path.join(fd, key + "_log.json"))}
    rows += score(ds, yy, k2, n2, ct("cr_conn_all_n30_p30_d1"), Q)

R = pd.DataFrame(rows)
panel = ~R.method.str.startswith("kernel, other")
for col, (lo, hi, p) in {"gain": ("gain_lo", "gain_hi", "gain_p"), "inc": ("inc_lo", "inc_hi", "inc_p")}.items():
    R[col + "_sep"] = np.where(R[lo] > 0, "above", np.where(R[hi] < 0, "below", "not separated"))
    R[col + "_holm"] = np.nan
    R.loc[panel, col + "_holm"] = holm(R.loc[panel, p].values)
R.round(6).to_csv(OUT, index=False)

pd.set_option("display.width", 250)
print("")
print(R[["dataset", "method", "ll_walk", "gain", "gain_lo", "gain_hi", "gain_holm", "increment", "inc_lo",
         "inc_hi", "inc_holm"]].round(4).to_string(index=False))
Pn = R[panel]
for col in ("gain", "inc"):
    c = Pn[col + "_sep"].value_counts().to_dict()
    print("%s over 48 pairs: %s; after Holm above %d, below %d" % (
        col, c, ((Pn[col + "_sep"] == "above") & (Pn[col + "_holm"] < 0.05)).sum(),
        ((Pn[col + "_sep"] == "below") & (Pn[col + "_holm"] < 0.05)).sum()))
