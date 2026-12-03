"""PBA's one free scale on LARRY (added 2026-12-03): the source rate R outside the terminal populations
(0.05 in 145, from the repository's example) changes how strongly the potential drives cells (the
README: scaling R by f is the same as scaling the diffusion by 1/f). As R goes to 0 the potential
vanishes and PBA becomes a plain random walk on its own 10-neighbour graph with weak absorption at the
terminal cells, so the sweep separates the population-balance drift from the graph. Scores as 126
(cell-level Pearson r, Pearson task) and 137 (clone-level AUROC), paired bootstrap over clones against
the walk (2,000 resamples, seed 97).

Usage: 145b_pba_scale.py <featdir_all> <d2_labels.tsv> <out.csv> <tag> [<tag> ...]   (tag "" = 0.05)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FD, LAB, OUT = sys.argv[1:4]
TAGS = sys.argv[4:]
T = pd.read_csv(LAB, sep="\t")


def share(name):
    M = np.load(os.path.join(FD, "nm_" + name + ".npy"))
    if M.ndim == 2 and M.shape[1] > 1:
        s = M[:, 0] + M[:, 1]
        return np.where(s > 0, M[:, 0] / np.where(s > 0, s, 1), 0.5)
    return M.ravel()


# Pearson task (126) and AUROC task (137)
tp = ((T["n_neu_mono"] >= 3) & T["f_neu"].notna()).values
yp = T.loc[tp, "f_neu"].values.astype(float)
ucp, ivp = np.unique(T.loc[tp, "clone"].values, return_inverse=True)
ta = ((T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])).values
uca, iva = np.unique(T.loc[ta, "clone"].values, return_inverse=True)
ya = (T.loc[ta].groupby("clone")["dom"].first().reindex(uca).values == "Neutrophil").astype(int)
rng = np.random.default_rng(97)
Bp = rng.integers(0, len(ucp), size=(2000, len(ucp)))
Wp = np.stack([np.bincount(b, minlength=len(ucp))[ivp] for b in Bp]).astype(float)
Ba = [b for b in np.random.default_rng(97).integers(0, len(uca), size=(2000, len(uca))) if ya[b].min() != ya[b].max()]


def wr(W, x, y):
    s = W.sum(1)
    mx, my = W @ x / s, W @ y / s
    return (W @ (x * y) / s - mx * my) / np.sqrt((W @ (x * x) / s - mx ** 2) * (W @ (y * y) / s - my ** 2))


def clone_mean(x):
    return np.bincount(iva, weights=x[ta], minlength=len(uca)) / np.bincount(iva, minlength=len(uca))


w = share("cr_conn_n30_p30_d1")
wp, wa = w[tp], clone_mean(w)
rows = []
for tag in TAGS:
    name = "snap_pba" + tag
    x = share(name)
    xp, xa = x[tp], clone_mean(x)
    dr = wr(Wp, xp, yp) - wr(Wp, wp, yp)
    da = np.array([roc_auc_score(ya[b], xa[b]) - roc_auc_score(ya[b], wa[b]) for b in Ba])
    lg = json.load(open(os.path.join(FD, name + "_log.json")))
    rows.append(dict(tag=tag or "_s0.05", source=lg.get("source"), V_range=lg.get("V_range"),
                     r=wr(np.ones((1, len(yp))), xp, yp)[0],
                     r_gain=wr(np.ones((1, len(yp))), xp, yp)[0] - wr(np.ones((1, len(yp))), wp, yp)[0], r_lo=np.percentile(dr, 2.5),
                     r_hi=np.percentile(dr, 97.5), auroc=roc_auc_score(ya, xa),
                     auroc_gain=roc_auc_score(ya, xa) - roc_auc_score(ya, wa), auroc_lo=np.percentile(da, 2.5),
                     auroc_hi=np.percentile(da, 97.5)))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print("walk: r %.3f, AUROC %.3f" % (wr(np.ones((1, len(yp))), wp, yp)[0], roc_auc_score(ya, wa)))
print(R.round(3).to_string(index=False))
