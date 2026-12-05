"""Pearson r instead of AUROC: each method's cell-level Pearson r with its clone's observed fate
share, as a gain over the walk.

Added 2026-12-01 after a reader asked whether Pearson and AUROC agree on all three data sets; not
pre-registered. Predictors and the walk are the stored arrays the paper scores (99_calibrated_table.py,
123_score_families.py). Task cells and target:
  LARRY          day-2 cells whose clone has at least three neutrophil or monocyte sisters; target
                 the clone's neutrophil share among them (the published continuous task, 64_cell_r.py);
                 prediction p_neu / (p_neu + p_mono)
  CellTag-multi  early cells whose clone has at least three mature sisters; target the clone's share
                 of the positive population among them, prediction as 97_fate_score.py (whose r_cell
                 this reproduces)
Pearson r over task cells (the unit of the published LARRY benchmark). Paired bootstrap over clones
(2,000 resamples, seed 97): each resample draws clones with replacement and weights every task cell
by its clone's count; the gain is r(method) - r(walk) in each resample. Minimum detectable difference
0.714 x interval width; two-sided bootstrap p-value (at least 1/2,000, as 117 and 118) for Holm over
the panel's 54 pairs. Walk band: r
at its 18 graph settings. Also printed: the cell-level Spearman correlation (point estimate) and the
quartiles of the walk's predictions, which explain where Pearson and AUROC part.

Usage: 126_pearson.py <root> <out.csv>   (reads <root>/out/feat_all, feat_ctm, feat_ctr, d2_labels.tsv)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
PANEL = {"snap_statot": "StationaryOT", "snap_wot": "Waddington-OT", "snap_cospar_state": "CoSpar",
         "snap_moscot": "moscot", "snap_pisde": "PI-SDE", "snap_prescient": "PRESCIENT",
         "snap_otcfm_g50k": "OT-CFM", "snap_sbcfm_g50k": "SB-CFM", "snap_scnode": "scNODE",
         "snap_mioflow": "MIOFlow", "snap_pace_fit": "PACE", "snap_scimf": "scIMF", "snap_usb": "USB",
         "snap_rtk_ub": "real-time kernel", "cr_velo": "velocity kernel",
         "cr_vkck": "velocity + connectivity", "cr_pseudo": "pseudotime kernel",
         "cr_lad_velocity_ss": "velocity, steady state",
         "cr_velo_sto": "velocity, stochastic",
         "cr_velo_velovi": "veloVI",
         "cr_velo_pyro": "Pyro-Velocity",
         "cr_velo_unitvelo": "UniTVelo",
         "cr_velo_velovae": "VeloVAE",
         "cr_velo_celldancer": "cellDancer",
         "cr_velo_dynamo": "dynamo",
         "snap_scdiffeq": "scDiffEq"}  # last eight added 2026-12-05 (149-157)
FURTHER = {"cr_cytotrace": "CytoTRACE kernel", "snap_palantir": "Palantir", "snap_via": "VIA",
           "snap_stavia": "StaVia", "snap_pba": "PBA", "snap_fateid": "FateID",
           "ref_heldout": "held-out clonal estimate"}   # last three: 145, 146 (added 2026-12-03)
DS = [("LARRY", "feat_all", "Neutrophil", "cr_conn_n30_p30_d1", "cr_conn_n*_p*_d*"),
      ("CellTag-multi haematopoiesis", "feat_ctm", "Mono", "cr_conn_all_n30_p30_d1", "cr_conn_all_n*_p*_d*"),
      ("CellTag-multi reprogramming", "feat_ctr", "reprogramming", "cr_conn_all_n30_p30_d1",
       "cr_conn_all_n*_p*_d*")]


def states(fd, name):
    lp = os.path.join(fd, name + "_log.json")
    if os.path.exists(lp):
        p = json.load(open(lp)).get("populations")
        if p:
            return p
    L = json.load(open(os.path.join(fd, "cellrank_log.json")))
    if name + "_states" in L:
        return L[name + "_states"]
    return list(L["terminal_states"].keys())


def wr(W, x, y):
    """Pearson r of x and y under each row of cell weights W."""
    s = W.sum(1)
    mx, my = W @ x / s, W @ y / s
    cxy = W @ (x * y) / s - mx * my
    vx, vy = W @ (x * x) / s - mx ** 2, W @ (y * y) / s - my ** 2
    return cxy / np.sqrt(vx * vy)


rows = []
for ds, sub, pos, ref, pat in DS:
    fd = os.path.join(ROOT, "out", sub)
    if ds == "LARRY":
        T = pd.read_csv(os.path.join(ROOT, "out", "d2_labels.tsv"), sep="\t")
        task = ((T["n_neu_mono"] >= 3) & T["f_neu"].notna()).values
        y = T.loc[task, "f_neu"].values.astype(float)

        def share(name):
            nm = os.path.join(fd, "nm_" + name + ".npy")
            if os.path.exists(nm):
                M = np.load(nm)
                if M.ndim == 1 or M.shape[1] == 1:
                    return M.ravel()
            P, st = np.load(os.path.join(fd, name + ".npy")), states(fd, name)
            pp, pn = P[:, st.index("Neutrophil")], P[:, st.index("Monocyte")]
            s = pp + pn
            return np.where(s > 0, pp / np.where(s > 0, s, 1.0), 0.5)
    else:
        T = pd.read_csv(os.path.join(fd, "labels.tsv"), sep="\t")
        task = (T["n_mature"] >= 3).values
        y = T.loc[task, "f_" + pos.lower()].values.astype(float)

        def share(name):
            P, st = np.load(os.path.join(fd, name + ".npy")), states(fd, name)
            tot = P.sum(1)
            return np.where(tot > 0, P[:, st.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
    assert list(T["cell"]) == json.load(open(os.path.join(fd, "d2_names.json")))
    it = np.where(task)[0]
    ucl, inv = np.unique(T.loc[task, "clone"].values, return_inverse=True)
    rng = np.random.default_rng(97)
    B = rng.integers(0, len(ucl), size=(2000, len(ucl)))
    W = np.stack([np.bincount(b, minlength=len(ucl))[inv] for b in B]).astype(float)
    one = np.ones((1, len(it)))
    x0 = share(ref)[it]
    r0, b0 = wr(one, x0, y)[0], wr(W, x0, y)
    rho0 = spearmanr(x0, y)[0]
    print(ds, "walk predictions: quantiles 5/25/50/75/95 %s" % np.round(np.percentile(x0, [5, 25, 50, 75, 95]), 3))
    if ds == "LARRY":   # LARRY's walk band: the stored shares, as 99_calibrated_table.py
        band = [wr(one, np.load(f).ravel()[it], y)[0]
                for f in sorted(glob.glob(os.path.join(fd, "nm_" + pat + ".npy")))]
    else:
        band = [wr(one, share(os.path.basename(f)[:-4])[it], y)[0]
                for f in sorted(glob.glob(os.path.join(fd, pat + ".npy")))]
    for group, names in (("panel", PANEL), ("further", FURTHER)):
        for k, lab in names.items():
            if not (os.path.exists(os.path.join(fd, k + ".npy"))
                    or os.path.exists(os.path.join(fd, "nm_" + k + ".npy"))):
                continue
            x = share(k)[it]
            r, d = wr(one, x, y)[0], wr(W, x, y) - b0
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / len(d))   # as 117, 118
            rows.append(dict(dataset=ds, group=group, method=lab, key=k, r=r, walk_r=r0,
                             rho=spearmanr(x, y)[0], walk_rho=rho0,
                             walk_min=min(band), walk_max=max(band), n_band=len(band), gain=r - r0,
                             lo=lo, hi=hi, mdd=0.714 * (hi - lo), p_boot=p, n_cells=len(it),
                             n_clones=len(ucl)))
R = pd.DataFrame(rows)
R["separated"] = np.where(R.lo > 0, "above", np.where(R.hi < 0, "below", "not separated"))
# Holm over the panel's pairs
P = R[R.group == "panel"].sort_values("p_boot")
m = len(P)
adj = np.maximum.accumulate([min(1.0, (m - i) * p) for i, p in enumerate(P.p_boot)])
R.loc[P.index, "p_holm"] = adj
R.round(6).to_csv(OUT, index=False)
pd.set_option("display.width", 220)
print(R.drop(columns=["key"]).round(3).to_string(index=False))
for ds in R.dataset.unique():
    S = R[(R.dataset == ds) & (R.group == "panel")]
    print(ds, "panel:", S.separated.value_counts().to_dict(), "holm<0.05 above:",
          int(((S.p_holm < 0.05) & (S.gain > 0)).sum()), "below:", int(((S.p_holm < 0.05) & (S.gain < 0)).sum()))
