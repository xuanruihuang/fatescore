"""Score the further methods and controls (paper Appendix D) exactly as the paper's
table: clone-level AUROC of the positive-fate share, gain over the walk (connectivity kernel, n30 p30,
density normalised; the stored array the paper uses) with a paired bootstrap over clones (2,000
resamples, seed 97, as 97_fate_score.py and 99_calibrated_table.py), minimum detectable difference,
a two-sided bootstrap p-value, and the gain over the walk recomputed on the identical graph
(cr_walk_exact, 120_cytotrace_kernel.py). Also the pre-registered paired contrasts (method vs its
control). Existing methods are rescored as a check against out/calibrated_table.csv.

Usage: 123_score_families.py <root> <out_dir>   (reads <root>/out/feat_all, feat_ctm, feat_ctr, d2_labels.tsv)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
NEW = {"cr_cytotrace": "CytoTRACE kernel", "cr_cytotrace_hard": "CytoTRACE kernel (hard scheme)",
       "cr_ct_shuffled": "shuffled CytoTRACE ordering", "cr_ct_gec": "genes-per-cell ordering",
       "cr_ct_day": "sampling-day ordering", "cr_walk_exact": "walk, same graph (exact neighbours)",
       "snap_palantir": "Palantir", "snap_via": "VIA", "snap_stavia": "StaVia",
       "snap_otcfm_g50k_shufday": "OT-CFM, shuffled days", "snap_sbcfm_g50k_shufday": "SB-CFM, shuffled days",
       "snap_nomotion": "no motion (read-out of the start cell)"}
NEW.update({"cr_ct_shuffled_s%d" % s: "shuffled CytoTRACE ordering, seed %d" % s for s in range(5)})
OLD = {"snap_otcfm_g50k": "OT-CFM", "snap_sbcfm_g50k": "SB-CFM", "cr_pseudo": "CellRank pseudotime kernel",
       "snap_statot": "StationaryOT", "snap_wot": "Waddington-OT"}
PAIRS = [("cr_cytotrace", "cr_ct_shuffled"), ("cr_cytotrace", "cr_ct_gec"), ("cr_cytotrace", "cr_ct_day"),
         ("cr_cytotrace", "cr_pseudo"), ("snap_otcfm_g50k", "snap_otcfm_g50k_shufday"),
         ("snap_sbcfm_g50k", "snap_sbcfm_g50k_shufday"), ("snap_otcfm_g50k_shufday", "snap_nomotion"),
         ("snap_sbcfm_g50k_shufday", "snap_nomotion"), ("snap_otcfm_g50k", "snap_nomotion"),
         ("snap_stavia", "snap_via")]
DS = [("LARRY", os.path.join(ROOT, "out", "feat_all"), "Neutrophil", "cr_conn_n30_p30_d1"),
      ("CellTag-multi haematopoiesis", os.path.join(ROOT, "out", "feat_ctm"), "Mono", "cr_conn_all_n30_p30_d1"),
      ("CellTag-multi reprogramming", os.path.join(ROOT, "out", "feat_ctr"), "reprogramming", "cr_conn_all_n30_p30_d1")]


def states(fd, name):
    lp = os.path.join(fd, name + "_log.json")
    if os.path.exists(lp):
        p = json.load(open(lp)).get("populations")
        if p:
            return p
    return list(json.load(open(os.path.join(fd, "cellrank_log.json")))["terminal_states"].keys())


rows, prs = [], []
for ds, fd, pos, ref in DS:
    if ds == "LARRY":
        T = pd.read_csv(os.path.join(ROOT, "out", "d2_labels.tsv"), sep="\t")
        task = ((T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])).values

        def share(name):
            P, st = np.load(os.path.join(fd, name + ".npy")), states(fd, name)
            pp, pn = P[:, st.index("Neutrophil")], P[:, st.index("Monocyte")]
            s = pp + pn
            return np.where(s > 0, pp / np.where(s > 0, s, 1.0), 0.5)
    else:
        T = pd.read_csv(os.path.join(fd, "labels.tsv"), sep="\t")
        task = (T["n_mature"] >= 3).values

        def share(name):
            P, st = np.load(os.path.join(fd, name + ".npy")), states(fd, name)
            tot = P.sum(1)
            return np.where(tot > 0, P[:, st.index(pos)] / np.where(tot > 0, tot, 1), 0.5)
    assert list(T["cell"]) == json.load(open(os.path.join(fd, "d2_names.json")))
    it = np.where(task)[0]
    ucl, inv = np.unique(T.loc[task, "clone"].values, return_inverse=True)
    ydom = (T.loc[task].groupby("clone")["dom"].first().reindex(ucl).values == pos).astype(int)

    def cm(s):
        return np.bincount(inv, weights=s[it], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))

    rng = np.random.default_rng(97)
    Bt = [b for b in rng.integers(0, len(ucl), size=(2000, len(ucl))) if ydom[b].min() != ydom[b].max()]
    C = {}
    for n in list(NEW) + list(OLD) + [ref]:
        if os.path.exists(os.path.join(fd, n + ".npy")):
            C[n] = cm(share(n))
    pat = "cr_conn_n*_p*_d*.npy" if ds == "LARRY" else "cr_conn_all_n*_p*_d*.npy"
    band = [roc_auc_score(ydom, cm(share(os.path.basename(f)[:-4])))
            for f in glob.glob(os.path.join(fd, pat)) if "_log" not in f]

    def boot(c1, c0):
        d = np.array([roc_auc_score(ydom[b], c1[b]) - roc_auc_score(ydom[b], c0[b]) for b in Bt])
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        return roc_auc_score(ydom, c1) - roc_auc_score(ydom, c0), lo, hi, max(p, 1 / len(Bt))

    for n, lab in list(NEW.items()) + list(OLD.items()):
        if n not in C:
            continue
        g, lo, hi, p = boot(C[n], C[ref])
        r = dict(dataset=ds, predictor=n, method=lab, new=n in NEW, auroc=roc_auc_score(ydom, C[n]),
                 walk=roc_auc_score(ydom, C[ref]), walk_min=min(band), walk_max=max(band), n_band=len(band),
                 gain=g, lo=lo, hi=hi, mdd=0.714 * (hi - lo), p_boot=p, n_clones=len(ucl), n_pos=int(ydom.sum()))
        if "cr_walk_exact" in C and n != "cr_walk_exact":
            g2, lo2, hi2, _ = boot(C[n], C["cr_walk_exact"])
            r.update(gain_samegraph=g2, lo_samegraph=lo2, hi_samegraph=hi2)
        rows.append(r)
    for a1, a0 in PAIRS:
        if a1 in C and a0 in C:
            g, lo, hi, p = boot(C[a1], C[a0])
            prs.append(dict(dataset=ds, method=a1, control=a0, diff=g, lo=lo, hi=hi, p_boot=p))
R = pd.DataFrame(rows)
R["separated"] = np.where(R.lo > 0, "above", np.where(R.hi < 0, "below", "not separated"))
R.round(4).to_csv(os.path.join(OUT, "families_scores.csv"), index=False)
Pd = pd.DataFrame(prs)
Pd["separated"] = np.where(Pd.lo > 0, "above", np.where(Pd.hi < 0, "below", "not separated"))
Pd.round(4).to_csv(os.path.join(OUT, "families_pairs.csv"), index=False)
pd.set_option("display.width", 250)
print(R[["dataset", "predictor", "auroc", "walk", "gain", "lo", "hi", "mdd", "separated"]
        + [c for c in ("gain_samegraph",) if c in R]].round(3).to_string(index=False))
print(Pd.round(3).to_string(index=False))
# check against the paper's table
cal = os.path.join(ROOT, "out", "calibrated_table.csv")
if os.path.exists(cal):
    K = pd.read_csv(cal)
    for _, r in R[~R.new].iterrows():
        k = K[(K.dataset == r.dataset) & (K.method == r.method)]
        if len(k):
            print("check %s / %s: gain %.4f here, %.4f in calibrated_table; interval %.4f..%.4f vs %.4f..%.4f"
                  % (r.dataset, r.method, r.gain, k.gain.iloc[0], r.lo, r.hi, k.lo.iloc[0], k.hi.iloc[0]))
