"""Checks of the one pair above the walk on AUROC after the Holm correction: Pyro-Velocity on LARRY
(added 2026-12-06, when the broader comparison of 149-157 found it +0.035 [0.017, 0.057]).

Two questions, both answered on LARRY's main task with 99_calibrated_table.py's scoring (clone means of
the neutrophil share, AUROC, paired bootstrap over clones, 2,000 resamples, seed 97, against CellRank's
connectivity kernel n30 p30 d1, and against the kernel's 18 graph settings):

1. Seeds. Is the gain a property of the method or of seed 42? Pyro-Velocity rerun with seeds 0, 1, 2
   (154_pyrovelocity.py --seed), each scored through 150_velocity_fate.py as the main run.
2. Where the gain comes from. Pyro-Velocity hands CellRank two things: its velocities and its own
   expression state (the posterior mean of the spliced counts, in place of the shared moments Ms).
   Controls, each scored through 150:
     ms       its velocities against the shared moments Ms (its expression state left out)
     shuffled its velocities permuted across cells (seed 0), against its own expression state
     ss_state scVelo's steady-state velocities (the prep object's vel_det) against its expression state
   If 'shuffled' or 'ss_state' keeps the gain, the gain comes from the expression state rather than from
   the dynamics the velocities describe. Each control is also compared with the method's main run on the same
   resamples (vs_main). The same controls for cellDancer (run_158_cd.sh) are the cd_control_* rows; its
   expression state is the shared moments, so only its 'shuffled' control is informative.

Usage: 158_pyro_check.py controls <prep.h5ad> <pyro.npz> <outdir>
       158_pyro_check.py score <larry_featdir_all> <larry_labels.tsv> <checkdir> <out.csv>
"""
import glob
import json
import os
import sys

import numpy as np


def controls(prep, npz, outdir):
    import anndata as ad
    os.makedirs(outdir, exist_ok=True)
    Z = np.load(npz, allow_pickle=True)
    V, X, genes, cells = Z["V"], Z["X"], Z["genes"], Z["cells"]
    np.savez(os.path.join(outdir, "ms.npz"), V=V, genes=genes, cells=cells)
    perm = np.random.default_rng(0).permutation(V.shape[0])
    np.savez(os.path.join(outdir, "shuffled.npz"), V=V[perm], X=X, genes=genes, cells=cells)
    B = ad.read_h5ad(prep)
    pos = {g: j for j, g in enumerate(B.var_names)}
    cols = [pos[str(g)] for g in genes]
    vs = np.asarray(B.layers["vel_det"][:, cols], dtype=np.float32)
    fitted = np.asarray(B.var["vel_det_genes"]).astype(bool)[cols]
    vs[:, ~fitted] = np.nan
    np.savez(os.path.join(outdir, "ss_state.npz"), V=vs, X=X, genes=genes, cells=cells)
    print(json.dumps(dict(cells=int(V.shape[0]), pyro_genes=int(len(genes)), ss_genes_among_them=int(fitted.sum()))))


def score(fall, lab, checkdir, out):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    T = pd.read_csv(lab, sep="\t")
    m = (T["n_sis"] >= 3) & T["dom"].isin(["Neutrophil", "Monocyte"])
    im = np.where(m.values)[0]
    ucl, inv = np.unique(T.loc[m, "clone"].values, return_inverse=True)
    y = (T.loc[m].groupby("clone")["dom"].first().reindex(ucl).values == "Neutrophil").astype(int)

    def clone_mean(s):
        return np.bincount(inv, weights=s[im], minlength=len(ucl)) / np.bincount(inv, minlength=len(ucl))

    def nm(path):
        M = np.load(path)
        if M.ndim == 2 and M.shape[1] == 1:
            return M.ravel()
        pops = json.load(open(path[:-4] + "_log.json"))["populations"]
        pp, pn = M[:, pops.index("Neutrophil")], M[:, pops.index("Monocyte")]
        s = pp + pn
        return np.where(s > 0, pp / np.where(s > 0, s, 1.0), 0.5)

    rng = np.random.default_rng(97)
    Bs = rng.integers(0, len(ucl), size=(2000, len(ucl)))
    ref = clone_mean(nm(os.path.join(fall, "nm_cr_conn_n30_p30_d1.npy")))
    kern = [roc_auc_score(y, clone_mean(nm(f))) for f in sorted(glob.glob(os.path.join(fall, "nm_cr_conn_n*.npy")))]
    runs = [("main run (seed 42)", os.path.join(fall, "nm_cr_velo_pyro.npy")),
            ("scVelo steady state, shared Ms", os.path.join(fall, "nm_cr_lad_velocity_ss.npy"))]
    runs += [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(checkdir, "*.npy")))]
    # each control is also compared with its method's main run on the same resamples (cd_* with cellDancer)
    mains = {"pyro": clone_mean(nm(os.path.join(fall, "nm_cr_velo_pyro.npy"))),
             "cd": clone_mean(nm(os.path.join(fall, "nm_cr_velo_celldancer.npy")))}
    rows = []
    for name, f in runs:
        c = clone_mean(nm(f))
        a = roc_auc_score(y, c)
        ok = [b for b in Bs if y[b].min() != y[b].max()]
        d = [roc_auc_score(y[b], c[b]) - roc_auc_score(y[b], ref[b]) for b in ok]
        lo, hi = np.percentile(d, [2.5, 97.5])
        row = dict(run=name, auroc=a, gain=a - roc_auc_score(y, ref), lo=lo, hi=hi,
                   above_settings=int(sum(a > k for k in kern)), n_settings=len(kern))
        if "control" in name:
            mc = mains["cd" if name.startswith("cd_") else "pyro"]
            e = [roc_auc_score(y[b], c[b]) - roc_auc_score(y[b], mc[b]) for b in ok]
            row.update(vs_main=a - roc_auc_score(y, mc), vs_main_lo=np.percentile(e, 2.5),
                       vs_main_hi=np.percentile(e, 97.5))
        rows.append(row)
    R = pd.DataFrame(rows)
    R["separated"] = np.where(R.lo > 0, "above", np.where(R.hi < 0, "below", "not separated"))
    R.round(4).to_csv(out, index=False)
    print("walk %.3f (settings %.3f-%.3f), %d clones" % (roc_auc_score(y, ref), min(kern), max(kern), len(ucl)))
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        controls(*sys.argv[2:5])
    elif sys.argv[1] == "score":
        score(*sys.argv[2:6])
    else:
        sys.exit(__doc__)
