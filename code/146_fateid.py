"""FateID (Herman, Sagar and Grün 2018, Nat Methods; CRAN package FateID), the third method of the
published LARRY benchmark, run here on every data set (added 2026-12-03; user: "能跑完的就自己跑了。
实在不行再留空。").

Inputs as Palantir and VIA (122_palantir_via.py): the walk's principal components, annotations and
sampling days (121_traj_prep.py) and the feature directory's terminal populations. FateID needs a
feature matrix, a clustering and the target clusters:
  features   the first 50 principal components; FateID's own distance, 1 - Pearson correlation of the
             features
  clusters   the annotations; targets: the annotated terminal populations (as for every other method)
  settings   fateBias with all its defaults (minnr and minnrh from the target sizes, confidence 0.75,
             nbfactor 5, adapt), seed 12345
  cells      FateID holds a dense cell-by-cell distance matrix and takes medians over it at every step,
             which does not finish on 28,000 to 49,000 cells; it runs on 8,000 cells per data set: every
             early cell with at least one mature sister (all scored cells, including LARRY's published
             test cells), at least 100 cells of each terminal population (all if fewer), and random
             other cells (seed 0) up to 8,000. Early cells outside the subsample get 0 (none is scored).
Fate = FateID's fate-bias probabilities of the early cells, columns the directory's terminal populations.

Writes <featdir>/snap_fateid.npy (early cells x populations) with _log.json; on LARRY also the nm_ copy
(neutrophil, monocyte).

Usage: 146_fateid.py <in.npz> <featdir> <labels.tsv> <workdir> [--rscript PATH] [--rlib PATH] [--n 8000]
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd


def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("featdir")
ap.add_argument("labels")
ap.add_argument("workdir")
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--rscript", default="Rscript")
ap.add_argument("--rlib", default="")
ap.add_argument("--npcs", type=int, default=50)
a = ap.parse_args()
Z = np.load(a.npz, allow_pickle=True)
state, eidx = Z["state"], Z["early_idx"]
FD = a.featdir
pops = list(json.load(open(os.path.join(FD, "cellrank_log.json")))["terminal_states"].keys())
larry = "Neutrophil" in pops
present = [p for p in pops if (state == p).sum() >= (30 if larry else 1)]
N = len(state)
os.makedirs(a.workdir, exist_ok=True)
L = pd.read_csv(a.labels, sep="\t")
assert len(L) == len(eidx)
nsis = L["n_sis"].values if larry else L["n_mature"].values
scored = eidx[nsis >= 1]
keep = set(scored.tolist())
rng = np.random.default_rng(0)
for p in present:
    ii = np.where(state == p)[0]
    keep.update(rng.choice(ii, size=min(100, len(ii)), replace=False).tolist())
rest = np.setdiff1d(np.arange(N), np.fromiter(keep, int))
if len(keep) < a.n:
    keep.update(rng.choice(rest, size=a.n - len(keep), replace=False).tolist())
sub = np.sort(np.fromiter(keep, int))
labels = sorted(set(state))
cid = {s: i + 1 for i, s in enumerate(labels)}
X = pd.DataFrame(Z["X_pca"][sub, :a.npcs], columns=["PC%d" % (i + 1) for i in range(a.npcs)])
X.insert(0, "cluster", [cid[s] for s in state[sub]])
X.insert(0, "cell", ["c%d" % i for i in sub])
X.to_csv(os.path.join(a.workdir, "fateid_in.csv"), index=False)
tar = [cid[p] for p in present]
json.dump(dict(targets=tar, populations=present), open(os.path.join(a.workdir, "fateid_args.json"), "w"))
say("%d cells, subsample %d (scored early cells %d), %d features; targets %s"
    % (N, len(sub), len(scored), a.npcs, dict(zip(present, tar))))
R = r"""
args <- commandArgs(trailingOnly = TRUE)
if (nchar(args[4]) > 0) .libPaths(c(args[4], .libPaths()))
suppressMessages(library(FateID))
d <- read.csv(args[1], check.names = FALSE)
x <- as.data.frame(t(as.matrix(d[, grep("^PC", names(d))])))
colnames(x) <- d$cell
y <- d$cluster; names(y) <- d$cell
a <- jsonlite::fromJSON(args[2])
t0 <- Sys.time()
fb <- fateBias(x, y, a$targets, z = NULL, adapt = TRUE, confidence = 0.75, nbfactor = 5,
               use.dist = FALSE, seed = 12345, nbtree = NULL, verbose = TRUE)
cat("FateID", as.character(packageVersion("FateID")), "seconds", as.numeric(difftime(Sys.time(), t0, units = "secs")), "\n")
p <- as.data.frame(fb$probs)
p$cell <- rownames(fb$probs)
write.csv(p, args[3], row.names = FALSE)
"""
open(os.path.join(a.workdir, "fateid_run.R"), "w").write(R)
t0 = time.time()
out = os.path.join(a.workdir, "fateid_probs.csv")
subprocess.run([a.rscript, os.path.join(a.workdir, "fateid_run.R"), os.path.join(a.workdir, "fateid_in.csv"),
                os.path.join(a.workdir, "fateid_args.json"), out, a.rlib], check=True)
Pr = pd.read_csv(out).set_index("cell").reindex(["c%d" % i for i in range(N)])
say("probability columns %s; cells without a probability %d" % (list(Pr.columns), int(Pr.isna().all(1).sum())))
# FateID names the columns t<cluster number>
P = np.zeros((len(eidx), len(pops)))
for p, t in zip(present, tar):
    col = [c for c in Pr.columns if c in ("t%d" % t, str(t))]
    assert len(col) == 1, (p, t, list(Pr.columns))
    P[:, pops.index(p)] = Pr[col[0]].fillna(0).values[eidx]
log = dict(method="FateID", populations=pops, present=present, targets=dict(zip(present, tar)),
           n_subsample=int(len(sub)), n_scored_early=int(len(scored)), n_pcs=a.npcs, n_cells=N,
           seconds=time.time() - t0,
           own_population_prob={p: float(Pr["t%d" % t].values[state == p].mean()) if "t%d" % t in Pr else None
                                for p, t in zip(present, tar)})
np.save(os.path.join(FD, "snap_fateid.npy"), P.astype(np.float32))
json.dump(log, open(os.path.join(FD, "snap_fateid_log.json"), "w"), indent=1, default=str)
if larry:
    np.save(os.path.join(FD, "nm_snap_fateid.npy"),
            P[:, [pops.index("Neutrophil"), pops.index("Monocyte")]].astype(np.float32))
say("fateid: %.0f s; mean probability %s" % (log["seconds"], dict(zip(pops, P.mean(0).round(3)))))
