"""scDiffEq (Vinyard et al.; scdiffeq 1.1.5, neural SDE) under this analysis' protocol for learned models
(added 2026-12-05, when reviewers asked for a broader comparison; 110_common.py, as USB and PACE).

Data: the shared object of 41_ot_fate.build (the data set's highly variable genes, log-normalised,
30-component PCA), all sampling days, time = the sampling day. Model: scDiffEq with its package defaults
(SDE with a fixed potential drift, drift network 512 x 512, diffusion network 32 x 32, Sinkhorn loss between
simulated and observed cells at each sampling day, RMSprop, 2,500 training epochs, dt 0.1, seed 0), fitted
directly in the 30 components (no encoder). Training is checked without clonal labels: first-day cells
carried to each later day, W2 against real cells, next to the same-day floor (as 100 and 110). Fate rule,
fixed before scoring: each early cell is simulated to the last day 10 times and each endpoint classified by
the fraction of its 20 nearest last-day cells in each terminal population; fractions averaged over the
simulations (the rule used for the other SDE models, 100). Writes <featdir>/snap_scdiffeq.npy with
_log.json and _run_log.json.

Simulation runs all start cells at once unless --chunk is given (then in consecutive pieces of that many
cells, one random stream; same rule, different noise draws). --ckpt loads a model this script saved in an
earlier run (its Lightning checkpoint) instead of training. Both were added when the reprogramming run
(28,000 cells, day 3 to day 21) finished training and then ran out of the GPU's 32 GB carrying every day-3
cell to day 21 at once; it was resumed from its last checkpoint with --chunk 2000 (LARRY and haematopoiesis
ran without either).

Usage: 157_scdiffeq.py <h5ad> <featdir> <workdir> [--epochs 2500] [--n-sims 10] [--chunk 0] [--ckpt path]
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("c110", os.path.join(HERE, "110_common.py"))
c110 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c110)

ap = argparse.ArgumentParser()
ap.add_argument("h5ad")
ap.add_argument("featdir")
ap.add_argument("workdir")
ap.add_argument("--epochs", type=int, default=2500)
ap.add_argument("--n-sims", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--chunk", type=int, default=0)
ap.add_argument("--ckpt", default=None)
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)

import anndata  # noqa: E402
import torch  # noqa: E402
import scdiffeq as sdq  # noqa: E402

t_start = time.time()
F = c110.FateData(a.h5ad, a.featdir)
keep = np.isfinite(F.day)
names = np.array(["c%d" % i for i in range(len(F.Z))])
S = anndata.AnnData(X=F.Z[keep].copy(), obs=pd.DataFrame({"day": F.day[keep]}, index=names[keep]))
S.obsm["X_pca"] = F.Z[keep].copy()
fit_ref = F.fit_reference(c110.w2)
c110.say("fit references: %s" % {k: round(v, 3) for k, v in fit_ref.items()})

# no encoder: the latent space is the 30 components themselves (its default latent_dim, 50, is for an encoder)
model = sdq.scDiffEq(adata=S, use_key="X_pca", time_key="day", seed=a.seed, working_dir=a.workdir,
                     latent_dim=S.obsm["X_pca"].shape[1])
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if a.ckpt:
    # the package's own model.load calls load_from_checkpoint on an instance, which Lightning refuses;
    # the weights go straight into the network built above (strict: every key must match)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.DiffEq.load_state_dict(ck["state_dict"], strict=True)
    model.DiffEq.to(dev)
    c110.say("loaded %s (epoch %s)" % (a.ckpt, ck.get("epoch")))
else:
    model.fit(train_epochs=a.epochs)
    c110.say("trained (%.0f s)" % (time.time() - t_start))
diffeq = model.DiffEq
diffeq.eval()


def carry(idx_rows, t_end, n, seed):
    """Endpoints at t_end of n simulations from the given rows of F.Z (rows x n, 30)."""
    torch.manual_seed(seed)
    t = torch.linspace(F.days[0], t_end, int(round((t_end - F.days[0]) / 0.1)) + 1)
    step = a.chunk if a.chunk > 0 else len(idx_rows)
    out = []
    for j in range(0, len(idx_rows), step):
        sim = sdq.tl.simulate(S, diffeq=diffeq, idx=pd.Index(names[idx_rows[j:j + step]]), use_key="X_pca",
                              time_key="day", N=n, t=t, device=dev)
        last = np.isclose(sim.obs["t"].values, float(t[-1]))
        out.append((np.asarray(sim.X[last]), sim.obs.loc[last, "z0_idx"].values, sim.obs.loc[last, "sim_i"].values))
        del sim
        torch.cuda.empty_cache()
    return tuple(np.concatenate(x) for x in zip(*out))


fits = {}
start_rows = F.fit_idx[F.days[0]][:F.half[F.days[0]]]
for d in F.days[1:]:
    E, _, _ = carry(start_rows, d, 1, 940)
    fits["sim_day%g_vs_day%g" % (d, d)] = c110.w2(E, F.fit_target(d))
c110.say("fit: %s" % {k: round(v, 3) for k, v in fits.items()})

K = len(F.pops)
P = np.zeros((len(F.d2i), K))
pos = {n: i for i, n in enumerate(names[F.d2i])}
for s in range(a.n_sims):
    E, root, _ = carry(F.d2i, F.days[-1], 1, 1000 + s)
    C = F.classify(E)
    rows = np.array([pos[r] for r in root])
    np.add.at(P, rows, C)
    c110.say("simulation %d done" % s)
P /= a.n_sims
log = dict(method="scDiffEq 1.1.5", epochs=a.epochs, n_sims=a.n_sims, seed=a.seed, chunk=a.chunk, ckpt=a.ckpt,
           fit=fits, fit_reference=fit_ref,
           n_early=int(len(F.d2i)), rule="endpoint fractions of the 20 nearest last-day cells, averaged over simulations",
           seconds=round(time.time() - t_start))
F.save(a.featdir, "snap_scdiffeq", P, log)
c110.say("mean probability %s" % dict(zip(F.pops, P.mean(0).round(3))))
