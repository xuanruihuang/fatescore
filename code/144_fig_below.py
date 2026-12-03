"""Figure for Section 6: why the methods fall below the walk.

(a) LARRY, the object of the ladder (walk 0.810): gain over the walk of CellRank's velocity kernel as
    the scale of its softmax goes from uniform weights (0) to twice CellRank's default, driven by
    zero-mean noise in place of the velocity (mean over three permutations; band from the lowest to
    the highest per-permutation 95% interval) and by the estimated steady-state velocity (its 95%
    interval). The estimated dynamical velocity at the default scale is a single marker
    (134_kernel_cost.py output kernel_cost134.csv; the ladder's out/ladder_fate.csv).
(b) Simulation, priming 0.2: random error in the true velocity (share of each cell's velocity
    replaced by another cell's), one line per delta (98_mechanism_sim.py).
(c) Simulation, priming 0.2: a uniform decay term added, one line per delta, including dynamics that
    favour the wrong fate (delta < 0).
Simulated quantities stay on their own axes (b, c); (a) holds real data only. Panels (b) and (c) were
panels of the positive-control figure (103) until 2026-12-03.

Usage: 144_fig_below.py <kernel_cost134.csv> <ladder_fate.csv> <mechanism_sim.csv>
       <mechanism_sim_noise.csv> <mechanism_sim_wrong.csv> <resolution.csv> <out.pdf>
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COST, LADDER, SIM, NOISE, WRONG, RES, OUT = sys.argv[1:8]
import figstyle as fs  # noqa: E402
fs.apply()
DIV = {-0.5: fs.DIV_NEG, 0.0: fs.DIV_ZERO, 0.5: fs.DIV_POS_LIGHT, 1.0: fs.DIV_POS}
SCALE = {"x0.25": 0.25, "x0.5": 0.5, "auto": 1.0, "x2": 2.0}
C = pd.read_csv(COST)
L = pd.read_csv(LADDER).set_index("predictor")
S, N, W = pd.read_csv(SIM), pd.read_csv(NOISE), pd.read_csv(WRONG)
R = pd.read_csv(RES)
mdd_lo, mdd_hi = R.mdd_min.min(), R.mdd_max.max()

# ---- (a) real data
uni = C[C.field == "uniform_weights"].iloc[0]
rows = []
for f in C.field:
    if "@" not in f:
        continue
    kind, sc = f.split("@")
    rows.append((kind.split("_s")[0] if kind.startswith("noise") else kind, SCALE[sc], f))
T = pd.DataFrame(rows, columns=["kind", "scale", "field"]).merge(C, on="field")
noise = T[T.kind == "noise"].groupby("scale").agg(g=("gain", "mean"), lo=("lo", "min"), hi=("hi", "max")).reset_index()
steady = T[T.kind == "steady"].groupby("scale").agg(g=("gain", "mean"), lo=("lo", "min"), hi=("hi", "max")).reset_index()
start = pd.DataFrame({"scale": [0.0], "g": [uni.gain], "lo": [uni.lo], "hi": [uni.hi]})
noise = pd.concat([start, noise]).sort_values("scale")
steady = pd.concat([start, steady]).sort_values("scale")
walk_ladder = L.loc["nm_cr_lad_connectivity", "auroc_clone"]
dyn_gain = L.loc["nm_cr_lad_velocity_dyn", "auroc_clone"] - walk_ladder

fig, axs = plt.subplots(1, 3, figsize=(fs.TEXT, 1.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
ax = axs[0]
fs.walk_line(ax, 0, horizontal=True)
GREY, VEL = fs.INK2, fs.FAM_COLOUR["cellrank"]
for d, c, lab, dy in [(noise, GREY, "noise in place\nof the velocity", -0.004), (steady, VEL, "estimated velocity\n(steady state)", 0.012)]:
    ax.fill_between(d.scale, d.lo, d.hi, color=c, alpha=0.16, lw=0, zorder=2)
    ax.plot(d.scale, d.g, "-", color=c, lw=1.3, zorder=3)
    ax.plot(d.scale, d.g, "o", ms=3.4, mfc=c, mec="white", mew=0.5, zorder=4)
    ax.text(d.scale.iloc[-1] + 0.07, d.g.iloc[-1] + dy, lab, va="center", ha="left", fontsize=6.3,
            color=fs.INK2, linespacing=0.95)
ax.plot([1.0], [dyn_gain], "D", ms=4.2, mfc=VEL, mec="white", mew=0.6, zorder=5)
ax.annotate("estimated velocity\n(dynamical)", xy=(1.0, dyn_gain), xytext=(1.12, 0.012), fontsize=6.3,
            color=fs.INK2, va="center", ha="left", linespacing=0.95,
            arrowprops=dict(arrowstyle="-", color=fs.AXIS, lw=0.6))
ax.text(0.07, uni.gain + 0.004, "uniform\nweights", ha="left", va="bottom", fontsize=6.0, color=fs.MUTED,
        linespacing=0.95)
ax.set_xlim(-0.08, 3.05)
ax.set_xticks([0, 0.5, 1, 1.5, 2])
ax.set_ylim(-0.14, 0.035)
ax.set_xlabel("softmax scale ($\\times$ CellRank's default)")
ax.set_ylabel("AUROC gain over the walk")
fs.panel(ax, "a", "LARRY: a field without fate")
fs.clean(ax)


# ---- (b, c) simulation
def agg(d, by):
    return d.groupby(by).agg(g=("vk_minus_ck", "mean"), lo=("lo", "min"), hi=("hi", "max")).reset_index()


def line(ax, x, d, color, label, dy=0.0, at_start=False):
    ax.fill_between(d[x], d.lo, d.hi, color=color, alpha=0.18, lw=0, zorder=2)
    ax.plot(d[x], d.g, "-", color=color, lw=1.2, zorder=3, solid_capstyle="round")
    ax.plot(d[x], d.g, "o", ms=3.2, mfc=color, mec="white", mew=0.5, zorder=4)
    if at_start:
        ax.text(d[x].iloc[0] + 0.04, d.g.iloc[0] + dy + 0.006, label, va="bottom", ha="left", fontsize=6.5,
                color=fs.INK2)
    else:
        span = ax.get_xlim()[1] - ax.get_xlim()[0]
        ax.text(d[x].iloc[-1] + 0.03 * span, d.g.iloc[-1] + dy, label, va="center", ha="left", fontsize=6.5,
                color=fs.INK2)


for a in axs[1:]:
    a.axhspan(mdd_lo, mdd_hi, color=fs.BAND, lw=0, zorder=0)
    fs.walk_line(a, 0, horizontal=True)
    a.set_ylim(-0.07, 0.11)
axs[2].sharey(axs[1])
axs[1].set_xlim(-0.04, 1.32)
axs[2].set_xlim(-0.08, 2.65)
n0 = S[(S.priming == 0.2) & S.delta.isin(N.delta.unique())].assign(noise=0.0)
b = agg(pd.concat([n0, N[N.priming == 0.2]]), ["delta", "noise"])
for dl, d in b.groupby("delta"):
    line(axs[1], "noise", d, DIV.get(dl, fs.INK), "$\\delta$ = %.1f" % dl, at_start=True)
axs[1].set_xlabel("random error (share of velocity replaced)")
fs.panel(axs[1], "b", "simulation: random error")
w = W[(W.priming == 0.2) & (W.noise == 0)]
c = agg(w, ["delta", "decay"])
for dl, d in c.groupby("delta"):
    line(axs[2], "decay", d, DIV.get(dl, fs.INK), ("$\\delta$ = %+.1f" % dl) if dl else "$\\delta$ = 0")
axs[2].set_xlabel("uniform decay term ($\\times$ velocity norm)")
fs.panel(axs[2], "c", "simulation: decay, wrong fate")
for a in axs[1:]:
    fs.clean(a)
axs[1].text(1.3, mdd_hi - 0.003, "resolution\nof the data", ha="right", va="top", fontsize=6.0, color=fs.MUTED,
            linespacing=0.95)
axs[2].text(-0.04, -0.066, "below the walk", ha="left", va="bottom", fontsize=6.5, color=fs.DIV_NEG)
axs[0].text(2.95, -0.003, "walk", ha="right", va="top", fontsize=6.5, color=fs.INK)
fs.save(fig, OUT)
print(noise.round(3).to_string(index=False)); print(steady.round(3).to_string(index=False))
print("dynamical velocity gain on the ladder object %.4f (walk %.4f)" % (dyn_gain, walk_ladder))
print(b.round(3).to_string(index=False)); print(c.round(3).to_string(index=False))
