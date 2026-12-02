"""Figure: the simulated positive control (98_mechanism_sim.py output), one column wide.

Gain of CellRank's velocity kernel driven by the true velocity over the connectivity kernel on the
same graph, against how much fate the dynamics carry (delta), one line per priming (how much fate the
progenitors' present state carries). Shaded: the real data sets' minimum detectable differences (min
to max over method pairs). Means over seeds; bands = range of the per-seed 95% intervals.

Until 2026-12-03 this figure also had the random-error and decay panels; they moved to
144_fig_below.py, the figure of Section 6 (why the methods fall below the walk).

Usage: 103_fig_mechanism.py <mechanism_sim.csv> <resolution.csv> <out.pdf>
"""
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIM, RES, OUT = sys.argv[1:4]
import figstyle as fs  # noqa: E402
fs.apply()
S = pd.read_csv(SIM)
R = pd.read_csv(RES)
mdd_lo, mdd_hi = R.mdd_min.min(), R.mdd_max.max()


def agg(d, by):
    return d.groupby(by).agg(g=("vk_minus_ck", "mean"), lo=("lo", "min"), hi=("hi", "max"),
                             k=("auroc_connectivity_kernel", "mean")).reset_index()


fig, ax = plt.subplots(figsize=(fs.COL, 1.8))
ax.axhspan(mdd_lo, mdd_hi, color=fs.BAND, lw=0, zorder=0)
fs.walk_line(ax, 0, horizontal=True)
ax.set_ylim(-0.03, 0.165)
ax.set_xlim(-0.04, 1.42)
a = agg(S, ["priming", "delta"])
DY0 = {0.0: 0.009, 0.1: -0.003, 0.2: 0.0, 0.4: 0.0}
for i, (p, d) in enumerate(a.groupby("priming")):
    thick = abs(p - 0.2) < 1e-9
    c = fs.RAMP[i]
    ax.fill_between(d.delta, d.lo, d.hi, color=c, alpha=0.18, lw=0, zorder=2)
    ax.plot(d.delta, d.g, "-", color=c, lw=1.8 if thick else 1.0, zorder=3, solid_capstyle="round")
    ax.plot(d.delta, d.g, "o", ms=3.8 if thick else 3.2, mfc=c, mec="white", mew=0.5, zorder=4)
    ax.text(d.delta.iloc[-1] + 0.04, d.g.iloc[-1] + DY0.get(round(p, 1), 0), "priming %.1f" % p,
            va="center", ha="left", fontsize=6.5, color=fs.INK if thick else fs.INK2)
ax.text(0.0, mdd_hi + 0.003, "resolution of the data", ha="left", va="bottom", fontsize=6.0, color=fs.MUTED)
ax.text(1.38, -0.004, "walk", ha="right", va="top", fontsize=6.5, color=fs.INK)
ax.set_xlabel(r"fate carried by the dynamics, $\delta$")
ax.set_ylabel("AUROC gain over the walk")
fs.clean(ax)
fs.save(fig, OUT)
print(a.round(3).to_string(index=False))
