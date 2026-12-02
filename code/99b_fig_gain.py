"""Figure: every method's gain over the walk without direction (CellRank's connectivity kernel) on the
three lineage data sets.

Reads out/calibrated_table.csv (99_calibrated_table.py) and out/mechanism_sim.csv
(98_mechanism_sim.py). From the simulation it prints, but no longer draws, the gain of the velocity
kernel fed the true velocity at the priming where the walk scores as on the real data (priming 0.2,
AUROC about 0.83), for a fate signal in the dynamics of 0.25 to 1 (mean over seeds); 102_resolution.py
reads it. The band was drawn until 2026-12-01 and removed after a reader pointed out that a simulated
gain does not say where true dynamics would sit on real data. Methods are grouped
and coloured by family; missing methods (no splicing layer) are left blank. Drawn at the printed
size (figstyle.py).

With the optional fourth argument (out/metrics137.csv, 137_metrics.py; added 2026-12-02) each panel gets
a strip on its right: for every method, the outcome on the five metrics of Table 2 (AUROC, Pearson r,
Brier score, accuracy, total variation; the last three recalibrated): filled dark below the walk, open
not separated, filled gold above it (95% paired bootstrap over clones).

Usage: 99b_fig_gain.py <calibrated_table.csv> <mechanism_sim.csv> <out.pdf> [<metrics137.csv>]
"""
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import figstyle as fs  # noqa: E402

TAB, SIM, OUT = sys.argv[1:4]
MET = sys.argv[4] if len(sys.argv) > 4 else None
fs.apply()
R = pd.read_csv(TAB)
S = pd.read_csv(SIM)
band = S[(S.priming == 0.2) & (S.delta > 0)].groupby("delta")["vk_minus_ck"].mean()
lo_b, hi_b = band.min(), band.max()
GROUPS = [("coupling", ["StationaryOT", "Waddington-OT", "CoSpar", "moscot"]),
          ("generative", ["PI-SDE", "PRESCIENT", "OT-CFM", "SB-CFM", "scNODE", "MIOFlow", "PACE", "scIMF", "USB"]),
          ("cellrank", ["CellRank real-time kernel", "CellRank velocity kernel (dynamical)",
                        "CellRank velocity + connectivity kernel", "CellRank pseudotime kernel",
                        "CellRank velocity kernel (steady state)"])]
SHORT = {"CellRank real-time kernel": "real-time kernel", "CellRank velocity kernel (dynamical)": "velocity kernel",
         "CellRank velocity + connectivity kernel": "velocity + connectivity",
         "CellRank pseudotime kernel": "pseudotime kernel",
         "CellRank velocity kernel (steady state)": "velocity, steady state"}
METRICS = [("auroc", "raw", "AUROC"), ("pearson", "raw", "r"), ("brier", "recal", "Brier"),
           ("accuracy", "recal", "accuracy"), ("tv", "recal", "total var.")]
BELOW, ABOVE = fs.INK2, fs.TRUE_TEXT
# Pearson r rows (126) name the velocity kernels without the CellRank prefix
PEARSON_NAME = {"velocity kernel": "CellRank velocity kernel (dynamical)",
                "velocity + connectivity": "CellRank velocity + connectivity kernel",
                "pseudotime kernel": "CellRank pseudotime kernel",
                "real-time kernel": "CellRank real-time kernel",
                "velocity, steady state": "CellRank velocity kernel (steady state)"}
present = set(R.method)
rows, y = [], 0.0
for g, ms in GROUPS:
    for m in [m for m in ms if m in present]:
        rows.append((y, m))
        y -= 1
    y -= 0.7
ymin = y + 0.7
DS = [("LARRY", "LARRY"), ("CellTag-multi haematopoiesis", "Haematopoiesis"),
      ("CellTag-multi reprogramming", "Reprogramming")]
if MET:
    M = pd.read_csv(MET)
    M["method"] = M["method"].replace(PEARSON_NAME)
    fig, ax_all = plt.subplots(1, 6, figsize=(fs.TEXT, 4.0), sharey=True,
                               gridspec_kw=dict(width_ratios=[1, 0.32] * 3, wspace=0.08))
    axes, strips = ax_all[0::2], ax_all[1::2]
    for a in axes[1:]:
        a.sharex(axes[0])
else:
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT, 4.0), sharey=True, sharex=True)
    strips = [None] * 3
for i, (ax, st, (ds, short)) in enumerate(zip(axes, strips, DS)):
    D = R[R.dataset == ds].set_index("method")
    fs.walk_line(ax)
    for yy, m in rows:
        if m not in D.index:
            continue
        r = D.loc[m]
        c = fs.colour(m)
        fs.interval(ax, r.lo, r.hi, yy, c)
        fs.dot(ax, r.gain, yy, c)
    k = D.iloc[0]
    fs.panel(ax, "abc"[i], short)
    if MET:   # narrower panels: the clone count goes under the title, inside the axes
        ax.text(0.0, 0.995, "%d clones, walk %.2f" % (k.n_clones, k.kernel_auroc), transform=ax.transAxes,
                fontsize=6.0, color=fs.MUTED, va="top", ha="left")
    else:
        ax.text(1.0, 1.005, "%d clones, walk %.2f" % (k.n_clones, k.kernel_auroc), transform=ax.transAxes,
                fontsize=6.5, color=fs.MUTED, va="bottom", ha="right")
    ax.set_xlim(-0.26, 0.12)
    ax.set_xticks([-0.2, -0.1, 0, 0.1])
    ax.set_xticklabels(["−0.2", "−0.1", "0", "0.1"])
    fs.clean(ax, left=False)
    if st is None:
        continue
    E = M[M.dataset == ds]
    for j, (met, ver, lab) in enumerate(METRICS):
        F = E[(E.metric == met) & (E.version == ver)].set_index("method")
        for yy, m in rows:
            if m not in F.index:
                continue
            s = F.loc[m, "separated"]
            if s == "below":
                st.plot(j, yy, "s", ms=3.2, mfc=BELOW, mec=BELOW, mew=0.6, zorder=3)
            elif s == "above":
                st.plot(j, yy, "s", ms=3.2, mfc=ABOVE, mec=ABOVE, mew=0.6, zorder=3)
            else:
                st.plot(j, yy, "s", ms=3.2, mfc="white", mec=fs.AXIS, mew=0.7, zorder=3)
        st.text(j, rows[0][0] + 0.9, lab, rotation=90, ha="center", va="bottom", fontsize=5.8, color=fs.INK2)
    st.set_xlim(-0.7, len(METRICS) - 0.3)
    st.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        st.spines[side].set_visible(False)
    st.tick_params(axis="y", length=0)
axes[0].text(-0.005, rows[0][0] + 1.0, "walk", ha="right", va="bottom", fontsize=6.5, color=fs.INK)
axes[1].set_xlabel("AUROC gain over the walk")
axes[0].set_yticks([r[0] for r in rows])
axes[0].set_yticklabels([SHORT.get(r[1], r[1]) for r in rows])
axes[0].set_ylim(ymin - 0.6, rows[0][0] + (4.6 if MET else 2.2))
h, lab = fs.family_handles()
if MET:
    h += [Line2D([], [], marker="s", ls="", ms=3.6, mfc=BELOW, mec=BELOW),
          Line2D([], [], marker="s", ls="", ms=3.6, mfc="white", mec=fs.AXIS, mew=0.7),
          Line2D([], [], marker="s", ls="", ms=3.6, mfc=ABOVE, mec=ABOVE)]
    lab += ["below the walk", "not separated", "above the walk"]
fig.legend(h, lab, loc="outside lower center", ncol=6 if MET else 3, handlelength=0.8, columnspacing=1.4)
fs.save(fig, OUT)
print("band %.3f-%.3f; wrote %s" % (lo_b, hi_b, OUT))
