"""Figure 2, the benchmark: every method against the walk without direction (CellRank's connectivity
kernel) on the same graph and terminal states. Rows (methods) are shared by all panels.

(a) The published LARRY fate benchmark on its own test cells (Weinreb et al. 2020, Fig. 5; the 335
    cells also used by PRESCIENT): Pearson r minus the walk's. Open markers, top block: published
    values (the held-out clonal upper bound, FateID, PBA and Waddington-OT as reproduced from the shared
    files; PRESCIENT as published, all 335 cells and its own pipeline, with and without proliferation
    weights, bar = +- SD over 5 training seeds, not paired). Filled: run here on the 298 test cells
    present in this object, 95% bootstrap interval over clones. Grey band: the walk at its 18 graph
    settings. Reads out/weinreb_test_scores.csv (101).
(b) The matrix: every method on every data set (LARRY, CellTag-multi haematopoiesis and reprogramming)
    on each of the five metrics of published fate benchmarks (out/metrics137.csv, 137_metrics.py):
    AUROC and Pearson r as given, the Brier score, accuracy and total variation after cross-fitted
    recalibration. Gain over the walk with 95% paired bootstrap over clones, oriented so that positive
    is better than the walk (the Brier score and total variation enter as walk minus method). Grouped
    by metric, so the three data sets of a metric share one axis; the count of pairs above the walk is
    written under each metric. Methods without a splicing layer are left blank.
Rows are grouped and coloured by family, and within a family ordered by the mean AUROC gain over the
three data sets (out/calibrated_table.csv, 99; best first).

From out/mechanism_sim.csv (98) it prints, but does not draw, the gain of the velocity kernel fed the
true velocity at priming 0.2 for a fate signal in the dynamics of 0.25 to 1 (mean over seeds);
102_resolution.py reads that line.

Until 2026-12-03 panel (a) was a figure of its own (101b_fig_published.py, removed); the AUROC panels and
the five-metric summaries that followed it the same day were replaced by the matrix.

Usage: 99b_fig_gain.py <calibrated_table.csv> <weinreb_test_scores.csv> <mechanism_sim.csv>
       <metrics137.csv> <out.pdf>
"""
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import figstyle as fs  # noqa: E402

TAB, WEIN, SIM, MET, OUT = sys.argv[1:6]
fs.apply()
R = pd.read_csv(TAB)
W = pd.read_csv(WEIN).set_index("method")
S = pd.read_csv(SIM)
band = S[(S.priming == 0.2) & (S.delta > 0)].groupby("delta")["vk_minus_ck"].mean()
lo_b, hi_b = band.min(), band.max()

REF = "cr_conn_n30_p30_d1"                       # the walk at its default graph setting
k_r = W.loc[REF, "r"]
kset = W.loc[[i for i in W.index if i.startswith("cr_conn_n")], "r"] - k_r
PRESCIENT_PUB = {"growth": (0.399, 0.025), "none": (0.196, 0.020)}   # Yeo et al. 2021, mean +- SD, 5 seeds
PUB = [("upper bound", "published: held-out clonal (upper bound)", None),
       ("PRESCIENT, weighted", "pub:growth", "PRESCIENT"),
       ("PRESCIENT, unweighted", "pub:none", "PRESCIENT"),
       ("FateID", "published: FateID", None),
       ("PBA", "published: PBA", None),
       ("Waddington-OT", "published: WOT", "Waddington-OT")]
GROUPS = [("coupling", ["StationaryOT", "Waddington-OT", "CoSpar", "moscot"]),
          ("generative", ["PI-SDE", "PRESCIENT", "OT-CFM", "SB-CFM", "scNODE", "MIOFlow", "PACE", "scIMF", "USB"]),
          ("cellrank", ["CellRank real-time kernel", "CellRank velocity kernel (dynamical)",
                        "CellRank velocity + connectivity kernel", "CellRank pseudotime kernel",
                        "CellRank velocity kernel (steady state)"])]
KEY = {"StationaryOT": "snap_statot", "Waddington-OT": "snap_wot", "CoSpar": "snap_cospar_state",
       "moscot": "snap_moscot", "PI-SDE": "snap_pisde", "PRESCIENT": "snap_prescient",
       "OT-CFM": "snap_otcfm_g50k", "SB-CFM": "snap_sbcfm_g50k", "scNODE": "snap_scnode",
       "MIOFlow": "snap_mioflow", "PACE": "snap_pace_fit", "scIMF": "snap_scimf", "USB": "snap_usb",
       "CellRank real-time kernel": "snap_rtk_ub", "CellRank velocity kernel (dynamical)": "cr_velo",
       "CellRank velocity + connectivity kernel": "cr_vkck", "CellRank pseudotime kernel": "cr_pseudo",
       "CellRank velocity kernel (steady state)": "cr_lad_velocity_ss"}
SHORT = {"CellRank real-time kernel": "real-time kernel", "CellRank velocity kernel (dynamical)": "velocity kernel",
         "CellRank velocity + connectivity kernel": "velocity + connectivity",
         "CellRank pseudotime kernel": "pseudotime kernel",
         "CellRank velocity kernel (steady state)": "velocity, steady state"}
PEARSON_NAME = {"velocity kernel": "CellRank velocity kernel (dynamical)",     # Pearson r rows (126) name the
                "velocity + connectivity": "CellRank velocity + connectivity kernel",   # kernels without the prefix
                "pseudotime kernel": "CellRank pseudotime kernel",
                "real-time kernel": "CellRank real-time kernel",
                "velocity, steady state": "CellRank velocity kernel (steady state)"}
DS = [("LARRY", "LARRY"), ("CellTag-multi haematopoiesis", "haematopoiesis"),
      ("CellTag-multi reprogramming", "reprogramming")]
# metric, version, header, ticks (shared by the three data sets of the metric)
METRICS = [("auroc", "raw", "AUROC", [-0.2, 0]), ("pearson", "raw", "Pearson $r$", [-0.3, 0]),
           ("brier", "recal", "Brier score", [-0.04, 0]), ("accuracy", "recal", "accuracy", [-0.1, 0]),
           ("tv", "recal", "total variation", [-0.05, 0])]

# ---- shared rows: the published block on top (panel a only), then the 18 methods by family
mean_gain = R.groupby("method").gain.mean()
present = set(R.method)
pub_rows, run_rows, y = [], [], 0.0
for lab, key, fam_of in PUB:
    pub_rows.append((y, lab, key, fam_of))
    y -= 1
y -= 1.3
y_run_top = y
for fam, ms in GROUPS:
    for m in sorted([m for m in ms if m in present], key=lambda m: -mean_gain[m]):
        run_rows.append((y, m))
        y -= 1
    y -= 0.6
y_lo, y_hi = y + 0.6 - 0.8, 1.4

M = pd.read_csv(MET)
M = M[M.method.isin(present) | M.method.isin(PEARSON_NAME)]
M["method"] = M["method"].replace(PEARSON_NAME)

# ---- layout: a grid, rows = data sets, columns = panel a then the five metrics
y_top_run = y_run_top + 0.9                     # top of the rows of haematopoiesis and reprogramming
units = [y_hi - y_lo, y_top_run - y_lo, y_top_run - y_lo]
H = 6.3
fig = plt.figure(figsize=(fs.TEXT, H), layout="none")
ROWS = [0, 2, 4]                                   # rows 1 and 3 of the grid are spacers
gs = fig.add_gridspec(5, 7, width_ratios=[1.3, 0.22, 1, 1, 1, 1, 1],
                      height_ratios=[units[0], 3.4, units[1], 1.3, units[2]], hspace=0, wspace=0.14,
                      left=1.0 / fs.TEXT, right=1 - 0.2 / fs.TEXT, top=1 - 0.18 / H, bottom=0.42 / H)
grid = [[None] * 5 for _ in range(3)]
first = [fig.add_subplot(gs[ROWS[i], 0]) for i in range(3)]
for i in range(3):
    for j in range(5):
        grid[i][j] = fig.add_subplot(gs[ROWS[i], 2 + j], sharey=first[i], sharex=grid[0][j] if i else None)
ylabels = [SHORT.get(r[1], r[1]) for r in run_rows]

# ---- (a) the published benchmark, Pearson r (first column of the LARRY row)
ax = first[0]
ax.axvspan(kset.min(), kset.max(), color=fs.BAND, lw=0, zorder=0)
fs.walk_line(ax)
for yy, lab, key, fam_of in pub_rows:
    c = fs.colour(fam_of) if fam_of else fs.INK2
    if key.startswith("pub:"):
        pm, ps = PRESCIENT_PUB[key[4:]]
        fs.interval(ax, pm - k_r - ps, pm - k_r + ps, yy, c)
        fs.dot(ax, pm - k_r, yy, c, hollow=True, ms=3.6)
    else:
        r = W.loc[key]
        fs.interval(ax, r.r_lo, r.r_hi, yy, c)
        if "held-out" in key:
            fs.dot(ax, r.r_minus_kernel, yy, fs.INK, hollow=True, marker="D", ms=3.2)
        else:
            fs.dot(ax, r.r_minus_kernel, yy, c, hollow=True, ms=3.6)
for yy, m in run_rows:
    r = W.loc[KEY[m]]
    fs.interval(ax, r.r_lo, r.r_hi, yy, fs.colour(m))
    fs.dot(ax, r.r_minus_kernel, yy, fs.colour(m), ms=3.4)
ax.set_xlim(-0.44, 0.25)
ax.set_xticks([-0.4, -0.2, 0, 0.2])
ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2"], fontsize=6)
ax.text(-0.43, pub_rows[0][0] + 0.7, "as published", ha="left", va="bottom", fontsize=6, color=fs.MUTED)
ax.text(-0.43, y_run_top + 0.7, "run here", ha="left", va="bottom", fontsize=6, color=fs.MUTED)
ax.text(0.012, pub_rows[0][0] + 0.7, "walk", ha="left", va="bottom", fontsize=6.3, color=fs.INK)
ax.set_xlabel("Pearson $r$ gain over the walk", fontsize=6.5, labelpad=2)
fs.panel(ax, "a", "LARRY, published test")
ax.set_yticks([r[0] for r in pub_rows] + [r[0] for r in run_rows])
ax.set_yticklabels([r[1] for r in pub_rows] + ylabels, fontsize=6)
ax.set_ylim(y_lo, y_hi)
fs.clean(ax, left=False)
for i in (1, 2):                                   # label-only axes in front of the other two rows
    ax = first[i]
    ax.set_yticks([r[0] for r in run_rows])
    ax.set_yticklabels(ylabels, fontsize=6)
    ax.set_ylim(y_lo, y_top_run)
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.patch.set_visible(False)

# ---- (b) the grid: data set x metric
for j, (met, ver, head, ticks) in enumerate(METRICS):
    E = M[(M.metric == met) & (M.version == ver)]
    assert len(E) == 48, (met, len(E))
    span = E.hi.max() - E.lo.min()
    xl = (E.lo.min() - 0.05 * span, max(E.hi.max(), 0) + 0.05 * span)
    for i, (ds, dname) in enumerate(DS):
        ax = grid[i][j]
        D = E[E.dataset == ds].set_index("method")
        ax.plot([0, 0], [y_lo, y_run_top + 0.6], color=fs.INK, lw=0.7, zorder=2)
        for yy, m in run_rows:
            if m not in D.index:
                continue
            r = D.loc[m]
            fs.interval(ax, r.lo, r.hi, yy, fs.colour(m), lw=0.9)
            fs.dot(ax, r.gain, yy, fs.colour(m), ms=3.0)
        ax.set_xlim(*xl)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelbottom=(i == 2), labelsize=6, length=2, pad=1.5)
        if i == 2:
            ax.set_xticklabels([("%g" % t).replace("-", "−") for t in ticks])
        ax.tick_params(axis="y", labelleft=False)
        fs.clean(ax, left=False)
        ax.patch.set_visible(False)
        if j == 4:                                 # row label on the right
            ax.text(1.06, (y_run_top + 0.6 - y_lo) / 2 / ((y_hi if i == 0 else y_top_run) - y_lo),
                    dname, transform=ax.transAxes, rotation=270, ha="left", va="center", fontsize=7,
                    color=fs.INK)
    n_up = int((E.separated == "above").sum())
    top = grid[0][j]
    top.text(0.5 * (xl[0] + xl[1]), y_run_top + 1.9, head, ha="center", va="bottom", fontsize=7, color=fs.INK)
    top.text(0.5 * (xl[0] + xl[1]), y_run_top + 1.0, "none above" if n_up == 0 else "%d above" % n_up,
             ha="center", va="bottom", fontsize=6, color=fs.MUTED)
fs.panel(grid[0][0], "b", "three data sets, five metrics")
x0, x1 = grid[2][0].get_position().x0, grid[2][4].get_position().x1
fig.text(0.5 * (x0 + x1), 0.01, "gain over the walk (positive: better than the walk)", ha="center", va="bottom",
         fontsize=7, color=fs.INK)

# legend in the empty band above the metric headers
fh, fl = fs.family_handles()
h = fh + [Patch(color=fs.BAND, lw=0)]
lab = fl + ["the walk at 18 graph settings (a)"]
yl = fig.transFigure.inverted().transform(grid[0][0].transData.transform((0, pub_rows[1][0])))[1]
fig.legend(h, lab, ncol=4, loc="center", bbox_to_anchor=(0.5 * (x0 + x1), yl), handlelength=1.0, fontsize=6.3,
           columnspacing=1.4)
fs.save(fig, OUT)
print("walk r %.3f, settings %.3f to %.3f" % (k_r, k_r + kset.min(), k_r + kset.max()))
print("band %.3f-%.3f; wrote %s" % (lo_b, hi_b, OUT))
