"""Figure 2, the benchmark: every method against the walk without direction (CellRank's connectivity
kernel) on the same graph and terminal states. Rows (methods) are shared by all panels.

(a) The published LARRY fate benchmark on its own test cells (Weinreb et al. 2020, Fig. 5; the 335
    cells also used by PRESCIENT): Pearson r minus the walk's. Open markers, top block: published
    values (the held-out clonal upper bound, FateID, PBA and Waddington-OT as reproduced from the shared
    files; PRESCIENT as published, all 335 cells and its own pipeline, with and without proliferation
    weights, bar = +- SD over 5 training seeds, not paired). Filled: run here on the 298 test cells
    present in this object, 95% bootstrap interval over clones. Grey band: the walk at its 18 graph
    settings. Reads out/weinreb_test_scores.csv (101).
(b) A heatmap: every method (rows) on every data set (LARRY, CellTag-multi haematopoiesis and
    reprogramming) and each of the five metrics of published fate benchmarks (columns; out/metrics137.csv,
    137_metrics.py): AUROC and Pearson r as given, the Brier score, accuracy and total variation after
    cross-fitted recalibration. Colour: the gain over the walk as a percentage of the walk's score,
    oriented so that positive is better (the Brier score and total variation enter as walk minus method);
    purple below the walk (darker further below, clipped at -25%), gold above it (clipped at +10%),
    white when the 95% paired bootstrap interval over clones covers zero. Hatched: velocity kernels on
    data without a splicing layer.
Rows are grouped and coloured by family, and within a family ordered by the mean AUROC gain over the
three data sets (out/calibrated_table.csv, 99; best first).

From out/mechanism_sim.csv (98) it prints, but does not draw, the gain of the velocity kernel fed the
true velocity at priming 0.2 for a fate signal in the dynamics of 0.25 to 1 (mean over seeds);
102_resolution.py reads that line.

Until 2026-12-03 panel (a) was a figure of its own (101b_fig_published.py, removed); the AUROC panels, the
five-metric summaries and a grid of forest plots that followed it the same day gave way to the heatmap
(the grid's text was too small at print size).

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

# ---- layout: label column, panel a, heatmap; drawn at print size with 7-pt text
H = 4.3
fig = plt.figure(figsize=(fs.TEXT, H))
fig.set_layout_engine("none")                     # axes are placed by hand
BOT, TOP = 0.78, 0.2
ax0 = fig.add_axes([1.27 / fs.TEXT, BOT / H, 1.4 / fs.TEXT, 1 - (BOT + TOP) / H])
axh = fig.add_axes([2.93 / fs.TEXT, BOT / H, 3.78 / fs.TEXT, 1 - (BOT + TOP) / H], sharey=ax0)
ylabels = [SHORT.get(r[1], r[1]) for r in run_rows]

# ---- (a) the published benchmark, Pearson r
ax = ax0
ax.axvspan(kset.min(), kset.max(), color=fs.BAND, lw=0, zorder=0)
fs.walk_line(ax)
for yy, lab, key, fam_of in pub_rows:
    c = fs.colour(fam_of) if fam_of else fs.INK2
    if key.startswith("pub:"):
        pm, ps = PRESCIENT_PUB[key[4:]]
        fs.interval(ax, pm - k_r - ps, pm - k_r + ps, yy, c)
        fs.dot(ax, pm - k_r, yy, c, hollow=True)
    else:
        r = W.loc[key]
        fs.interval(ax, r.r_lo, r.r_hi, yy, c)
        if "held-out" in key:
            fs.dot(ax, r.r_minus_kernel, yy, fs.INK, hollow=True, marker="D", ms=3.6)
        else:
            fs.dot(ax, r.r_minus_kernel, yy, c, hollow=True)
for yy, m in run_rows:
    r = W.loc[KEY[m]]
    fs.interval(ax, r.r_lo, r.r_hi, yy, fs.colour(m))
    fs.dot(ax, r.r_minus_kernel, yy, fs.colour(m))
ax.set_xlim(-0.44, 0.25)
ax.set_xticks([-0.4, -0.2, 0, 0.2])
ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2"], fontsize=7)
ax.text(-0.43, pub_rows[0][0] + 0.7, "as published", ha="left", va="bottom", fontsize=7, color=fs.MUTED)
ax.text(-0.43, y_run_top + 0.7, "run here", ha="left", va="bottom", fontsize=7, color=fs.MUTED)
ax.text(0.012, pub_rows[0][0] + 0.7, "walk", ha="left", va="bottom", fontsize=7, color=fs.INK)
ax.set_xlabel("Pearson $r$ gain over the walk", fontsize=7, labelpad=2)
fs.panel(ax, "a", "LARRY, published test")
ax.set_yticks([r[0] for r in pub_rows] + [r[0] for r in run_rows])
ax.set_yticklabels([r[1] for r in pub_rows] + ylabels, fontsize=7)
ax.set_ylim(y_lo, y_hi)
fs.clean(ax, left=False)

# ---- (b) heatmap: data set x metric
from matplotlib.colors import to_rgb  # noqa: E402
NEG = [to_rgb("#e7e1ef"), to_rgb("#3f3160")]       # light to dark purple: below the walk
POS = [to_rgb("#f1e6c9"), to_rgb("#86662f")]       # light to dark gold: above the walk
NEG_CLIP, POS_CLIP = 25.0, 10.0


def mix(pair, t):
    t = max(0.0, min(1.0, t))
    return tuple(a + (b - a) * t for a, b in zip(*pair))


def colour_of(pct, sep):
    if sep == "below":
        return mix(NEG, abs(pct) / NEG_CLIP)
    if sep == "above":
        return mix(POS, pct / POS_CLIP)
    return (1, 1, 1)


SHORT_MET = {"auroc": "AUROC", "pearson": "Pearson $r$", "brier": "Brier score", "accuracy": "accuracy",
             "tv": "total variation"}
GAP = 0.6
ax = axh
for g, (ds, dname) in enumerate(DS):
    x_g = g * (len(METRICS) + GAP)
    for k, (met, ver, head, ticks) in enumerate(METRICS):
        x = x_g + k
        E = M[(M.metric == met) & (M.version == ver) & (M.dataset == ds)].set_index("method")
        for yy, m in run_rows:
            if m in E.index:
                r = E.loc[m]
                ax.add_patch(plt.Rectangle((x - 0.46, yy - 0.44), 0.92, 0.88, facecolor=colour_of(
                    100 * r.gain / r.walk, r.separated), edgecolor=fs.AXIS, lw=0.3))
            else:
                ax.add_patch(plt.Rectangle((x - 0.46, yy - 0.44), 0.92, 0.88, facecolor="#f3f2ef",
                                           edgecolor=fs.AXIS, lw=0.3, hatch="//////"))
        ax.text(x, y_run_top + 0.75, SHORT_MET[met], rotation=90, ha="center", va="bottom", fontsize=7,
                color=fs.INK2)
    ax.text(x_g + (len(METRICS) - 1) / 2, pub_rows[0][0] + 0.5, dname, ha="center", va="bottom", fontsize=7,
            color=fs.INK)
ax.set_xlim(-0.6, len(DS) * (len(METRICS) + GAP) - GAP - 0.4)
ax.set_xticks([])
ax.tick_params(axis="y", labelleft=False, length=0)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)
fs.panel(ax, "b", "every data set and metric")
plt.rcParams["hatch.linewidth"] = 0.4
plt.rcParams["hatch.color"] = fs.AXIS

# colour key under the heatmap: purple ramp, gold ramp, then white and hatched swatches
import numpy as np  # noqa: E402
kx = fig.add_axes([3.05 / fs.TEXT, 0.36 / H, 1.75 / fs.TEXT, 0.11 / H])
xs = np.linspace(-NEG_CLIP, POS_CLIP, 351)
cols = [colour_of(v, "below" if v < 0 else "above") for v in xs]
kx.imshow([cols], extent=(-NEG_CLIP, POS_CLIP, 0, 1), aspect="auto")
kx.axvline(0, color="white", lw=1.2)
kx.set_yticks([])
kx.set_xticks([-20, -10, 0, 10])
kx.set_xticklabels(["−20%", "−10%", "0", "+10%"], fontsize=7)
kx.tick_params(axis="x", length=2, pad=1.5)
for side in ("top", "right", "left"):
    kx.spines[side].set_visible(False)
kx.spines["bottom"].set_color(fs.AXIS)
kx.text(-NEG_CLIP, 1.25, "below the walk", transform=kx.get_xaxis_transform(), ha="left", va="bottom",
        fontsize=7, color=fs.INK2)
kx.text(POS_CLIP, 1.25, "above", transform=kx.get_xaxis_transform(), ha="right", va="bottom", fontsize=7,
        color=fs.INK2)
fig.text(3.05 / fs.TEXT + 0.875 / fs.TEXT, 0.02, "difference from the walk, % of its score", ha="center",
         va="bottom", fontsize=7, color=fs.INK)
sw = [Patch(facecolor="white", edgecolor=fs.AXIS, lw=0.5, label="not separated"),
      Patch(facecolor="#f3f2ef", edgecolor=fs.AXIS, lw=0.5, hatch="//////", label="no splicing layer")]
fig.legend(handles=sw, loc="lower left", bbox_to_anchor=(5.1 / fs.TEXT, 0.2 / H), fontsize=7, handlelength=1.4,
           labelspacing=0.5)
# family key under panel a
fh, fl = fs.family_handles()
fig.legend(fh + [Patch(color=fs.BAND, lw=0)], fl + ["walk, 18 graph settings"], loc="lower left",
           bbox_to_anchor=(0.0, 0.0), ncol=2, fontsize=7, handlelength=1.0, columnspacing=1.0, labelspacing=0.3)
fs.save(fig, OUT)
print("walk r %.3f, settings %.3f to %.3f" % (k_r, k_r + kset.min(), k_r + kset.max()))
print("band %.3f-%.3f; wrote %s" % (lo_b, hi_b, OUT))
