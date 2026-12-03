"""Figure 2, the benchmark: every method against the walk without direction (CellRank's connectivity
kernel) on the same graph and terminal states, in four panels that share their rows.

(a) The published LARRY fate benchmark on its own test cells (Weinreb et al. 2020, Fig. 5; the 335
    cells also used by PRESCIENT): Pearson r minus the walk's. Open markers, top block: published
    values (the held-out clonal upper bound, FateID, PBA and Waddington-OT as reproduced from the shared
    files; PRESCIENT as published, all 335 cells and its own pipeline, with and without proliferation
    weights, bar = +- SD over 5 training seeds, not paired). Filled: run here on the 298 test cells
    present in this object, 95% bootstrap interval over clones. Reads out/weinreb_test_scores.csv (101).
(b-d) Clone-level AUROC minus the walk's on the three lineage data sets (out/calibrated_table.csv, 99),
    95% paired bootstrap over clones; methods without a splicing layer are left blank.
Grey band in panels a-d: the walk at its 18 graph settings. Rows are grouped and coloured by family,
and within a family ordered by the mean AUROC gain over the three data sets (best first).
(e) The 48 method-data set pairs on the five metrics of published fate benchmarks (out/metrics137.csv,
    137_metrics.py): AUROC and Pearson r as given, the Brier score, accuracy and total variation after
    cross-fitted recalibration. One small panel per metric; the pairs sorted by gain over the walk
    (positive = better than the walk, so the Brier score and total variation enter as walk minus
    method), 95% paired bootstrap over clones, coloured by family; the count of pairs above the walk
    is written in each panel.

From out/mechanism_sim.csv (98) it prints, but does not draw, the gain of the velocity kernel fed the
true velocity at priming 0.2 for a fate signal in the dynamics of 0.25 to 1 (mean over seeds);
102_resolution.py reads that line.

Until 2026-12-03 panel (a) was a figure of its own (101b_fig_published.py, removed) and panels (b-d)
carried a strip of squares with the outcome on five metrics; panel (e) replaced the strip the same day.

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
DS = [("LARRY", "LARRY"), ("CellTag-multi haematopoiesis", "Haematopoiesis"),
      ("CellTag-multi reprogramming", "Reprogramming")]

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

fig = plt.figure(figsize=(fs.TEXT, 4.95))
top, bottom = fig.subfigures(2, 1, height_ratios=[3.55, 1.4], hspace=0.0)
axs = top.subplots(1, 4, sharey=True)

# ---- (a) the published benchmark, Pearson r
ax = axs[0]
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
ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2"])
ax.text(-0.43, pub_rows[0][0] + 0.75, "as published", ha="left", va="bottom", fontsize=6.3, color=fs.MUTED)
ax.text(-0.43, y_run_top + 0.75, "run here", ha="left", va="bottom", fontsize=6.3, color=fs.MUTED)
ax.text(0.012, pub_rows[0][0] + 0.75, "walk", ha="left", va="bottom", fontsize=6.5, color=fs.INK)
ax.set_xlabel("Pearson $r$ gain over the walk")
fs.panel(ax, "a", "LARRY, published test")

# ---- (b-d) three data sets, clone-level AUROC
for i, (ds, title) in enumerate(DS):
    ax = axs[i + 1]
    D = R[R.dataset == ds].set_index("method")
    k = D.iloc[0]
    ax.fill_betweenx([y_lo, y_run_top + 0.7], k.kernel_min - k.kernel_auroc, k.kernel_max - k.kernel_auroc,
                     color=fs.BAND, lw=0, zorder=0)
    ax.plot([0, 0], [y_lo, y_run_top + 0.7], color=fs.INK, lw=0.8, zorder=2)
    for yy, m in run_rows:
        if m not in D.index:
            continue
        r = D.loc[m]
        fs.interval(ax, r.lo, r.hi, yy, fs.colour(m))
        fs.dot(ax, r.gain, yy, fs.colour(m))
    ax.set_xlim(-0.26, 0.12)
    ax.set_xticks([-0.2, -0.1, 0, 0.1])
    ax.set_xticklabels(["−0.2", "−0.1", "0", "0.1"])
    fs.panel(ax, "bcd"[i], title)
axs[1].text(0, y_run_top + 0.8, "walk", ha="center", va="bottom", fontsize=6.5, color=fs.INK)
axs[2].set_xlabel("AUROC gain over the walk")
for ax in axs:
    fs.clean(ax, left=False)
    ax.patch.set_visible(False)        # the legend in panel c runs into panel d
axs[0].set_yticks([r[0] for r in pub_rows] + [r[0] for r in run_rows])
axs[0].set_yticklabels([r[1] for r in pub_rows] + [SHORT.get(r[1], r[1]) for r in run_rows])
axs[0].set_ylim(y_lo, y_hi)

# legend in the empty top block of panels b-d
fh, fl = fs.family_handles()
h = [fh[0], fh[1], fh[2], Patch(color=fs.BAND, lw=0)]
lab = fl + ["the walk at 18 graph settings"]
y_mid = (pub_rows[0][0] + pub_rows[-1][0]) / 2
leg = axs[2].legend(h, lab, ncol=2, loc="center", handlelength=1.0, columnspacing=1.6,
                    bbox_to_anchor=(0.5, (y_mid - y_lo) / (y_hi - y_lo)), bbox_transform=axs[2].transAxes)
leg.set_in_layout(False)

# ---- (e) the five metrics, every pair sorted by its gain
M = pd.read_csv(MET)
M = M[M.method.isin(present) | M.method.isin(PEARSON_NAME)]
M["method"] = M["method"].replace(PEARSON_NAME)
METRICS = [("auroc", "raw", "AUROC"), ("pearson", "raw", "Pearson $r$"), ("brier", "recal", "Brier score"),
           ("accuracy", "recal", "accuracy"), ("tv", "recal", "total variation")]
axe = bottom.subplots(1, len(METRICS))
for j, (met, ver, lab) in enumerate(METRICS):
    ax = axe[j]
    E = M[(M.metric == met) & (M.version == ver)].sort_values("gain", ascending=False).reset_index(drop=True)
    assert len(E) == 48, (met, len(E))
    fs.walk_line(ax, 0, horizontal=True)
    for x, r in E.iterrows():
        c = fs.colour(r.method)
        fs.interval(ax, r.lo, r.hi, x, c, horizontal=False, lw=0.7, alpha=0.4)
        ax.plot(x, r.gain, "o", ms=2.6, mfc=c, mec="none", zorder=4)
    n_up = int((E.separated == "above").sum())
    ax.text(0.98, 0.97, "none above" if n_up == 0 else "%d above" % n_up, transform=ax.transAxes,
            ha="right", va="top", fontsize=6.3, color=fs.MUTED)
    ax.set_xlim(-1.5, 48.5)
    ax.set_xticks([])
    ax.locator_params(axis="y", nbins=4)
    fs.panel(ax, "e" if j == 0 else None, lab)
    fs.clean(ax, bottom=False)
axe[0].set_ylabel("gain over the walk")
axe[2].set_xlabel("the 48 method–data set pairs, best to worst")
fs.save(fig, OUT)
print("walk r %.3f, settings %.3f to %.3f" % (k_r, k_r + kset.min(), k_r + kset.max()))
print("band %.3f-%.3f; wrote %s" % (lo_b, hi_b, OUT))
