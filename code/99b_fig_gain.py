"""Figure 2, the benchmark: every method, every data set and every metric against the walk without
direction (CellRank's connectivity kernel) on the same graph and terminal states, as one heatmap.

Rows: the published methods of the LARRY benchmark (held-out clonal estimate, which the benchmark called an upper bound, PRESCIENT with and
without proliferation weights, FateID, PBA, Waddington-OT; scored only on its test cells), then every
method run here, grouped as couplings, learned generative models, CellRank kernels and trajectory
methods (Palantir, VIA, StaVia; Appendix E), within a group by mean AUROC gain over the three lineage
data sets (best first).
Columns: four data sets (the 335 published LARRY test cells, of which 298 are matched, out/
weinreb_test_metrics.csv from 101; LARRY, CellTag-multi haematopoiesis and reprogramming, out/metrics137.csv
from 137) x the five metrics of published fate benchmarks: AUROC and Pearson r as given, the Brier score,
accuracy and total variation after cross-fitted recalibration.
Colour: the gain over the walk as a percentage of the walk's score, oriented so that positive is better
(the Brier score and total variation enter as walk minus method); purple below the walk (darker further
below, clipped at -25%), gold above it (clipped at +10%), white when the 95% paired bootstrap interval
over clones covers zero; grey where a method run here has no result (the velocity kernels on CellTag-multi
until 2026-12-04, when 147/148 counted its splicing layer from the raw reads; none since); blank where a result cannot exist (the published methods off the test cells,
PRESCIENT's paper on metrics other than Pearson r). PRESCIENT's published values (Yeo et al. 2021,
Pearson r only, own pipeline on all 335 cells) are not paired: they are compared with the walk's range
over its 18 graph settings (out/weinreb_test_scores.csv) and marked with a circle.

From out/mechanism_sim.csv (98) it prints, but does not draw, the gain of the velocity kernel fed the
true velocity at priming 0.2 for a fate signal in the dynamics of 0.25 to 1 (mean over seeds);
102_resolution.py reads that line.

History (2026-12-03): the published test was a figure of its own (101b_fig_published.py, removed), then
a forest panel beside AUROC panels, five-metric summaries, a grid of forest plots (text too small) and a
heatmap of the three lineage data sets with the 18 main methods; this version puts all of it in one map.
Cells that cannot have a result were grey until the same day and are now blank.

Usage: 99b_fig_gain.py <weinreb_test_scores.csv> <weinreb_test_metrics.csv> <mechanism_sim.csv>
       <metrics137.csv> <out.pdf>
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
import figstyle as fs  # noqa: E402

WSC, WMET, SIM, MET, OUT = sys.argv[1:6]
fs.apply()
S = pd.read_csv(SIM)
band = S[(S.priming == 0.2) & (S.delta > 0)].groupby("delta")["vk_minus_ck"].mean()
lo_b, hi_b = band.min(), band.max()

WS = pd.read_csv(WSC).set_index("method")
k_r = WS.loc["cr_conn_n30_p30_d1", "r"]                      # the walk on the test cells, default setting
CONN = [i for i in WS.index if i.startswith("cr_conn_n")]
WALK_PUB = {m: (WS.loc["cr_conn_n30_p30_d1", m], WS.loc[CONN, m].min(), WS.loc[CONN, m].max())
            for m in ("r", "auroc")}
k_r, k_lo, k_hi = WALK_PUB["r"]
# Yeo et al. 2021, mean over five seeds: Pearson r and AUROC; the other three metrics are not published
PRESCIENT_PUB = {"growth": {"pearson": 0.399, "auroc": 0.725}, "none": {"pearson": 0.196, "auroc": 0.601}}

PEARSON_NAME = {"velocity kernel": "CellRank velocity kernel (dynamical)",     # Pearson r rows (126) name the
                "velocity + connectivity": "CellRank velocity + connectivity kernel",   # kernels without the prefix
                "pseudotime kernel": "CellRank pseudotime kernel",
                "real-time kernel": "CellRank real-time kernel",
                "velocity, steady state": "CellRank velocity kernel (steady state)",
                "velocity, stochastic": "CellRank velocity kernel (stochastic)"}
M = pd.read_csv(MET)
M = M[M.group.isin(["panel", "further"])].copy()
M["method"] = M["method"].replace(PEARSON_NAME)
T = pd.read_csv(WMET)
KEY = {"StationaryOT": "snap_statot", "Waddington-OT": "snap_wot", "CoSpar": "snap_cospar_state",
       "moscot": "snap_moscot", "PI-SDE": "snap_pisde", "PRESCIENT": "snap_prescient",
       "OT-CFM": "snap_otcfm_g50k", "SB-CFM": "snap_sbcfm_g50k", "scNODE": "snap_scnode",
       "MIOFlow": "snap_mioflow", "PACE": "snap_pace_fit", "scIMF": "snap_scimf", "USB": "snap_usb",
       "CellRank real-time kernel": "snap_rtk_ub", "CellRank velocity kernel (dynamical)": "cr_velo",
       "CellRank velocity + connectivity kernel": "cr_vkck", "CellRank pseudotime kernel": "cr_pseudo",
       "CellRank velocity kernel (steady state)": "cr_lad_velocity_ss", "CytoTRACE kernel": "cr_cytotrace",
       "Palantir": "snap_palantir", "VIA": "snap_via", "StaVia": "snap_stavia", "PBA": "snap_pba",
       "FateID": "snap_fateid", "held-out clonal estimate": "ref_heldout",
       # added 2026-12-05
       "CellRank velocity kernel (stochastic)": "cr_velo_sto", "veloVI": "cr_velo_velovi",
       "Pyro-Velocity": "cr_velo_pyro", "UniTVelo": "cr_velo_unitvelo", "VeloVAE": "cr_velo_velovae",
       "cellDancer": "cr_velo_celldancer", "dynamo": "cr_velo_dynamo", "scDiffEq": "snap_scdiffeq"}
T["method"] = T["method"].map({v: k for k, v in KEY.items()}).fillna(T["method"])
T["dataset"] = "test"
M = pd.concat([M, T[M.columns.intersection(T.columns)]], ignore_index=True)

PUB = [("held-out clonal estimate", "published: held-out clonal (upper bound)"),
       ("PRESCIENT, weighted", "pub:growth"), ("PRESCIENT, unweighted", "pub:none"),
       ("FateID", "published: FateID"), ("PBA", "published: PBA"), ("Waddington-OT", "published: WOT")]
GROUPS = [("reference, uses the clonal labels", ["held-out clonal estimate"]),
          ("couplings", ["StationaryOT", "Waddington-OT", "CoSpar", "moscot"]),
          ("learned generative models", ["PI-SDE", "PRESCIENT", "OT-CFM", "SB-CFM", "scNODE", "MIOFlow", "PACE",
                                         "scIMF", "USB", "scDiffEq"]),
          ("RNA velocity, through CellRank's velocity kernel",
           ["CellRank velocity kernel (dynamical)", "CellRank velocity kernel (steady state)",
            "CellRank velocity kernel (stochastic)", "veloVI", "Pyro-Velocity", "UniTVelo", "VeloVAE", "cellDancer",
            "dynamo", "CellRank velocity + connectivity kernel"]),
          ("other CellRank kernels", ["CellRank real-time kernel", "CellRank pseudotime kernel", "CytoTRACE kernel"]),
          ("trajectory and fate-bias methods", ["Palantir", "VIA", "StaVia", "PBA", "FateID"])]
SHORT = {"CellRank real-time kernel": "real-time kernel", "CellRank velocity kernel (dynamical)": "scVelo dynamical",
         "CellRank velocity + connectivity kernel": "velocity + connectivity",
         "CellRank pseudotime kernel": "pseudotime kernel",
         "CellRank velocity kernel (steady state)": "scVelo steady state",
         "CellRank velocity kernel (stochastic)": "scVelo stochastic"}
DS = [("test", "LARRY,\npublished test"), ("LARRY", "LARRY"), ("CellTag-multi haematopoiesis", "haematopoiesis"),
      ("CellTag-multi reprogramming", "reprogramming")]
METRICS = [("auroc", "raw", "AUROC"), ("pearson", "raw", "Pearson $r$"), ("brier", "recal", "Brier score"),
           ("accuracy", "recal", "accuracy"), ("tv", "recal", "total variation")]

# ---- rows
AU = M[(M.metric == "auroc") & (M.dataset != "test")].groupby("method").gain.mean()
rows, heads, y = [], [], 0.35                    # rows: (y, label, kind, key)
for g, ms in GROUPS:                             # every method run here, on every data set
    ms = sorted([m for m in ms if m in AU.index], key=lambda m: -AU[m])
    if not ms:
        continue
    y -= 0.35
    heads.append((y, g))
    y -= 1
    for m in ms:
        rows.append((y, SHORT.get(m, m), "run", m))
        y -= 1
y -= 0.35                                        # the published values, test cells only, at the bottom so
y_pub = y                                        # that the key can sit beside them
heads.append((y, "as published (LARRY test cells only)"))
y -= 1
for lab, key in PUB:
    rows.append((y, lab, "pub", key))
    y -= 1
y_bot = y + 0.5

# ---- colours
NEG = [to_rgb("#e7e1ef"), to_rgb("#3f3160")]       # light to dark purple: below the walk
POS = [to_rgb("#f1e6c9"), to_rgb("#86662f")]       # light to dark gold: above the walk
NONE = "#e4e2dd"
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


# ---- figure, drawn at print size with 7-pt text
ROW_IN, HEAD_IN, BOT_IN = 0.112, 0.98, 0.04
H = (0.6 - y_bot) * ROW_IN + HEAD_IN + BOT_IN
fig = plt.figure(figsize=(fs.TEXT, H))
fig.set_layout_engine("none")                     # axes are placed by hand
LEFT = 1.2
ax = fig.add_axes([LEFT / fs.TEXT, BOT_IN / H, 1 - (LEFT + 0.05) / fs.TEXT, 1 - (BOT_IN + HEAD_IN) / H])
GAP = 0.55
xg = [g * (len(METRICS) + GAP) for g in range(len(DS))]
X0, X1 = -0.6, xg[-1] + len(METRICS) - 0.4
UNIT = (fs.TEXT - LEFT - 0.05) / (X1 - X0)       # inches per column


def at(xd, yd):                                   # data coordinates to inches from the lower left
    return LEFT + (xd - X0) * UNIT, BOT_IN + (yd - y_bot) * ROW_IN

missing = []
for g, (ds, dname) in enumerate(DS):
    E = M[M.dataset == ds]
    for k, (met, ver, head) in enumerate(METRICS):
        x = xg[g] + k
        F = E[(E.metric == met) & (E.version == ver)].set_index("method")
        for yy, lab, kind, key in rows:
            mark = False
            if kind == "pub" and (ds != "test" or (key.startswith("pub:") and met not in ("pearson", "auroc"))):
                continue                           # not applicable: published for the test cells only;
            if kind == "pub" and key.startswith("pub:"):   # PRESCIENT's paper gives Pearson r and AUROC
                v = PRESCIENT_PUB[key[4:]][met]
                w, w_lo, w_hi = WALK_PUB["r" if met == "pearson" else "auroc"]
                sep = "below" if v < w_lo else ("above" if v > w_hi else "not separated")
                face, mark = colour_of(100 * (v - w) / w, sep), True
            else:
                face = NONE                        # run here but no result: velocity kernels on
                if key in F.index:                 # CellTag-multi, which has no splicing layer
                    r = F.loc[key]
                    face = colour_of(100 * r.gain / r.walk, r.separated)
                else:
                    missing.append((key, ds, met))
            white = face == (1, 1, 1)
            ax.add_patch(plt.Rectangle((x - 0.42, yy - 0.4), 0.84, 0.8, facecolor=face,
                                       edgecolor=fs.AXIS if white else face, lw=0.5))
            if mark:                               # light ring on a dark cell, dark ring on a light one
                dark = sum(face) / 3 < 0.55
                ax.plot(x, yy, "o", ms=3.0, mfc="none", mec="white" if dark else fs.INK, mew=0.7, zorder=5)
        ax.text(x, 0.75, head, rotation=90, ha="center", va="bottom", fontsize=7, color=fs.INK2)
    ax.text(xg[g] + (len(METRICS) - 1) / 2, 0.75 + 5.6, dname, ha="center", va="bottom", fontsize=7,
            color=fs.INK, linespacing=1.0)
ax.set_xlim(X0, X1)
ax.set_ylim(y_bot, 0.6)
ax.set_xticks([])
ax.set_yticks([r[0] for r in rows])
ax.set_yticklabels([r[1] for r in rows], fontsize=7)
ax.tick_params(axis="y", length=0, pad=3)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)
tr = blended_transform_factory(fig.transFigure, ax.transData)
for yy, g in heads:
    ax.text(0.06 / fs.TEXT, yy, g, transform=tr, ha="left", va="center", fontsize=7, color=fs.MUTED,
            style="italic")

# ---- key, beside the published rows
kx0, ky0 = at(xg[1] - 0.42, y_pub - 2.6)
kx = fig.add_axes([kx0 / fs.TEXT, ky0 / H, 1.55 / fs.TEXT, 0.1 / H])
xs = np.linspace(-NEG_CLIP, POS_CLIP, 351)
kx.imshow([[colour_of(v, "below" if v < 0 else "above") for v in xs]], extent=(-NEG_CLIP, POS_CLIP, 0, 1),
          aspect="auto")
kx.axvline(0, color="white", lw=1.2)
kx.set_yticks([])
kx.set_xticks([-20, -10, 0, 10])
kx.set_xticklabels(["−20%", "−10%", "0", "+10%"], fontsize=7)
kx.tick_params(axis="x", length=2, pad=1.5)
for side in ("top", "right", "left"):
    kx.spines[side].set_visible(False)
kx.spines["bottom"].set_color(fs.AXIS)
kx.text(-NEG_CLIP, 1.3, "below the walk", transform=kx.get_xaxis_transform(), ha="left", va="bottom",
        fontsize=7, color=fs.INK2)
kx.text(POS_CLIP, 1.3, "above", transform=kx.get_xaxis_transform(), ha="right", va="bottom", fontsize=7,
        color=fs.INK2)
fig.text((kx0 + 0.775) / fs.TEXT, (ky0 - 0.3) / H, "difference from the walk, % of its score",
         ha="center", va="top", fontsize=7, color=fs.INK)
sw = [Patch(facecolor="white", edgecolor=fs.AXIS, lw=0.6, label="not separated from the walk")]
if missing:
    velo = all(m.startswith("CellRank velocity") and d.startswith("CellTag") for m, d, _ in missing)
    sw.append(Patch(facecolor=NONE, edgecolor=NONE, lw=0.5,
                    label="no result (no splicing layer)" if velo else "no result"))
sw.append(Line2D([], [], marker="o", ls="", ms=3.4, mfc="none", mec=fs.INK, mew=0.6,
                 label="published, not paired: against the\nwalk's range over 18 graph settings"))
lx0, ly0 = at(xg[2] + 1.0, y_bot)
fig.legend(handles=sw, loc="lower left", bbox_to_anchor=(lx0 / fs.TEXT, ly0 / H), fontsize=7,
           handlelength=1.3, labelspacing=0.35, borderaxespad=0, borderpad=0.2)
fs.save(fig, OUT)
print("cells without a result:", len(missing), sorted({(m, d) for m, d, _ in missing}))
print("walk r on the test cells %.3f, settings %.3f to %.3f" % (k_r, k_lo, k_hi))
print("band %.3f-%.3f; wrote %s" % (lo_b, hi_b, OUT))
