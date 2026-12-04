"""LaTeX tables for the appendix "Further methods and controls" (main.tex, app:further).

Reads the outputs of 123_score_families.py (families_scores.csv, families_pairs.csv) and
124_multistage_metrics.py (multistage_metrics.csv) and writes further_tables.tex, which is pasted
into main.tex unchanged. Gains use the stored reference walk, as every other table of the paper.

With a third argument, metrics137.csv (137_metrics.py), Table 8 also lists PBA, FateID and the held-out
clonal estimate (145, 146; added 2026-12-03), scored as in Figure 2 (its own bootstrap draws).

Usage: 125_further_tables.py <dir with the csv files> <out.tex> [<metrics137.csv>]
"""
import csv
import os
import sys

D, OUT = sys.argv[1], sys.argv[2]
SETS = ["LARRY", "CellTag-multi haematopoiesis", "CellTag-multi reprogramming"]


def rd(name):
    return list(csv.DictReader(open(os.path.join(D, name), encoding="utf-8")))


def n(x, d=3):
    v = round(float(x), d)
    if v == 0:
        v = 0.0  # no negative zero
    return "$%.*f$" % (d, v)


def ci(g, lo, hi):
    return "%s [%s, %s]" % (n(g), n(lo), n(hi))


S = {(r["dataset"], r["predictor"]): r for r in rd("families_scores.csv")}
P = {(r["dataset"], r["method"], r["control"]): r for r in rd("families_pairs.csv")}
M = rd("multistage_metrics.csv")

rows = [
    ("CytoTRACE kernel", "cr_cytotrace"),
    ("CytoTRACE kernel, hard scheme", "cr_cytotrace_hard"),
    ("Palantir", "snap_palantir"),
    ("VIA", "snap_via"),
    ("StaVia", "snap_stavia"),
    (r"\emph{Orderings in the same kernel}", None),
    ("shuffled CytoTRACE ordering", "cr_ct_shuffled"),
    ("genes per cell", "cr_ct_gec"),
    ("sampling day", "cr_ct_day"),
    (r"\emph{Learned models without the real days}", None),
    ("OT-CFM, shuffled days", "snap_otcfm_g50k_shufday"),
    ("SB-CFM, shuffled days", "snap_sbcfm_g50k_shufday"),
    ("no motion (classified where it stands)", "snap_nomotion"),
]
L = []
L.append(r"\begin{table}[h]")
L.append(r"\centering")
L.append(r"\scriptsize")
L.append(r"\setlength{\tabcolsep}{2.5pt}")
L.append(r"\caption{Further methods and controls: clone-level AUROC and gain over the walk "
         r"(95\%% paired bootstrap over clones). Walk: %s, %s and %s.}"
         % tuple(n(S[(s, "cr_ct_day")]["walk"]) for s in SETS))
L.append(r"\label{tab:further}")
L.append(r"\begin{tabular}{@{}lrlrlrl@{}}")
L.append(r"\toprule")
L.append(r" & \multicolumn{2}{c}{LARRY} & \multicolumn{2}{c}{CellTag-multi haem.} & "
         r"\multicolumn{2}{c}{CellTag-multi reprog.} \\")
L.append(r" & AUROC & gain & AUROC & gain & AUROC & gain \\")
L.append(r"\midrule")
for lab, key in rows:
    if key is None:
        L.append(r"\multicolumn{7}{@{}l}{%s} \\" % lab)
        continue
    cells = []
    for s in SETS:
        r = S[(s, key)]
        cells += [n(r["auroc"]), ci(r["gain"], r["lo"], r["hi"])]
    L.append("%s & %s \\\\" % (lab, " & ".join(cells)))
if len(sys.argv) > 3:                     # PBA, FateID and the held-out clonal estimate, from 137
    A = {(r["dataset"], r["method"]): r for r in csv.DictReader(open(sys.argv[3], encoding="utf-8"))
         if r["metric"] == "auroc"}
    L.append(r"\multicolumn{7}{@{}l}{\emph{The published benchmark's methods, run here (scored as in "
             r"Fig.~\ref{fig:gain})}} \\")
    for lab, key in (("PBA", "PBA"), ("FateID", "FateID"),
                     ("held-out clonal estimate (uses the clonal labels)", "held-out clonal estimate")):
        cells = []
        for s in SETS:
            r = A[(s, key)]
            cells += [n(r["value"]), ci(r["gain"], r["lo"], r["hi"])]
        L.append("%s & %s \\\\" % (lab, " & ".join(cells)))
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{table}")
L.append("")

pairs = [
    ("CytoTRACE minus shuffled ordering", "cr_cytotrace", "cr_ct_shuffled"),
    ("CytoTRACE minus sampling-day ordering", "cr_cytotrace", "cr_ct_day"),
    ("OT-CFM, real minus shuffled days", "snap_otcfm_g50k", "snap_otcfm_g50k_shufday"),
    ("SB-CFM, real minus shuffled days", "snap_sbcfm_g50k", "snap_sbcfm_g50k_shufday"),
    ("OT-CFM, shuffled days minus no motion", "snap_otcfm_g50k_shufday", "snap_nomotion"),
    ("SB-CFM, shuffled days minus no motion", "snap_sbcfm_g50k_shufday", "snap_nomotion"),
]
L.append(r"\begin{table}[h]")
L.append(r"\centering")
L.append(r"\footnotesize")
L.append(r"\setlength{\tabcolsep}{4pt}")
L.append(r"\caption{Direct contrasts on the same clones (AUROC difference, 95\% paired bootstrap). "
         r"No motion: the early cell classified where it stands.}")
L.append(r"\label{tab:contrasts}")
L.append(r"\begin{tabular}{@{}llll@{}}")
L.append(r"\toprule")
L.append(r" & LARRY & CellTag-multi haem. & CellTag-multi reprog. \\")
L.append(r"\midrule")
for lab, a, b in pairs:
    cells = [ci(P[(s, a, b)]["diff"], P[(s, a, b)]["lo"], P[(s, a, b)]["hi"]) for s in SETS]
    L.append("%s & %s \\\\" % (lab, " & ".join(cells)))
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{table}")
L.append("")

walk = [r for r in M if r["method"] == "Walk"][0]
L.append(r"\begin{table}[h]")
L.append(r"\centering")
L.append(r"\footnotesize")
L.append(r"\caption{MultistageOT's metrics on the 771 six-fate LARRY clones: accuracy for the dominant "
         r"fate (raw and after cross-fitted recalibration) and total variation from the sisters' "
         r"distribution over fates after recalibration (lower is better). Differences from the walk "
         r"with 95\%% paired bootstrap over clones. Walk: raw accuracy %s, recalibrated %s, total "
         r"variation %s.}" % (n(walk["acc_raw"]), n(walk["acc_recal"]), n(walk["tv_recal"])))
L.append(r"\setlength{\tabcolsep}{3pt}")
L.append(r"\label{tab:multistage}")
L.append(r"\begin{tabular}{@{}lrlll@{}}")
L.append(r"\toprule")
L.append(r" & accuracy, raw & raw $-$ walk & recalibrated $-$ walk & total variation $-$ walk \\")
L.append(r"\midrule")
for r in M:
    if r["method"] == "Walk":
        continue
    L.append("%s & %s & %s & %s & %s \\\\" % (
        r["method"].replace("CellRank ", ""), n(r["acc_raw"]),
        ci(r["acc_raw_minus_walk"], r["acc_raw_lo"], r["acc_raw_hi"]),
        ci(r["acc_recal_minus_walk"], r["acc_recal_lo"], r["acc_recal_hi"]),
        ci(r["tv_recal_minus_walk"], r["tv_recal_lo"], r["tv_recal_hi"])))
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
L.append(r"\end{table}")
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("wrote", OUT)
