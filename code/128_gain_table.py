"""LaTeX table of the method-data set AUROC gains of Fig. 2 (main.tex, Appendix "Scoring tool and statistics").

Reads out/calibrated_table.csv (99_calibrated_table.py) and writes gain_table.tex, pasted into main.tex
unchanged, so that the counts in the text (below, not separated, minimum detectable differences) can
be checked from numbers rather than from the figure. Also prints the counts.

Usage: 128_gain_table.py <calibrated_table.csv> <out.tex>
"""
import csv
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
BS = chr(92)
EOL = " " + BS + BS
SETS = ["LARRY", "CellTag-multi haematopoiesis", "CellTag-multi reprogramming"]
ORDER = [("StationaryOT", "StationaryOT"), ("Waddington-OT", "Waddington-OT"), ("CoSpar", "CoSpar"),
         ("moscot", "moscot"), ("PI-SDE", "PI-SDE"), ("PRESCIENT", "PRESCIENT"), ("OT-CFM", "OT-CFM"),
         ("SB-CFM", "SB-CFM"), ("scNODE", "scNODE"), ("MIOFlow", "MIOFlow"), ("PACE", "PACE"),
         ("scIMF", "scIMF"), ("USB", "USB"), ("scDiffEq", "scDiffEq"),
         # RNA velocity, each through CellRank's velocity kernel (all but the first three added 2026-12-05)
         ("CellRank velocity kernel (dynamical)", "scVelo dynamical"),
         ("CellRank velocity kernel (steady state)", "scVelo steady state"),
         ("CellRank velocity kernel (stochastic)", "scVelo stochastic"),
         ("veloVI", "veloVI"), ("Pyro-Velocity", "Pyro-Velocity"), ("UniTVelo", "UniTVelo"),
         ("VeloVAE", "VeloVAE"), ("cellDancer", "cellDancer"), ("dynamo", "dynamo"),
         ("CellRank velocity + connectivity kernel", "velocity + connectivity"),
         ("CellRank real-time kernel", "real-time kernel"),
         ("CellRank pseudotime kernel", "pseudotime kernel")]
R = {(r["dataset"], r["method"]): r for r in csv.DictReader(open(SRC, encoding="utf-8"))}
assert len(R) == 3 * len(ORDER) and all(m in [k[1] for k in R] for m, _ in ORDER), (len(R), 3 * len(ORDER))


def n(x, d=3):
    v = round(float(x), d)
    if v == 0:
        v = 0.0
    return "$%.*f$" % (d, v)


rows = []
for key, lab in ORDER:
    cells = []
    for s in SETS:
        r = R.get((s, key))
        cells += ([n(r["auroc_clone"]), "%s [%s, %s]" % (n(r["gain"]), n(r["lo"]), n(r["hi"])), n(r["mdd"])]
                  if r else ["--", "", ""])
    rows.append("%s & %s%s" % (lab, " & ".join(cells), EOL))
w = [next(r for (s, _), r in R.items() if s == ds) for ds in SETS]
L = [BS + "begin{table}[h]", BS + "centering", BS + "scriptsize", BS + "setlength{" + BS + "tabcolsep}{2pt}"]
# the closing sentence only while some pair has no result (the velocity kernels on CellTag-multi until their
# splicing layer was counted from the raw reads, 147/148, 2026-12-04)
missing = sum(1 for key, _ in ORDER for s in SETS if (s, key) not in R)
tail = (" Velocity kernels need a splicing layer, which the deposited CellTag-multi matrices lack." if missing else "")
L.append(BS + ("caption{The %d method--data set pairs of Fig.~" + BS + "ref{fig:gain}: clone-level AUROC, gain over "
         "the walk (95" + BS + "%% paired bootstrap over clones) and minimum detectable difference (MDD). "
         "Walk: %s, %s and %s; over its 18 graph settings %s--%s, %s--%s and %s--%s.%s}") % (
             len(R), n(w[0]["kernel_auroc"]), n(w[1]["kernel_auroc"]), n(w[2]["kernel_auroc"]),
             n(w[0]["kernel_min"]), n(w[0]["kernel_max"]), n(w[1]["kernel_min"]), n(w[1]["kernel_max"]),
             n(w[2]["kernel_min"]), n(w[2]["kernel_max"]), tail))
L.append(BS + "label{tab:gain}")
L.append(BS + "begin{tabular}{@{}lrlrrlrrlr@{}}")
L.append(BS + "toprule")
L.append(" & " + BS + "multicolumn{3}{c}{LARRY} & " + BS + "multicolumn{3}{c}{CellTag-multi haem.} & "
         + BS + "multicolumn{3}{c}{CellTag-multi reprog.}" + EOL)
L.append(" & AUROC & gain & MDD & AUROC & gain & MDD & AUROC & gain & MDD" + EOL)
L.append(BS + "midrule")
L += rows
L += [BS + "bottomrule", BS + "end{tabular}", BS + "end{table}"]
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
v = list(R.values())
print("wrote", OUT)
print("pairs %d; below %d; not separated %d; above %d" % (
    len(v), sum(r["separated"] == "below" for r in v), sum(r["separated"] == "not separated" for r in v),
    sum(r["separated"] == "above" for r in v)))
md = [float(r["mdd"]) for r in v]
print("MDD %.3f-%.3f; resolve 0.05: %d; resolve 0.10: %d" % (min(md), max(md), sum(m <= 0.05 for m in md),
                                                          sum(m <= 0.10 for m in md)))
