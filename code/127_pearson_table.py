"""LaTeX table of the Pearson-r scoring (main.tex, Appendix "Scoring tool and statistics").

Reads pearson_gain.csv (126_pearson.py) and writes pearson_table.tex, pasted into main.tex unchanged.

Usage: 127_pearson_table.py <pearson_gain.csv> <out.tex>
"""
import csv
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
BS = chr(92)
EOL = " " + BS + BS
SETS = ["LARRY", "CellTag-multi haematopoiesis", "CellTag-multi reprogramming"]
ORDER = ["StationaryOT", "Waddington-OT", "CoSpar", "moscot", "PI-SDE", "PRESCIENT", "OT-CFM", "SB-CFM",
         "scNODE", "MIOFlow", "PACE", "scIMF", "USB", "scDiffEq", "velocity kernel", "velocity, steady state",
         "velocity, stochastic", "veloVI", "Pyro-Velocity", "UniTVelo", "VeloVAE", "cellDancer", "dynamo",
         "velocity + connectivity", "real-time kernel", "pseudotime kernel"]   # by family; eight added 2026-12-05
SHOW = {"velocity kernel": "scVelo dynamical", "velocity, steady state": "scVelo steady state",
        "velocity, stochastic": "scVelo stochastic"}   # the velocity kernel's rows named by their velocities
FURTHER = ["CytoTRACE kernel", "Palantir", "VIA", "StaVia", "PBA", "FateID"]   # last two: 145, 146 (2026-12-03)
REFERENCE = ["held-out clonal estimate"]                                       # 145; uses the clonal labels
R = {(r["dataset"], r["method"]): r for r in csv.DictReader(open(SRC, encoding="utf-8"))}


def n(x, d=3):
    v = round(float(x), d)
    if v == 0:
        v = 0.0
    return "$%.*f$" % (d, v)


def row(lab):
    cells = []
    for s in SETS:
        r = R.get((s, lab))
        cells += [n(r["r"]), "%s [%s, %s]" % (n(r["gain"]), n(r["lo"]), n(r["hi"]))] if r else ["--", ""]
    return "%s & %s%s" % (SHOW.get(lab, lab), " & ".join(cells), EOL)


w = [R[(s, "StationaryOT")] for s in SETS]
L = [BS + "begin{table}[h]", BS + "centering", BS + "scriptsize", BS + "setlength{" + BS + "tabcolsep}{2.5pt}"]
L.append(BS + ("caption{Pearson $r$ between each early cell's prediction and its clone's observed share of the "
         "positive fate, and its gain over the walk (95" + BS + "%% paired bootstrap over clones). Cells and "
         "clones: %d and %d (LARRY; at least three neutrophil or monocyte sisters, the published "
         "continuous task), %d and %d, %d and %d. Walk: %s, %s and %s; over its 18 graph settings "
         "%s--%s, %s--%s and %s--%s.}" % (
             int(w[0]["n_cells"]), int(w[0]["n_clones"]), int(w[1]["n_cells"]), int(w[1]["n_clones"]),
             int(w[2]["n_cells"]), int(w[2]["n_clones"]), n(w[0]["walk_r"]), n(w[1]["walk_r"]),
             n(w[2]["walk_r"]), n(w[0]["walk_min"]), n(w[0]["walk_max"]), n(w[1]["walk_min"]),
             n(w[1]["walk_max"]), n(w[2]["walk_min"]), n(w[2]["walk_max"]))))
L.append(BS + "label{tab:pearson}")
L.append(BS + "begin{tabular}{@{}lrlrlrl@{}}")
L.append(BS + "toprule")
L.append(" & " + BS + "multicolumn{2}{c}{LARRY} & " + BS + "multicolumn{2}{c}{CellTag-multi haem.} & "
         + BS + "multicolumn{2}{c}{CellTag-multi reprog.}" + EOL)
L.append(" & $r$ & gain & $r$ & gain & $r$ & gain" + EOL)
L.append(BS + "midrule")
L += [row(m) for m in ORDER]
L.append(BS + "multicolumn{7}{@{}l}{" + BS + "emph{Further methods (Appendix~" + BS + "ref{app:further})}}" + EOL)
L += [row(m) for m in FURTHER]
L.append(BS + "multicolumn{7}{@{}l}{" + BS + "emph{Reference that uses the clonal labels}}" + EOL)
L += [row(m) for m in REFERENCE if any((s_, m) in R for s_ in SETS)]
L += [BS + "bottomrule", BS + "end{tabular}", BS + "end{table}"]
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("wrote", OUT)
