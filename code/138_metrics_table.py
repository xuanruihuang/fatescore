"""LaTeX tables for the five metrics (main text tab:metrics, appendix tab:metricsds), from 137_metrics.py.

Added 2026-12-02. Counts of the 78 method--data set pairs (48 until 2026-12-04, 54 until 2026-12-05) below the walk, not separated from it and above
it, for each metric (main versions: AUROC and Pearson r as they are, Brier score, accuracy and total
variation after recalibration), overall (main text) and by data set with the raw versions (appendix).
Pasted into main.tex unchanged.

Usage: 138_metrics_table.py <metrics137.csv> <out.tex>
"""
import sys

import pandas as pd

R = pd.read_csv(sys.argv[1])
R = R[R.group == "panel"] if "group" in R else R[~R.method.str.startswith("kernel, other")]
B = chr(92)
ORDER = [("auroc", "raw", "AUROC (clones)", "this paper"),
         ("pearson", "raw", "Pearson $r$ (cells)", "Weinreb, PRESCIENT, Chreode, LIFT"),
         ("brier", "recal", "Brier score", "LineageFlow"),
         ("accuracy", "recal", "accuracy", "MultistageOT"),
         ("tv", "recal", "total variation", "MultistageOT")]
SETS = [("LARRY", "LARRY"), ("CellTag-multi haematopoiesis", "haem."), ("CellTag-multi reprogramming", "reprog.")]


def counts(x):
    c = x.separated.value_counts()
    return int(c.get("below", 0)), int(c.get("not separated", 0)), int(c.get("above", 0))


L = ["% main text: tab:metrics", B + "begin{tabular}{@{}lrrrr@{}}", B + "toprule",
     "metric & below & n.s. & above & above, Holm " + B + B, B + "midrule"]
for m, v, name, who in ORDER:
    x = R[(R.metric == m) & (R.version == v)]
    assert len(x) == 78, (m, v, len(x))
    b, n, a = counts(x)
    ah = int(((x.separated == "above") & (x.p_holm < 0.05)).sum())
    L.append("%s & $%d$ & $%d$ & $%d$ & $%d$ %s%s" % (name, b, n, a, ah, B, B))
L += [B + "bottomrule", B + "end{tabular}", ""]

L += ["% appendix: tab:metricsds (below / not separated / above, by data set)",
      B + "begin{tabular}{@{}llccc@{}}", B + "toprule",
      "metric & version & " + " & ".join(s for _, s in SETS) + " " + B + B, B + "midrule"]
for m, _, name, _ in ORDER:
    for v in (["raw"] if m in ("auroc", "pearson") else ["recal", "raw"]):
        cells = []
        for ds, _ in SETS:
            b, n, a = counts(R[(R.metric == m) & (R.version == v) & (R.dataset == ds)])
            cells.append("%d / %d / %d" % (b, n, a))
        L.append("%s & %s & %s %s%s" % (name, "recalibrated" if v == "recal" else "as given", " & ".join(cells), B, B))
L += [B + "bottomrule", B + "end{tabular}", ""]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(L))
print("\n".join(L))
