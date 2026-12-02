"""Task definitions in numbers (paper Appendix G): cells and clones of each task, ties, the clones that
enter only one of the two LARRY tasks, the six-fate composition, and task cells that are themselves
annotated mature on the early day.

Usage: 129_task_counts.py <root>   (reads <root>/out/d2_labels.tsv, out/feat_ctm/labels.tsv, out/feat_ctr/labels.tsv)
"""
import os
import sys

import pandas as pd

ROOT = os.path.abspath(sys.argv[1])
T = pd.read_csv(os.path.join(ROOT, "out", "d2_labels.tsv"), sep="\t")
a = (T.n_sis >= 3) & T.dom.isin(["Neutrophil", "Monocyte"])
p = (T.n_neu_mono >= 3) & T.f_neu.notna()
print("LARRY AUROC task: %d cells, %d clones" % (a.sum(), T.loc[a, "clone"].nunique()))
print("LARRY Pearson task: %d cells, %d clones" % (p.sum(), T.loc[p, "clone"].nunique()))
ca, cp = set(T.loc[a, "clone"]), set(T.loc[p, "clone"])
print("clones only in the Pearson task: %d %s; only in the AUROC task: %d" % (
    len(cp - ca), T[T.clone.isin(cp - ca)].groupby("clone").dom.first().value_counts().to_dict(), len(ca - cp)))
g = T.loc[a].groupby("clone").first()
print("AUROC-task clones with as many neutrophil as monocyte sisters (counted neutrophil): %d"
      % int((g.n_neu == g.n_mono).sum()))
six = ["Neutrophil", "Monocyte", "Baso", "Meg", "Mast", "Erythroid"]
m6 = (T.n_sis >= 3) & T.dom.isin(six)
print("six-fate task: %d clones %s" % (T.loc[m6, "clone"].nunique(),
                                      T.loc[m6].groupby("clone").dom.first().value_counts().to_dict()))
print("AUROC-task cells annotated on day 2: %s" % T.loc[a, "state_d2"].value_counts().to_dict())
for name, sub, pos in (("haematopoiesis", "feat_ctm", "Mono"), ("reprogramming", "feat_ctr", "reprogramming")):
    L = pd.read_csv(os.path.join(ROOT, "out", sub, "labels.tsv"), sep="\t")
    t = L.n_mature >= 3
    c = L.loc[t].groupby("clone").first()
    print("CellTag-multi %s task: %d cells, %d clones, %d %s-dominated; target values %s" % (
        name, t.sum(), len(c), int((c.dom == pos).sum()), pos,
        sorted(L.loc[t, "f_" + pos.lower()].round(3).unique())[:5]))
