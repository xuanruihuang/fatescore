"""Every number the paper cites about what takes a field without dynamics below the walk.

Added 2026-12-02. Reads the outputs of 130_ladder_axis.py, 132_below_walk.py, 133_sim_no_forward.py,
134_kernel_cost.py and 135_sim_softmax.py and prints the values used in Section 4 ("A field without
dynamics costs the walk"), Section 5 ("What takes a method below the walk"), the contributions and
Appendix C ("What a field without dynamics costs").

Usage: 136_mechanism_numbers.py <dir with ladder_axis130.csv, below_walk132.csv, sim_no_forward133.csv,
       kernel_cost134.csv, sim_softmax135.csv>
"""
import os
import sys

import pandas as pd

D = sys.argv[1]
r = lambda name: pd.read_csv(os.path.join(D, name))
a130, b132, s133, k134, s135 = (r("ladder_axis130.csv"), r("below_walk132.csv"), r("sim_no_forward133.csv"),
                                r("kernel_cost134.csv"), r("sim_softmax135.csv"))

walk = b132.loc[b132.field == "walk", "auroc"].item()
print("LARRY object of the ladder: walk %.3f" % walk)
g = b132.set_index("field")
for f in ("decay", "pull_to_centre", "shared_decay", "push_from_centre", "steady", "steady_without_pull",
          "shuffled_without_noise"):
    print("  %-24s gain %+.3f [%.3f, %.3f]  neu+mono mass %.2f  day drift %+.3f" % (
        f, g.loc[f, "gain"], g.loc[f, "lo"], g.loc[f, "hi"], g.loc[f, "mass_neu_mono"], g.loc[f, "day_drift"]))
print("  walk neu+mono mass %.2f" % g.loc["walk", "mass_neu_mono"])
for stem in ("shuffled_s", "shuffled_noise_s"):
    x = b132[b132.field.str.startswith(stem) & b132.field.str[len(stem):].str.isdigit()]
    print("  %-17s 5 permutations: AUROC %.3f to %.3f, gain %+.3f to %+.3f" % (
        stem, x.auroc.min(), x.auroc.max(), x.gain.max(), x.gain.min()))
for f in ("shuffled_mean_of_5_seeds", "shuffled_noise_mean_of_5_seeds"):
    print("  %-30s gain %+.3f [%.3f, %.3f]" % (f, g.loc[f, "gain"], g.loc[f, "lo"], g.loc[f, "hi"]))

print("Global neutrophil-minus-monocyte axis removed (130):")
for f in ("decay", "steady", "shuffled"):
    x = a130[a130.field == f].set_index("debiased")
    print("  %-9s %+.3f -> %+.3f" % (f, x.loc[False, "gain"], x.loc[True, "gain"]))

print("Softmax scale on LARRY (134):")
k = k134.set_index("field")
print("  uniform weights gain %+.3f [%.3f, %.3f]" % (k.loc["uniform_weights", "gain"], k.loc["uniform_weights", "lo"],
                                                   k.loc["uniform_weights", "hi"]))
for m in ("x0.25", "x0.5", "auto", "x2"):
    n = k134[k134.field.str.startswith("noise_s") & k134.field.str.endswith("@" + m)]
    st = k.loc["steady@" + m, "gain"]
    print("  scale %-5s noise gain %+.3f to %+.3f (mean %+.3f), largest transition %.2f; steady state %+.3f" % (
        m, n.gain.max(), n.gain.min(), n.gain.mean(), n.mean_max_transition.mean(), st))

print("Simulation, fields with no forward component (133; mean over seeds, then range over primings/deltas):")
s = s133.groupby(["priming", "delta", "field"]).vk_minus_ck.mean().reset_index()
n_rows = s133.groupby(["priming", "delta", "field"]).size()
print("  rows per cell: %d-%d (complete: 3)" % (n_rows.min(), n_rows.max()))
for f in ("true", "permuted", "forward_only", "true_plus_decay", "decay_only", "pull_to_centre", "noise", "reversed"):
    x = s[s.field == f]
    print("  %-16s %s" % (f, ", ".join("p%.1f d%.1f %+.3f" % (p, d, v) for p, d, v in
                                        zip(x.priming, x.delta, x.vk_minus_ck))))

print("Simulation, softmax scale (135; priming 0.2):")
s = s135[s135.delta == 0.0].groupby(["field", "scale_multiple"])[["vk_minus_ck", "mean_max_transition"]].mean()
for (f, m), row in s.iterrows():
    print("  %-9s x%-5g gain %+.3f  largest transition %.2f" % (f, m, row.vk_minus_ck, row.mean_max_transition))
