"""The settings chosen by distribution fit alone (paper Appendix B), recomputed from the run logs.

OT-CFM and SB-CFM on LARRY: four variants of 94_flow_matching_fate.py (logs/run94v.sh), read from
logs/94_<tag>.log (one fit line per model and seed: W2 of simulated against real cells of each later
day). Tags: g (global scale, sigma 0.1, 20,000 steps), p (per-component scale), gs5 (global scale,
sigma 0.5), g50k (global scale, 50,000 steps). PACE: its two scRNA presets per data set
(out/feat_*/snap_pace_run_log.json, snap_pace_ipsc_run_log.json). USB: its growth scale 10 or 15
(out/feat_*/snap_usb_run_log.json, delta_fits). For each, the mean W2 over later days (and seeds) and
the setting with the lowest one.

Usage: 131_fit_choice.py <root>
"""
import ast
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.abspath(sys.argv[1])
TAGS = {"g": "global scale, sigma 0.1, 20,000 steps", "p": "per-component scale, 20,000 steps",
        "gs5": "global scale, sigma 0.5, 20,000 steps", "g50k": "global scale, sigma 0.1, 50,000 steps"}
pat = re.compile(r"(otcfm|sbcfm) seed (\d+) fit \(W2\): (\{.*\})")
fits = {}
for tag in TAGS:
    for line in open(os.path.join(ROOT, "logs", "94_%s.log" % tag), encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if m:
            d = ast.literal_eval(m.group(3))
            fits.setdefault((m.group(1), tag), []).append(np.mean(list(d.values())))
print("OT-CFM and SB-CFM on LARRY, mean W2 over days 4 and 6 and seeds:")
for model in ("otcfm", "sbcfm"):
    row = {t: np.mean(fits[(model, t)]) for t in TAGS if (model, t) in fits}
    for t, v in row.items():
        print("  %s %-5s %.3f  (%d seeds; %s)" % (model, t, v, len(fits[(model, t)]), TAGS[t]))
    print("  %s best: %s" % (model, min(row, key=row.get)))
for ds, sub in (("LARRY", "feat_all"), ("haematopoiesis", "feat_ctm"), ("reprogramming", "feat_ctr")):
    pr = {}
    for f in ("snap_pace_run_log.json", "snap_pace_ipsc_run_log.json"):
        L = json.load(open(os.path.join(ROOT, "out", sub, f)))
        pr[L["preset"]] = np.mean([v for k, v in L["fit"].items() if k.startswith("sim_")])
    print("PACE %s: %s; best %s" % (ds, {k: round(v, 3) for k, v in pr.items()}, min(pr, key=pr.get)))
    L = json.load(open(os.path.join(ROOT, "out", sub, "snap_usb_run_log.json")))
    uf = {k: np.mean([v for kk, v in d.items() if kk.startswith("sim_")]) for k, d in L["delta_fits"].items()}
    print("USB %s: %s; chosen %s" % (ds, {k: round(v, 3) for k, v in uf.items()}, L["delta"]))
