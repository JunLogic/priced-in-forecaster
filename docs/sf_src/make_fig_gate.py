"""Figure for the spec from real_gate.json.   python docs/sf_src/make_fig_gate.py docs/sf_src/out"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
G = json.load(open(os.path.join(out, "real_gate.json")))
R = G["results"]["non-sports"]
nr = R["random"]["n"]
order = [f"{m}/{s}" for m in ("masked", "forecast", "resolve") for s in ("ladder", "siblings", "isolated", "hidden-event")]
groups = [g for g in order if g in R["heuristic"]["raw"] and R["heuristic"]["raw"][g]["n"] >= 10]
short = {"ladder": "ladder", "siblings": "siblings", "isolated": "isolated", "hidden-event": "hidden"}
labels = [short[g.split("/")[1]] for g in groups]
series = [("heuristic (single spec)", "heuristic", "single", "#1d4ed8"),
          (f"random specs, ensemble of {nr}", "random", "ensemble", "#93c5fd"),
          ("headroom: oracle − null oracle", "random", "headroom", "#047857")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.4, 3.1))
x = np.arange(len(groups), dtype=float)
# gaps between modes
modes = [g.split("/")[0] for g in groups]
for i in range(1, len(groups)):
    if modes[i] != modes[i - 1]:
        x[i:] += 0.6
wd = 0.26
for j, (lab, pol, key, col) in enumerate(series):
    v = [R[pol]["raw"][g][key] for g in groups]
    m = np.array([a[0] for a in v]); lo = np.array([a[1] for a in v]); hi = np.array([a[2] for a in v])
    ax.bar(x + (j - 1) * wd, m, wd, color=col, label=lab, edgecolor="#1f2937", linewidth=0.4)
    ax.errorbar(x + (j - 1) * wd, m, yerr=[m - lo, hi - m], fmt="none", ecolor="#1f2937", lw=0.7, capsize=1.5)
ax.axhline(0, color="#6b7280", lw=0.8)
ax.set_xticks(x, labels)
for md in ("masked", "forecast", "resolve"):
    xs = [x[i] for i, g in enumerate(groups) if g.startswith(md)]
    if xs:
        ax.text(np.mean(xs), -0.12, {"masked": "MASKED (target hidden)", "forecast": "FORECAST (7 days)",
                                     "resolve": "RESOLVE (outcome)"}[md], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color="#374151", fontweight="bold")
ax.set_ylabel("KL improvement over baseline")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.subplots_adjust(bottom=0.22, top=0.88, left=0.09, right=0.99)
fig.savefig(os.path.join(out, "fig_gate.pdf"))
print("ok")
