import json, sys
import os, sys as _sys; _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from implied.eval import make_universe, selectors_for, compare_selectors, paired_bootstrap
out = sys.argv[1]
res = {}
for n in (150, 300):
    u = make_universe(n_markets=n, n_factors=10, seed=0)
    sel = selectors_for(u, seed=1)
    end = lambda t: u.start + int(u.days * 0.8) * 86400
    r = compare_selectors(u.store, u.ids[:n], sel, k=10, end=end)
    per = r["per_target"]
    sem, lex = np.clip(per["semantic (simulated LLM)"], -1, 1), np.clip(per["lexical tf-idf"], -1, 1)
    res[n] = {"n_targets": r["n_targets"], "median": r["median_r2"], "vs_random": {k: str(v) for k, v in r["vs_random"].items()},
              "sem_vs_lex": str(paired_bootstrap(sem, lex)), "per": {k: list(map(float, v)) for k, v in per.items()}}
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "per"} for k, v in res.items()}, open(out + "/e1_results.json", "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per"} for k, v in res.items()}, indent=1))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.2, 2.5))
names = ["oracle", "semantic (simulated LLM)", "lexical tf-idf", "random"]
data = [np.clip(res[300]["per"][n], -1, 1) for n in names]
bp = ax.boxplot(data, orientation="horizontal", tick_labels=["oracle (true loadings)", "semantic (simulated LLM)", "lexical TF-IDF", "random"],
                showfliers=False, whis=(5, 95), widths=0.55, patch_artist=True, medianprops=dict(color="#1f2937", lw=1.4))
for patch, c in zip(bp["boxes"], ["#1d4ed8", "#3b82f6", "#93c5fd", "#d1d5db"]):
    patch.set_facecolor(c); patch.set_edgecolor("#1f2937"); patch.set_linewidth(0.6)
ax.axvline(0, color="#9ca3af", lw=0.8, ls="--")
ax.invert_yaxis()
ax.set_xlabel("out-of-sample R² of daily logit changes (per target, clipped to [−1, 1])")
fig.tight_layout(); fig.savefig(out + "/fig_e1.pdf")
