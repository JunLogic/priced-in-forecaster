import sys, json
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import implied.demos as wx
out = sys.argv[1]
res = {"aramco": wx.example_aramco(600), "taiwan": wx.example_taiwan(600)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
ink, accent, muted = "#1f2937", "#2563eb", "#9ca3af"
def panel(ax, r, title, override=None, xmax=None):
    s = r.samples
    bins = np.linspace(0, xmax or max(s.max()*1.05, 0.05), 40)
    ax.hist(s, bins=bins, color=accent, alpha=0.75, label="base case")
    if override is not None:
        ax.hist(override.samples, bins=bins, histtype="step", color=ink, lw=1.2, label="analyst override")
    lo, hi = r.quantiles[0.05], r.quantiles[0.95]
    ax.axvline(r.central, color=ink, lw=1, ls="--")
    ax.axvspan(lo, hi, color=muted, alpha=0.18, lw=0)
    if r.bounds is not None and r.bounds.upper < 0.999:
        ax.axvline(r.bounds.upper, color="#b91c1c", lw=1, ls=":")
        ax.text(r.bounds.upper, ax.get_ylim()[1]*0.9, " market-forced\n upper bound", color="#b91c1c", fontsize=7, va="top")
    ax.set_title(title, fontsize=9, loc="left", color=ink)
    ax.set_xlabel("estimated probability"); ax.set_yticks([])
panel(axes[0], wx.SAMPLES["aramco"], "Aramco quarterly loss (illustrative)", xmax=0.08)
panel(axes[1], wx.SAMPLES["taiwan"], "Taiwan 'self-reliant deterrence' proxy", override=wx.SAMPLES["taiwan_override"], xmax=1.0)
axes[1].legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.75))
fig.tight_layout()
fig.savefig(out + "/fig_distributions.pdf")
json.dump(res, open(out + "/fig_numbers.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
