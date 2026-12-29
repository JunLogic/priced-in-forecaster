"""Print the markdown tables of docs/build/DATA_AUDIT.md from eval/audit/*.json (no computation)."""
import json
from pathlib import Path

E = Path(__file__).resolve().parents[2] / "eval" / "audit"
J = lambda n: json.load(open(E / n, encoding="utf-8"))  # noqa: E731
G = ("overall", "siblings+hidden-event", "ladder", "siblings", "isolated", "hidden-event")
f = lambda c, nd=3: f"{c['mean']:+.{nd}f} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}]"  # noqa: E731

q = J("q1_q3.json")
print("## Q2 families")
for g, v in q["q2"]["families"].items():
    print(f"| {g} | {v['n']} | " + ", ".join(f"{k} {100*x:.0f}%" for k, x in v["family_share"].items()) + f" | {100*v['copy_one_market_share']:.0f}% | {100*v['any_single_input_spec_share']:.0f}% |")
print("## Q2 KL")
for g, v in q["q2"]["kl"].items():
    m = v["mean_kl"]
    print(f"| {g} | {v['n']} | {m['sft_target']:.3f} | {m['v1.2']:.3f} | {m['base_rate']:.3f} | {f(v['mean_diff_sft_minus_v1.2'])} | {f(v['mean_diff_sft_minus_base'])} | {100*v['share_sft_worse_than_base']:.0f}% | {100*v['share_sft_worse_than_v1.2']:.0f}% |")
print("## Q3")
for g, v in q["q3"].items():
    m = v["mean_kl"]
    print(f"| {g} | {v['n']} | {m['v1.1']:.3f} | {m['v1.2']:.3f} | {m['nearest']:.3f} | {m['base']:.3f} | {100*v['share_nearest_lowest_incl_ties']:.1f}% | {100*v['share_nearest_strictly_lowest']:.1f}% | {100*v['share_nearest_identical_to_v1.1']:.0f}% |")
o = J("q4_oracle.json")
print("## Q4 oracle")
for kind in ("all", "structured", "menu"):
    k = o["kinds"][kind]
    print(f"kind {kind} (mean cands {k['mean_candidates_per_task']:.1f})")
    for g in G:
        d = k["groups"][g]
        print(f"| {g} | {d['n']} | {d['mean_kl_v1.2']:.4f} | {d['mean_kl_oracle']:.4f} | {f(d['oracle_gain_vs_v1.2'])} | {100*d['share_tasks_v1.2_is_best']:.1f}% |")
print("placebo", {g: round(v["mean"], 4) for g, v in o["placebo_all_oracle_gain_vs_v1.2"].items()})
print("curve", o["placebo_curve_gain_by_K_random_candidates"])
print("lottery share", {g: round(v, 2) for g, v in o["copy_lottery_share_of_all_oracle_gain"].items()})
s = J("q4_selector_cv.json")
print("## Q4 selector")
for t, v in s["R"].items():
    print(t, " | ".join(f"{g}: {f(v['gain_vs_v1.2'][g], 4)}" for g in G), "| changed", {g: round(x, 2) for g, x in v["share_prediction_changed_vs_v1.2"].items()}, round(v["share_of_changed_that_improved"], 3))
print("C", " | ".join(f"{g}: {f(s['C_classifier_sensitivity']['gain_vs_v1.2'][g], 3)}" for g in G))
c = J("q5_learning_curve.json")
print("## Q5")
for fr, v in c["sizes"].items():
    for m in ("M4s", "selector_R"):
        d = v[m]
        print(fr, round(v["training_events_per_fold_mean"]), m, [round(x, 4) for x in d["mean_gain_per_repeat_overall"]], f(d["gain_averaged_over_repeats"]["overall"], 4), f(d["gain_averaged_over_repeats"]["siblings+hidden-event"], 4))
