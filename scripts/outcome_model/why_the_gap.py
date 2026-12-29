"""The numbers of docs/method/WHY_THE_GAP.md: how much of a correction was deserved, on the probability scale.

    python scripts/outcome_model/why_the_gap.py --data E:/priced-in-pc/model_data/snapshots/07ecc5af --runs E:/priced-in-pc/model_data/runs/07ecc5af/STUDY

Exploratory. Reads the stored forecasts of the study inside the training months, training rows and training answers; nothing of tuning or the test.
f = the counting rule, g = forecast - f, b = sum g(Y - f) / sum g^2, gain = mean (f - Y)^2 - mean (q - Y)^2 = (2b - 1) mean g^2 (above 0: better than f)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.outcome_model import baselines as B, data as D, study  # noqa: E402
from implied.outcome_model.messages import clip  # noqa: E402
from implied.outcome_model.models import read_jsonl  # noqa: E402
from implied.outcome_model.scoring import BOOT_SEED, N_BOOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", required=True)
a = ap.parse_args()
rows = D.load_rows(a.data, "train")
labels = D.load_labels(a.data, "train", rows)
yes = {k: v["outcome"] for k, v in labels.items()}
names = ("M17", "M17e1", "M17lr", "M4", "N17")
val, q = [], {}
for b in study.BLOCKS:
    fit, v = study.split_block(rows, labels, b)
    v = D.primary(v)
    val += v
    for n in names:
        for s in study.SEEDS:
            p = {x["row_id"]: clip(x["p"]) for x in read_jsonl(Path(a.runs) / f"{n}-s{s}" / f"block{b}" / "val.jsonl")}
            q.setdefault(n, [[] for _ in study.SEEDS])[s] += [p[r["row_id"]] for r in v]
    for n in ("B2", "B4"):
        q.setdefault(n, [[]])[0] += list(B.fit_predict(n, fit, yes, v)[0])
y, f = np.array([yes[r["row_id"]] for r in val], float), B.b1(val)
who = sorted({str(r["cluster_id"]) for r in val})
at = np.array([who.index(str(r["cluster_id"])) for r in val])
draw = np.random.default_rng(BOOT_SEED).integers(0, len(who), (N_BOOT, len(who)))


def total(x):  # the sum of x in each of the draws of whole clusters
    return np.bincount(at, x, len(who))[draw].sum(1)


def ci(value, draws):
    return [round(float(v), 4) for v in (value, *np.percentile(draws, [2.5, 97.5]))]


def numbers(qs):
    """All seeds together: each seed is one forecast, sums run over seeds and questions."""
    g = np.array(qs) - f
    gy, gg = (g * (y - f)).mean(0), (g ** 2).mean(0)
    gain = 2 * gy - gg
    assert abs(gain.mean() - (((f - y) ** 2) - ((np.array(qs) - y) ** 2).mean(0)).mean()) < 1e-12  # the identity itself
    n = total(np.ones(len(y)))
    return {"gain": ci(gain.mean(), total(gain) / n), "size E[g^2]": ci(gg.mean(), total(gg) / n),
            "b": ci(gy.sum() / gg.sum(), total(gy) / total(gg)), "draws with b above one half": round(float((total(gy) > total(gg) / 2).mean()), 4)}


out = {"data": "TRAINING months, exploratory", "events": len(y), "clusters": len(who), "f": "counting rule", "brier of f": round(float(((f - y) ** 2).mean()), 4), "methods": {}}
for n, qs in q.items():
    x = numbers(qs)
    if len(qs) > 1:
        x["average of the three seeds"] = numbers([np.mean(qs, axis=0)])
        jitter = np.var(np.array(qs), axis=0, ddof=1)
        weight = total(np.ones(len(y)))
        each = ((f - y) ** 2) - ((np.array(qs) - y) ** 2).mean(0)
        x["variance between seeds"] = ci(jitter.mean(), total(jitter) / weight)
        x["gain with the variance between seeds taken out"] = ci((each + jitter).mean(), total(each + jitter) / weight)
    out["methods"][n] = x
print(json.dumps(out, indent=1))
