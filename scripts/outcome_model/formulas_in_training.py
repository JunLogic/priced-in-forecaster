"""Was the counting rule (B1) lucky on the tuning questions? The simple methods on the two forward blocks inside the training months.

    python scripts/outcome_model/formulas_in_training.py --data E:/priced-in-pc/model_data/snapshots/07ecc5af

Exploratory, thought of after the test look of 24 December 2026. Reads training rows and training answers only (as the study of amendment 6): no look at tuning, nothing of the test.
Each formula is fitted, settings included, on the events that were settled before the block and share no cluster with it."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.outcome_model import baselines as B  # noqa: E402
from implied.outcome_model import data as D  # noqa: E402
from implied.outcome_model import study  # noqa: E402
from implied.outcome_model.scoring import brier, paired_interval  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
a = ap.parse_args()
rows = D.load_rows(a.data, "train")
labels = D.load_labels(a.data, "train", rows)
yes = {k: v["outcome"] for k, v in labels.items()}
p, y, cl, block = {}, [], [], []
for b in study.BLOCKS:
    fit, val = study.split_block(rows, labels, b)
    val = D.primary(val)
    y += [yes[r["row_id"]] for r in val]
    cl += [str(r["cluster_id"]) for r in val]
    block += [b] * len(val)
    w = np.array([r["weight"] for r in fit], float)
    p.setdefault("constant", []).extend([float(np.average([yes[r["row_id"]] for r in fit], weights=w))] * len(val))
    p.setdefault("B0", []).extend(B.b0(val))
    p.setdefault("B1", []).extend(B.b1(val))
    for name in ("B2", "B3", "B4"):
        p.setdefault(name, []).extend(B.fit_predict(name, fit, yes, val)[0])
y, block = np.array(y, float), np.array(block)
err = {k: (np.array(v) - y) ** 2 for k, v in p.items()}
print(json.dumps({"data": "TRAINING months, exploratory", "events": len(y), "clusters": len(set(cl)), "methods": {
    k: {"brier": round(brier(np.array(v), y), 4), "by block": {b: round(float(err[k][block == b].mean()), 4) for b in study.BLOCKS},
        "minus the counting rule": {x: round(z, 4) for x, z in paired_interval(err[k] - err["B1"], cl).items() if x in ("diff", "lo", "hi")}} for k, v in p.items()}}, indent=1))
