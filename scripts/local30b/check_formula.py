"""Rebuilds the 460 stored questions of B5 with the LIVE code from the saved world and compares the formula with the stored forecasts (about 40 seconds).

    python scripts/local30b/check_formula.py E:/priced-in-pc/_p90_tmp/B3/world2.pkl

It opens no answer and scores nothing.
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.local30b import live as L  # noqa: E402
from implied.outcomes import rules as R  # noqa: E402

STORED = Path("E:/priced-in-pc/model_data/runs/07ecc5af/TEST/B2.jsonl")

with open(sys.argv[1], "rb") as f:
    w, picks, cluster, _ = pickle.load(f)
builder = L.LiveBuilder(w, L.OpenRelated(w, vectorizer=L.frozen_words()), cluster)
stored = {x["row_id"]: x["p"] for x in map(json.loads, STORED.read_text(encoding="utf-8").splitlines())}
diff = {}
for p in (p for ps in picks.values() for p in ps):
    row = f"{R.VERSION}:{w.ids[p.market]}:{p.as_of.isoformat()}"
    if row in stored:
        diff[row] = abs(builder.row_at(p, R.ts(p.as_of))["formula"] - stored[row])
print(f"{len(diff)} of {len(stored)} stored questions rebuilt, largest difference {max(diff.values()):.1e}")
raise SystemExit(0 if len(diff) == len(stored) and max(diff.values()) <= 1e-6 else 1)
