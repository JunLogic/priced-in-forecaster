"""Writes src/implied/local30b/b2.json: the weights of formula B2 exactly as fitted for B5 (same rows, same code, same seed).

    python scripts/local30b/freeze_formula.py            # write
    python scripts/local30b/freeze_formula.py --check    # compare the file with the stored forecasts only

It reads the training rows and their answers (as the first fit did), the test QUESTIONS and the stored B2 forecasts for them. It never opens the
test answers and scores nothing.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.local30b import formula as F  # noqa: E402
from implied.outcome_model import baselines as B, data as D  # noqa: E402

DATA = Path("E:/priced-in-pc/model_data/snapshots/07ecc5af")
STORED = Path("E:/priced-in-pc/model_data/runs/07ecc5af/TEST/B2.jsonl")
FROZEN = "4132a7d996e4f7f439694c02710485960b994ac9a614c9cfb6a51daa02a11ece"  # docs/model/TEST_FREEZE.json
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    if sha(STORED) != FROZEN:
        raise SystemExit("the stored forecasts are not the frozen ones")
    if "--check" not in sys.argv:
        train = D.load_rows(DATA, "train")
        labels = {k: int(v["outcome"]) for k, v in D.load_labels(DATA, "train", train).items()}
        y, w = B._yw(train, labels)
        params, _ = B._choose("B2", train, y, w, 5, 0)
        m = B._Model("B2", params, 0).fit(train, y, w)
        cols = [{"name": n} for n in m.cols[0]] + [{"name": n, "is": t} for n, t in m.cols[1]]
        kept = [c for c, k in zip(cols, m.keep) if k]
        out = {"what": "formula B2, logistic regression, as fitted for B5", "settings": params, "clip": list(B.CLIP), "intercept": float(m.m.intercept_[0]),
               "columns": [{**c, "mean": float(a), "scale": float(s), "weight": float(b)}
                           for c, a, s, b in zip(kept, m.scale.mean_, m.scale.scale_, m.m.coef_[0])],
               "left_out": [c["name"] for c, k in zip(cols, m.keep) if not k], "training_rows": len(train),
               "sha256": {"rows_train.jsonl": sha(DATA / "rows_train.jsonl"), "labels_train.jsonl": sha(DATA / "labels_train.jsonl"), "stored B2 forecasts": FROZEN}}
        F.FILE.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
        F.weights.cache_clear()
    rows = D.primary(D.load_test_rows(DATA))
    stored = {x["row_id"]: x["p"] for x in map(json.loads, STORED.read_text(encoding="utf-8").splitlines())}
    worst = F.compare(rows, stored)
    print(f"{len(rows)} stored forecasts, largest difference {worst:.2e}")
    return 0 if worst <= 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
