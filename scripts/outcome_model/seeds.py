"""The mean of a model's seeds against another configuration, on tuning rows that already had their look (this uses no look).

    seeds.py --data <snapshot> [--seeds G2 G2-s1 G2-s2] [--against U3 C3 B1] [--out FILE]

As in section 7 of the plan: the error of the candidate on a row is the mean of the errors of its seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.outcome_model import data as D, ladder as G, looks as L  # noqa: E402
from implied.outcome_model.scoring import paired_interval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", nargs="+", default=["G2", "G2-s1", "G2-s2"])
    ap.add_argument("--against", nargs="+", default=["U3", "C3", "B1"])
    ap.add_argument("--runs", default=str(G.RUNS))
    ap.add_argument("--ledger", default=str(L.LEDGER))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    st = G.Store(D.version_of(a.data), a.runs, a.ledger)
    missing = [c for c in (*a.seeds, *a.against) if c not in st.lines()]
    if missing:
        raise SystemExit(f"these had no look, so they are not compared: {missing}")
    rows = D.load_rows(a.data, "tune")
    off, lab = D.primary(rows), D.load_labels(a.data, "tune", rows)
    y, cl = np.array([lab[r["row_id"]]["outcome"] for r in off], float), np.array([r["cluster_id"] for r in off])
    err = {c: (np.clip([st.forecasts(c)[r["row_id"]] for r in off], 0.01, 0.99) - y) ** 2 for c in (*a.seeds, *a.against)}
    mean = np.mean([err[c] for c in a.seeds], axis=0)
    d = {"seeds": {c: float(err[c].mean()) for c in a.seeds}, "mean": float(mean.mean()), "questions": len(off), "data": "TUNING (not a test result)",
         "against": {r: {"mean": paired_interval(mean - err[r], cl), **{c: paired_interval(err[c] - err[r], cl) for c in a.seeds}} for r in a.against}}
    text = json.dumps(d, indent=1)
    if a.out:
        a.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
