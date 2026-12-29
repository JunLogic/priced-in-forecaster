"""F1 step 1 hand check: compare classifier output with labels written by hand before the classifier existed.

    python -I scripts/feeds/check_classes.py

Sample: ``random.Random(101)``, 20 dev-set targets and 20 Kalshi eligible targets. Labels:
``eval/feeds/class_handcheck_seed101_labels.csv``; classifier output: ``eval/feeds/target_classes.csv``.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval" / "feeds"


def main() -> None:
    with open(EVAL / "target_classes.csv", encoding="utf-8", newline="") as f:
        code = {r["market_id"]: r for r in csv.DictReader(f)}
    with open(EVAL / "class_handcheck_seed101_labels.csv", encoding="utf-8", newline="") as f:
        hand = list(csv.DictReader(f))
    out = [{**r, "code_class": code[r["market_id"]]["class"], "rule_id": code[r["market_id"]]["rule_id"],
            "agree": int(r["hand_class"] == code[r["market_id"]]["class"])} for r in hand]
    with open(EVAL / "class_handcheck_seed101.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{sum(r['agree'] for r in out)} / {len(out)} agree")
    for r in out:
        if not r["agree"]:
            print(r["n"], r["market_id"], "hand", r["hand_class"], "code", r["code_class"], r["rule_id"])


if __name__ == "__main__":
    main()
