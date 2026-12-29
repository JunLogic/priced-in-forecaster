"""Dry run of the event-balanced builder on pm.db's TRAIN window (docs/build/G3_PREREG_DRAFT.md §13). Train only.

    python scripts/g3/dry_run.py [--db E:/priced-in-pc/pm.db] [--out eval/g3/dry_run_train.json]
                                 [--window train|train-month]

Writes no task file and touches neither the G3 split nor any December data (the builder refuses those windows).
pm.db is opened read-only and its SHA-256 is checked before and after."""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from implied.forecaster.g3.builder import dry_run  # noqa: E402
from implied.forecaster.splits import SPLITS_V1, Split  # noqa: E402

# A train-window month shaped like December (as-of 8-24, truth by month end): a sensitivity, still train data.
WINDOWS = {"train": next(s for s in SPLITS_V1 if s.name == "train"),
           "train-month": Split("train-month-2026-07", "2026-07-08", "2026-07-31", seed=101)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="E:/priced-in-pc/pm.db")
    ap.add_argument("--out", default=str(REPO / "eval/g3/dry_run_{window}.json"))
    ap.add_argument("--window", choices=sorted(WINDOWS), default="train")
    a = ap.parse_args()
    res = dry_run(a.db, WINDOWS[a.window], a.out.format(window=a.window.replace("-", "_")))
    print(json.dumps({k: res[k] for k in ("window", "n", "events", "q", "m_eff", "fallback", "run", "reason", "as_of_range",
                                         "per_stratum", "slices")}, indent=1))


if __name__ == "__main__":
    main()
