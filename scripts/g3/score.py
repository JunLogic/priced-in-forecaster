"""Score the G3 window ONCE (docs/build/G3_PREREG_DRAFT.md §7, §8). One look.

    python scripts/g3/score.py [--snapshot ...] [--tasks runs/g3/tasks] [--out runs/g3/score]

Refuses unless every §7 guard holds (see implied/forecaster/g3/guards.py and scorer.py). Writes the TEST_LOG row before
parsing any truth and the 'statistics started' marker before computing any statistic."""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from implied.forecaster.g3.guards import GuardConfig  # noqa: E402
from implied.forecaster.g3.scorer import score_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="E:/priced-in-pc/pm-2027-01.db")
    ap.add_argument("--tasks", default=str(REPO / "runs/g3/tasks"))
    ap.add_argument("--out", default=str(REPO / "runs/g3/score"))
    ap.add_argument("--pm-db", default="E:/priced-in-pc/pm.db")
    a = ap.parse_args()
    res = score_run(GuardConfig(), a.snapshot, a.tasks, a.out, pm_db=a.pm_db)
    h1 = res["statistics"]["H1"]
    print(f"H1: {h1['mean']:+.4f} [{h1['lo']:+.4f}, {h1['hi']:+.4f}] n={h1['n']} events={h1['clusters']} -> {h1['verdict']}")
    print("results:", res["results_path"], "- TEST_LOG rows were appended: commit and push them.")


if __name__ == "__main__":
    main()
