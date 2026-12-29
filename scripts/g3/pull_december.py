"""Run the registered December pull (docs/build/G3_PREREG_DRAFT.md §5.1, Amendment 1 A1.2). Holder: Arjun.

    python scripts/g3/pull_december.py           (from the frozen checkout; on or after 2027-01-04 00:00 UTC)

Refuses before 2027-01-04 00:00 UTC, if pm-2027-01.db exists, and unless the stage-2 freeze is pushed and the tree is
clean. Writes the new file's SHA-256 into eval/TEST_LOG.md: commit and push that before building tasks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from implied.forecaster.g3.guards import GuardConfig  # noqa: E402
from implied.forecaster.g3.pull import DEFAULT_WORKDIR, run_pull  # noqa: E402

if __name__ == "__main__":
    run_pull(GuardConfig(), workdir=DEFAULT_WORKDIR)
