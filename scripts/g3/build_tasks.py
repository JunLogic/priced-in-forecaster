"""Build the G3 task file ONCE from the recorded December snapshot (docs/build/G3_PREREG_DRAFT.md §4.3, §8.1 step 4).

    python scripts/g3/build_tasks.py [--snapshot E:/priced-in-pc/pm-2027-01.db] [--out runs/g3/tasks]

Refuses unless the stage-2 freeze is pushed, the tree is clean, the snapshot's SHA-256 is recorded in the COMMITTED
eval/TEST_LOG.md, and nothing has been built yet. Afterwards it records the task-file hashes (or the "not run" row,
§4.2) in eval/TEST_LOG.md: commit and push that before scoring."""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from implied.forecaster.g3 import guards as G  # noqa: E402
from implied.forecaster.g3.builder import build_once  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="E:/priced-in-pc/pm-2027-01.db")
    ap.add_argument("--out", default=str(REPO / "runs/g3/tasks"))
    a = ap.parse_args()
    cfg = G.GuardConfig()
    G.raise_if_failed(G.check_repo_state(cfg), "G3 builder")
    sha = G.recorded_snapshot_sha(cfg)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    man = build_once(a.snapshot, a.out, sha or "", code_commit=head)
    G.record_build(cfg, man)
    print(f"N={man['n']} E={man['events']} q={man['q']} fallback={man['fallback']} run={man['run']} ({man['reason']})")
    print("Recorded in eval/TEST_LOG.md: COMMIT AND PUSH IT" + ("." if man["run"] else " (a 'not run' row: H1 is not run)."))


if __name__ == "__main__":
    main()
