"""Draws the second comparison (REPEAT_PLAN.md) with the first one's own code: ``left_out.py`` with the longer list beside this file, then ``harness-bench draw``.

    python eval/method_v1/compare_repeat/draw.py <snapshot folder> <questions per topic> [bank]

It needs the three earlier banks and the first comparison's ``tasks.json`` and ``frozen.json`` under ``runs/harness/bench``.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compare"))
import left_out  # noqa: E402

from implied.method.harness import bench as B  # noqa: E402

NAME, TRACK = "compare-repeat-20261226", r"E:\priced-in-pc\skill_data\track_record\batch-20261221"
EARLIER = ("a5-20261223b", "l-20261224", "compare-20261224", "left-out-compare")

if __name__ == "__main__":
    snapshot, n, bank = sys.argv[1], sys.argv[2], (sys.argv[3:] or [NAME])[0]
    left_out.HERE = HERE
    left_out.main(snapshot)
    raise SystemExit(B.main(["draw", "--bank", bank, "--snapshot", snapshot, "--seed", NAME, "--topics", *(f"{g}={n}" for g in ("politics", "geopolitics", "economics")),
                             "--track-batch", TRACK, "--disjoint-from", *EARLIER]))
