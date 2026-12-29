"""Print the final reading of the Kalshi confirmation, combined with M1 in code (D-67e). Reads no truth.

    python -I final_reading.py

Inputs: ``eval/signal_confirm/results/scored.json`` (``score_confirm.py``) and
``eval/signal_confirm/memory_probe_result.json`` (``score_probe.py``). Refuses (exit 2, no reading printed) if either is
missing, or if the M1 result was scored on other probe sets than the frozen ``memory_probe_sets.json``. The rule is
v3's: fallbacks > 10% in an arm -> inconclusive; G1 and G2 pass and no memory flag (M1, M2, M3) -> confirmed; G1 and G2
pass with any flag -> confounded; otherwise not confirmed. M1 flags iff the post-cutoff AUC lower 95% bound > 0.65.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.confirm import scoring  # noqa: E402

CONFIRM = ROOT / "eval" / "signal_confirm"
SCORED = CONFIRM / "results" / "scored.json"
M1_RESULT = CONFIRM / "memory_probe_result.json"
PROBE_SETS = CONFIRM / "memory_probe_sets.json"


def main(scored=SCORED, m1=M1_RESULT, sets=PROBE_SETS) -> int:
    try:
        final = scoring.final_reading_files(scored, m1, scoring.sha256_file(sets))
    except scoring.ScoringRefused as e:
        print(f"REFUSED: {e}")
        return 2
    print(json.dumps({k: v for k, v in final.items() if k != "reading"}, indent=1))
    print(f"FINAL READING (D-67e, with M1): {final['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
