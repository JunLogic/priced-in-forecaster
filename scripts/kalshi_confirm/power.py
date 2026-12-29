"""Power of G1 for the reduced Kalshi cohort, with the formula and inputs of PROMPT_signal_kalshi_confirm_DRAFT_v2.

    python -I scripts/kalshi_confirm/power.py

Draft: SE(E) = SE_train * sqrt(116 / E), power = Phi(delta / SE(E) - 1.96), delta = +0.025. The formula has events
only; it assumes about 4 tasks per event, as in the train run (464 tasks, 116 events). Added here, not in the draft:
how much the answer depends on that assumption, as a function of the within-event correlation ``rho`` of the per-task
gain (a task-weighted mean over events of unequal size; rho = 1 counts events only, rho = 0 counts tasks only).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SE_TRAIN = ((0.0767 - 0.0251) / 2) / 1.96
E_TRAIN, M_TRAIN = 116, 4
DELTA = 0.025


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def power(se: float, delta: float = DELTA) -> float:
    return phi(delta / se - 1.96)


def se_draft(events: int, se_train: float = 0.0132) -> float:
    """The draft's formula, with SE_train rounded as the draft rounds it."""
    return se_train * math.sqrt(E_TRAIN / events)


def variance_factor(sizes: list, rho: float) -> float:
    """Variance, up to a constant, of a task-weighted mean over clusters of these sizes with within-cluster
    correlation ``rho``."""
    return sum(m * (1 + (m - 1) * rho) for m in sizes) / sum(sizes) ** 2


def se_sized(sizes: list, rho: float, se_train: float = 0.0132) -> float:
    return se_train * math.sqrt(variance_factor(sizes, rho) / variance_factor([M_TRAIN] * E_TRAIN, rho))


def table(sizes: list) -> dict:
    events, tasks = len(sizes), sum(sizes)
    out = {"events": events, "tasks": tasks, "tasks_per_event": round(tasks / events, 3),
           "draft_formula": {"se": round(se_draft(events), 5), "power": round(power(se_draft(events)), 3)}}
    out["with_task_counts_by_rho"] = {
        str(r): {"se": round(se_sized(sizes, r), 5), "power": round(power(se_sized(sizes, r)), 3)}
        for r in (1.0, 0.5, 0.2, 0.0)}
    return out


def main() -> None:
    cohort = json.loads((ROOT / "eval" / "signal_confirm" / "cohort.json").read_text(encoding="utf-8"))
    sizes = [len(e["tasks"]) for e in cohort["events"]]
    print(f"SE_train from the interval: {SE_TRAIN:.5f} (draft rounds to 0.0132); delta {DELTA}")
    for e in (250, 260, 288, 300):
        print(f"draft formula E={e}: SE {se_draft(e):.5f}, power {power(se_draft(e)):.3f}")
    print(json.dumps(table(sizes), indent=1))


if __name__ == "__main__":
    main()
