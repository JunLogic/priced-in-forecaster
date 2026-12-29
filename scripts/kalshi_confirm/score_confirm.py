"""Score the Kalshi confirmation, once, after the forecast worker AND the M1 probe have been scored.

    python -I score_confirm.py          # refuses without E:\\priced-in-pc\\signal_confirm_done.json

Order: done marker -> predictions hash -> the M1 result ``eval/signal_confirm/memory_probe_result.json`` must exist
(``score_probe.py`` runs first; D-67e: no final reading without M1; checked BEFORE the one-look guard, so a missing M1
result costs no look) -> one-look guard -> only then the truth prices and settlement flags. Writes
``eval/signal_confirm/results/scored.json`` (the analysis plus ``final``, the code-combined reading) and
``eval/signal_confirm/results/SIGNAL_CONFIRM_RESULT_numbers.md`` (the numbers, final reading first), and prints the
final reading. ``final_reading.py`` reprints the final reading from the two files without reading any truth.
Sensitivities (D-67d, never GO): Polymarket train B in the shrink step (``b_fit.json`` ``sensitivity_pm_train_b``)
and the bootstrap by situation cluster (``cohort.json``). ``tests/test_kalshi_pipeline.py`` runs the scorer on
synthetic data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.confirm import scoring  # noqa: E402
from implied.data.kalshi_world import load_kalshi_world  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
CONFIRM = ROOT / "eval" / "signal_confirm"
DONE, GUARD = WORK / "signal_confirm_done.json", WORK / "signal_confirm_scored.json"
PREDICTIONS = ROOT / "runs" / "signal_confirm" / "predictions.json"
M1_RESULT = CONFIRM / "memory_probe_result.json"
PROBE_SETS = CONFIRM / "memory_probe_sets.json"
RESULTS = CONFIRM / "results"
KALSHI_DB = str(WORK / "kalshi.db")
WINDOW = ("2026-09-01", "2026-11-23")


def situation_clusters(cohort: dict) -> dict:
    return {e["event"]: e["situation_cluster"] for e in cohort["events"]}


def main() -> int:
    marker = scoring.require_done(DONE, PREDICTIONS)
    if not M1_RESULT.exists():
        raise scoring.ScoringRefused(f"no M1 result at {M1_RESULT}: run score_probe.py first (D-67e)")
    probe = json.loads(M1_RESULT.read_text(encoding="utf-8"))
    sets_sha = scoring.sha256_file(PROBE_SETS)
    scoring.m1_reading(probe, sets_sha)  # refuses a malformed or mismatched M1 result before the look is spent
    contexts = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))
    fit = json.loads((CONFIRM / "b_fit.json").read_text(encoding="utf-8"))
    base, pm_base = fit["b"], fit["sensitivity_pm_train_b"]
    if pm_base != scoring.PM_TRAIN_B:
        raise scoring.ScoringRefused("b_fit.json's Polymarket B differs from the registered sensitivity values")
    clusters = situation_clusters(json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8")))
    preds = json.loads(PREDICTIONS.read_text(encoding="utf-8"))["arms"]
    scoring.claim_one_look(GUARD, marker)  # nothing below runs twice
    rows = contexts["rows"]
    world = load_kalshi_world(KALSHI_DB, window=WINDOW)
    truth = scoring.load_truths(world, rows)
    sealed = scoring.sealed_flags(KALSHI_DB, rows)
    out = scoring.analyse(rows, preds, base, truth, sealed, pm_base=pm_base, clusters=clusters)
    out["inputs"] = {"predictions_sha256": marker["predictions_sha256"], "config_sha256": marker["config_sha256"],
                     "memory_probe_result_sha256": scoring.sha256_file(M1_RESULT), "memory_probe_sets_sha256": sets_sha}
    out["final"] = scoring.final_reading(out, probe, sets_sha)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scored.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                                         encoding="utf-8")
    (RESULTS / "SIGNAL_CONFIRM_RESULT_numbers.md").write_text(scoring.numbers_markdown(out, out["final"]),
                                                              encoding="utf-8", newline="\n")
    print(f"FINAL READING (D-67e, with M1): {out['final']['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
