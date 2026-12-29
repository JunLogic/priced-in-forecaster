"""Score the Qwen cohort test, ONCE, after the forecast and both M1q probe results exist.

    python score_qwen_cohort.py

Order (as ``scripts/kalshi_confirm/score_confirm.py``): done marker ``E:\\priced-in-pc\\qwen_cohort_done.json`` and
the predictions hash (``scoring.require_done``) -> the freeze is still committed alone and unchanged, and the done
marker's adapter, config and freeze commit equal it -> the base and adapter M1q results exist
(``eval/qwen_test/probe_base.json``, ``eval/qwen_test/probe_adapter_<sha12>.json``), are on the frozen probe sets and
the adapter result is for the frozen adapter (all checked BEFORE the guard, so a missing input costs no look) -> the
one-look guard ``E:\\priced-in-pc\\qwen_cohort_scored.json`` -> only then truth prices and settlement flags, through
``implied.confirm.scoring``. Writes ``eval/qwen_test/results/scored.json`` and
``eval/qwen_test/results/QWEN_COHORT_RESULT_numbers.md`` and prints the final reading. Never run in the tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.confirm import scoring  # noqa: E402
from implied.qwen_test import analysis as A, cohort as C  # noqa: E402
from implied.qwen_test.probe import SETS_SHA256  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
CONFIRM = ROOT / "eval" / "signal_confirm"
QT = ROOT / "eval" / "qwen_test"
DONE, GUARD = WORK / "qwen_cohort_done.json", WORK / "qwen_cohort_scored.json"
PREDICTIONS = ROOT / "runs" / "qwen_cohort" / "predictions.json"
PROBE_SETS = CONFIRM / "memory_probe_sets.json"
RESULTS = QT / "results"
KALSHI_DB = str(WORK / "kalshi.db")
WINDOW = ("2026-09-01", "2026-11-23")


def prechecks(*, root=ROOT, done=DONE, predictions=PREDICTIONS, qt=QT, probe_sets=PROBE_SETS) -> tuple:
    """Everything before the guard: (marker, freeze, probe_adapter, probe_base, sets_sha, preds)."""
    marker = scoring.require_done(done, predictions)
    commit = C.freeze_commit(root)
    freeze = C.parse_freeze((Path(root) / C.FREEZE_PATH).read_text(encoding="utf-8"))
    if marker.get("freeze_commit") != commit:
        raise C.CohortRefused("the forecast ran under another freeze commit")
    for k in ("adapter_sha256", "config_sha256"):
        if str(marker.get(k, "")).lower() != str(freeze[k]).lower():
            raise C.CohortRefused(f"the done marker's {k} differs from the freeze")
    sets_sha = scoring.sha256_file(probe_sets)
    if sets_sha.upper() != SETS_SHA256 or str(freeze["probe_sets_sha256"]).upper() != SETS_SHA256:
        raise C.CohortRefused("the probe sets differ from the frozen memory_probe_sets.json")
    paths = {"base": Path(qt) / "probe_base.json",
             "adapter": Path(qt) / f"probe_adapter_{str(freeze['adapter_sha256']).lower()[:12]}.json"}
    for name, p in paths.items():
        if not p.exists():
            raise C.CohortRefused(f"no {name} M1q result at {p}: run probe_qwen.py first")
    probe_base, probe_adapter = (json.loads(paths[n].read_text(encoding="utf-8")) for n in ("base", "adapter"))
    preds = json.loads(Path(predictions).read_text(encoding="utf-8"))
    A.check_probe_inputs(probe_adapter, probe_base, freeze, sets_sha)
    return marker, freeze, probe_adapter, probe_base, sets_sha, preds


def main() -> int:
    from implied.data.kalshi_world import load_kalshi_world

    marker, freeze, probe_adapter, probe_base, sets_sha, preds = prechecks()
    contexts = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))
    C.check_inputs(freeze, CONFIRM / "contexts.json", CONFIRM / "b_fit.json")
    fit = json.loads((CONFIRM / "b_fit.json").read_text(encoding="utf-8"))
    base, pm_base = fit["b"], fit["sensitivity_pm_train_b"]
    if pm_base != scoring.PM_TRAIN_B:
        raise C.CohortRefused("b_fit.json's Polymarket B differs from the registered sensitivity values")
    clusters = {e["event"]: e["situation_cluster"]
                for e in json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))["events"]}
    scoring.claim_one_look(GUARD, marker)  # nothing below runs twice
    rows = contexts["rows"]
    world = load_kalshi_world(KALSHI_DB, window=WINDOW)
    truth = scoring.load_truths(world, rows)
    sealed = scoring.sealed_flags(KALSHI_DB, rows)
    out = A.analyse_qwen(rows, preds["arms"], base, truth, {"Q": freeze["lambda_Q"], "Q0": freeze["lambda_Q0"]},
                         sealed=sealed, pm_base=pm_base, clusters=clusters)
    out["caps_descriptive"] = preds.get("caps_descriptive")
    out["inputs"] = {"predictions_sha256": marker["predictions_sha256"], "config_sha256": marker["config_sha256"],
                     "adapter_sha256": marker["adapter_sha256"], "freeze_commit": marker["freeze_commit"],
                     "probe_sets_sha256": sets_sha}
    out["final"] = A.final_reading_qwen(out, probe_adapter, probe_base, freeze, sets_sha)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "scored.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                                         encoding="utf-8")
    (RESULTS / "QWEN_COHORT_RESULT_numbers.md").write_text(A.numbers_markdown_qwen(out, out["final"]),
                                                           encoding="utf-8", newline="\n")
    print(f"FINAL READING (with M1q): {out['final']['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
