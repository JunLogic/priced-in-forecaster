"""Apply the registered TUNE-only selection rule (implied.qwen_test.select) to the candidates' TUNE reports.

    python select_on_tune.py --entries e1.json e2.json ... [--candidates eval/qwen_test/candidates.json]
                             [--out eval/qwen_test/selection.json] [--allow-draft]

Each entry: ``{"candidate_id", "status": "evaluated" | "not_run", "reason", "run_manifest": <run_manifest.json body>,
"report": <train.py evaluate report>, "lambda_source": "train_oof", "lambda_fit_q0": <fit_lambda on the Q0 OOF
predictions>, "tune_rows_sha256", "tune_events": [...]}``. Reads no truth and nothing of the cohort except its event
list (``eval/signal_confirm/cohort.json``), used only to refuse a TUNE set that holds a cohort event. Prints the
selection and the block the freeze copies. ``--allow-draft`` accepts a candidate list that is not registered yet and
marks the result DRAFT.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.qwen_test import select as S  # noqa: E402

CANDIDATES = ROOT / "eval" / "qwen_test" / "candidates.json"
COHORT = ROOT / "eval" / "signal_confirm" / "cohort.json"


def cohort_events(path=COHORT) -> set:
    return {e["event"] for e in json.loads(Path(path).read_text(encoding="utf-8"))["events"]}


def main(argv=None, cohort_path=COHORT) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", nargs="+", required=True)
    ap.add_argument("--candidates", default=str(CANDIDATES))
    ap.add_argument("--out")
    ap.add_argument("--allow-draft", action="store_true")
    args = ap.parse_args(argv)
    try:
        cands = S.load_candidates(args.candidates, allow_draft=args.allow_draft)
        entries = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.entries]
        res = S.select(cands, entries, cohort_events=cohort_events(cohort_path))
    except S.SelectionRefused as e:
        print(f"REFUSED: {e}")
        return 2
    text = json.dumps(res, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
