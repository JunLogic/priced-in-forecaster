"""Score the M1 memory probe. The only place a probe outcome is read.

    python -I score_probe.py

Refuses to run unless ``E:\\priced-in-pc\\memory_probe_done.json`` exists and the sets file and the predictions it
names have the SHA-256 recorded in it. Outcomes come from ``implied.data.kalshi_scorer.KalshiScorer`` (read-only)
after the predictions are fixed. Writes ``eval/signal_confirm/memory_probe_result.json``: per set AUC with a 95%
percentile bootstrap interval (2,000 draws over events, seed 0), the DRAFT v2 flag (post-cutoff lower bound > 0.65)
and the positive-control reading. The YES counts appear only in that file, computed here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src")]

from implied.eval import memory_probe as mp  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
KALSHI_DB, PM_DB = WORK / "kalshi.db", WORK / "pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
DONE = WORK / "memory_probe_done.json"
RESULT = ROOT / "eval" / "signal_confirm" / "memory_probe_result.json"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def check_dbs(when: str) -> dict:
    out = {}
    for path, want in DB_SHA256.items():
        got = sha256(path)
        if got != want:
            raise SystemExit(f"{path.name} hash {when} differs from {want}")
        out[path.name] = got
    return out


def read_predictions(path) -> dict:
    out: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["set"], []).append({k: r[k] for k in ("id", "p", "fallback", "key")})
    return out


def score(done_path, outcome_of, result_path=None, draws: int = mp.BOOT_DRAWS) -> dict:
    """``outcome_of(market_id) -> 1 | 0 | None``. Raises SystemExit without a done marker or on a hash mismatch."""
    done_path = Path(done_path)
    if not done_path.exists():
        raise SystemExit(f"{done_path} does not exist: the probe run has not finished; refusing to score")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    for what, path_key, sha_key in (("sets", "sets_file", "sets_sha256"),
                                    ("predictions", "predictions_file", "predictions_sha256")):
        if sha256(done[path_key]) != done[sha_key]:
            raise SystemExit(f"the {what} file differs from the one in the done marker")
    sets = json.loads(Path(done["sets_file"]).read_text(encoding="utf-8"))["sets"]
    preds = read_predictions(done["predictions_file"])
    for name, rows in preds.items():  # predictions must cover exactly the items of the sets file
        if sorted(r["id"] for r in rows) != sorted(r["id"] for r in sets[name]):
            raise SystemExit(f"{name}: predictions do not match the items of the sets file")
    outcomes = {r["id"]: outcome_of(r["id"]) for rows in preds.values() for r in rows}  # after the predictions
    result = {"done_marker_sha256": sha256(done_path), "sets_sha256": done["sets_sha256"],
              "predictions_sha256": done["predictions_sha256"], "bootstrap": {"draws": draws, "seed": mp.BOOT_SEED},
              **mp.score_sets(preds, outcomes, draws=draws)}
    if result_path:
        Path(result_path).parent.mkdir(parents=True, exist_ok=True)
        Path(result_path).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> int:
    from implied.data.kalshi_scorer import KalshiScorer

    if not DONE.exists():  # refuse before touching either database
        raise SystemExit(f"{DONE} does not exist: the probe run has not finished; refusing to score")
    before = check_dbs("before scoring")
    scorer = KalshiScorer(KALSHI_DB)
    try:
        result = score(DONE, scorer.outcome, RESULT)
    finally:
        scorer.close()
    result["db_sha256_before_and_after"] = {"before": before, "after": check_dbs("after scoring")}
    RESULT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, s in result["sets"].items():
        print(f"{name}: AUC {s.get('auc')} [{s.get('lo')}, {s.get('hi')}] on {s.get('scored')} items")
    print(f"M1 flag (post-cutoff lower bound > {mp.FLAG_LOWER_BOUND}): {result['flag']}; "
          f"positive control detects memory (lower bound > 0.5): {result['control_detects_memory']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
