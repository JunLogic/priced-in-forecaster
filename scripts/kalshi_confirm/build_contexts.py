"""Build the clue-only contexts of the cohort tasks and the V baseline on them (PR 6, D-64b).

    python -I scripts/kalshi_confirm/build_contexts.py [--out eval/signal_confirm/contexts.json]

Reads the frozen cohort (``tasks.json``, hash checked against ``cohort.json``), the merged Haiku labels and the Kalshi
window world through ``KalshiView`` only (prices at or before each as-of). Writes, per task, the question, the as-of
date, the clues Haiku labelled CLUE with their as-of prices and strengths, and V's prediction. No truth price, no
outcome and no settlement is read; the scorer is not imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.confirm.contexts import build_rows  # noqa: E402
from implied.data.kalshi_world import load_kalshi_world  # noqa: E402

CONFIRM = ROOT / "eval" / "signal_confirm"
KALSHI_DB, PM_DB = r"E:\priced-in-pc\kalshi.db", r"E:\priced-in-pc\pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
WINDOW = ("2026-09-01", "2026-11-23")


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def check_dbs(when: str) -> None:
    for path, want in DB_SHA256.items():
        got = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                got.update(chunk)
        if got.hexdigest().upper() != want:
            sys.exit(f"STOP: {path} hash {when} differs")
        print(f"{Path(path).name} SHA-256 {when}: ok", flush=True)


def build(out: Path) -> dict:
    head = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    if sha256(CONFIRM / "tasks.json") != head["tasks_sha256"]:
        sys.exit("STOP: tasks.json does not match cohort.json")
    body = json.loads((CONFIRM / "tasks.json").read_text(encoding="utf-8"))
    merged = json.loads((CONFIRM / "labels_merged.json").read_text(encoding="utf-8"))
    world = load_kalshi_world(KALSHI_DB, window=WINDOW)
    rows = build_rows(world, body["tasks"], body, merged["contexts"])
    clues = [len(r["clues"]) for r in rows.values()]
    summary = {"tasks": len(rows), "events": len({r["event"] for r in rows.values()}),
               "clues_per_task_mean": round(sum(clues) / len(clues), 2), "tasks_without_clues": clues.count(0),
               "clues_per_task_max": max(clues), "v_fallbacks": sum(r["v"]["fallback"] for r in rows.values()),
               "crypto_tasks": sum(r["crypto"] for r in rows.values()),
               "tasks_by_stratum": dict(sorted(Counter(r["stratum"] for r in rows.values()).items()))}
    meta = {"decisions": ["D-60", "D-64"], "rule": "HP and V show only the pairs labelled CLUE after the D-60 merge; "
            "HP0 shows no clues; prices are read at the as-of through KalshiView",
            "tasks_sha256": head["tasks_sha256"], "cohort_sha256": sha256(CONFIRM / "cohort.json"),
            "labels_merged_sha256": sha256(CONFIRM / "labels_merged.json"), "summary": summary}
    text = ("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
                                for k, v in meta.items())
            + ",\n \"rows\": {\n" + ",\n".join(f"  {json.dumps(t)}: {json.dumps(rows[t], ensure_ascii=False, sort_keys=True)}"
                                               for t in sorted(rows)) + "\n }\n}\n")
    json.loads(text)
    out.write_bytes(text.encode("utf-8"))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CONFIRM / "contexts.json"))
    args = ap.parse_args()
    check_dbs("before")
    summary = build(Path(args.out))
    check_dbs("after")
    print(json.dumps({**summary, "sha256": sha256(args.out)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
