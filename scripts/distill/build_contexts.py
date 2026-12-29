"""Build the clue-only contexts of the Kalshi TRAIN and TUNE tasks (Prompt 30, step 2).

    python -I scripts/distill/build_contexts.py --labels E:\\priced-in-pc\\priced-in-ktrain\\runs\\kalshi_train\\labels_merged.json

The PR 6 builder ``implied.confirm.contexts.build_rows`` is used UNCHANGED. Each split is built on its own window world
with the D-54 listed markets removed (``exclusions.training_world``), exactly as ``scripts/kalshi_train/build_train.py``
built the tasks (the builder raises if a rebuilt candidate list differs from the frozen one). Prices are read through the
task's KalshiView only; no truth, outcome or settlement is read and the scorer is not imported. The rows are the same
for HP and HP0 (HP0's prompt just omits the ``clues`` key, ``frozen.task_message``). Does not hash the databases
(8.5 GB): the caller hashes them once before and once after.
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

import implied  # noqa: E402
from implied.confirm.contexts import build_rows  # noqa: E402
from implied.data.kalshi_world import load_kalshi_world  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402

KALSHI_DB = r"E:\priced-in-pc\kalshi.db"
TASKS = ROOT / "eval" / "kalshi_train"
SPLITS = {"train": ("2025-07-01", "2026-08-24"), "tune": ("2026-09-01", "2026-11-23")}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def write_rows(path: Path, meta: dict, rows: dict) -> None:
    text = ("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
                                for k, v in meta.items())
            + ",\n \"rows\": {\n" + ",\n".join(f"  {json.dumps(t)}: {json.dumps(rows[t], ensure_ascii=False, sort_keys=True)}"
                                               for t in sorted(rows)) + "\n }\n}\n")
    json.loads(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "distill_data"))
    args = ap.parse_args()
    print("implied.__file__", implied.__file__, flush=True)
    merged_path = Path(args.labels)
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    report = {"labels_merged_sha256": sha256(merged_path), "implied_file": implied.__file__}
    for name, window in SPLITS.items():
        tpath = TASKS / f"tasks_{name}.json"
        if sha256(tpath) != merged[f"tasks_{name}_sha256"]:
            sys.exit(f"STOP: {tpath} does not match the hash recorded in labels_merged.json")
        body = json.loads(tpath.read_text(encoding="utf-8"))
        print(f"[{name}] loading window world {window}", flush=True)
        world = exclusions.training_world(load_kalshi_world(KALSHI_DB, window=window))
        rows = build_rows(world, body["tasks"], body, merged["contexts"])
        clues = [len(r["clues"]) for r in rows.values()]
        summary = {"tasks": len(rows), "events": len({r["event"] for r in rows.values()}),
                   "clues_per_task_mean": round(sum(clues) / len(clues), 2), "tasks_without_clues": clues.count(0),
                   "clues_per_task_max": max(clues), "v_fallbacks": sum(r["v"]["fallback"] for r in rows.values()),
                   "tasks_by_stratum": dict(sorted(Counter(r["stratum"] for r in rows.values()).items()))}
        meta = {"decisions": ["D-54", "D-60", "D-64"], "split": name, "window": list(window),
                "rule": "clue-only: the pairs labelled CLUE after the D-60 merge; HP0 shows none; prices at the "
                        "as-of through KalshiView; markets of excluded_from_training.json removed from the world",
                "tasks_sha256": sha256(tpath), "labels_merged_sha256": report["labels_merged_sha256"],
                "summary": summary}
        path = out / f"contexts_{name}.json"
        write_rows(path, meta, rows)
        report[name] = {**summary, "path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
        print(json.dumps(report[name], indent=1), flush=True)
    (out / "contexts_report.json").write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
