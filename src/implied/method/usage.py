"""``method usage``: how many model runs, how long and how many turns (WS-7f), to size the pilot against limits.

Reads the runners' ``usage.csv`` files (``runs/method/usage.csv``: batch, task_id, model, mode, started_at, wall_s,
num_turns, status) and, with ``--bench``, the harness benchmark's per-task ``result.json`` files. Prints runs per day
(UTC) and, per model: runs, status counts, median and p90 wall time and median turns. Reads logs only: no records,
no truth, nothing sealed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

__all__ = ["read_usage_csv", "read_bench", "summarise", "main"]


def _f(x) -> Optional[float]:
    try:
        return None if x in (None, "", "None") else float(x)
    except (TypeError, ValueError):
        return None


def read_usage_csv(path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return [{"source": str(path), "batch": r.get("batch"), "model": r.get("model"), "day": (r.get("started_at") or "")[:10],
                 "wall_s": _f(r.get("wall_s")), "num_turns": _f(r.get("num_turns")), "status": r.get("status") or "?"}
                for r in csv.DictReader(f)]


def read_bench(bank_dir) -> list:
    """One row per model call in a harness bench folder (``<bank>/<arm>/<task>/result.json``); BR has no model."""
    rows = []
    for res in sorted(Path(bank_dir).glob("*/*/result.json")):
        arm = res.parent.parent.name
        if arm == "BR":
            continue
        d = json.loads(res.read_text(encoding="utf-8"))
        meta = d.get("meta") or {}
        day = (meta.get("started_at") or "")[:10] or None
        tr = res.parent / "transcript.jsonl"
        if day is None and tr.exists():
            day = datetime.fromtimestamp(os.path.getmtime(tr), timezone.utc).strftime("%Y-%m-%d")
        calls = [c for c in meta.get("calls") or [] if isinstance(c, dict)]
        turns = meta.get("num_turns")
        if turns is None and calls and any(c.get("num_turns") is not None for c in calls):
            turns = sum(c.get("num_turns") or 0 for c in calls)
        status = d.get("status") or (calls[-1].get("status") if calls else None) or \
            ("ok" if d.get("valid") else "invalid")
        rows.append({"source": str(res), "batch": f"bench:{arm}", "model": meta.get("model") or arm, "day": day or "?",
                     "wall_s": _f(meta.get("wall_s")), "num_turns": _f(turns), "status": status})
    return rows


def _pct(xs: list, p: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[k]


def summarise(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    by_day, by_model = {}, {}
    for r in rows:
        by_day[r["day"]] = by_day.get(r["day"], 0) + 1
        m = by_model.setdefault(r["model"], {"runs": 0, "status": {}, "wall": [], "turns": []})
        m["runs"] += 1
        m["status"][r["status"]] = m["status"].get(r["status"], 0) + 1
        if r["wall_s"] is not None:
            m["wall"].append(r["wall_s"])
        if r["num_turns"] is not None:
            m["turns"].append(r["num_turns"])
    models = {k: {"runs": v["runs"], "status": dict(sorted(v["status"].items())),
                  "median_wall_s": statistics.median(v["wall"]) if v["wall"] else None,
                  "p90_wall_s": _pct(v["wall"], 0.9),
                  "median_turns": statistics.median(v["turns"]) if v["turns"] else None}
              for k, v in sorted(by_model.items(), key=lambda kv: str(kv[0]))}
    return {"runs": len(rows), "runs_per_day": dict(sorted(by_day.items())), "by_model": models}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method usage", description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="*", help="usage.csv files (default: runs/method/usage.csv if it exists)")
    ap.add_argument("--bench", nargs="*", default=[], help="harness bench bank folders (runs/harness/bench/<bank>)")
    a = ap.parse_args(argv)
    files = [Path(p) for p in a.csv] or [p for p in [Path("runs/method/usage.csv")] if p.exists()]
    rows = []
    for p in files:
        rows += read_usage_csv(p)
    for b in a.bench:
        rows += read_bench(b)
    out = summarise(rows)
    out["sources"] = [str(p) for p in files] + list(a.bench)
    print(json.dumps(out, indent=1))
    return 0
