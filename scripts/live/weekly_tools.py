"""Model-free, network-free helpers of ``weekly.ps1`` (D-80): the post-append check, the chain head file, the run notes.

    python scripts/live/weekly_tools.py check --snapshot ID [--no-llm]
    python scripts/live/weekly_tools.py head
    python scripts/live/weekly_tools.py notes --start ISO --finish ISO --status TEXT [--snapshot ID]

``check`` and ``head`` open live.db read-only. Nothing here scores anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from implied.live import LIVE_DB, db  # noqa: E402

RUNS = ROOT / "runs" / "live"
LATE_AFTER = timedelta(hours=24)


def snapshot_time(snapshot_id: str) -> datetime:
    """The snapshot id is its UTC time (``collect.snapshot_id_for``)."""
    return datetime.strptime(snapshot_id, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def is_late(snapshot_id: str, finish: datetime) -> bool:
    """D-80: a run finishing MORE than 24 h after its snapshot is late."""
    return finish - snapshot_time(snapshot_id) > LATE_AFTER


def note_line(start: str, finish: str, status: str, snapshot_id: str = "") -> str:
    line = f"snapshot={snapshot_id or 'none'} start={start} finish={finish} status={status}"
    if snapshot_id:
        end = datetime.fromisoformat(finish)
        hours = (end - snapshot_time(snapshot_id)).total_seconds() / 3600
        line += f" hours_after_snapshot={hours:.2f}"
        if is_late(snapshot_id, end):
            line += " late"
    return line


def problems(con, snapshot_id: str, runs: Path, no_llm: bool) -> list:
    """What D-80's "all arms" lacks for this snapshot. An empty list means the run is complete."""
    by_arm = dict(con.execute("SELECT arm, COUNT(*) FROM forecast_log WHERE snapshot_id = ? GROUP BY arm",
                              (snapshot_id,)).fetchall())
    out = [f"no {a} forecast is logged" for a in (("B", "P0") if no_llm else ("B", "P0", "V12", "HP", "HP0"))
           if not by_arm.get(a)]
    if not no_llm:
        summary = json.loads((runs / snapshot_id / "forecast_summary.json").read_text(encoding="utf-8"))
        left = summary.get("labelling", {}).get("left", 0)
        if left:
            out.append(f"{left} pairs are unlabelled, so some targets lack V12/HP/HP0")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("check", "head", "notes"))
    ap.add_argument("--snapshot", default="")
    ap.add_argument("--db", default=LIVE_DB)
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--start")
    ap.add_argument("--finish")
    ap.add_argument("--status")
    args = ap.parse_args(argv)
    if args.command == "notes":
        line = note_line(args.start, args.finish, args.status, args.snapshot)
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        with open(args.runs_dir / "RUN_NOTES.txt", "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        print(line)
        return 0
    con = db.connect_readonly(args.db)
    chain = db.verify_chain(con)
    print(json.dumps(chain))
    if not chain["ok"]:
        print("STOP: the hash chain is broken")
        return 1
    if args.command == "head":
        text = f"{datetime.now(timezone.utc):%Y-%m-%d} seq {chain['seq']} head {chain['head']}\n"
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        (args.runs_dir / "CHAIN_HEAD.txt").write_text(text, encoding="utf-8", newline="\n")
        print(text, end="")
        return 0
    for p in problems(con, args.snapshot, args.runs_dir, args.no_llm):
        print(f"PROBLEM: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
