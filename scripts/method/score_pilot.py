"""Score the EXPLORE arms of one pilot day with the pinned scorer (D-94.2), from a checkout that is not the pilot's.

    python E:/priced-in-pc/priced-in-scorer/scripts/method/score_pilot.py --scorer <full commit> --plan <plan file> [--check]

launch74's own scorer mixes up the two arms' tool logs in its L1 recheck; PR #49's reads them per arm. So the pilot's outputs are
read here, with this checkout's code:

* This checkout is at ``--scorer`` with no changed file, and it is not the pilot's checkout.
* The seal is the PILOT's: registry, pins, looks log and sealed store are the pilot checkout's (this checkout doesn't have the
  live packets). A confirm row is therefore refused, as everywhere; this script has no option to open a look.
* Nothing in the pilot checkout is written: the files read are hashed before and after.
* Refused before the last t+7 of the bank (+10 minutes), without both arms' records, or without their leak scans.
* Late rule (D-96.2): a record that finished more than LATE_HOURS = 10 h after the pull (the plan's ``as_of_utc``) is late:
  left out of the primary, and prereg rule 3 (more than 10% of an arm missing or late: the pull is incomplete) is reported
  for the explore stream only (the sealed confirm stream is counted at its look). What was asked comes from the plan's bank
  (mid-week: each arm's own), so a task that was never started counts as missing too (56-S5, D-97.3).
* Output in a NEW folder ``<out>/<batch>``: resolutions.jsonl (hash chain), forecast.json, forecast.md, scorer.json.

``--check`` stops after the checks (nothing asked, nothing written). ``--resolutions FILE`` scores with given t+7 prices instead of
asking Kalshi (synthetic dry runs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.method import resolve, scoring, seal  # noqa: E402
from implied.method.bank.tasks import read_targets  # noqa: E402
from implied.method.schema import iter_jsonl, parse_utc  # noqa: E402

ARMS = ("b", "g0")
LATE_HOURS = 10        # D-96.2: a record that finished more than 10 h after its pull (the plan's as_of_utc) is late


def stop(why: str):
    raise SystemExit(f"REFUSED: {why}")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def use_pilot_seal(checkout: Path) -> None:
    """Read the pilot checkout's registry and looks log. A missing config or packet there refuses every read."""
    seal.REPO_ROOT = checkout
    seal.CONFIG_PATH = checkout / "src/implied/method/config/seal.json"
    seal.SEALED_ROOT = None
    if not seal.CONFIG_PATH.is_file():
        stop(f"{seal.CONFIG_PATH} is missing")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scorer", required=True, help="the pinned commit (40 characters)")
    ap.add_argument("--plan", required=True, type=Path, help=r"pilot_plans\day-YYYYMMDD.json or midweek-YYYYMMDD.json")
    ap.add_argument("--checkout", type=Path, default=Path("E:/priced-in-pc/priced-in-launch74"))
    ap.add_argument("--out", type=Path, default=Path("E:/priced-in-pc/pilot_scores"))
    ap.add_argument("--resolutions", type=Path, help="given t+7 prices (JSONL) instead of Kalshi's")
    ap.add_argument("--now", help="UTC time (default: the clock); only with --resolutions")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.now and not a.resolutions:
        ap.error("--now only with --resolutions")
    checkout = a.checkout.resolve()
    if checkout == ROOT or ROOT.is_relative_to(checkout):
        stop("run this from the scorer's checkout, not the pilot's")
    if git("rev-parse", "HEAD") != a.scorer.lower():
        stop(f"this checkout is at {git('rev-parse', 'HEAD')}, not at the pinned scorer {a.scorer}")
    if git("status", "--porcelain", "--untracked-files=no"):
        stop("this checkout has changed files")
    now = parse_utc(a.now) if a.now else datetime.now(timezone.utc)
    plan = json.loads(a.plan.read_text(encoding="utf-8-sig"))
    if Path(plan["checkout"]).resolve() != checkout:
        stop(f"the plan is of {plan['checkout']}")
    if not plan.get("as_of_utc"):
        stop("the plan has no as_of_utc: the pull's timestamp is needed for the late rule (D-96.2)")
    try:
        parse_utc(plan["as_of_utc"])
    except ValueError:
        stop(f"the plan's as_of_utc {plan['as_of_utc']!r} is not a UTC time")
    live, bank = checkout / "runs/method/live-pilot", Path(plan["bank"])
    banks = [bank / arm for arm in ARMS] if plan.get("midweek") else [bank]
    dirs = [live / f"{plan['batch']}-{arm}" for arm in ARMS]
    if not all(p.resolve().is_relative_to(live.resolve()) for p in [*banks, *dirs]):
        stop("the plan names a folder outside runs/method/live-pilot")
    out = a.out / plan["batch"]
    if out.resolve().is_relative_to(checkout):
        stop("--out is inside the pilot's checkout")
    if out.exists():
        stop(f"{out} exists: a score is never overwritten")
    use_pilot_seal(checkout)
    leaks, records = [], []
    for d in dirs:
        r, scans = d / "records.jsonl", sorted(d.glob("leaks-*.json"))
        n = sum(1 for _ in iter_jsonl(r)) if r.is_file() else 0  # guarded: a confirm row stops here
        if not n:
            stop(f"{d.name} has no records: this day is not complete (a void day is not scored)")
        if not scans:
            stop(f"{d.name} has no leak scan")
        if not scoring.load_records([r])[0]:                          # 56-S1: lines that all fail the schema are no records
            stop(f"{d.name} has no valid record: this day is not complete")
        records.append(r)
        leaks.append(scans[-1])
    due = [parse_utc(s["due_utc"]) for b in banks for t in read_targets(b) for s in t["targets"] if s["kind"] == "price_t_plus_7"]
    if not due:
        stop("the bank has no t+7 targets")
    ready = max(due) + timedelta(seconds=resolve.T7_GRACE_S)
    if now < ready:
        stop(f"day 7 is only complete at {ready:%Y-%m-%d %H:%M} UTC")
    used = [*records, *leaks, *(b / "targets/targets.jsonl" for b in banks), *(p for d in dirs for p in sorted(d.rglob("*.jsonl")))]
    before = {str(p): sha(p) for p in used}
    print(f"checked: {plan['batch']}, {len(due)} targets, scorer {a.scorer[:7]}")
    if a.check:
        return 0
    out.mkdir(parents=True)
    paths = lambda ps: [str(p) for p in ps]  # noqa: E731
    chain = a.resolutions or out / "resolutions.jsonl"
    if not a.resolutions:
        code = resolve.main(["--targets", *paths(banks), "--records", *paths(records), "--chain", str(chain)])
        if code:
            stop(f"resolve ended with {code}; {out} is not complete: move it away and start again")
    code = scoring.main(["--mode", "forecast", "--records", *paths(records), "--targets", *paths(banks), "--leaks", *paths(leaks),
                         "--resolutions", str(chain), "--batches", *paths(dirs),
                         "--batch-banks", *paths(banks if plan.get("midweek") else [bank] * len(dirs)), "--out", str(out / "forecast.json"),
                         "--md", str(out / "forecast.md"), "--now", now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "--pull-time", plan["as_of_utc"], "--late-hours", str(LATE_HOURS)])
    if {str(p): sha(p) for p in used} != before:
        stop("a file of the pilot changed while it was scored: do not use this score")
    report = json.loads((out / "forecast.json").read_text(encoding="utf-8")) if (out / "forecast.json").is_file() else {}
    rule3 = (report.get("rule3") or {}).get("incomplete")
    (out / "scorer.json").write_text(json.dumps({"scorer": a.scorer.lower(), "plan": str(a.plan), "plan_sha256": sha(a.plan),
                                                 "scored_at": now.isoformat(), "exit": code, "inputs_sha256": before,
                                                 "late_rule": (report.get("late_rule") or {}).get("rule"),
                                                 "rule3_explore_incomplete": rule3}, indent=1), encoding="utf-8")
    if rule3:
        print("RULE 3 (explore stream): INCOMPLETE, more than 10% of an arm's records missing or late; see forecast.md")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
