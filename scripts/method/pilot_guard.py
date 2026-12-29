"""Checks before a live pilot step (D-92.2, D-93.1). ``pilot_asof.ps1`` and ``pilot_day.ps1`` call it; any refusal exits 1.

``check --checkout DIR --pinned SHA``   the checkout is the ONE pilot checkout, holds the sealed store and runs the pinned code.
``plan --plans DIR --kind day|midweek|daily``  today's plan file (Melbourne date): its path, its pinned commit and how long to wait.

The pinned commit. The as-of pull commits its candidate packet and the day run commits the chain head, so HEAD moves while the
code stays. HEAD must therefore be the pinned commit or descend from it through the pilot's OWN data commits only: new files in
``eval/method_v1/pilot/live/`` and ``eval/method_v1/chain_heads/``, and new pins in ``config/seal.json``. Anything else refuses.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[2]
LAUNCH = Path(r"E:\priced-in-pc\priced-in-launch74")   # D-93.1: the one pilot checkout
TZ = ZoneInfo("Australia/Melbourne")
SEAL = "src/implied/method/config/seal.json"
DATA_DIRS = ("eval/method_v1/pilot/live/", "eval/method_v1/chain_heads/")
LAG = timedelta(hours=2)            # GKG publication lag after the as_of's 15-minute slot
MAX_WAIT_S = 30 * 60                # the 14:00 run of a 12:00 pull waits out the rest of the lag; a longer one is refused
MAX_AGE = timedelta(hours=12)       # D-88.4, as in pilot_day.ps1
KINDS = {"day": False, "midweek": True, "daily": True}          # kind: the plan's ``midweek`` flag (per-arm update banks)


class Refused(Exception):
    pass


def git(checkout: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, encoding="utf-8")
    if p.returncode:
        raise Refused(f"git {args[0]} failed: {p.stderr.strip()[:300]}")
    return p.stdout


def _seal_only_adds_pins(old: dict, new: dict) -> bool:
    a, b = old.get("pinned_candidates") or {}, new.get("pinned_candidates") or {}
    rest = [{k: v for k, v in d.items() if k != "pinned_candidates"} for d in (old, new)]
    return rest[0] == rest[1] and all(b.get(k) == v for k, v in a.items()) and all(
        k.startswith(DATA_DIRS[0]) for k in set(b) - set(a))


def check_checkout(checkout, pinned: str, *, launch: Path = LAUNCH, here: Path = HERE) -> str:
    """HEAD of the checkout, or Refused."""
    c = Path(checkout).resolve()
    if c != Path(launch).resolve():
        raise Refused(f"{c} is not the pilot checkout {launch} (D-93.1)")
    if Path(here).resolve() != c:
        raise Refused(f"these scripts are in {here}, not in the pilot checkout {c}")
    if not re.fullmatch(r"[0-9a-f]{40}", pinned or ""):
        raise Refused(f"no pinned commit (40 hex digits): {pinned!r}")
    if not (c / "runs" / "method" / "sealed" / "STORE.json").is_file():
        raise Refused("runs/method/sealed/ is missing: this checkout has no sealed store")
    branch = git(c, "branch", "--show-current").strip()
    if branch in ("", "main", "master"):
        raise Refused(f"use the pilot branch, not {branch or 'a detached HEAD'}")
    if git(c, "status", "--porcelain", "--untracked-files=no").strip():
        raise Refused("the checkout has uncommitted changes")
    if git(c, "status", "--porcelain", "--", "src", "scripts", ".claude").strip():
        raise Refused("the checkout has untracked code files")
    head = git(c, "rev-parse", "HEAD").strip()
    if head == pinned:
        return head
    if subprocess.run(["git", "-C", str(c), "merge-base", "--is-ancestor", pinned, head], capture_output=True).returncode:
        raise Refused(f"HEAD {head[:9]} does not descend from the pinned commit {pinned[:9]}")
    for line in git(c, "log", "--format=", "--name-status", "--no-renames", "-m", f"{pinned}..{head}").splitlines():
        if not line.strip():
            continue
        status, path = line.split("\t", 1)
        if path == SEAL and status == "M":
            continue
        if not (status == "A" and path.startswith(DATA_DIRS)):
            raise Refused(f"HEAD {head[:9]} is not the pinned commit {pinned[:9]}: {status} {path} changed since")
    old, new = (json.loads(git(c, "show", f"{x}:{SEAL}")) for x in (pinned, head))
    if not _seal_only_adds_pins(old, new):
        raise Refused(f"{SEAL} changed in more than new live pins since {pinned[:9]}")
    return head


def _when(s) -> datetime:
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("no time zone")
    return d.astimezone(timezone.utc)


def plan_path(plans, kind: str, now: datetime, days_back: int = 0) -> Path:
    return Path(plans) / f"{kind}-{now.astimezone(TZ).date() - timedelta(days=days_back):%Y%m%d}.json"


def todays_plan(plans, kind: str, now: datetime) -> dict:
    """{path, head, checkout, wait_s} of today's plan, or Refused."""
    p = plan_path(plans, kind, now)
    if not p.is_file():
        raise Refused(f"no plan for today: {p}")
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        as_of = _when(d["as_of_utc"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused(f"{p} is not a plan ({type(e).__name__}: {e})") from None
    if bool(d.get("midweek")) != KINDS[kind]:
        raise Refused(f"{p} is not a {kind} plan")
    if bool(d.get("daily")) != (kind == "daily"):
        raise Refused(f"{p} is {'not ' if kind == 'daily' else ''}a daily plan")
    if as_of.astimezone(TZ).date() != now.astimezone(TZ).date():
        raise Refused(f"{p} has as_of {d['as_of_utc']}, which is not today")
    if as_of > now:
        raise Refused(f"{p} has an as_of in the future")
    if now - as_of > MAX_AGE:
        raise Refused(f"{p} is older than {MAX_AGE.total_seconds() / 3600:g} h")
    slot = 900
    ready = datetime.fromtimestamp(math.ceil(as_of.timestamp() / slot) * slot, timezone.utc) + LAG
    wait = max(0, math.ceil((ready - now).total_seconds()))
    if wait > MAX_WAIT_S:
        raise Refused(f"{p} is under 2 h old: ready at {ready.astimezone(TZ):%H:%M} Melbourne time")
    return {"path": str(p), "head": d.get("head"), "checkout": d.get("checkout"), "wait_s": wait}


def main(argv=None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--checkout", required=True)
    c.add_argument("--pinned", required=True)
    for name in ("plan", "path"):
        p = sub.add_parser(name)
        p.add_argument("--plans", required=True)
        p.add_argument("--kind", choices=sorted(KINDS), required=True)
        p.add_argument("--days-back", type=int, default=0)
    a = ap.parse_args(argv)
    now = now or datetime.now(timezone.utc)
    try:
        if a.cmd == "check":
            out = {"ok": True, "head": check_checkout(a.checkout, a.pinned)}
        elif a.cmd == "plan":
            out = {"ok": True, **todays_plan(a.plans, a.kind, now)}
        else:
            out = {"ok": True, "path": str(plan_path(a.plans, a.kind, now, a.days_back))}
    except Refused as e:
        print(json.dumps({"ok": False, "refused": str(e)}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
