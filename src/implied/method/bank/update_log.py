"""``update-log`` (WS-4d): what changed between an update record and the record it updates, as one ``change`` entry per record in the
method hash chain.

    python -m implied.method update-log --bank <update bank>/<arm> --batch <batch folder> --chain <chain>.jsonl [--dry-run]

The differences are computed from the two records, never taken from the model's word. ``matches_change_log`` says whether the
record's own last ``change_log`` entry tells the same story; a mismatch is written down, not hidden and not fatal. Explore stream only:
the readers refuse confirm rows. Running it twice adds nothing (one entry per record id); a record that changed since its entry is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..chain import Chain
from .tasks import FORECAST, read_tasks

__all__ = ["diff", "entries_for", "cli_main"]

TOL = 1e-6


def diff(prior: dict, new: dict) -> dict:
    """The change from ``prior`` to ``new`` (two record dicts of one question)."""
    old, now = ({e["id"]: e for e in r.get("evidence") or []} for r in (prior, new))
    off = lambda e: not e.get("enabled", True)  # noqa: E731
    added = sorted(i for i in now if i not in old and not off(now[i]))
    removed = sorted(i for i in old if not off(old[i]) and (i not in now or off(now[i])))
    changed = sorted(i for i in now if i in old and not off(now[i]) and now[i] != old[i])
    out = {"evidence_added": added, "evidence_removed": removed, "evidence_changed": changed,
           "p0_before": prior["base_rate"]["p0"], "p0_after": new["base_rate"]["p0"], "q_before": prior["q"], "q_after": new["q"],
           "price_before": (prior.get("log") or {}).get("market_price_seen"), "price_after": (new.get("log") or {}).get("market_price_seen")}
    said, bad = (new.get("change_log") or [None])[-1], []
    if said is None or len(new["change_log"]) != len(prior.get("change_log") or []) + 1:
        bad.append("not exactly one new change_log entry")
    if said:
        bad += [k for k in ("q_before", "q_after") if abs(said[k] - out[k]) > TOL]
        bad += [k for k in ("evidence_added", "evidence_removed", "evidence_changed") if sorted(said.get(k) or []) != out[k]]
        out["reason"] = said.get("reason")
    return {**out, "matches_change_log": not bad, "mismatch": bad}


def entries_for(bank, batch) -> tuple[list[tuple], dict]:
    """([(kind, payload, key)], counts) for the update tasks of one arm's bank and its finished batch."""
    from ..scoring import load_records
    tasks = {t["task_id"]: t for t in read_tasks(bank, FORECAST)}
    if not tasks or any(not t.get("prior_record") for t in tasks.values()):
        raise ValueError(f"{bank} is not one arm's update bank (every task needs a prior_record)")
    recs, bad = load_records([Path(batch) / "records.jsonl"])
    items, done = [], set()
    for r in recs:
        tid = r.record_id.split("|")[0]
        if tid not in tasks:
            raise ValueError(f"{r.record_id} is not a task of {bank}")
        prior, new = tasks[tid]["prior_record"], r.model_dump(mode="json")
        if (prior.get("log") or {}).get("runner_id") != r.log.runner_id:
            raise ValueError(f"{r.record_id}: its prior is a record of {(prior.get('log') or {}).get('runner_id')}, another arm")
        done.add(tid)
        items.append(("change", {"record_id": r.record_id, "record_hash": r.chain.hash if r.chain else None, "prior_record_id": prior["record_id"],
                                 "prior_as_of": prior["as_of"], "as_of": new["as_of"], "ticker": tasks[tid]["ticker"], **diff(prior, new)}, r.record_id))
    return items, {"tasks": len(tasks), "records": len(items), "invalid_lines": len(bad), "no_record": len(tasks) - len(done),
                   "mismatches": sum(not p["matches_change_log"] for _, p, _ in items)}


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    """0 written (or nothing new), 2 refused or a usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method update-log", description=__doc__.split("\n")[0])
    for x in ("--bank", "--batch", "--chain"):
        ap.add_argument(x, required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the entries, write nothing")
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        items, counts = entries_for(a.bank, a.batch)
        chain = Chain(a.chain)
        have = {e.get("key"): e["payload"] for e in chain.entries("change")} if Path(a.chain).exists() else {}
        new = [x for x in items if x[2] not in have]
        other = [k for _, p, k in items if k in have and {**have[k], "reason": None} != {**p, "reason": None}]
        if other:
            raise ValueError(f"{len(other)} records differ from their entry in the chain (made again?), first: {other[0]}")
        if a.dry_run:
            print(json.dumps({"ok": True, "dry_run": True, **counts, "new": [x[1] for x in new]}, indent=1))
            return 0
        if new:
            chain.append_many(new, unique_keys=True)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        return 2
    print(json.dumps({"ok": True, **counts, "written": len(new), "already_there": len(items) - len(new)}))
    return 0


if __name__ == "__main__":
    sys.exit(cli_main())
