"""WS-4d: the mid-week UPDATE bank of one pilot as-of batch (D-86 cadence; PILOT_PREREG_DRAFT decision 10).

At as_of + about 3 days, every question of an as-of bank that an arm answered gets one update task for THAT arm: a
``forecast`` task at the update's own as_of (a fresh read-only Kalshi pull: the new visible price), carrying the arm's
own earlier record in ``prior_record`` (the prompt shows it with the skill's UPDATE rule). Per-arm banks, so one arm never
sees the other's record: ``<out>/<update_id>/<arm>/`` with ``tasks/forecast.jsonl`` and ``targets/targets.jsonl``.

Scoring (decision 10, a SECONDARY metric): the update's ``price_t_plus_7`` is due at the ORIGINAL as_of + 7 days (the same
label as the as-of forecast); its ``no_change`` baseline is the price at the update's as_of. ``horizon_days`` = whole days
left to that due time. Target ``notes`` carry ``update_of:<as-of task id>``; cluster id and links are the original's.

Skipped and counted: a market that is no longer open or priced in the pull (``not_open``), a question without a record in
that arm (``no_prior``), an original due time already passed (``past_due``).

**Daily loop (explore only).** ``subset`` + ``seed`` take the same few questions every day: the first ``subset`` task ids in the order of
SHA-256(seed, task id), chosen before any price is read. An arm may have several batch folders (the as-of batch and earlier
updates); its prior is the latest record before the new as_of, so each update follows the last one.

**Confirm stream.** The confirm as-of bank and its records live in the sealed store. ``sealed=True`` reads them there
with raw file reads (no ``seal.guard``: nothing leaves the store), writes the update banks to
``<sealed_root>/banks/<update_id>/<arm>/`` and returns COUNTS only, never a q or a price. The refusal rule is
that ``sealed=True`` requires every input path and the output to be inside the sealed root; the opposite case (a sealed
input with ``sealed=False``) goes through the guarded readers and is refused without a look.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable, Optional

from ...forecaster import exclusions as excl_mod
from .. import seal
from . import BANK_VERSION, kalshi_live
from .families import families_of
from .sample import bank_id_for
from .tasks import FORECAST, TARGETS_DIR, TARGETS_FILE, build_task, read_targets, read_tasks, write_bank
from .twins import TwinIndex

__all__ = ["UPDATE_VERSION", "update_id_for", "subset_of", "prior_records", "build_update_bank", "cli_main"]

UPDATE_VERSION = "update-bank-v1"


def update_id_for(orig_bank_id: str, as_of: int) -> str:
    return f"{orig_bank_id}-u-{bank_id_for(as_of)}"


def subset_of(task_ids, n: int, seed: str) -> set:
    """The same ``n`` ids for the same seed, whatever the order of the input (no price, no label is looked at)."""
    return set(sorted(task_ids, key=lambda t: hashlib.sha256(f"{seed}|{t}".encode()).hexdigest())[:n])


def _raw_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def _inside(p: Path, root: Path) -> bool:
    return Path(p).resolve().is_relative_to(Path(root).resolve())


def prior_records(batch_dir, task_ids: set, sealed: bool, before: Optional[int] = None, refused: Callable = lambda d: set()) -> dict:
    """{task id: the latest record (by as_of, then file order) of that question in the ``records.jsonl`` of one batch folder or of
    several; ``before``: only records made before that time}. ``refused(folder)``: record ids of that folder to leave out."""
    from ..schema import iter_jsonl, parse_utc  # iter_jsonl is guarded: a confirm record is refused without a look
    rows = []
    for d in batch_dir if isinstance(batch_dir, (list, tuple)) else [batch_dir]:
        p = Path(d) / "records.jsonl"
        got = _raw_jsonl(p) if sealed else [r for _, r in iter_jsonl(p) if isinstance(r, dict)] if p.is_file() else []
        out_ids = refused(Path(d)) if got else set()
        rows += [r for r in got if r.get("record_id") not in out_ids]
    when = {id(r): parse_utc(r["as_of"]).timestamp() for r in rows if r.get("as_of")}
    rows = sorted((r for r in rows if id(r) in when and (before is None or when[id(r)] < before)), key=lambda r: when[id(r)])
    out = {}
    for r in rows:
        rid = str(r.get("record_id") or "")
        tid = next((t for t in task_ids if rid.startswith(t)), None)
        if tid:
            out[tid] = r
    return out


def _refused_ids(batch_dir: Path) -> set:
    """Record ids of a batch that may not be handed on: no complete leak scan, or a leak flag. An L1 failure is no reason: the pilot
    scores those records too, and the local arm fails L1 so often that its loop would be empty."""
    from ..schema import iter_jsonl
    from ..scoring import load_leaks
    scans = load_leaks(sorted(Path(batch_dir).glob("leaks-*.json")))

    def clean(r: dict) -> bool:                                  # as scoring.leak_for: a scan of another run of this id does not count
        h = (r.get("chain") or {}).get("hash")
        e = scans.get(f"hash:{h}") if h else None
        if e is None:
            e = scans.get(r.get("record_id"))
            if e and h and e.get("hash") not in (None, h):
                return False
        return bool(e and e["complete"] and not e["flag"])
    return {r.get("record_id") for _, r in iter_jsonl(Path(batch_dir) / "records.jsonl") if isinstance(r, dict) and not clean(r)}


def _one_runner_per_arm(priors: dict) -> None:
    """Each arm's priors come from one runner, and no two arms share one: an arm never sees the other's record."""
    who = {arm: {str((r.get("log") or {}).get("runner_id")) for r in recs.values()} for arm, recs in priors.items()}
    if any(len(w) > 1 for w in who.values()) or len({x for w in who.values() for x in w}) < sum(len(w) for w in who.values()):
        raise ValueError(f"the batch folders mix the arms' runners: { {a: sorted(w) for a, w in sorted(who.items())} }")


def build_update_bank(as_of_bank, arms: dict, out_root, as_of: Optional[int] = None, fetch=None, sealed: bool = False,
                      max_pages: int = 10_000, say: Callable = print, exclusions=None, subset: Optional[int] = None,
                      seed: Optional[str] = None) -> dict:
    """``as_of_bank``: the as-of bank folder (explore, or the sealed confirm bank with ``sealed=True``). ``arms``:
    {arm name: that arm's batch folder}. Returns the manifest (counts; with ``sealed`` nothing priced)."""
    as_of = int(as_of if as_of is not None else time.time())
    bank = Path(as_of_bank)
    root = seal.sealed_root()
    if (subset is None) != (seed is None) or (subset is not None and subset < 1):
        raise ValueError("subset needs a positive number and a seed")
    arms = {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in arms.items()}
    if sealed:
        if subset is not None:
            raise seal.SealError("the daily subset is for the explore stream only")
        for p in [bank, *(d for ds in arms.values() for d in ds)]:
            if not _inside(p, root):
                raise seal.SealError(f"sealed=True but {p} is outside the sealed store {root}")
        out_base = root / "banks"
    else:
        out_base = Path(out_root)
    tasks0 = read_tasks(bank, FORECAST)
    if not tasks0:
        raise ValueError(f"{bank}: no forecast tasks")
    orig_ids = {t["bank_id"] for t in tasks0}
    if len(orig_ids) != 1:
        raise ValueError(f"{bank}: tasks of several banks {sorted(orig_ids)}")
    orig_id = orig_ids.pop()
    if any(t.get("prior_record") for t in tasks0):
        raise ValueError(f"{bank} is itself an update bank: update the as-of bank")
    if any(t["as_of_ts"] >= as_of for t in tasks0):
        raise ValueError("the update as_of must be after the as-of bank's as_of")
    targets0 = {t["task_id"]: t for t in (_raw_jsonl(bank / TARGETS_DIR / TARGETS_FILE) if sealed else read_targets(bank))}
    if subset is not None:
        chosen = subset_of([t["task_id"] for t in tasks0], subset, seed)
        tasks0 = [t for t in tasks0 if t["task_id"] in chosen]
    uid = update_id_for(orig_id, as_of)
    out = out_base / uid
    if out.exists() and any(out.rglob("*.jsonl")):
        raise FileExistsError(f"{out} already holds an update bank; never overwritten")
    ids = {t["task_id"] for t in tasks0}
    # the daily loop hands a record on for days, so a flagged one stops there; the pilot's mid-week rule is unchanged
    refused = _refused_ids if subset is not None else lambda d: set()
    priors = {arm: prior_records(d, ids, sealed, as_of, refused) for arm, d in arms.items()}
    _one_runner_per_arm(priors)
    fetch = fetch or kalshi_live.make_fetcher()
    rows, events, _ = kalshi_live.pull(fetch, None, now=as_of, max_pages=max_pages, say=say, also_categories=("crypto",))
    by_ticker = {r["ticker"]: r for r in rows}
    fams = families_of(events)
    index = TwinIndex(rows)
    price_of = {r["ticker"]: r["price"] for r in rows}
    counts = {arm: {"tasks": 0, "no_prior": 0} for arm in arms}
    skipped = {"not_open": 0, "past_due": 0}
    per_arm: dict = {arm: ([], []) for arm in arms}
    for t0 in tasks0:
        tg0 = targets0.get(t0["task_id"])
        if tg0 is None:
            raise ValueError(f"{t0['task_id']}: no target in {bank}")
        due = next((s["due_utc"] for s in tg0["targets"] if s["kind"] == "price_t_plus_7"), None)
        outcome = next((s for s in tg0["targets"] if s["kind"] == "outcome"), None)
        from ..schema import parse_utc
        due_ts = int(parse_utc(due).timestamp()) if due else None
        if due_ts is None or due_ts <= as_of:
            skipped["past_due"] += 1
            continue
        row = by_ticker.get(t0["ticker"])
        if row is None or row.get("price") is None:
            skipped["not_open"] += 1
            continue
        fam = fams.get(row["event_ticker"])
        task, target = build_task(row, FORECAST, as_of, uid, family=fam, stratum=tg0.get("stratum") or "",
                                  family_prices={m: price_of.get(m) for m in (fam["members"] if fam else ())},
                                  twin_prices=index.twin_prices(row["ticker"]), cluster_links=tg0.get("cluster_links"),
                                  cluster_id=tg0.get("cluster_id"))
        specs = [{"kind": "price_t_plus_7", "value": None, "due_utc": due}]
        if outcome:
            specs.append(dict(outcome))
        target = target.model_validate({**target.model_dump(mode="json"), "targets": specs,
                                        "notes": [*target.notes, f"update_of:{t0['task_id']}",
                                                  f"update_version:{UPDATE_VERSION}"]})
        left = max(1, math.ceil((due_ts - as_of) / 86400))
        for arm in arms:
            rec = priors[arm].get(t0["task_id"])
            if rec is None:
                counts[arm]["no_prior"] += 1
                continue
            instr = (task.instructions + f" This is the {'daily' if subset is not None else 'mid-week'} UPDATE of your earlier record "
                     f"(prior_record, made at {rec['as_of']}); the question is scored against the market price at {due}.")
            ta = task.model_validate({**task.model_dump(mode="json"), "horizon_days": left, "instructions": instr,
                                      "prior_record": rec})
            per_arm[arm][0].append(ta)
            per_arm[arm][1].append(target)
            counts[arm]["tasks"] += 1
    files = {}
    for arm, (ts, tgs) in per_arm.items():
        excl_mod.check_rows([t.agent_view() for t in ts] + [t.model_dump(mode="json") for t in tgs], "method update bank")
        files[arm] = write_bank(out / arm, ts, tgs)
    manifest = {"update_version": UPDATE_VERSION, "bank_version": BANK_VERSION, "update_id": uid,
                "orig_bank_id": orig_id, "as_of": as_of, "sealed": sealed, "arms": sorted(arms),
                "counts": counts, "skipped": skipped, "orig_tasks": len(tasks0), "subset": subset, "seed": seed,
                "files": {arm: f for arm, f in files.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    if sealed:  # counts only: no path names a record, no q, no price
        return {k: manifest[k] for k in ("update_version", "update_id", "orig_bank_id", "as_of", "sealed", "arms",
                                          "counts", "skipped", "orig_tasks")}
    return {**manifest, "out": str(out)}


def cli_main(argv: Optional[list] = None) -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m implied.method update-bank", description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True, help="the as-of bank folder")
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=BATCH_DIR",
                    help="an arm and its as-of batch folder, e.g. b=runs/method/live-pilot/pilot-X-b (repeat; the same NAME again adds "
                         "an earlier update batch)")
    ap.add_argument("--subset", type=int, help="daily loop: only this many questions, the same ones for the same --seed (explore only)")
    ap.add_argument("--seed", help="any text; needed with --subset")
    ap.add_argument("--out", default="runs/method/live-pilot/updates")
    ap.add_argument("--sealed", action="store_true", help="confirm stream: inputs and output inside the sealed store")
    ap.add_argument("--from-raw", help="replay a saved raw/ folder (tests)")
    ap.add_argument("--max-pages", type=int, default=10_000)
    a = ap.parse_args(argv)
    arms: dict = {}
    for x in a.arm:
        name, _, d = x.partition("=")
        if not name or not d or Path(d) in arms.get(name, []):
            ap.error(f"--arm {x!r}: NAME=BATCH_DIR, each folder once")
        arms.setdefault(name, []).append(Path(d))
    as_of = kalshi_live.raw_as_of(a.from_raw) if a.from_raw else None
    m = build_update_bank(a.bank, arms, a.out, as_of=as_of, fetch=kalshi_live.make_fetcher(a.from_raw), sealed=a.sealed,
                          max_pages=a.max_pages, say=lambda s: print(s, file=sys.stderr), subset=a.subset, seed=a.seed)
    print(json.dumps({"ok": True, **m}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
