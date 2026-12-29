"""D-90.1: drop the pilot candidates that overlap the legacy M5 smoke bank (``20261212T082147Z``).

M5 stays a smoke set. Every pilot candidate whose market, event or cluster touches an M5 task leaves the pilot: the
WHOLE cluster goes (both questions of a ladder pair). Committed candidate files are never edited, so the drop is its own
committed file ``eval/method_v1/pilot/pilot_drop_<name>.json`` (pinned with its SHA-256 in ``config/seal.json``
``drop_files``). It holds the M5 identities (task ids, tickers, events; no price, book, volume or target) and the
dropped candidates (pull file, task id, ticker, event, cluster id, split, the overlapping keys).

Who reads it:

* ``seal.registry``: a dropped cluster is not a confirm unit any more (M5 smoke records can be read without a look).
* ``pilot.quotas`` (via ``pilot.build_pilot_pull``): dropped clusters do not count as "have", so later pulls replace
  them; they stay frozen in the draw (never redrawn), and every M5 identity is frozen too, so no later pull, in the
  candidate folder or the live folder, draws a cluster linked to an M5 task.
* ``signals.pilot_refusal`` is unchanged: base rates keep refusing dropped candidates' events (the safe side).

Overlap = a candidate's seal keys (``seal._candidate_keys``: ticker / market id, own event, twin events, the ``event:``
cluster links) meet an M5 task's keys (its ticker / market id, its event). Then the candidate's whole cluster is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

__all__ = ["DROP_PREFIX", "DROP_VERSION", "m5_identities", "overlap_keys", "build_drop", "load_drops",
           "dropped_clusters", "frozen_items", "cli_main"]

DROP_PREFIX = "pilot_drop_"
DROP_VERSION = "pilot-drop-v1"
_VENUE = ("kalshi:", "polymarket:")
_ROOT = Path(__file__).resolve().parents[4]
CANDIDATE_DIR = _ROOT / "eval" / "method_v1" / "pilot"


def _norm(t) -> str:
    t = str(t)
    for v in _VENUE:
        if t.startswith(v):
            return t[len(v):]
    return t


def _task_rows(bank_dir: Path) -> list[dict]:
    rows = []
    for f in sorted((Path(bank_dir) / "tasks").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise FileNotFoundError(f"{bank_dir}: no tasks/*.jsonl rows")
    return rows


def m5_identities(bank_dir) -> dict:
    """The identities of every task of a bank: task ids, tickers, events (nothing priced)."""
    rows = _task_rows(Path(bank_dir))
    bank_ids = sorted({str(r.get("bank_id")) for r in rows if r.get("bank_id")})
    return {"bank_ids": bank_ids, "n_tasks": len(rows),
            "task_ids": sorted({r["task_id"] for r in rows}),
            "tickers": sorted({_norm(t) for r in rows for t in (r.get("ticker"), r.get("market_id")) if t}),
            "events": sorted({r["event_ticker"] for r in rows if r.get("event_ticker")})}


def overlap_keys(ident: dict) -> set:
    return {f"tk:{t}" for t in ident["tickers"]} | {f"ev:{e}" for e in ident["events"]} \
        | {f"task:{t}" for t in ident["task_ids"]}


def build_drop(bank_dir, cand_dir=CANDIDATE_DIR, name: str = "m5", decision: str = "D-90.1") -> dict:
    """The drop document for every committed candidate file in ``cand_dir`` (and its ``live`` folder)."""
    from .. import seal
    ident = m5_identities(bank_dir)
    keys = overlap_keys(ident)
    d = Path(cand_dir)
    files = sorted([*d.glob("pilot_pull_*.json"), *(d / "live").glob("pilot_pull_*.json")])
    hit_clusters: dict = {}
    cands = []
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        rel = f.relative_to(d).as_posix()
        for c in doc.get("candidates") or ():
            cands.append((rel, c))
            ov = sorted(seal._candidate_keys(c) & keys)
            if ov:
                hit_clusters.setdefault(c["cluster_id"], set()).update(ov)
    dropped = []
    for rel, c in cands:
        if c["cluster_id"] in hit_clusters:
            dropped.append({"pull_file": rel, "task_id": c["task_id"], "ticker": c["ticker"],
                            "event_ticker": c["event_ticker"], "cluster_id": c["cluster_id"], "split": c.get("split"),
                            "stratum": c.get("stratum"),
                            "overlap": sorted(hit_clusters[c["cluster_id"]])})
    by_file: dict = {}
    for x in dropped:
        by_file[x["pull_file"]] = by_file.get(x["pull_file"], 0) + 1
    doc = {"drop_version": DROP_VERSION, "name": name, "decision": decision,
           "reason": "legacy M5 smoke bank overlap: M5 stays a smoke set; the pilot drops every candidate cluster "
                     "whose market, event or cluster touches an M5 task",
           "source_bank": {**{k: ident[k] for k in ("bank_ids", "n_tasks")},
                           "identities_sha256": hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()},
           "m5": {k: ident[k] for k in ("task_ids", "tickers", "events")},
           "candidate_files": [f.relative_to(d).as_posix() for f in files],
           "counts": {"candidates_checked": len(cands), "dropped_questions": len(dropped),
                      "dropped_clusters": len(hit_clusters),
                      "dropped_confirm_clusters": len({x["cluster_id"] for x in dropped if x["split"] == "confirm"}),
                      "dropped_by_file": by_file},
           "dropped": dropped}
    from .pilot import check_no_prices
    check_no_prices(doc)
    return doc


def _pinned() -> dict:
    """{resolved path: SHA-256} of the drop files pinned in config/seal.json (re-review B-S1)."""
    from .. import seal
    cfg = seal.load_config()
    return {(seal.REPO_ROOT / rel).resolve(): str(sha).upper() for rel, sha in (cfg.get("drop_files") or {}).items()}


def load_drops(dirs: Iterable = (CANDIDATE_DIR,), pinned_only: bool = True) -> list[dict]:
    """The drop files in ``dirs``. ``pinned_only`` (default): only files pinned in config/seal.json with their exact
    SHA-256 count, so a stray or edited file can steer neither the quotas nor the draw; others are skipped."""
    from .. import seal
    pins = _pinned() if pinned_only else None
    out, seen = [], set()
    for d in dirs:
        d = Path(d)
        for f in sorted(d.glob(f"{DROP_PREFIX}*.json")) if d.is_dir() else ():
            r = f.resolve()
            if r in seen:
                continue
            seen.add(r)
            if pins is not None and pins.get(r) != seal._sha_file(f):
                continue
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def dropped_clusters(drops: Iterable[dict]) -> set:
    return {x["cluster_id"] for doc in drops for x in doc.get("dropped") or ()}


def frozen_items(drops: Iterable[dict]) -> list[dict]:
    """Draw-blocking items for the M5 identities: one per M5 event (``event_ticker`` + its ``event:`` link)."""
    evs = sorted({e for doc in drops for e in (doc.get("m5") or {}).get("events") or ()})
    return [{"event_ticker": e, "cluster_links": [f"event:{e}"]} for e in evs]


def cli_main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method.bank.pilot_drop", description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True, help="the legacy bank folder (holds tasks/*.jsonl)")
    ap.add_argument("--candidates", default=str(CANDIDATE_DIR))
    ap.add_argument("--name", default="m5")
    ap.add_argument("--write", action="store_true", help="write eval/.../pilot_drop_<name>.json (never overwrites)")
    a = ap.parse_args(argv)
    doc = build_drop(a.bank, a.candidates, a.name)
    if a.write:
        p = Path(a.candidates) / f"{DROP_PREFIX}{a.name}.json"
        if p.exists():
            raise FileExistsError(f"{p} exists; a drop file is never overwritten")
        p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        doc["file"] = str(p)
    print(json.dumps({"ok": True, "counts": doc["counts"], "file": doc.get("file")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(cli_main())
