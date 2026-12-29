"""Dataset exporter for a future local model's narrow roles (WS-8a). It writes files; it trains nothing.

    python -m implied.method export --bank <bank> [...] --train-before YYYY-MM-DD --out <folder>
        [--records <local records.jsonl> [...] --leaks <leak report> [...]] [--resolutions <r.jsonl> [...]]

Three roles, one JSONL row each: ``{"role", "split", "task_id", "cluster", "as_of", "input", "target"}``.

* ``write_record``: input = the agent's view of the question and, if a local record exists, its evidence items (claim, url,
  date). target = None: this is an RL prompt, scored by a reward function; there is no text to imitate.
* ``aggregate``: input = the question, the base rate and the same evidence items. target = a NUMBER: the market price at
  as_of (hidden_price) or the resolved outcome.
* ``coherence``: input = the labels, strikes and prices of a family. target = the rule's verdict (a ladder that is not
  monotone, or exclusive prices that sum above 1, by more than ``SLACK``). Label-free: no forecaster is involved.

Rules in code:

1. **No model output is ever a target.** ``Target`` takes a number or a yes/no from one of three sources: the market's
   snapshot, the resolver, the rule. Records are read only from a ``local:`` runner with a model on ``LOCAL_MODELS``; the
   records of any other model are refused even as input. There is no switch for it.
2. **Evaluation data never leaves.** Every bank row passes ``trainable.assert_trainable`` (``evaluation_only``, as_of from 1 Dec 2026
   on) and ``forecaster.exclusions.check_rows`` (D-54; twins and family members too, and again on the finished rows). All banks
   made so far are evaluation-only, so today the exporter refuses every one of them. A bank built from TRAIN dates says
   ``evaluation_only: false``, which ``bank.tasks`` accepts only for an as_of before 1 Dec 2026.
3. **Confirm-stream rows are refused** (``seal.is_confirm``) before any target is opened, so a refusal never uses up a look.
4. **Chronological split by cluster.** train = as_of before ``--train-before``; val = the rest, without clusters that train has.
   Clusters are worked out over all banks together. An OUTCOME is a label only if its ``resolved_at`` is known, not in the future
   and before 1 Dec 2026 (D-49), and for a train row before ``--train-before``: train never knows something from val's time.
5. A record is used only if its leak scan is complete and clean and every source date is at or before as_of (L1 ``source_dates``),
   in every mode. An evidence item that states a protected price (the target's, its family's, a twin's) or names a prediction
   market is dropped; a reference class that does so is left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

__all__ = ["EXPORT_VERSION", "SLACK", "ExportError", "Target", "is_local_model", "family_verdict", "build", "main"]

EXPORT_VERSION = "export-v0.2"
SLACK = 0.02                                     # 2 cents, as in the coherence scan (a candidate, not an arbitrage claim)
ROLES = ("write_record", "aggregate", "coherence")
SOURCES = {"price_at_as_of": "market_snapshot", "outcome": "resolver", "violates": "rule"}
LOCAL_MODELS = frozenset({"qwen3:8b"})           # exact names; the only local model of the project (D-90). Add one here by review.
_MARKET_TALK = re.compile(r"kalshi|polymarket|predictit|manifold|metaculus|betfair|smarkets|prediction[- ]markets?|"
                          r"betting (?:odds|markets?)|bookmakers?|bookies?|sportsbooks?|implied probabilit", re.I)
PRICE_KEYS = {"price", "bid", "ask", "last", "snapshot", "targets", "family_snapshot", "twin_snapshot", "q", "q_raw", "log_lr"}


class ExportError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    """The only thing a row may be trained towards."""
    kind: str
    value: Union[float, bool]
    source: str

    def __post_init__(self):
        if SOURCES.get(self.kind) != self.source:
            raise ExportError(f"target {self.kind!r} from {self.source!r}: targets come only from {sorted(SOURCES.items())}")
        ok = isinstance(self.value, bool) if self.kind == "violates" else (
            isinstance(self.value, (int, float)) and not isinstance(self.value, bool) and 0 <= self.value <= 1)
        if not ok:
            raise ExportError(f"target {self.kind} must be a {'yes/no' if self.kind == 'violates' else 'number in [0, 1]'}, "
                              f"not {type(self.value).__name__}")


def is_local_model(model: Optional[str], runner_id: Optional[str] = None) -> bool:
    """True only for a model on ``LOCAL_MODELS`` that a ``local:`` runner ran: every other name counts as a frontier model."""
    return str(model or "").removeprefix("ollama:") in LOCAL_MODELS and str(runner_id or "").startswith("local:")


def _no_prices(obj: Any, where: str) -> None:
    if isinstance(obj, dict):
        hit = sorted(PRICE_KEYS & set(obj))
        if hit:
            raise ExportError(f"{where}: the input holds {hit}")
        for v in obj.values():
            _no_prices(v, where)
    elif isinstance(obj, list):
        for v in obj:
            _no_prices(v, where)


def family_verdict(relation: str, prices: Sequence[float]) -> Optional[bool]:
    """Do these prices (in the family's order) break the rule of their relation? None when the relation has no rule."""
    slack = SLACK + 1e-9                                        # a gap of exactly 2 cents is no violation, whatever the float noise
    pairs = [(a, b) for i, a in enumerate(prices) for b in prices[i + 1:]]
    if relation == "ladder_above":
        return any(b > a + slack for a, b in pairs)
    if relation == "ladder_below":
        return any(b < a - slack for a, b in pairs)
    if relation == "mutually_exclusive":
        return sum(prices) > 1 + slack
    return None


def _check_rows(rows: list[dict], what: str) -> None:
    from ..forecaster.exclusions import check_rows
    from . import seal
    from .trainable import assert_trainable
    if any(seal.is_confirm(r) for r in rows):
        raise ExportError(f"{what} holds confirm-stream rows: they are never exported")
    assert_trainable(rows, what)
    check_rows(rows, what)
    # tickers are written without a venue in these fields, which check_rows cannot read
    check_rows([json.dumps([f"kalshi:{m}" for r in rows for m in (*(r.get("twin_snapshot") or ()), *(r.get("family_snapshot") or ()),
                                                                  *(r.get("denied_tickers") or ()),
                                                                  r.get("event_ticker"), r.get("ticker")) if m])], f"{what} (twins and family)")


def check_finished(rows: list) -> None:
    """D-54 once more on the rows as written: every venue id in any text."""
    from ..forecaster.exclusions import check_rows
    check_rows(rows, "the finished rows")


def _says_price(text: Optional[str], protected: list) -> bool:
    from .bank.tasks import MARKET_LINK, find_prices
    text = text or ""
    both = [x for p in protected for x in (p, 1 - p)]            # a price is also told by the price of No
    for p in both:
        pct = f"{p * 100:.1f}".rstrip("0").rstrip(".")
        if re.search(rf"(?<![\d.]){re.escape(pct)}(?:\.0+)?\s*(?:pc\b|(?:in|out of)\s+(?:100|a hundred|one hundred)\b)", text, re.I):
            return True
    return bool(_MARKET_TALK.search(text) or MARKET_LINK.search(text) or find_prices(text, both))


def _evidence(rec, protected: list, n: Counter) -> list[dict]:
    """The enabled items without those that state a protected price or name a prediction market."""
    on = [e for e in rec.evidence if e.enabled]
    keep = [e for e in on if not _says_price(f"{e.claim} {e.source_url}", protected)]
    n["evidence_dropped_states_a_price"] += len(on) - len(keep)
    return [{"claim": e.claim, "source_url": e.source_url, "published_at": e.published_at} for e in keep]


def _why_not_usable(rec, scans: dict) -> Optional[str]:
    from .l1 import _check_source_dates
    from .scoring import leak_for
    lk = leak_for(scans, rec)
    if not (lk and lk["complete"] and not lk["flag"]):
        return "record_not_clean"
    return None if _check_source_dates(rec)["ok"] else "record_source_after_as_of"


def _outcome(got: Optional[dict], train: bool, cut: date, now: datetime) -> tuple[Optional[float], str]:
    """(0.0 or 1.0, "") when the resolution may be a label, else (None, the counter that says why not)."""
    from .schema import parse_utc
    from .trainable import EVALUATION_FROM
    if not got or got.get("value") not in (0, 1) or isinstance(got["value"], bool):
        return None, "no_label_yet"
    if not got.get("resolved_at"):
        return None, "outcome_without_a_date"
    at = parse_utc(got["resolved_at"])
    if at > now or at.date() >= date.fromisoformat(EVALUATION_FROM) or (train and at.date() >= cut):
        return None, "outcome_known_too_late"
    return float(got["value"]), ""


def _clusters(targets: dict) -> dict:
    """{task_id: cluster} over all banks: tasks that share an event, a link or one bank's cluster_id are one cluster."""
    from .bank.twins import assign_clusters
    items = list(targets.values())
    joint = assign_clusters(items) if items else []
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for g, j in zip(items, joint):
        for other in (f"event:{g['event_ticker']}", f"bank:{g['bank_id']}:{g.get('cluster_id') or g['event_ticker']}"):
            a, b = sorted((find(f"joint:{j}"), find(other)))
            parent[b] = a
    names: dict = {}
    for g, j in zip(items, joint):
        r = find(f"joint:{j}")
        names[r] = min(names.get(r, g["event_ticker"]), g["event_ticker"])
    return {g["task_id"]: f"cluster:{names[find(f'joint:{j}')]}" for g, j in zip(items, joint)}


def build(banks: Iterable, train_before: str, records: Iterable = (), leaks: Iterable = (), resolutions: Iterable = (),
          now: Optional[datetime] = None) -> tuple[list, dict]:
    """(rows, counts). Raises before anything is returned when one row may not be used."""
    from .bank.tasks import protected_prices, read_targets, read_tasks
    from .scoring import TargetIndex, load_leaks, load_records, load_resolutions
    banks = [Path(b) for b in banks]
    cut, now = date.fromisoformat(train_before), now or datetime.now(timezone.utc)
    tasks, targets, read = [], {}, []
    for b in banks:                                             # every task row is checked before one target is opened
        ts = read_tasks(b)
        _check_rows(ts, b.name)
        read.append(ts)
    for b, ts in zip(banks, read):
        gs = read_targets(b)
        _check_rows(gs, b.name)
        twice = {g["task_id"] for g in gs} & set(targets)
        if twice:
            raise ExportError(f"{b.name}: {len(twice)} of its tasks are already in another bank given here")
        tasks += ts
        targets.update({g["task_id"]: g for g in gs})
    TargetIndex.load(banks)                                     # the bank check: files, labels, leak and D-54 guards
    recs, bad = load_records([Path(p) for p in records])
    if bad:
        raise ExportError(f"{len(bad)} invalid record lines in {bad[0]['file']}")
    foreign = sorted({f"{r.log.runner_id} / {r.log.model}" for r in recs if not is_local_model(r.log.model, r.log.runner_id)})
    if foreign:
        raise ExportError(f"records of {foreign}: only a local model's records may be used, and only as input")
    scans = load_leaks([Path(p) for p in leaks]) if leaks else {}
    done = load_resolutions([Path(p) for p in resolutions]) if resolutions else {}
    by_task, clusters = {}, _clusters(targets)
    rows, n = [], Counter()
    for r in recs:
        tid = r.record_id.split("|")[0]
        if tid in by_task:
            raise ExportError(f"two records for {tid}: give one batch of one model")
        if tid not in targets:
            n["record_without_a_task"] += 1
        by_task[tid] = r
    for t in tasks:
        g = targets.get(t["task_id"])
        if g is None:
            n["no_target"] += 1
            continue
        base = {"task_id": t["task_id"], "cluster": clusters[t["task_id"]], "as_of": t["as_of"]}
        rec, ev = by_task.get(t["task_id"]), None
        snap = g["snapshot"]
        protected = protected_prices({"price": snap["price"], "bid": snap["bid"], "ask": snap["ask"], "last_price": snap["last_price"]},
                                     {**g["family_snapshot"], **(g.get("twin_snapshot") or {})}, t["mode"])
        if rec is not None:
            why = _why_not_usable(rec, scans)
            if why:
                n[why] += 1
                rec = None
            else:
                ev = _evidence(rec, protected, n)
        view = {k: t[k] for k in ("mode", "as_of", "question")}     # not the instructions: they name fields that are left out here
        if t["mode"] != "stale_anchor":                          # its view holds an earlier price of the same market
            rows.append({"role": "write_record", **base, "input": {**view, "evidence": ev}, "target": None})
        if rec is not None and t["mode"] != "stale_anchor":
            x = next((s for s in g["targets"] if s["kind"] == "price_at_as_of" and t["mode"] == "hidden_price"), None)
            tgt = Target("price_at_as_of", x["value"], "market_snapshot") if x and x["value"] is not None else None
            why = "no_label_yet"
            if tgt is None:
                y, why = _outcome(done.get((t["task_id"], "outcome")), date.fromisoformat(t["as_of"][:10]) < cut, cut, now)
                tgt = None if y is None else Target("outcome", y, "resolver")
            if tgt is None:
                n[why] += 1
            else:
                br = rec.base_rate
                rows.append({"role": "aggregate", **base, "target": asdict(tgt), "input": {
                    "question": t["question"], "as_of": t["as_of"], "evidence": ev,
                    "base_rate": {"p0": br.p0, "n": br.n,
                                  "reference_class": None if _says_price(br.reference_class, protected) else br.reference_class}}})
    seen = set()
    for t in tasks:                                             # one coherence row per family and bank
        g, fam = targets.get(t["task_id"]), t.get("family")
        if not g or not fam or (t["bank_id"], fam["family_id"]) in seen:
            continue
        have = [(m, g["family_snapshot"].get(m)) for m in fam["members"]]
        have = [(m, p) for m, p in have if p is not None]
        verdict = family_verdict(fam["relation"], [p for _, p in have]) if len(have) >= 2 else None
        if verdict is None:
            continue
        seen.add((t["bank_id"], fam["family_id"]))
        rows.append({"role": "coherence", "task_id": f"coherence:{fam['family_id']}:{t['bank_id']}", "as_of": t["as_of"],
                     "cluster": clusters[t["task_id"]], "target": asdict(Target("violates", verdict, "rule")),
                     "input": {"relation": fam["relation"], "members": [
                         {"label": fam["labels"].get(m), "strike": fam["strikes"].get(m), "member_price": p} for m, p in have]}})
    for r in rows:
        _no_prices(r["input"], r["task_id"])
        r["split"] = "train" if date.fromisoformat(r["as_of"][:10]) < cut else "val"
    in_train = {r["cluster"] for r in rows if r["split"] == "train"}
    kept = [r for r in rows if r["split"] == "train" or r["cluster"] not in in_train]
    n["val_rows_dropped_cluster_in_train"] = len(rows) - len(kept)
    check_finished(kept)
    for r in kept:
        n[f"{r['split']}:{r['role']}"] += 1
    return kept, dict(n)


def _inputs(paths: Iterable) -> dict:
    """{path: SHA-256} of every input file (a bank's task, target and manifest files)."""
    files = [f for p in map(Path, paths) for f in (sorted(x for x in p.rglob("*.json*") if x.is_file()) if p.is_dir() else [p])]
    return {f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest().upper() for f in files}


def _commit() -> Optional[str]:
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``export``: 0 written, 1 nothing to write, 2 refused or a usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method export", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", nargs="+", required=True)
    ap.add_argument("--train-before", required=True)
    ap.add_argument("--records", nargs="+", default=[])
    ap.add_argument("--leaks", nargs="+", default=[])
    ap.add_argument("--resolutions", nargs="+", default=[])
    ap.add_argument("--out", required=True)
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    out = Path(a.out)
    try:
        if out.exists():
            raise ExportError(f"{out} exists: choose a new folder")
        rows, counts = build(a.bank, a.train_before, a.records, a.leaks, a.resolutions)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if not rows:
        print(json.dumps({"rows": 0, "counts": counts}))
        return 1
    out.mkdir(parents=True)
    files = {}
    for split in ("train", "val"):
        for role in ROLES:
            got = [r for r in rows if r["split"] == split and r["role"] == role]
            if got:
                p = out / f"{split}_{role}.jsonl"
                p.write_bytes("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in got).encode("utf-8"))
                files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest().upper()
    man = {"export_version": EXPORT_VERSION, "banks": [str(b) for b in a.bank], "train_before": a.train_before, "counts": counts,
           "code_commit": _commit(), "inputs": _inputs([*a.bank, *a.records, *a.leaks, *a.resolutions]), "files": files}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=1))
    return 0
