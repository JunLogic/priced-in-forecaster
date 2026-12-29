"""Tasks for the three modes, their targets (kept apart), the leak guard, writers and ``method tasks``.

A **Task** is everything an agent may see: the question (wording only), as_of, the mode, the family (tickers and
labels, no prices), the visible price in forecast mode only, the anchor in stale_anchor mode only, and the tickers it
must not look up (hidden_price / stale_anchor: the target market, its whole family and its known twins in other events;
not a complete list, see BANK.md). ``Task.agent_view()`` is the
payload a runner shows. A Task has no field that could hold a target value.

A **Target** holds what the task is scored against: the snapshot at as_of (price, book, volume, open interest, the
hash-chain entry that pins it), the prices of the family and the twins, the question's cluster, the target specs and
the baselines. Targets are written to
``<bank>/targets/targets.jsonl``; tasks to ``<bank>/tasks/<mode>.jsonl``. Runners read ``tasks/`` only.

Modes (DESIGN_method_v0.md, signals 1 and 1b, and the L2 forecast layer):

* ``forecast``: the market price at as_of is shown. Targets: the price at as_of + 7 days and the outcome (both
  unknown when the task is built; the resolver fills them later).
* ``hidden_price``: no price; liquid markets only. Target: the snapshot price at as_of.
  Baselines: 0.5 (and the stratum base rate, filled by the scorer).
* ``stale_anchor``: the price k in {3, 5, 7} days before as_of is shown as the anchor. Target: the snapshot price
  at as_of. Baseline: the anchor.

``check_agent_view`` refuses (raises ``TaskLeakError``, a ``forecaster.world.LeakError``) any payload in which a
protected price appears outside the market's own wording: written as 0.63, .63, 63c, 63¢, 63%, 63 cents or 63
percent (and the deci-cent forms), or which carries a link to a market site. A protected price that appears in the
static wording (a strike of "63%" when the price is 0.63) is a coincidence of listing-time text, not a leak; it is
recorded in ``Target.notes``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, model_validator

from ...forecaster.world import LeakError
from .. import chain as chain_mod
from . import BANK_VERSION
from .question import MARKET_LINK, build_question, iso_utc

__all__ = ["MODES", "FORECAST", "HIDDEN_PRICE", "STALE_ANCHOR", "HORIZON_DAYS", "INSTRUCTIONS", "TaskLeakError",
           "Question", "FamilyView", "VisiblePrice", "Anchor", "Task", "SnapshotRef", "TargetSpec", "Target",
           "task_id_for", "build_task", "question_block", "price_patterns", "find_prices", "check_agent_view", "write_bank",
           "read_tasks", "read_targets", "check_bank", "cli_main"]

FORECAST, HIDDEN_PRICE, STALE_ANCHOR = "forecast", "hidden_price", "stale_anchor"
MODES = (FORECAST, HIDDEN_PRICE, STALE_ANCHOR)
HORIZON_DAYS = 7
TASKS_DIR, TARGETS_DIR, TARGETS_FILE = "tasks", "targets", "targets.jsonl"

INSTRUCTIONS = {
    FORECAST: ("Forecast the probability that this question resolves YES, as of {as_of}. The market's price at "
               "{as_of} is given in visible_price: it is evidence, not the answer. Use only sources published on or "
               "before {as_of}."),
    HIDDEN_PRICE: ("Estimate the probability that this question resolves YES, as of {as_of}. No market price is "
                   "given. Do not look up this market or any market in denied_tickers, and do not use prediction-"
                   "market, betting-odds or forecast-aggregator sites. Use only sources published on or before "
                   "{as_of}."),
    STALE_ANCHOR: ("Estimate the probability that this question resolves YES, as of {as_of}. The anchor is the "
                   "market's price {k} days earlier ({anchor_at}); update it with what happened between then and "
                   "{as_of}. Do not look up this market or any market in denied_tickers, and do not use prediction-"
                   "market, betting-odds or forecast-aggregator sites. Use only sources published on or before "
                   "{as_of}."),
}


class TaskLeakError(LeakError):
    """An agent payload would reveal a target. Never catch it and continue."""


_STRICT = ConfigDict(extra="forbid", frozen=True)


def _check_train_marker(row):
    """``evaluation_only: false`` (a bank built from TRAIN dates) is accepted only before the D-49 date."""
    from ..schema import parse_utc
    from ..trainable import EVALUATION_FROM
    first = parse_utc(f"{EVALUATION_FROM}T00:00:00Z")
    if not row.evaluation_only and (parse_utc(row.as_of) >= first or row.as_of_ts >= first.timestamp()):
        raise ValueError(f"{row.task_id}: evaluation_only may be false only for an as_of before {EVALUATION_FROM} (D-49)")
    return row


class Question(BaseModel):
    model_config = _STRICT
    text: str
    resolution_criteria: str
    edge_cases: list[str]
    deadline: Optional[str]
    deadline_source: str
    close_time: Optional[str]
    expiration_time: Optional[str]
    settlement_sources: list[dict]
    event_title: Optional[str]


class FamilyView(BaseModel):
    model_config = _STRICT
    family_id: str
    relation: Literal["ladder_above", "ladder_below", "mutually_exclusive", "other"]
    members: list[str]
    labels: dict[str, str]
    position: int
    strikes: dict[str, Union[float, str]] = {}  # ladders and buckets: a number, or an ISO date ("strictly before")


class VisiblePrice(BaseModel):
    model_config = _STRICT
    price: float
    bid: Optional[float]
    ask: Optional[float]
    source: str
    at: str


class Anchor(BaseModel):
    model_config = _STRICT
    price: float
    k_days: int
    at: str
    source: str


class Task(BaseModel):
    """The agent-facing task. Field list = the agent payload; nothing here is a target."""
    model_config = _STRICT
    task_id: str
    bank_id: str
    bank_version: str
    mode: Literal["forecast", "hidden_price", "stale_anchor"]
    as_of: str
    as_of_ts: int
    venue: Literal["kalshi"]
    market_id: str
    ticker: str
    event_ticker: str
    question: Question
    family: Optional[FamilyView]
    visible_price: Optional[VisiblePrice]
    anchor: Optional[Anchor]
    denied_tickers: list[str]
    horizon_days: Optional[int]
    instructions: str
    evaluation_only: bool = True  # True: never training data (trainable.py). False only for an as_of before 1 Dec 2026
    # WS-4d mid-week update (bank/update.py): this arm's own earlier record of the question; forecast mode only
    prior_record: Optional[dict] = None

    _train_dates_only = model_validator(mode="after")(_check_train_marker)

    @model_validator(mode="after")
    def _mode_fields(self):
        if self.prior_record is not None and self.mode != FORECAST:
            raise ValueError("prior_record (a mid-week update) only in forecast mode")
        if self.mode == FORECAST:
            if self.visible_price is None or self.anchor is not None or self.denied_tickers:
                raise ValueError("forecast: visible_price required; no anchor; nothing denied")
        else:
            if self.visible_price is not None:
                raise ValueError(f"{self.mode}: no visible price")
            if (self.mode == STALE_ANCHOR) != (self.anchor is not None):
                raise ValueError("an anchor exactly in stale_anchor mode")
            need = {self.ticker, *(self.family.members if self.family else ())}
            if not need <= set(self.denied_tickers):
                raise ValueError(f"{self.mode}: denied_tickers must hold the target and its family")
        return self

    def agent_view(self) -> dict:
        """The payload a runner shows the agent (fields that do not apply to the mode are left out)."""
        d = self.model_dump(mode="json")
        for k in ("visible_price", "anchor", "family", "horizon_days", "prior_record"):
            if d.get(k) is None:
                d.pop(k, None)
        return d


class SnapshotRef(BaseModel):
    model_config = _STRICT
    key: str
    price: float
    price_source: str
    bid: Optional[float]
    ask: Optional[float]
    last_price: Optional[float]
    spread: Optional[float]
    volume: float
    volume_24h: float
    open_interest: float
    updated_time: Optional[int]
    chain_path: Optional[str]
    chain_seq: Optional[int]
    chain_hash: Optional[str]


class TargetSpec(BaseModel):
    model_config = _STRICT
    kind: Literal["price_at_as_of", "price_t_plus_7", "outcome"]
    value: Optional[float]
    due_utc: Optional[str]


class Target(BaseModel):
    """What a task is scored against. Written to targets/targets.jsonl, never shown to an agent."""
    model_config = _STRICT
    task_id: str
    bank_id: str
    mode: Literal["forecast", "hidden_price", "stale_anchor"]
    market_id: str
    ticker: str
    event_ticker: str
    series_ticker: str
    family_id: Optional[str]
    family_relation: Optional[str]
    stratum: str
    category: str
    as_of: str
    as_of_ts: int
    snapshot: SnapshotRef
    family_snapshot: dict[str, Optional[float]]
    twin_snapshot: dict[str, Optional[float]] = {}  # denied modes: {twin's ticker: price at as_of} (twins.py)
    cluster_id: Optional[str] = None  # scorers cap and bootstrap on it (within one bank)
    cluster_links: list[str] = []  # for twins.assign_clusters over several banks
    targets: list[TargetSpec]
    baselines: dict[str, Optional[float]]
    anchor: Optional[Anchor]
    notes: list[str]
    evaluation_only: bool = True

    _train_dates_only = model_validator(mode="after")(_check_train_marker)


# ------------------------------------------------------------------ building
def task_id_for(mode: str, ticker: str, bank_id: str) -> str:
    return f"{mode}:kalshi:{ticker}:{bank_id}"


def _family_view(family: Optional[dict], ticker: str) -> Optional[FamilyView]:
    if not family or ticker not in family["members"]:
        return None
    return FamilyView(family_id=family["family_id"], relation=family["relation"], members=list(family["members"]),
                      labels=dict(family["labels"]), position=family["members"].index(ticker),
                      strikes=dict(family.get("strikes") or {}))


def _order_key(strike: Union[float, str]) -> float:
    """A ladder rung's key: the numeric strike, or the ordinal day of an ISO date strike."""
    return float(date.fromisoformat(strike).toordinal()) if isinstance(strike, str) else float(strike)


def question_block(task: Union[Task, dict]) -> dict:
    """The exact ``ForecastRecord.question`` object of a task (a ``Task`` or its ``agent_view`` dict): every field of
    ``schema.Question``, nothing else. Runners show this block and the agent copies it verbatim.

    ``question_id`` is the market id. ``family_relation`` is stated only where the bank can derive it: a ladder rung
    with a strike (``order_key`` = the strike, or the ordinal day of a date strike, so a rung keeps its key when other
    rungs close) and a mutually exclusive set (``exhaustive`` False and no ``n_outcomes``: the members are the OPEN
    markets only, so neither the size nor completeness is known). Otherwise it is null and ``family_id`` still names
    the family."""
    t = task.model_dump(mode="json") if isinstance(task, Task) else task
    q, fam, rel = t["question"], t.get("family"), None
    if fam:
        strike = (fam.get("strikes") or {}).get(t["ticker"])
        if fam["relation"] in ("ladder_above", "ladder_below") and strike is not None:
            rel = {"ladder": {"ladder_id": "default", "order_key": _order_key(strike),
                              "monotone": "nonincreasing" if fam["relation"] == "ladder_above" else "nondecreasing"},
                   "exclusive": None, "implies": []}
        elif fam["relation"] == "mutually_exclusive":
            rel = {"ladder": None, "exclusive": {"group": "default", "exhaustive": False, "n_outcomes": None},
                   "implies": []}
    deadline = q.get("deadline") or q.get("close_time") or q.get("expiration_time")
    if not deadline:
        raise ValueError(f"{t['task_id']}: a question without any deadline has no ForecastRecord")
    return {"question_id": t["market_id"], "text": q["text"], "resolution_criteria": q["resolution_criteria"],
            "deadline": deadline, "edge_cases": list(q["edge_cases"]), "venue": t["venue"],
            "market_ticker": t["ticker"], "event_ticker": t["event_ticker"],
            "family_id": fam["family_id"] if fam else None, "family_relation": rel}


def build_task(row: dict, mode: str, as_of: int, bank_id: str, family: Optional[dict] = None,
               anchor: Optional[dict] = None, stratum: str = "", snapshot_entry: Optional[dict] = None,
               chain_path: Optional[str] = None, family_prices: Optional[dict] = None,
               twin_prices: Optional[dict] = None, cluster_links: Optional[list] = None,
               cluster_id: Optional[str] = None) -> tuple[Task, Target]:
    """One (Task, Target) pair from a market row. ``anchor``: one entry of ``kalshi_live.anchor_prices`` (stale
    mode). ``snapshot_entry``: the chain entry that pins the row's snapshot. ``twin_prices``, ``cluster_links``:
    ``twins.TwinIndex`` (twins are denied and protected in the denied modes only). Runs ``check_agent_view``."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    as_of_iso = iso_utc(as_of)
    fam = _family_view(family, row["ticker"])
    twins = {} if mode == FORECAST else {t: p for t, p in sorted((twin_prices or {}).items())}
    denied = [] if mode == FORECAST else sorted({row["ticker"], *(fam.members if fam else ()), *twins})
    vis = anc = None
    fmt = {"as_of": as_of_iso}
    if mode == FORECAST:
        vis = VisiblePrice(price=row["price"], bid=row.get("bid"), ask=row.get("ask"), source=row["price_source"],
                           at=as_of_iso)
    if mode == STALE_ANCHOR:
        if anchor is None:
            raise ValueError("stale_anchor needs an anchor")
        anc = Anchor(price=anchor["price"], k_days=anchor["k_days"], at=iso_utc(anchor["ts"]), source=anchor["source"])
        fmt.update(k=anc.k_days, anchor_at=anc.at)
    tid = task_id_for(mode, row["ticker"], bank_id)
    task = Task(task_id=tid, bank_id=bank_id, bank_version=BANK_VERSION, mode=mode, as_of=as_of_iso, as_of_ts=as_of,
                venue="kalshi", market_id=row["market_id"], ticker=row["ticker"], event_ticker=row["event_ticker"],
                question=Question(**build_question(row)), family=fam, visible_price=vis, anchor=anc,
                denied_tickers=denied, horizon_days=HORIZON_DAYS if mode == FORECAST else None,
                instructions=INSTRUCTIONS[mode].format(**fmt))
    snap = SnapshotRef(key=(snapshot_entry or {}).get("key") or f"{row['market_id']}@{bank_id}", price=row["price"],
                       price_source=row["price_source"], bid=row.get("bid"), ask=row.get("ask"),
                       last_price=row.get("last_price"), spread=row.get("spread"), volume=float(row.get("volume") or 0),
                       volume_24h=float(row.get("volume_24h") or 0),
                       open_interest=float(row.get("open_interest") or 0), updated_time=row.get("updated_time"),
                       chain_path=chain_path, chain_seq=(snapshot_entry or {}).get("seq"),
                       chain_hash=(snapshot_entry or {}).get("row_hash"))
    if mode == FORECAST:
        specs = [TargetSpec(kind="price_t_plus_7", value=None, due_utc=iso_utc(as_of + HORIZON_DAYS * 86400)),
                 TargetSpec(kind="outcome", value=None, due_utc=iso_utc(row.get("expiration_time") or row.get("close_time")))]
        baselines = {"no_change": row["price"]}
    elif mode == HIDDEN_PRICE:
        specs = [TargetSpec(kind="price_at_as_of", value=row["price"], due_utc=as_of_iso)]
        baselines = {"uniform": 0.5, "stratum_base_rate": None}
    else:
        specs = [TargetSpec(kind="price_at_as_of", value=row["price"], due_utc=as_of_iso)]
        baselines = {"anchor": anc.price, "uniform": 0.5}
    fam_snap = {t: (family_prices or {}).get(t) for t in (fam.members if fam else ())}
    notes = check_agent_view(task.agent_view(), mode, protected_prices(row, {**fam_snap, **twins}, mode))
    target = Target(task_id=tid, bank_id=bank_id, mode=mode, market_id=row["market_id"], ticker=row["ticker"],
                    event_ticker=row["event_ticker"], series_ticker=row.get("series_ticker") or "",
                    family_id=fam.family_id if fam else None, family_relation=fam.relation if fam else None,
                    stratum=stratum, category=row.get("category") or "", as_of=as_of_iso, as_of_ts=as_of,
                    snapshot=snap, family_snapshot=fam_snap, twin_snapshot=twins, cluster_id=cluster_id,
                    cluster_links=list(cluster_links or ()), targets=specs, baselines=baselines, anchor=anc,
                    notes=notes)
    return task, target


# ------------------------------------------------------------------ the leak guard
def protected_prices(row: dict, family_prices: dict, mode: str) -> list[float]:
    """Prices an agent payload must not carry: the target's price and book and its family's and twins' prices
    (``family_prices``; hidden_price, stale_anchor). Forecast mode shows the price and its targets lie in the future: nothing to protect."""
    if mode == FORECAST:
        return []
    vals = [row.get("price"), row.get("bid"), row.get("ask"), row.get("last_price"), *family_prices.values()]
    return sorted({round(float(v), 4) for v in vals if v is not None})


def price_patterns(p: float) -> list[re.Pattern]:
    """Regexes for the ways a price p in (0, 1) can be written: 0.63 / .63 / 0.630, 63c / 63¢ / 63% / 63 cents /
    63 percent / 63 pct; deci-cent prices (0.635) also as 63.5%. Digits next to the match break it (163%, 0.631)."""
    out = []
    for val in {round(p, 2), round(p, 3)}:
        frac = f"{val:.3f}".split(".")[1].rstrip("0") or "0"
        out.append(re.compile(rf"(?<![\d.])0?\.{frac}0*(?![\d])"))
        pct = f"{val * 100:.1f}".rstrip("0").rstrip(".")
        out.append(re.compile(rf"(?<![\d.]){re.escape(pct)}(?:\.0+)?\s*(?:%|¢|c\b|cents?\b|percent\b|per cent\b|pct\b)",
                              re.I))
    return out


def find_prices(text: str, prices) -> list[str]:
    hits = []
    for p in prices:
        for pat in price_patterns(p):
            hits += [m.group(0) for m in pat.finditer(text)]
    return sorted(set(hits))


# Fields that come from the market's own wording or identifiers, fixed at listing.
_STATIC = ("question", "family", "task_id", "market_id", "ticker", "event_ticker", "denied_tickers", "bank_id",
           "bank_version")


def check_agent_view(view: dict, mode: str, protected: list) -> list[str]:
    """Raise ``TaskLeakError`` if the payload carries a market-site link, a price field the mode does not allow, or a
    protected price outside the static wording. Returns notes (protected prices that occur in the wording)."""
    full = json.dumps(view, ensure_ascii=False, sort_keys=True)
    if MARKET_LINK.search(full):
        raise TaskLeakError(f"{view.get('task_id')}: the payload links to a market site")
    if mode != FORECAST and "visible_price" in view:
        raise TaskLeakError(f"{view.get('task_id')}: {mode} payload carries a visible price")
    if mode != STALE_ANCHOR and "anchor" in view:
        raise TaskLeakError(f"{view.get('task_id')}: {mode} payload carries an anchor")
    if not protected:
        return []
    dynamic = {k: v for k, v in view.items() if k not in _STATIC and not (mode == STALE_ANCHOR and k == "anchor")}
    hits = find_prices(json.dumps(dynamic, ensure_ascii=False, sort_keys=True), protected)
    if hits:
        raise TaskLeakError(f"{view.get('task_id')}: protected price written in the payload: {hits}")
    static = {k: v for k, v in view.items() if k in _STATIC}
    wording_hits = find_prices(json.dumps(static, ensure_ascii=False, sort_keys=True), protected)
    return [f"static wording contains a token equal to a protected price: {wording_hits} (set at listing; not a leak)"
            ] if wording_hits else []


# ------------------------------------------------------------------ files
def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def write_bank(out_dir, tasks: list[Task], targets: list[Target]) -> dict:
    """``tasks/<mode>.jsonl`` (agent views) and ``targets/targets.jsonl``; returns {relative path: sha256}."""
    out = Path(out_dir)
    (out / TASKS_DIR).mkdir(parents=True, exist_ok=True)
    (out / TARGETS_DIR).mkdir(parents=True, exist_ok=True)
    files = {}
    for mode in MODES:
        p = out / TASKS_DIR / f"{mode}.jsonl"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for t in tasks:
                if t.mode == mode:
                    f.write(json.dumps(t.agent_view(), ensure_ascii=False, sort_keys=True) + "\n")
        files[f"{TASKS_DIR}/{mode}.jsonl"] = _sha_file(p)
    p = out / TARGETS_DIR / TARGETS_FILE
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for t in targets:
            f.write(json.dumps(t.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n")
    files[f"{TARGETS_DIR}/{TARGETS_FILE}"] = _sha_file(p)
    (out / TARGETS_DIR / "README.txt").write_text(
        "Targets for scoring only. Runners and agents never read this folder (method v0 leak rule).\n",
        encoding="utf-8")
    return files


def read_tasks(bank_dir, mode: Optional[str] = None) -> list[dict]:
    from .. import seal  # an update task's prior_record is a record: confirm ones open only in a look (B-M1)
    out = []
    for m in ([mode] if mode else MODES):
        p = Path(bank_dir) / TASKS_DIR / f"{m}.jsonl"
        if p.exists():
            out += seal.guard([json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()],
                              "tasks", [p])
    return out


def read_targets(bank_dir) -> list[dict]:
    p = Path(bank_dir) / TARGETS_DIR / TARGETS_FILE
    from .. import seal  # WS-7b: confirm-stream targets open only in a look
    return seal.guard([json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()], "targets", [p])


def _check_files(bank_dir: Path) -> tuple[str, list[str]]:
    """The bank's files against the SHA-256s in its manifest."""
    p = bank_dir / "manifest.json"
    if not p.exists():
        return "skipped: no manifest.json", []
    want = json.loads(p.read_text(encoding="utf-8")).get("files") or {}
    bad = [f"{name}: {'changed since' if (bank_dir / name).exists() else 'missing, but in'} the manifest"
           for name, sha in want.items() if not (bank_dir / name).exists() or _sha_file(bank_dir / name) != sha]
    return (f"FAILED: {len(bad)} files" if bad else f"passed ({len(want)} files)"), bad


def _find_chain(bank_dir: Path, recorded: str) -> Optional[Path]:
    """The chain file a target names: as given, or relative to a folder above the bank (its worktree)."""
    for base in (Path(), *bank_dir.resolve().parents):
        if (base / recorded).is_file():
            return base / recorded
    return None


def _check_labels(bank_dir: Path, targets: list[dict], chain_path) -> tuple[str, list[str]]:
    """Each target's label and snapshot against its own chain entry, and the chain itself."""
    bad, chains, compared = [], {}, 0
    for t in targets:
        snap = t["snapshot"]
        label = next((x["value"] for x in t["targets"] if x["kind"] == "price_at_as_of"), None)
        if label is not None and label != snap["price"]:
            bad.append(f"{t['task_id']}: label {label} is not the snapshot price {snap['price']}")
        if snap.get("chain_seq") is None:
            continue
        ref = str(chain_path or snap["chain_path"])
        if ref not in chains:
            p = _find_chain(bank_dir, ref)
            ver = chain_mod.verify(p) if p else None
            if ver and not ver["ok"]:
                bad.append(f"chain {p}: broken at {ver['broken_at']} ({ver['why']})")
            chains[ref] = {e["seq"]: e for e in chain_mod.entries(p)} if ver and ver["ok"] else None
        if chains[ref] is None:
            continue
        e = chains[ref].get(snap["chain_seq"])
        compared += 1
        if e is None or e["row_hash"] != snap["chain_hash"] or e["key"] != snap["key"]:
            bad.append(f"{t['task_id']}: chain entry {snap['chain_seq']} is not the one the target pins")
            continue
        for k in ("price", "bid", "ask", "last_price", "volume", "open_interest"):
            if e["payload"].get(k) != snap.get(k) and not (e["payload"].get(k) in (None, 0) and snap.get(k) in (None, 0)):
                bad.append(f"{t['task_id']}: snapshot {k} {snap.get(k)} but the chain says {e['payload'].get(k)}")
        chained = (e["payload"].get("anchor") or {}).get("price")
        if t.get("anchor") and chained is not None and t["anchor"]["price"] != chained:
            bad.append(f"{t['task_id']}: anchor {t['anchor']['price']} but the chain says {chained}")
    if bad:
        return f"FAILED: {len(bad)} problems", bad
    pinned = sum(1 for t in targets if t["snapshot"].get("chain_seq") is not None)
    if not pinned:
        return "skipped: the bank has no chain", []
    return (f"passed ({compared} targets)" if compared == pinned else
            f"skipped for {pinned - compared} of {pinned} targets: chain file not found (give --chain)"), []


def check_bank(bank_dir, exclusions_check: bool = True, chain_path=None) -> dict:
    """Re-validate a written bank: every task parses as a Task and passes the leak guard against its target (its
    family's and twins' prices included), tasks and targets pair up one to one without repeats, every twin is denied,
    each cluster serves one mode, the files match the manifest's hashes, every label equals its chain entry
    (``chain_path``: where the chain is now, if it moved), and (``exclusions_check``) every id passes the D-54 guard.
    Scorers call this before they read a label."""
    bank_dir = Path(bank_dir)
    tasks, targets = read_tasks(bank_dir), read_targets(bank_dir)
    by_id = {t["task_id"]: t for t in targets}
    problems = []
    for what, rows in (("task", tasks), ("target", targets)):
        seen: set = set()
        for r in rows:
            if r["task_id"] in seen:
                problems.append(f"{r['task_id']}: {what} written more than once")
            seen.add(r["task_id"])
    for v in tasks:
        try:
            Task(**{"visible_price": None, "anchor": None, "family": None, "horizon_days": None, **v})
            tg = by_id.get(v["task_id"])
            if tg is None:
                problems.append(f"{v['task_id']}: no target")
                continue
            snap = tg["snapshot"]
            row = {"price": snap["price"], "bid": snap["bid"], "ask": snap["ask"], "last_price": snap["last_price"]}
            twins = tg.get("twin_snapshot") or {}
            check_agent_view(v, v["mode"], protected_prices(row, {**tg["family_snapshot"], **twins}, v["mode"]))
            if not set(twins) <= set(v["denied_tickers"]):
                problems.append(f"{v['task_id']}: twins missing from denied_tickers: "
                                f"{sorted(set(twins) - set(v['denied_tickers']))}")
        except (ValueError, LeakError) as e:
            problems.append(f"{v.get('task_id')}: {e}")
    missing = sorted(set(by_id) - {v["task_id"] for v in tasks})
    problems += [f"{t}: target without a task" for t in missing]
    modes: dict = {}
    for t in targets:
        if t.get("cluster_id"):
            modes.setdefault(t["cluster_id"], set()).add(t["mode"])
    problems += [f"{c}: one cluster in several modes {sorted(m)}" for c, m in modes.items() if len(m) > 1]
    files, bad = _check_files(bank_dir)
    problems += bad
    labels, bad = _check_labels(bank_dir, targets, chain_path)
    problems += bad
    d54 = "skipped"
    if exclusions_check:
        from ...forecaster import exclusions
        try:
            exclusions.check_rows(tasks + targets, "method bank")
            exclusions.check_events({t["event_ticker"] for t in targets}, "method bank events")
            d54 = "passed"
        except exclusions.ExcludedEventError as e:
            d54 = f"FAILED: {e}"
            problems.append(d54)
    counts: dict = {}
    for t in targets:
        c = counts.setdefault(t["mode"], {"tasks": 0, "events": set(), "clusters": set(), "twins": 0, "strata": {}})
        c["tasks"] += 1
        c["clusters"].add(t.get("cluster_id") or t["event_ticker"])
        c["twins"] += bool(t.get("twin_snapshot"))
        c["events"].add(t["event_ticker"])
        c["strata"][t["stratum"]] = c["strata"].get(t["stratum"], 0) + 1
    return {"ok": not problems, "tasks": len(tasks), "targets": len(targets), "problems": problems[:50],
            "d54_guard": d54, "files_check": files, "labels_check": labels,
            "events": len({t["event_ticker"] for t in targets}),
            "clusters": len({t.get("cluster_id") or t["event_ticker"] for t in targets}),
            "by_mode": {m: {"tasks": c["tasks"], "events": len(c["events"]), "clusters": len(c["clusters"]),
                            "tasks_with_twins": c["twins"], "strata": c["strata"]}
                        for m, c in counts.items()}}


def cli_main(argv: Optional[list] = None) -> int:
    """``tasks show <bank> [--mode M] [--i N | --task-id ID]`` prints agent views (what a runner shows);
    ``tasks check <bank> [--chain FILE]`` re-runs the leak guard and the D-54 guard, re-hashes the files against the
    manifest and compares the labels with the chain (exit 1 on a problem)."""
    ap = argparse.ArgumentParser(prog="python -m implied.method tasks")
    ap.add_argument("action", choices=("show", "check"))
    ap.add_argument("bank")
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--i", type=int)
    ap.add_argument("--task-id")
    ap.add_argument("--chain", help="check: the chain file, if it is not where the targets say")
    a = ap.parse_args(argv)
    if a.action == "check":
        r = check_bank(a.bank, chain_path=a.chain)
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    views = read_tasks(a.bank, a.mode)
    if a.task_id:
        views = [v for v in views if v["task_id"] == a.task_id]
    elif a.i is not None:
        views = views[a.i:a.i + 1]
    for v in views:
        sys.stdout.write(json.dumps(v, ensure_ascii=False, indent=1 if len(views) == 1 else None) + "\n")
    return 0 if views else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
