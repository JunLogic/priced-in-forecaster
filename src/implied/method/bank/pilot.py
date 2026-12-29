"""``method sample --pilot``: the live pilot's question set, drawn by CLUSTER over several pulls (WS-4e; D-86, D-87).

The pilot counts clusters, not events (D-87.2): at least ``TOTAL_CLUSTERS`` clusters, at most ``PER_CLUSTER``
questions per cluster, about ``TOTAL_QUESTIONS`` questions, from ``PLANNED_PULLS`` pulls on different days. A
cluster is ``twins.py``'s connected set (own event, twins, same-situation events, a named person, the US
presidential race of a year, a rare shared number); the whole 2028 presidential race is ONE cluster (D-87.3,
``twins._us_president_race`` and its fallback).

**Pulls.** Pull k (as_of k) reads every committed candidate file of pulls < k in ``eval/method_v1/pilot/`` and adds
only clusters that are not already there: a market whose cluster links touch any earlier pilot question (or its
event) is skipped, so a cluster is born in exactly one pull and never grows or merges later; the union of the pulls
is the pilot. Each pull's quotas are what is still missing divided by the pulls still planned. Two pulls on the same
UTC day are refused.

**Strata** (one per question, decided in this order; the shares are of the primary questions):

* ``crypto_threshold`` / ``crypto_event``: Kalshi's crypto category (D-86: its own reported stratum, OUTSIDE the
  primary; the threshold group, a price level of a coin, is the computable control). Extra to the primary quotas.
* ``ladder_siblings`` (~25%): the market's event is a ladder or a mutually exclusive set (``families.py``) with at
  least one other eligible priced member. Only this stratum may take two questions of one cluster (a sibling pair of
  one event, for the coherence checks), within the pull's pair budget.
* ``thin`` (~50%): a thin market (``strata.THIN``) not in a ladder or sibling set.
* ``no_sibling`` (~25%, "hidden-event-like"): a liquid or middle market (the crowd price is a fair label, as in the
  hidden-price mode) in an event with no ladder or sibling set, with no twin and no same-situation event (its cluster
  links name no other event), and not priced directly by another market (``sample.market_derived``).

Every question: the bank's filter (``sample.filter_rows``: sports, the D-54 list, a D-49 price in the band, no
market-site link), not a Kalshi TUNE event (``build_base_rates.tune_events``), traded (thin, middle or liquid), and at
least ``sample.FORECAST_MIN_DAYS`` to its close and stated deadline (room for the t+7 price and the mid-week update).

**Split.** Explore/confirm 70/30 by cluster with ``split.split_of`` (a hash of the cluster id and a committed seed;
independent of which clusters a pull holds). The pilot cluster id is ``race:us-president-<year>`` for the race, else
``cluster:<first event ticker of the component>``.

**Files.** Tasks and targets (they hold prices) go to ``runs/method/pilot/<pull_id>/`` (never committed). The
committed CANDIDATE list ``eval/method_v1/pilot/pilot_pull_<k>_<pull_id>.json`` holds tickers, events, clusters,
cluster links, strata, split, the pull's as_of and the SHA-256 of the task and target files, and NO price, book,
volume or target field (``check_no_prices`` refuses). It also carries the base-rate refusal list of the pilot (its
events and their twins' events, D-85.3) and the quotas, with any shortfall. Dry run: no model call; the hash chain is
not written unless ``--chain`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

from ...forecaster import exclusions as excl_mod
from .. import seal
from .. import split as split_mod
from . import BANK_VERSION, kalshi_live, strata
from .families import LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE, families_of
from .sample import FORECAST_MIN_DAYS, bank_id_for, days_left, filter_rows, market_derived, seed_for
from .tasks import FORECAST, build_task, write_bank
from .twins import TwinIndex, assign_clusters, linked

__all__ = ["PILOT_VERSION", "TOTAL_QUESTIONS", "TOTAL_CLUSTERS", "PER_CLUSTER", "PLANNED_PULLS", "SHARES",
           "CRYPTO_EACH", "THIN", "LADDER", "NO_SIBLING", "CRYPTO_EVENT", "CRYPTO_THRESHOLD", "PRIMARY", "CRYPTO",
           "CANDIDATE_DIR", "FORBIDDEN_KEYS", "base_stratum", "crypto_kind", "load_prior", "quotas", "draw_pilot",
           "pilot_cluster_ids", "candidate_entries", "check_no_prices", "build_pilot_pull", "next_pull_command",
           "cli_main"]

PILOT_VERSION = "pilot-sample-v1"
TOTAL_QUESTIONS = 200
TOTAL_CLUSTERS = 150
PER_CLUSTER = 2
PLANNED_PULLS = 3
THIN, LADDER, NO_SIBLING = "thin", "ladder_siblings", "no_sibling"
CRYPTO_EVENT, CRYPTO_THRESHOLD = "crypto_event", "crypto_threshold"
PRIMARY = (THIN, LADDER, NO_SIBLING)
CRYPTO = (CRYPTO_EVENT, CRYPTO_THRESHOLD)
SHARES = {THIN: 0.50, LADDER: 0.25, NO_SIBLING: 0.25}
CRYPTO_EACH = 6  # per crypto group over the whole pilot, extra to TOTAL_QUESTIONS (a proposal, PILOT_PREREG_DRAFT.md)
FILL_ORDER = (NO_SIBLING, LADDER, CRYPTO_THRESHOLD, CRYPTO_EVENT, THIN)  # scarcest first
SIBLING_RELATIONS = (LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE)
CRYPTO_CATEGORY = "crypto"
CRYPTO_SERIES_PREFIXES = ("KXBTC", "KXETH", "KXSOL", "KXXRP", "KXDOGE", "KXCRYPTO", "KXSHIBA", "KXADA", "KXBNB")
_ROOT = Path(__file__).resolve().parents[4]
CANDIDATE_DIR = _ROOT / "eval" / "method_v1" / "pilot"
DEFAULT_OUT = Path("runs/method/pilot")
FILE_PREFIX = "pilot_pull_"
# Keys that would carry a price, a book, liquidity numbers or a target: never in a committed candidate file.
FORBIDDEN_KEYS = frozenset({"price", "price_source", "bid", "ask", "spread", "last_price", "volume", "volume_24h",
                            "open_interest", "visible_price", "anchor", "targets", "target", "value", "outcome",
                            "snapshot", "family_snapshot", "twin_snapshot", "baselines", "family_prices",
                            "twin_prices", "price_t_plus_7", "no_change"})


def _key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def _day(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def is_crypto(row: dict) -> bool:
    return (str(row.get("category") or "").lower() == CRYPTO_CATEGORY
            or str(row.get("series_ticker") or "").upper().startswith(CRYPTO_SERIES_PREFIXES))


def crypto_kind(row: dict) -> str:
    """``crypto_threshold`` for a coin's price level (a numeric strike, or a dollar amount / "price" in the wording),
    else ``crypto_event`` (an ETF approval, a law, a listing)."""
    import re
    if row.get("floor_strike") is not None or row.get("cap_strike") is not None:
        return CRYPTO_THRESHOLD
    text = " ".join(str(row.get(k) or "") for k in ("event_title", "market_title", "yes_sub_title"))
    if re.search(r"\$\s?\d|\bprice\b|\babove\b|\bbelow\b|\bhigh(?:er|est)?\b|\blow(?:er|est)?\b", text, re.I):
        return CRYPTO_THRESHOLD
    return CRYPTO_EVENT


def base_stratum(row: dict, family: Optional[dict], sibling_ok: bool) -> Optional[str]:
    """The question's stratum before the cluster-link check (``no_sibling`` is confirmed in the draw), or None when
    it belongs to none. ``sibling_ok``: another member of its family is eligible and priced."""
    liq = row.get("liquidity") or strata.stratum_of(row)
    if liq not in (strata.THIN, strata.MIDDLE, strata.LIQUID):
        return None
    if is_crypto(row):
        return crypto_kind(row)
    if family and family.get("relation") in SIBLING_RELATIONS and sibling_ok:
        return LADDER
    if liq == strata.THIN:
        return THIN
    if (family is None or family.get("relation") not in SIBLING_RELATIONS) and not market_derived(row):
        return NO_SIBLING
    return None


# ------------------------------------------------------------------ earlier pulls and quotas
def load_prior(cand_dir=CANDIDATE_DIR) -> list[dict]:
    """The committed candidate files of earlier pulls, in pull order."""
    d = Path(cand_dir)
    files = sorted(d.glob(f"{FILE_PREFIX}*.json")) if d.is_dir() else []
    out = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    return sorted(out, key=lambda x: x["pull"])


def _have(prior: list[dict], dropped: Iterable[str] = ()) -> dict:
    dropped = set(dropped)
    items = [c for p in prior for c in p["candidates"] if c["cluster_id"] not in dropped]
    by_cluster: dict = {}
    for c in items:
        by_cluster.setdefault(c["cluster_id"], []).append(c)
    have = {s: sum(1 for c in items if c["stratum"] == s) for s in PRIMARY + CRYPTO}
    have.update(questions=sum(have[s] for s in PRIMARY), clusters=len({c["cluster_id"] for c in items
                                                                      if c["stratum"] in PRIMARY}),
                pairs=sum(1 for v in by_cluster.values() if len(v) >= 2))
    return have


def quotas(prior: list[dict], planned_pulls: int = PLANNED_PULLS, total_questions: int = TOTAL_QUESTIONS,
           total_clusters: int = TOTAL_CLUSTERS, crypto_each: int = CRYPTO_EACH, dropped: Iterable[str] = ()) -> dict:
    """This pull's targets: what is still missing over the pilot, divided by the pulls still planned (at least 1).
    ``dropped``: cluster ids taken out by a committed drop file (D-90.1); they do not count as had."""
    dropped = set(dropped)
    have = _have(prior, dropped)
    rem = max(1, planned_pulls - len(prior))
    want = {s: max(0, math.ceil((SHARES[s] * total_questions - have[s]) / rem)) for s in PRIMARY}
    want.update({s: max(0, math.ceil((crypto_each - have[s]) / rem)) for s in CRYPTO})
    want["clusters"] = max(0, math.ceil((total_clusters - have["clusters"]) / rem))
    want["pairs"] = max(0, math.ceil(((total_questions - total_clusters) - have["pairs"]) / rem))
    want["questions"] = sum(want[s] for s in PRIMARY)
    return {"pull": len(prior) + 1, "pulls_planned": planned_pulls, "pulls_left_including_this": rem,
            "have_before": have, "want": want,
            "dropped_clusters_excluded": len(dropped & {c["cluster_id"] for p in prior for c in p["candidates"]})}


# ------------------------------------------------------------------ the draw
def draw_pilot(rows: list, families: dict, want: dict, seed: int, links_fn: Callable, twins_fn: Callable,
               prior_items: Iterable[dict] = (), say: Callable = print) -> tuple[list, dict]:
    """Seeded draw. ``rows``: eligible rows with ``liquidity``. ``want``: per-stratum targets and ``pairs`` (the
    budget of two-question clusters). ``links_fn(row)`` -> cluster links; ``twins_fn(ticker)`` -> its twins.
    ``prior_items``: earlier pulls' candidates (``event_ticker``, ``cluster_links``); nothing linked to them is taken.
    Returns ([(stratum, row, links)], report)."""
    by_event: dict = {}
    for r in rows:
        by_event.setdefault(r["event_ticker"], []).append(r)
    eligible_in_event = {e: {r["ticker"] for r in rs} for e, rs in by_event.items()}
    base = {}
    for e, rs in by_event.items():
        fam = families.get(e)
        for r in rs:
            sib = bool(fam) and any(t in eligible_in_event[e] for t in fam["members"] if t != r["ticker"])
            base[r["ticker"]] = base_stratum(r, fam, sib)
    order = sorted(by_event, key=lambda e: _key(seed, "event", e))
    frozen = [(x["event_ticker"], set(x.get("cluster_links") or ()) | {f"event:{x['event_ticker']}"})
              for x in prior_items]
    frozen_events = {e for e, _ in frozen}
    placed: list = []  # (event, links)
    picks: list = []
    used: set = set()
    pairs_left = int(want.get("pairs", 0))
    report = {s: {"wanted": int(want.get(s, 0)), "taken": 0, "clusters": 0, "pairs": 0,
                  "pool_events": len({e for e in by_event if any(base[r["ticker"]] == s for r in by_event[e])}),
                  "skipped_linked_to_earlier": 0, "skipped_has_sibling": 0} for s in PRIMARY + CRYPTO}

    def blocked(e, links, skip=None):
        for pe, pl in frozen + placed:
            if pl is skip:
                continue
            if linked(links, pl, e, pe):
                return True
        return False

    for s in FILL_ORDER:
        rep = report[s]
        for e in order:
            if rep["taken"] >= rep["wanted"]:
                break
            if e in used or e in frozen_events:
                continue
            cands = sorted((r for r in by_event[e] if base[r["ticker"]] == s), key=lambda r: _key(seed, e, r["ticker"]))
            if not cands:
                continue
            limit = 2 if (s == LADDER and pairs_left > 0 and rep["wanted"] - rep["taken"] >= 2) else 1
            got = []
            for r in cands[:8]:
                links = set(links_fn(r)) | {f"event:{e}"}
                if s == NO_SIBLING and (twins_fn(r["ticker"]) or any(x.startswith("event:") and x != f"event:{e}"
                                                                      for x in links)):
                    rep["skipped_has_sibling"] += 1
                    break  # the event has a close sibling: it is not hidden-event-like
                if blocked(e, links, skip=got[0][2] if got else None):
                    rep["skipped_linked_to_earlier"] += 1
                    continue
                got.append((s, r, links))
                if len(got) >= limit:
                    break
            if not got:
                continue
            used.add(e)
            picks.extend(got)
            # one cluster: the pair shares its event; record the union of their links once
            placed.append((e, set().union(*(g[2] for g in got))))
            rep["taken"] += len(got)
            rep["clusters"] += 1
            if len(got) == 2:
                rep["pairs"] += 1
                pairs_left -= 1
    for s in PRIMARY + CRYPTO:
        report[s]["shortfall"] = max(0, report[s]["wanted"] - report[s]["taken"])
    return picks, report


def pilot_cluster_ids(items: list[dict]) -> list[str]:
    """The pilot cluster id of each item (``event_ticker``, ``cluster_links``): ``race:us-president-<year>`` for the
    race's component, else ``assign_clusters``' ``cluster:<first event>``. Raises if a component has more than
    ``PER_CLUSTER`` questions."""
    comp = assign_clusters(items)
    members: dict = {}
    for c, x in zip(comp, items):
        members.setdefault(c, []).append(x)
    name = {}
    for c, xs in members.items():
        if len(xs) > PER_CLUSTER:
            raise RuntimeError(f"cluster {c} holds {len(xs)} questions (cap {PER_CLUSTER})")
        races = sorted({ln for x in xs for ln in x.get("cluster_links") or () if ln.startswith("race:")})
        name[c] = races[0] if races else c
    return [name[c] for c in comp]


# ------------------------------------------------------------------ the committed candidate list
def check_no_prices(obj, path: str = "$") -> None:
    """Raise ValueError if a committed object carries a forbidden (price, book, liquidity or target) key."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise ValueError(f"forbidden field {path}.{k} in a committed pilot candidate file")
            check_no_prices(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_prices(v, f"{path}[{i}]")


def candidate_entries(picks: list, cluster_ids: list[str], tasks: list, twins_fn: Callable, rows_by_ticker: dict,
                      as_of: int, pull_id: str, exclusions=None) -> list[dict]:
    x = exclusions if exclusions is not None else excl_mod.load_exclusions()
    d54_events = {r["event_ticker"] for r in rows_by_ticker.values() if x.has_event(r["event_ticker"])}
    out = []
    for (s, r, links), cid, t in zip(picks, cluster_ids, tasks):
        # D-54 events never enter the base-rate table, and a committed file names none of them
        twin_events = sorted({rows_by_ticker[x]["event_ticker"] for x in twins_fn(r["ticker"]) if x in rows_by_ticker}
                             - set(d54_events))
        out.append({"ticker": r["ticker"], "market_id": r["market_id"], "event_ticker": r["event_ticker"],
                    "series_ticker": r.get("series_ticker") or "", "category": r.get("category") or "",
                    "stratum": s, "liquidity": r["liquidity"], "primary_thin": s in PRIMARY and r["liquidity"] == strata.THIN,
                    "cluster_id": cid, "cluster_links": sorted(links), "split": split_mod.split_of(cid),
                    "twin_events": twin_events, "deadline": r.get("_deadline"),
                    "close_time_utc": datetime.fromtimestamp(int(r["close_time"]), timezone.utc).isoformat()
                    if r.get("close_time") else None,
                    "task_id": t.task_id, "pull_id": pull_id, "as_of": as_of})
    return out


def next_pull_command(cand_dir=CANDIDATE_DIR) -> str:
    return ("$env:PYTHONPATH='E:\\priced-in-pc\\priced-in-pilot\\src'; $env:CUDA_VISIBLE_DEVICES='-1'; "
            "Set-Location E:\\priced-in-pc\\priced-in-pilot; "
            "& E:\\priced-in-pc\\priced-in\\.venv\\Scripts\\python.exe -m implied.method sample --pilot "
            f"--candidates {Path(cand_dir).relative_to(_ROOT).as_posix() if Path(cand_dir).is_relative_to(_ROOT) else cand_dir}"
            "   # on a later UTC day than every earlier pull; then commit the new eval/method_v1/pilot/pilot_pull_<k>_*.json")


def build_pilot_pull(out_root=DEFAULT_OUT, cand_dir=CANDIDATE_DIR, as_of: Optional[int] = None,
                     seed: Optional[int] = None, fetch=None, planned_pulls: int = PLANNED_PULLS,
                     total_questions: int = TOTAL_QUESTIONS, total_clusters: int = TOTAL_CLUSTERS,
                     crypto_each: int = CRYPTO_EACH, max_pages: int = 10_000, exclusions=None, tune=None,
                     keep_raw: bool = True, write_candidates: bool = True, say: Callable = print,
                     command: Optional[str] = None) -> dict:
    """One pilot pull. Returns the committed candidate document (also written unless ``write_candidates`` is False)."""
    as_of = int(as_of if as_of is not None else time.time())
    seed = seed_for(as_of) if seed is None else int(seed)
    pull_id = bank_id_for(as_of)
    prior = load_prior(cand_dir)
    for p in prior:
        if p["pull_id"] == pull_id:
            raise FileExistsError(f"pull {pull_id} is already committed as pull {p['pull']}")
        if _day(p["as_of"]) == _day(as_of):
            raise ValueError(f"pull {p['pull']} ({p['pull_id']}) is on the same UTC day as {pull_id}: the pilot's "
                             "pulls are on different days (D-87.2)")
        if p["as_of"] > as_of:
            raise ValueError(f"pull {p['pull']} ({p['pull_id']}) is later than {pull_id}: pulls go forward in time")
    # D-90.1: drop files of this folder and of the committed pilot folder (the M5 overlap): dropped clusters are
    # missing for the quotas but stay frozen in the draw, and every M5 event is frozen too
    from . import pilot_drop
    drops = pilot_drop.load_drops([Path(cand_dir), CANDIDATE_DIR])
    dropped = pilot_drop.dropped_clusters(drops)
    q = quotas(prior, planned_pulls, total_questions, total_clusters, crypto_each, dropped=dropped)
    out = Path(out_root) / pull_id
    if out.exists() and any(out.glob("tasks/*.jsonl")):
        raise FileExistsError(f"{out} already holds tasks; a pull is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    store = None
    if isinstance(fetch, kalshi_live.ReplayFetcher):
        pulled = kalshi_live.raw_as_of(fetch.dir)
        if pulled is not None and pulled != as_of:
            raise ValueError(f"{fetch.dir} was pulled at {pulled}, not {as_of}")
        raw_dir = str(fetch.dir)
    else:
        store = kalshi_live.GzipRawStore(out, "raw") if keep_raw else None
        if store:
            (store.dir / kalshi_live.PULL_FILE).write_text(json.dumps({"as_of": as_of, "bank_id": pull_id}),
                                                           encoding="utf-8")
        raw_dir = str(store.dir) if store else None
    fetch = fetch or kalshi_live.make_fetcher()
    t0 = time.time()
    rows, events, pull_funnel = kalshi_live.pull(fetch, store, now=as_of, max_pages=max_pages, say=say,
                                                 also_categories=(CRYPTO_CATEGORY,))
    if store:
        (store.dir / "manifest.json").write_text(json.dumps(store.manifest, indent=1, sort_keys=True), encoding="utf-8")
    kept, filt = filter_rows(rows, exclusions)
    if tune is None:
        from ..signals.build_base_rates import tune_events
        tune = tune_events()
    funnel = dict(filt)
    elig = []
    funnel.update(tune_excluded=0, untraded=0, too_close=0)
    for r in kept:
        if r["event_ticker"] in tune:
            funnel["tune_excluded"] += 1
            continue
        liq = strata.stratum_of(r)
        if liq not in (strata.THIN, strata.MIDDLE, strata.LIQUID):
            funnel["untraded"] += 1
            continue
        if days_left(r, as_of) < FORECAST_MIN_DAYS:
            funnel["too_close"] += 1
            continue
        elig.append({**r, "liquidity": liq})
    funnel["eligible"] = len(elig)
    fams = families_of(events)
    index = TwinIndex(rows)
    # re-review B-S2: a pull into another folder (the live folder) also freezes every committed candidate pull of the
    # pilot folder (not counted in its quotas), so a live pull never re-draws a candidate cluster
    others = load_prior(CANDIDATE_DIR) if Path(cand_dir).resolve() != Path(CANDIDATE_DIR).resolve() else []
    prior_items = ([c for p in prior for c in p["candidates"]] + [c for p in others for c in p["candidates"]]
                   + pilot_drop.frozen_items(drops))
    picks, report = draw_pilot(elig, fams, q["want"], seed, index.cluster_links, index.twins, prior_items, say=say)
    items = [{"event_ticker": r["event_ticker"], "cluster_links": sorted(ln)} for _, r, ln in picks]
    cids = pilot_cluster_ids(items)
    price_of = {r["ticker"]: r["price"] for r in rows}
    tasks, targets = [], []
    for (s, r, ln), cid in zip(picks, cids):
        fam = fams.get(r["event_ticker"])
        task, target = build_task(r, FORECAST, as_of, pull_id, family=fam, stratum=r["liquidity"],
                                  family_prices={t: price_of.get(t) for t in (fam["members"] if fam else ())},
                                  twin_prices=index.twin_prices(r["ticker"]), cluster_links=sorted(ln), cluster_id=cid)
        tasks.append(task)
        targets.append(target)
    rows_by_ticker = {r["ticker"]: r for r in rows}
    cands = candidate_entries(picks, cids, tasks, index.twins, rows_by_ticker, as_of, pull_id, exclusions)
    # the D-54 guard on everything written (tasks, targets, the committed list)
    excl_mod.check_rows([t.agent_view() for t in tasks] + [t.model_dump(mode="json") for t in targets] + cands,
                        "method pilot")
    excl_mod.check_events({c["event_ticker"] for c in cands} | {e for c in cands for e in c["twin_events"]},
                          "method pilot events")
    # WS-7b: confirm-stream tasks and targets go to the sealed store, the explore ones to the pull's bank
    sealed_ids = {c["task_id"] for c in cands if c["split"] == split_mod.CONFIRM}
    files = write_bank(out, [t for t in tasks if t.task_id not in sealed_ids],
                       [t for t in targets if t.task_id not in sealed_ids])
    sealed_bank = seal.write_sealed_bank(pull_id, [t for t in tasks if t.task_id in sealed_ids],
                                         [t for t in targets if t.task_id in sealed_ids])
    clusters = {c["cluster_id"] for c in cands}
    prim = [c for c in cands if c["stratum"] in PRIMARY]
    by_stratum = {s: {"questions": sum(1 for c in cands if c["stratum"] == s),
                      "clusters": len({c["cluster_id"] for c in cands if c["stratum"] == s})} for s in PRIMARY + CRYPTO}
    split_q = {sp: sum(1 for c in cands if c["split"] == sp) for sp in (split_mod.EXPLORE, split_mod.CONFIRM)}
    shortfalls = {s: report[s]["shortfall"] for s in PRIMARY + CRYPTO if report[s]["shortfall"]}
    prim_clusters = len({c["cluster_id"] for c in prim})
    if prim_clusters < q["want"]["clusters"]:
        shortfalls["clusters"] = q["want"]["clusters"] - prim_clusters
    if len(prim) < q["want"]["questions"]:
        shortfalls["questions"] = q["want"]["questions"] - len(prim)
    doc = {
        "pilot_version": PILOT_VERSION, "bank_version": BANK_VERSION, "status": "CANDIDATE (dry run; nothing registered)",
        "pull": q["pull"], "pull_id": pull_id, "as_of": as_of,
        "as_of_utc": datetime.fromtimestamp(as_of, timezone.utc).isoformat(), "seed": seed,
        "split_version": split_mod.SPLIT_VERSION, "command": command, "venue": "kalshi",
        "quotas": q, "shortfalls": shortfalls,
        "drop_files_applied": [{"name": d.get("name"), "decision": d.get("decision"),
                                "dropped_clusters": len({x["cluster_id"] for x in d.get("dropped") or ()}),
                                "frozen_events": len((d.get("m5") or {}).get("events") or ())} for d in drops],
        "counts": {"questions": len(cands), "primary_questions": len(prim), "clusters": len(clusters),
                   "primary_clusters": prim_clusters, "primary_thin_questions": sum(1 for c in prim if c["primary_thin"]),
                   "by_stratum": by_stratum, "split_questions": split_q,
                   "split_clusters": split_mod.split_counts(clusters),
                   "max_questions_per_cluster": max((sum(1 for c in cands if c["cluster_id"] == k) for k in clusters),
                                                    default=0)},
        "draw": report, "funnel": {**{k: v for k, v in funnel.items() if k != "sports_reasons"},
                                   "pull": {k: v for k, v in pull_funnel.items()}},
        "task_file_sha256": files["tasks/forecast.jsonl"], "target_file_sha256": files["targets/targets.jsonl"],
        "sealed_task_file_sha256": sealed_bank["files"]["tasks/forecast.jsonl"],
        "sealed_target_file_sha256": sealed_bank["files"]["targets/targets.jsonl"], "seal_version": seal.SEAL_VERSION,
        "task_file": f"{Path(out_root).as_posix()}/{pull_id}/tasks/forecast.jsonl (not committed: it holds the "
                     "visible prices)",
        "raw_dir": raw_dir, "raw_manifest_sha256": store.manifest_sha256() if store else None,
        "base_rate_refuse_events": sorted({c["event_ticker"] for c in cands} | {e for c in cands for e in c["twin_events"]}),
        "seconds": round(time.time() - t0, 1), "candidates": cands,
    }
    check_no_prices(doc)
    excl_mod.check_rows([doc], "method pilot candidate file")
    (out / "pilot_manifest.json").write_text(json.dumps({**doc, "files": files}, indent=1, sort_keys=True),
                                             encoding="utf-8")
    if write_candidates:
        cd = Path(cand_dir)
        cd.mkdir(parents=True, exist_ok=True)
        p = cd / f"{FILE_PREFIX}{q['pull']}_{pull_id}.json"
        if p.exists():
            raise FileExistsError(f"{p} exists; a candidate file is never overwritten")
        p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        doc["candidate_file"] = str(p)
    doc["out"] = str(out)
    return doc


def cli_main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method sample --pilot", description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="tasks/targets go to <out>/<pull_id>/ (not committed)")
    ap.add_argument("--candidates", default=str(CANDIDATE_DIR),
                    help="the committed candidate folder (earlier pulls are read from it); 'none' writes no file")
    ap.add_argument("--seed", type=int, help="draw order seed; default: the as_of date as YYYYMMDD")
    ap.add_argument("--pulls", type=int, default=PLANNED_PULLS, help="pulls planned for the whole pilot")
    ap.add_argument("--questions", type=int, default=TOTAL_QUESTIONS)
    ap.add_argument("--clusters", type=int, default=TOTAL_CLUSTERS)
    ap.add_argument("--crypto-each", type=int, default=CRYPTO_EACH)
    ap.add_argument("--max-pages", type=int, default=10_000)
    ap.add_argument("--from-raw", help="rebuild from a saved raw/ folder, at that pull's own as_of")
    ap.add_argument("--no-raw", action="store_true")
    a = ap.parse_args(argv)
    as_of = None
    if a.from_raw:
        as_of = kalshi_live.raw_as_of(a.from_raw)
        if as_of is None:
            ap.error(f"{a.from_raw}: no {kalshi_live.PULL_FILE} states its as_of")
    cand = None if a.candidates.lower() == "none" else Path(a.candidates)
    doc = build_pilot_pull(a.out, cand if cand is not None else Path(a.out) / "_no_candidates", as_of=as_of,
                           seed=a.seed, fetch=kalshi_live.make_fetcher(a.from_raw), planned_pulls=a.pulls,
                           total_questions=a.questions, total_clusters=a.clusters, crypto_each=a.crypto_each,
                           max_pages=a.max_pages, keep_raw=not a.no_raw, write_candidates=cand is not None,
                           say=lambda s: print(s, file=sys.stderr),
                           command=" ".join(["sample", "--pilot", *(argv if argv is not None else sys.argv[1:])]))
    print(json.dumps({"ok": True, "pull": doc["pull"], "pull_id": doc["pull_id"], "counts": doc["counts"],
                      "shortfalls": doc["shortfalls"], "candidate_file": doc.get("candidate_file"),
                      "task_file_sha256": doc["task_file_sha256"], "next_pull": next_pull_command()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
