"""``method sample``: draw a seeded question bank from one live Kalshi pull and snapshot it into the hash chain.

Steps: pull every open event (public API; raw bodies kept) -> filter (D-48 core categories and no sports via the
live log's scope, the bank's sports keyword fallback, the D-54 exclusion list, a D-49 price in the band, wording with
no market-site link) -> strata (``strata.py``) -> families (``families.py``) -> draw events in a seeded hash order,
each event serving ONE mode with at most ``per_event`` questions (so a family stays together, in one mode). The same
holds for each cluster (``twins.py``: events on the same question, person or race count as one):

1. hidden_price: liquid markets whose close AND stated deadline lie at least ``HIDDEN_MIN_DAYS`` after as_of, and
   that are not priced directly by another market (``MARKET_DERIVED_*``: index levels, rates, commodities, where
   futures/options or CME FedWatch quote the same probability; estimating those is copying, not reasoning);
2. stale_anchor: the same, open since before as_of - (k + 1) days, with an anchor price at as_of - k days
   (k drawn per market from {3, 5, 7}, seeded; the next k is tried if that one has no anchor);
3. forecast: thin markets whose close and stated deadline lie at least ``FORECAST_MIN_DAYS`` after as_of (room for
   the t+7 price; a question whose deadline has passed is awaiting settlement, its answer already public).

Then one ``snapshot`` chain entry per sampled market (``chain.py``), then Task/Target pairs (``tasks.py``, leak guard
on every payload), the D-54 guard on every output, and the files:
``<out>/<bank_id>/{raw/, tasks/<mode>.jsonl, targets/targets.jsonl, manifest.json}``.

Everything random is a seeded hash: the same pull and seed give the same bank (``--from-raw`` rebuilds a bank
offline from its raw folder).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from ...data.models import Market
from ...forecaster import exclusions as excl_mod
from .. import chain as chain_mod
from . import BANK_VERSION
from . import kalshi_live, strata
from .families import families_of
from .question import deadline_of, links_market_site
from .sports import sports_reason
from .tasks import FORECAST, HIDDEN_PRICE, MODES, STALE_ANCHOR, build_task, check_bank, write_bank
from .twins import TwinIndex, assign_clusters, linked

__all__ = ["PER_EVENT", "HIDDEN_MIN_DAYS", "FORECAST_MIN_DAYS", "MARKET_DERIVED_CATEGORIES",
           "MARKET_DERIVED_SERIES_PREFIXES", "DEFAULT_N", "seed_for", "filter_rows", "market_derived", "days_left",
           "draw", "build_bank", "cli_main"]

PER_EVENT = 2
HIDDEN_MIN_DAYS = 2  # hidden_price and stale_anchor
FORECAST_MIN_DAYS = 10  # horizon 7 + margin 3 (as in live.select)
# Not used in the denied modes (hidden_price, stale_anchor): another market quotes the same probability.
MARKET_DERIVED_CATEGORIES = frozenset({"financials", "commodities"})
MARKET_DERIVED_SERIES_PREFIXES = ("KXFED", "KXINX", "KXNASDAQ", "KXDJI", "KXWTI", "KXBRENT", "KXGOLD", "KXSILVER",
                                  "KXTNOTE", "KXTREAS", "KXEURUSD", "KXUSDJPY", "KXGBPUSD", "KXMORTGAGE")
DEFAULT_N = {HIDDEN_PRICE: 40, STALE_ANCHOR: 24, FORECAST: 40}
DEFAULT_OUT = Path("runs/method/bank")
DEFAULT_CHAIN = Path("runs/method/chain/snapshots.jsonl")


def seed_for(as_of: int) -> int:
    """Default seed: the as_of date as YYYYMMDD (the live log's convention)."""
    return int(datetime.fromtimestamp(as_of, timezone.utc).strftime("%Y%m%d"))


def _key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def bank_id_for(as_of: int) -> str:
    return datetime.fromtimestamp(as_of, timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def market_derived(row: dict) -> bool:
    return (str(row.get("category") or "").lower() in MARKET_DERIVED_CATEGORIES
            or str(row.get("series_ticker") or "").upper().startswith(MARKET_DERIVED_SERIES_PREFIXES))


def days_left(row: dict, as_of: int) -> float:
    """Days from as_of to the earlier of the close time and the stated deadline (end of that day, UTC)."""
    left = ((row.get("close_time") or 0) - as_of) / 86400.0
    if "_deadline" not in row:
        row["_deadline"] = deadline_of(row)[0]
    if row["_deadline"]:
        end = datetime.fromisoformat(row["_deadline"]).replace(tzinfo=timezone.utc).timestamp() + 86400
        left = min(left, (end - as_of) / 86400.0)
    return left


def filter_rows(rows: list, exclusions=None) -> tuple[list, dict]:
    """(kept rows with ``stratum``, funnel). Drops sports (keyword fallback), D-54 events, rows without a price in
    the band, and wording that links to a market site."""
    exclusions = exclusions if exclusions is not None else excl_mod.load_exclusions()
    funnel = {"priced_in_scope": len(rows), "sports_fallback": 0, "d54_excluded": 0, "out_of_band": 0,
              "wording_links_market_site": 0, "kept": 0, "sports_reasons": {}}
    kept = []
    for r in rows:
        why = sports_reason(r)
        if why:
            funnel["sports_fallback"] += 1
            funnel["sports_reasons"][why] = funnel["sports_reasons"].get(why, 0) + 1
            continue
        if exclusions.has_market(Market(id=r["market_id"], venue=r.get("venue", "kalshi"), title="", series=r["event_ticker"])):
            funnel["d54_excluded"] += 1
            continue
        if not strata.in_band(r):
            funnel["out_of_band"] += 1
            continue
        if links_market_site(r):
            funnel["wording_links_market_site"] += 1
            continue
        kept.append({**r, "stratum": strata.stratum_of(r)})
    funnel["kept"] = len(kept)
    return kept, funnel


def draw(rows: list, as_of: int, seed: int, n: Optional[dict] = None, per_event: int = PER_EVENT,
         anchor_fn: Optional[Callable] = None, ks=kalshi_live.ANCHOR_KS, say: Callable = print,
         links_fn: Optional[Callable] = None) -> tuple[list, dict]:
    """Seeded draw over filtered rows. Returns ([(mode, row, anchor_or_None)], report). ``anchor_fn(row)`` returns
    ``kalshi_live.anchor_prices``-style {k: anchor}; None skips stale_anchor. ``links_fn(row)`` returns
    ``TwinIndex.cluster_links``; None makes every event its own cluster."""
    n = {**DEFAULT_N, **(n or {})}
    by_event: dict = {}
    for r in rows:
        by_event.setdefault(r["event_ticker"], []).append(r)
    order = sorted(by_event, key=lambda e: _key(seed, "event", e))
    used: set = set()
    picks: list = []
    clusters: list = []  # [{mode, items: [(event, links)]}]: the connected components of the picks so far
    report = {m: {"wanted": n[m], "tasks": 0, "events": 0, "clusters": 0, "skipped_cluster_full": 0} for m in MODES}
    report[STALE_ANCHOR].update(anchor_requests=0, anchor_missing=0, anchor_errors=0, k_counts={})

    def members(e, ok):
        return sorted([r for r in by_event[e] if ok(r)], key=lambda r: _key(seed, e, r["ticker"]))

    def joins(r, links):
        return [c for c in clusters if any(linked(links, ln, r["event_ticker"], e) for e, ln in c["items"])]

    def has_room(mode, r):
        """Adding ``r`` keeps its (merged) cluster in one mode and at ``per_event`` questions or fewer."""
        hit = joins(r, set(links_fn(r)) if links_fn else {f"event:{r['event_ticker']}"})
        room = all(c["mode"] == mode for c in hit) and sum(len(c["items"]) for c in hit) < per_event
        report[mode]["skipped_cluster_full"] += not room
        return room

    def place(mode, r):
        links = set(links_fn(r)) if links_fn else {f"event:{r['event_ticker']}"}
        hit = joins(r, links)
        merged = {"mode": mode, "items": [(r["event_ticker"], links)] + [x for c in hit for x in c["items"]]}
        clusters[:] = [c for c in clusters if not any(c is h for h in hit)] + [merged]

    def fill(mode, ok, take):
        for e in order:
            if report[mode]["tasks"] >= n[mode]:
                break
            if e in used:
                continue
            limit = min(per_event, n[mode] - report[mode]["tasks"])
            got = take(e, members(e, ok)[: per_event * 3], limit)[:limit]
            if got:
                used.add(e)
                picks.extend((mode, r, a) for r, a in got)
                report[mode]["tasks"] += len(got)
                report[mode]["events"] += 1

    def plain(mode):
        def take(e, cands, limit):
            out = []
            for r in cands:
                if len(out) < limit and has_room(mode, r):
                    place(mode, r)
                    out.append((r, None))
            return out
        return take

    def with_anchor(e, cands, limit):
        out = []
        for r in cands:
            if len(out) >= limit:
                break
            st = report[STALE_ANCHOR]
            if not has_room(STALE_ANCHOR, r):
                continue
            st["anchor_requests"] += 1
            try:
                anchors = anchor_fn(r)
            except Exception as err:  # a market whose history cannot be read just gets no stale task
                st["anchor_errors"] += 1
                say(f"anchor {r['ticker']}: {str(err)[:120]}")
                continue
            ks_sorted = sorted(ks)
            first = int(_key(seed, "k", r["ticker"]), 16) % len(ks_sorted)
            for k in ks_sorted[first:] + ks_sorted[:first]:
                if k in anchors:
                    place(STALE_ANCHOR, r)
                    out.append((r, anchors[k]))
                    st["k_counts"][str(k)] = st["k_counts"].get(str(k), 0) + 1
                    break
            else:
                st["anchor_missing"] += 1
        return out

    day = 86400
    fill(HIDDEN_PRICE, lambda r: r["stratum"] == strata.LIQUID and not market_derived(r)
         and days_left(r, as_of) >= HIDDEN_MIN_DAYS, plain(HIDDEN_PRICE))
    if anchor_fn is not None and n[STALE_ANCHOR] > 0:
        fill(STALE_ANCHOR, lambda r: r["stratum"] == strata.LIQUID and not market_derived(r)
             and (r.get("open_time") or as_of) <= as_of - (max(ks) + 1) * day
             and days_left(r, as_of) >= HIDDEN_MIN_DAYS, with_anchor)
    fill(FORECAST, lambda r: r["stratum"] == strata.THIN and days_left(r, as_of) >= FORECAST_MIN_DAYS,
         plain(FORECAST))
    for m in MODES:
        report[m]["shortfall"] = max(0, n[m] - report[m]["tasks"])
        report[m]["clusters"] = sum(1 for c in clusters if c["mode"] == m)
    return picks, report


def drop_sealed(rows: list, links_fn: Callable) -> tuple[list, int]:
    """Drop rows in a sealed pilot confirm cluster (``seal.unit_of`` on the row's ticker, event and cluster links),
    BEFORE the draw: their targets may not be written outside the store, and ``check_bank`` would refuse them anyway.
    A seal config that cannot be read raises (``SealError``): fail closed."""
    from .. import seal
    reg = seal.registry()
    kept = [r for r in rows if seal.unit_of({"ticker": r.get("ticker"), "market_id": r.get("market_id"),
                                             "event_ticker": r.get("event_ticker"),
                                             "cluster_links": links_fn(r)}, reg) is None]
    return kept, len(rows) - len(kept)


def build_bank(out_root, as_of: Optional[int] = None, seed: Optional[int] = None, fetch=None,
               chain_path=DEFAULT_CHAIN, n: Optional[dict] = None, per_event: int = PER_EVENT,
               max_pages: int = 10_000, exclusions=None, stale: bool = True, keep_raw: bool = True,
               say: Callable = print, command: Optional[str] = None) -> dict:
    """The whole ``sample`` run. Returns the manifest (also written to ``<out>/<bank_id>/manifest.json``)."""
    as_of = int(as_of if as_of is not None else time.time())
    seed = seed_for(as_of) if seed is None else int(seed)
    bank_id = bank_id_for(as_of)
    out = Path(out_root) / bank_id
    if out.exists():
        raise FileExistsError(f"{out} exists; a bank is never overwritten")
    if isinstance(fetch, kalshi_live.ReplayFetcher):
        pulled = kalshi_live.raw_as_of(fetch.dir)
        if pulled is not None and pulled != as_of:
            raise ValueError(f"{fetch.dir} was pulled at {pulled}, not {as_of}: its prices are not prices of {as_of}")
    if chain_path and any(e["payload"].get("bank_id") == bank_id for e in chain_mod.entries(chain_path, "snapshot")):
        raise ValueError(f"{chain_path} already holds the snapshots of bank {bank_id}: replay with --chain none")
    out.mkdir(parents=True)
    store = kalshi_live.GzipRawStore(out, "raw") if keep_raw else None
    if store:
        (store.dir / kalshi_live.PULL_FILE).write_text(json.dumps({"as_of": as_of, "bank_id": bank_id}),
                                                       encoding="utf-8")
    fetch = fetch or kalshi_live.make_fetcher()
    t0 = time.time()
    rows, events, pull_funnel = kalshi_live.pull(fetch, store, now=as_of, max_pages=max_pages, say=say)
    dist = strata.distribution(rows)
    kept, filt = filter_rows(rows, exclusions)
    fams = families_of(events)
    anchor_fn = (lambda r: kalshi_live.anchor_prices(fetch, r, as_of, store=store)) if stale else None
    index = TwinIndex(rows)  # every priced in-scope market: a filtered-out twin gives the price away just the same
    kept, filt["sealed_pilot_excluded"] = drop_sealed(kept, index.cluster_links)
    filt["kept"] = len(kept)
    picks, report = draw(kept, as_of, seed, n, per_event, anchor_fn, say=say, links_fn=index.cluster_links)
    price_of = {r["ticker"]: r["price"] for r in rows}
    links = [index.cluster_links(r) for _, r, _ in picks]
    cluster_ids = assign_clusters([{"event_ticker": r["event_ticker"], "cluster_links": ln}
                                   for (_, r, _), ln in zip(picks, links)])

    def build_all(entries):
        tasks, targets = [], []
        for (mode, r, a), e, ln, cid in zip(picks, entries, links, cluster_ids):
            fam = fams.get(r["event_ticker"])
            fam_prices = {t: price_of.get(t) for t in (fam["members"] if fam else ())}
            task, target = build_task(r, mode, as_of, bank_id, family=fam, anchor=a, stratum=r["stratum"],
                                      snapshot_entry=e, chain_path=str(chain_path) if chain_path else None,
                                      family_prices=fam_prices, twin_prices=index.twin_prices(r["ticker"]),
                                      cluster_links=ln, cluster_id=cid)
            tasks.append(task)
            targets.append(target)
        return tasks, targets

    # 0. a dry build first: the leak guard and the D-54 guard pass before anything goes into the chain
    tasks, targets = build_all([None] * len(picks))
    excl_mod.check_rows([t.agent_view() for t in tasks] + [t.model_dump(mode="json") for t in targets], "method bank")
    excl_mod.check_events({t.event_ticker for t in targets}, "method bank events")
    # 1. snapshot every sampled market into the chain
    items = []
    for mode, r, a in picks:
        payload = {"bank_id": bank_id, "bank_version": BANK_VERSION, "as_of": as_of, "mode": mode,
                   **{k: r.get(k) for k in ("market_id", "ticker", "event_ticker", "series_ticker", "price",
                                            "price_source", "bid", "ask", "spread", "last_price", "volume",
                                            "volume_24h", "open_interest", "updated_time", "raw_file", "raw_sha256",
                                            "stratum")}}
        if a is not None:
            payload["anchor"] = a
        items.append(("snapshot", payload, f"{r['market_id']}@{bank_id}"))
    entries = chain_mod.Chain(chain_path).append_many(items, unique_keys=True) if chain_path else [None] * len(items)
    # 2. tasks and targets again, now pinned to their chain entries (leak guard runs inside build_task)
    tasks, targets = build_all(entries)
    # 3. D-54 guard on everything written, then the files
    rows_out = [t.agent_view() for t in tasks] + [t.model_dump(mode="json") for t in targets]
    excl_mod.check_rows(rows_out, "method bank")
    excl_mod.check_events({t.event_ticker for t in targets}, "method bank events")
    files = write_bank(out, tasks, targets)
    check = check_bank(out)
    if not check["ok"]:
        raise RuntimeError(f"bank check failed: {check['problems'][:5]}")
    head = chain_mod.Chain(chain_path).verify() if chain_path else None
    fam_rel: dict = {}
    for t in targets:
        fam_rel[t.family_relation or "none"] = fam_rel.get(t.family_relation or "none", 0) + 1
    manifest = {
        "bank_id": bank_id, "bank_version": BANK_VERSION, "as_of": as_of,
        "as_of_utc": datetime.fromtimestamp(as_of, timezone.utc).isoformat(), "seed": seed, "per_event": per_event,
        "command": command, "evaluation_only": True,
        "purpose": "evaluation only (live questions after 2026-12-01: never training data, D-49; trainable.py)",
        "pull": {**pull_funnel, "seconds": round(time.time() - t0, 1), "api": kalshi_live.KALSHI_PUBLIC_URL},
        "filter": filt, "distribution_all_priced_in_scope": dist,
        "distribution_after_filter": {k: v for k, v in strata.distribution(kept).items() if k != "thresholds"},
        "thresholds": strata.thresholds(), "draw": report, "family_relations_of_tasks": fam_rel,
        "events": check["events"], "clusters": check["clusters"],
        "tasks_with_twins": sum(1 for t in targets if t.twin_snapshot),
        "deadline_is_close_before_stated": sum(1 for t in tasks if "before the stated" in t.question.deadline_source),
        "files": files, "raw_manifest_sha256": store.manifest_sha256() if store else None,
        "raw_files": len(store.manifest) if store else 0,
        "chain": {"path": str(chain_path) if chain_path else None, "appended": len([e for e in entries if e]),
                  "verify": head},
        "d54_guard": check["d54_guard"], "bank_check": {k: v for k, v in check.items() if k not in ("problems", "files_check")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    if store:
        (out / "raw" / "manifest.json").write_text(json.dumps(store.manifest, indent=1, sort_keys=True),
                                                   encoding="utf-8")
    final = check_bank(out)  # now also the files against the manifest
    if not final["ok"]:
        raise RuntimeError(f"bank check failed: {final['problems'][:5]}")
    manifest["out"] = str(out)
    return manifest


def cli_main(argv: Optional[list] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--pilot" in args:  # the live pilot's cluster sampler (pilot.py, WS-4e)
        from .pilot import cli_main as pilot_main
        return pilot_main([x for x in args if x != "--pilot"])
    ap = argparse.ArgumentParser(prog="python -m implied.method sample", description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="banks go to <out>/<bank_id>/ (default runs/method/bank)")
    ap.add_argument("--chain", default=str(DEFAULT_CHAIN), help="snapshot chain file; 'none' to skip")
    ap.add_argument("--seed", type=int, help="default: the as_of date as YYYYMMDD")
    ap.add_argument("--n-hidden", type=int, default=DEFAULT_N[HIDDEN_PRICE])
    ap.add_argument("--n-stale", type=int, default=DEFAULT_N[STALE_ANCHOR])
    ap.add_argument("--n-forecast", type=int, default=DEFAULT_N[FORECAST])
    ap.add_argument("--per-event", type=int, default=PER_EVENT)
    ap.add_argument("--max-pages", type=int, default=10_000)
    ap.add_argument("--from-raw", help="rebuild offline from a bank's raw/ folder, at that pull's own as_of")
    ap.add_argument("--as-of", type=int, help="unix seconds (only with --from-raw, and only the pull's own as_of; a live pull is always 'now')")
    ap.add_argument("--no-stale", action="store_true", help="skip stale_anchor (no candle requests)")
    ap.add_argument("--no-raw", action="store_true", help="do not keep the raw response bodies (default: keep, gzipped)")
    a = ap.parse_args(argv)
    if a.as_of is not None and not a.from_raw:
        ap.error("--as-of only with --from-raw: a live pull's as_of is the time of the pull")
    if a.from_raw:
        pulled = kalshi_live.raw_as_of(a.from_raw)
        if pulled is None:
            ap.error(f"{a.from_raw}: neither {kalshi_live.PULL_FILE} nor the bank's manifest.json states its as_of")
        if a.as_of not in (None, pulled):
            ap.error(f"--as-of {a.as_of}, but {a.from_raw} was pulled at {pulled}")
        a.as_of = pulled
    chain_path = None if a.chain.lower() == "none" else Path(a.chain)
    m = build_bank(a.out, as_of=a.as_of, seed=a.seed, fetch=kalshi_live.make_fetcher(a.from_raw),
                   chain_path=chain_path, n={HIDDEN_PRICE: a.n_hidden, STALE_ANCHOR: a.n_stale, FORECAST: a.n_forecast},
                   per_event=a.per_event, max_pages=a.max_pages, stale=not a.no_stale, keep_raw=not a.no_raw,
                   say=lambda s: print(s, file=sys.stderr), command=" ".join(["sample", *(argv or sys.argv[1:])]))
    print(json.dumps({"ok": True, "out": m["out"], "bank_id": m["bank_id"], "seed": m["seed"], "draw": m["draw"],
                      "strata": m["distribution_all_priced_in_scope"]["strata"], "d54_guard": m["d54_guard"],
                      "events": m["events"], "clusters": m["clusters"], "tasks_with_twins": m["tasks_with_twins"],
                      "chain": m["chain"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
