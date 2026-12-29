"""Draw the two M1 probe sets (60 post-cutoff events, 60 positive-control events) and write
``eval/signal_confirm/memory_probe_sets.json``. Calls no model and makes no network call.

    python -I build_sets.py            # writes the file once; refuses to overwrite it
    python -I build_sets.py --dry-run  # pools and category mix only, writes nothing

Reads, all through the column-whitelisted read-only connection of ``implied.data.kalshi_world``:

* event metadata for every core, non-sports event (``load_kalshi_events``), no price, outcome or close time;
* ``kalshi_settlements.settlement_ts`` and nothing else of that table: a **date**, used only to say which events
  resolved in a window. No outcome, result or value is read here (the authorizer would refuse it);
* title, rules, listing time and the ``raw`` keys of the whitelist for the chosen candidates' markets.

The scorer (``score_probe.py``) is the only place an outcome is read. ``kalshi.db`` and ``pm.db`` are
hash-checked before and after.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src")]

from implied.data import kalshi_world as kw  # noqa: E402
from implied.data.kalshi_deadlines import stated_deadline  # noqa: E402
from implied.data.models import Market, to_ts  # noqa: E402
from implied.eval import memory_probe as mp  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
KALSHI_DB, PM_DB = WORK / "kalshi.db", WORK / "pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
CONFIRM = ROOT / "eval" / "signal_confirm"
OUT = CONFIRM / "memory_probe_sets.json"
SETTLEMENT_COLUMNS = {"kalshi_settlements": frozenset({"market_id", "settlement_ts"})}  # a date, never an outcome
DAY = 86400
MIN_HORIZON_DAYS = 24  # stated deadline - listing day: the cohort's shortest task horizon (first price + 14 d, deadline - 10 d)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def say(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def check_dbs(when: str) -> dict:
    out = {}
    for path, want in DB_SHA256.items():
        got = sha256(path)
        say(f"{path.name} SHA-256 {when}: {got}")
        if got != want:
            raise SystemExit(f"{path.name} hash {when} differs from {want}")
        out[path.name] = got
    return out


def day_of(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


def settled_in(windows: dict) -> dict:
    """{market id: (set name, settlement date)} for every market whose settlement date is in a window. Dates only."""
    src = kw._open_source(KALSHI_DB, SETTLEMENT_COLUMNS)
    try:
        out = {}
        for name, (lo, hi) in windows.items():
            first, last = to_ts(lo), to_ts(hi) + DAY  # inclusive end date
            for mid, ts in src.execute("SELECT market_id, settlement_ts FROM kalshi_settlements "
                                       "WHERE settlement_ts >= ? AND settlement_ts < ? AND settlement_ts < ?",
                                       (first, last, kw.SEAL_TS)):
                out[mid] = (name, day_of(ts))
        return out
    finally:
        src.close()


def read_markets(ids: list) -> dict:
    """Wording of the given markets through the loader's whitelist: {id: (Market, stated deadline, source)}."""
    src = kw._open_source(KALSHI_DB)
    out = {}
    try:
        for chunk in kw._chunks(sorted(ids)):
            for values in src.execute(f"SELECT {', '.join(kw._MARKET_SELECT)} FROM markets WHERE id IN "
                                      f"({kw._marks(chunk)})", chunk):
                row = dict(zip(kw._MARKET_SELECT, values))
                if row["venue"] != "kalshi" or row["category"] not in kw.CORE_CATEGORIES:
                    continue
                if row["open_time"] is None or row["open_time"] >= kw.SEAL_TS:
                    continue
                m = kw._clean_market(row)
                if is_sports(m):
                    continue
                deadline, source = stated_deadline(m.title, m.rules, m.raw["event_ticker"], m.open_time)
                out[m.id] = (m, deadline, source)
    finally:
        src.close()
    return out


def excluded_events() -> set:
    body = json.loads((CONFIRM / "excluded_from_training.json").read_text(encoding="utf-8"))
    head = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    out = set(body["kalshi_events"]) | set(body["dropped_from_cohort_still_excluded_d59"])
    out |= {e["event"] for e in head["events"]}
    return out


def build(dry: bool) -> int:
    t0 = time.time()
    before = check_dbs("before")
    excluded = excluded_events()
    say(f"excluded Kalshi events (cohort + twins + clusters, D-54/D-59): {len(excluded):,}")

    events, report = kw.load_kalshi_events(KALSHI_DB)
    by_ticker = {e.ticker: e for e in events}
    say(f"core non-sports events opened before the seal: {len(events):,} ({time.time() - t0:.0f}s)")

    settled = settled_in(mp.SETS)
    say(f"markets with a settlement date in either window: {len(settled):,}")
    market_event = {}
    for e in events:
        for mid in e.market_ids:
            if mid in settled:
                market_event[mid] = e.ticker
    s0_events = {name: sorted({market_event[m] for m, (n, _) in settled.items() if n == name and m in market_event})
                 for name in mp.SETS}
    for name, ev in s0_events.items():
        say(f"{name}: {len(ev):,} core events with a market settled in the window")

    info = read_markets([m for m in market_event])
    say(f"read the wording of {len(info):,} of those markets")

    cohort_mix = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))["summary"]["events_by_category"]
    sets, pools = {}, {}
    used: set = set()  # events of an earlier set: the sets share no event
    for name, (lo, hi) in mp.SETS.items():
        # eligible market: binary, stated deadline (D-52 parser), settled in this window
        eligible: dict = {}
        no_horizon: set = set()  # events that have a binary market with a stated deadline but only short ones
        for mid, (n, settle_day) in settled.items():
            if n != name or mid not in info or mid not in market_event:
                continue
            m, deadline, source = info[mid]
            if m.raw.get("market_type") != "binary" or deadline is None:
                continue
            if (deadline - datetime.fromtimestamp(m.open_time, timezone.utc).date()).days < MIN_HORIZON_DAYS:
                no_horizon.add(market_event[mid])  # intraday, daily and weekly markets are not cohort-like
                continue
            eligible.setdefault(market_event[mid], []).append((mid, m, deadline, source, settle_day))
        s1 = sorted(eligible)
        s2 = [t for t in s1 if t not in excluded and t not in used]
        by_series: dict = {}
        for t in s2:
            by_series.setdefault(by_ticker[t].series_ticker, []).append(t)
        rng = random.Random(f"{mp.SEED}:{name}:series")
        picked = {}
        for series in sorted(by_series):
            picked[series] = rng.choice(sorted(by_series[series]))  # one event per series
        s3 = sorted(picked.values())
        pool = []
        rng_m = random.Random(f"{mp.SEED}:{name}:market")
        for t in s3:
            mid, m, deadline, source, settle_day = rng_m.choice(sorted(eligible[t], key=lambda r: r[0]))  # one market
            pool.append({"event": t, "category": by_ticker[t].category, "series": by_ticker[t].series_ticker,
                         "id": mid, "question": m.title, "deadline": deadline.isoformat(),
                         "deadline_source": source, "resolved": settle_day, "event_markets_eligible": len(eligible[t])})
        supply = dict(Counter(p["category"] for p in pool))
        quotas = mp.category_quotas(cohort_mix, supply, mp.SET_SIZE)
        chosen = mp.draw_events(pool, quotas, mp.SEED)
        if len(chosen) < mp.SET_SIZE:
            raise SystemExit(f"{name}: only {len(chosen)} events can be drawn from {len(pool)}")
        pools[name] = {"window": [lo, hi], "events_with_a_market_settled_in_window": len(s0_events[name]),
                       "events_with_binary_market_and_stated_deadline": len(s1) + len(no_horizon - set(s1)),
                       "of_those_without_a_market_listed_24_days_or_more_before_its_deadline":
                           len(no_horizon - set(s1)),
                       "events_with_binary_market_stated_deadline_and_24_day_horizon": len(s1),
                       "of_those_excluded_cohort_twin_cluster_or_in_the_post_cutoff_set": len(s1) - len(s2),
                       "after_exclusion": len(s2), "series_after_exclusion": len(by_series),
                       "pool_one_event_per_series": len(s3), "supply_by_category": dict(sorted(supply.items())),
                       "quotas": dict(sorted(quotas.items()))}
        sets[name] = chosen
        used |= {p["event"] for p in chosen}
        say(f"{name}: pools {pools[name]}")

    ids = [p["id"] for chosen in sets.values() for p in chosen]
    if len(set(ids)) != len(ids) or len({p["event"] for c in sets.values() for p in c}) != len(ids):
        raise SystemExit("the two sets share a market or an event")
    clash = [p["event"] for c in sets.values() for p in c if p["event"] in excluded]
    if clash:
        raise SystemExit(f"probe events in the exclusion list: {clash}")

    body = {"note": "M1 memory probe sets (DRAFT v2 MEMORY SCREEN). Question text and stated deadline only; no price, "
                    "no base rate, no outcome. Outcomes are read only by scripts/kalshi_confirm/probe/score_probe.py.",
            "seed": mp.SEED, "decisions": ["D-48", "D-52", "D-54"],
            "inputs_sha256": {"kalshi.db": before["kalshi.db"], "pm.db": before["pm.db"],
                              "excluded_from_training.json": sha256(CONFIRM / "excluded_from_training.json"),
                              "cohort.json": sha256(CONFIRM / "cohort.json")},
            "rules": {"events": "D-48 core, non-sports (load_kalshi_events), not in excluded_from_training.json, "
                                "not in cohort.json; no event of the two sets shared",
                      "market": "market_type binary, a stated deadline from the D-52 parser (title > rules > ticker "
                                "date code > election year; never close_time) at least 24 days after the market was "
                                "listed (the cohort's shortest horizon), settlement date in the window; one "
                                "market per event (seeded)",
                      "event_choice": "one event per series (seeded), then per category seats = largest remainder "
                                      "of the cohort's category mix, capped by supply, shortfall handed on",
                      "recurring_cap": "implied by one event per series; cap_pick is not used"},
            "cohort_category_mix": cohort_mix, "pools": pools,
            "category_mix": {n: dict(sorted(Counter(p["category"] for p in c).items())) for n, c in sets.items()},
            "deadline_source_mix": {n: dict(sorted(Counter(p["deadline_source"] for p in c).items()))
                                    for n, c in sets.items()},
            "deadline_after_settlement": {n: sum(p["deadline"] > p["resolved"] for p in c) for n, c in sets.items()},
            "sets": {n: [{k: p[k] for k in ("id", "event", "series", "category", "question", "deadline",
                                            "deadline_source", "resolved")} for p in c] for n, c in sets.items()}}
    after = check_dbs("after")
    body["db_sha256_before_and_after"] = {"before": before, "after": after}
    text = json.dumps(body, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    if dry:
        say(f"dry run: {len(text):,} bytes, nothing written")
        for n in sets:
            say(f"{n}: categories {body['category_mix'][n]} sources {body['deadline_source_mix'][n]}")
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    OUT.write_text(text, encoding="utf-8", newline="\n")
    say(f"wrote {OUT} SHA-256 {sha256(OUT)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    sys.exit(build(ap.parse_args().dry_run))
