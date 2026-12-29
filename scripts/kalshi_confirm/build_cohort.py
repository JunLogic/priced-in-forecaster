"""Build the Kalshi confirmation cohort, its masked tasks and the training exclusion list (PR 4).

    python scripts/kalshi_confirm/build_cohort.py [--out eval/signal_confirm]

The rules are in ``docs/build/KALSHI_COHORT.md`` (sections 1 and 2, committed before the first run). Read-only on
``kalshi.db`` and ``pm.db``; no network, no model.

**Blindness.** The script selects the cohort and does not look at results. No outcome is read. No price is printed or
written. Prices are used inside the as-of eligibility test only; whether a truth price exists at as-of + 7 days is
decided from timestamps alone, and tasks carry ``truth: null``.

Outputs (deterministic; no timestamps): ``cohort.json``, ``tasks.json``, ``pairs_to_label.json``,
``excluded_from_training.json`` and ``twins_with_signal_cohort.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from implied.context import v4  # noqa: E402
from implied.data.kalshi_twins import (DAY, Event, TWIN_DAYS, TWIN_SIM, k3_match, pairs_above,  # noqa: E402
                                       situation_clusters, tfidf)
from implied.data.kalshi_world import SEAL_TS, count_sealed, load_kalshi_events, load_kalshi_world  # noqa: E402
from implied.data.models import Market, from_ts, to_ts  # noqa: E402
from implied.forecaster import kalshi_structure as ks  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import ForecastTask, TaskBuilder, build_context  # noqa: E402

KALSHI_DB = r"E:\priced-in-pc\kalshi.db"
PM_DB = r"E:\priced-in-pc\pm.db"
DB_SHA256 = {"pm.db": "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             "kalshi.db": "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
SIGNAL_COHORT = ROOT / "eval" / "signal_test" / "per_task_qwen3_8b.csv"
SIGNAL_TASKS, SIGNAL_EVENTS = 1237, 189

SEED = 20261205
FIRST, LAST = "2026-09-01", "2026-11-23"
FRESH_FROM = "2026-07-01"
HAND_EXCLUDED = ("KXSERBIAPM-27DEC31",)  # its pm.db twin has a faulty open_time
HORIZON, MARGIN, MIN_HISTORY, BAND = 7, 3, 14, (0.03, 0.97)
MIN_CUM_VOLUME = 5000
TARGET_EVENTS, MIN_EVENTS = 300, 250
TASKS_PER_EVENT, SPACING_DAYS = 4, 7
CLUSTER_SHARE = 0.02
HIDE_FRAC = 0.25
K = 20
DATE_TRIES = 200

# D-59: selected events with a hand-judged counterpart inside the 1,237-task signal cohort (KALSHI_COHORT.md 3.4).
# Dropped after selection: no replacement is drawn and every other event keeps its tasks. They stay on the
# training exclusion list.
DROPPED_D59 = ("KXACQPYPL-27JAN01", "KXBRPRESADVANCE-26OCT04", "KXDHOUSEWON-26NOV03", "KXEFFR-27JAN04",
               "KXELECTUKRAINE-30JAN01", "KXFRPRESBALLOT-27JUN30", "KXHEGSETHIMPEACHVOTES-26NOV06",
               "KXKAMALARUN-28", "KXLLMH2H-26DEC31METAOPEN", "KXRSENATEWON-26NOV03", "KXSPANISHPM-27AUG22",
               "KXUSIRANMEETING-27")

# D-64a: after D-59 three situation clusters hold 18 of 872 tasks (2.06% > 2%, D-49). One task is dropped from each,
# drawn with this seed among that cluster's tasks. No replacement, no label needed; contexts of the other tasks are
# unchanged.
SEED_D64 = 20261206

T0 = time.time()


def drop_for_cluster_cap(chosen: dict, cluster_of: dict, share: float = CLUSTER_SHARE) -> tuple:
    """D-64a. Returns (chosen without the dropped tasks, [(cluster, event, market, as_of)])."""
    total = sum(map(len, chosen.values()))
    by_cluster: dict = defaultdict(list)
    for e in sorted(chosen):
        for mid, t in chosen[e]:
            by_cluster[cluster_of[e]].append((e, mid, t))
    dropped = []
    for c in sorted(by_cluster):
        if len(by_cluster[c]) > share * total:
            tasks = sorted(by_cluster[c])
            dropped.append((c, *random.Random(f"{SEED_D64}|{c}").choice(tasks)))
    left = {e: [x for x in v if not any(d[1] == e and d[2:] == tuple(x) for d in dropped)] for e, v in chosen.items()}
    left = {e: v for e, v in left.items() if v}
    new_total = sum(map(len, left.values()))
    counts = Counter(cluster_of[e] for e, v in left.items() for _ in v)
    over = {c: n for c, n in counts.items() if n > share * new_total}
    if over:
        sys.exit(f"STOP: clusters still above {share:.0%} after D-64a: {over}")
    return left, dropped


def log(*a) -> None:
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def check_dbs(paths: dict, when: str) -> None:
    for name, path in paths.items():
        got = sha256(path)
        log(f"{name} SHA-256 {when}: {got}")
        if got != DB_SHA256[name]:
            sys.exit(f"STOP: {name} hash differs from {DB_SHA256[name]}")


def seeded(*parts) -> random.Random:
    return random.Random("|".join([str(SEED), *map(str, parts)]))


def order_key(event: str) -> str:
    return hashlib.sha256(f"{SEED}|{event}".encode()).hexdigest()


# ------------------------------------------------------------------ Polymarket side
def pm_events(path: str) -> dict:
    """slug -> title text, activity and dates of every pm.db event listed before the seal. Titles, rules, dates and
    price timestamps only."""
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        span = {m: (a, b) for m, a, b in con.execute(
            "SELECT market_id, MIN(ts), MAX(ts) FROM prices WHERE ts < ? GROUP BY market_id", (SEAL_TS,))}
        rows = con.execute("SELECT id, title, rules, category, series, open_time, close_time, raw FROM markets "
                           "ORDER BY id").fetchall()
    finally:
        con.close()
    out: dict = {}
    for mid, title, rules, cat, series, opened, closed, raw in rows:
        raw = json.loads(raw or "{}")
        e = out.setdefault(series or mid, {"title": "", "titles": [], "ids": [], "starts": [], "lasts": [],
                                           "stated": [], "closes": [], "sports": False, "listed": False})
        e["ids"].append(mid)
        if opened is not None and opened >= SEAL_TS and mid not in span:
            continue  # listed in December and no earlier price: its wording is December information
        e["listed"] = True
        e["title"] = e["title"] or (raw.get("event_title") or "").strip()
        if len(e["titles"]) < 2:
            e["titles"].append(title or "")
        e["sports"] |= is_sports(Market(id=mid, venue="polymarket", title=title or "", category=cat or "", raw=raw))
        first, last = span.get(mid, (None, None))
        e["starts"] += [x for x in (opened, first) if x is not None]
        if last is not None:
            e["lasts"].append(last)
        d = v4.deadline_for(v4.Contract(mid, title or "", rules or "", series, opened, None), SEAL_TS)
        if d.date:
            e["stated"].append(to_ts(d.date))
        if closed is not None:
            e["closes"].append(closed)
    return {k: v for k, v in out.items() if v["listed"]}


def pm_event(slug: str, e: dict, *, with_close: bool) -> Event:
    """``with_close``: also let ``close_time`` pass the date test (the exclusion list, which errs wide)."""
    stated = max(e["stated"]) if e["stated"] else None
    close = max(e["closes"]) if e["closes"] else None
    dates = tuple(x for x in (stated, close) if x is not None) if with_close else (
        (stated,) if stated is not None else (close,) if close is not None else ())
    ends = ([stated + DAY] if stated is not None else [close] if close is not None else []) + e["lasts"]
    return Event(slug, e["title"] or " ".join(e["titles"]), min(e["starts"]) if e["starts"] else None,
                 max(ends) if ends else None, dates)


def kalshi_event(e) -> Event:
    d = to_ts(e.deadline) if e.deadline else None
    return Event(e.ticker, f"{e.title} {e.sub_title}", e.open_time, None if d is None else d + DAY,
                 () if d is None else (d,), e.recurring)


def signal_cohort() -> list:
    with open(SIGNAL_COHORT, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    events = sorted({r["event"] for r in rows})
    if (len(rows), len(events)) != (SIGNAL_TASKS, SIGNAL_EVENTS):
        sys.exit(f"STOP: signal cohort is {len(rows)} tasks / {len(events)} events")
    return events


# ------------------------------------------------------------------ eligibility
def eligible_pairs(world, markets: list) -> dict:
    """Stage -> {market id: [days]} for F4 to F7. Truth existence is read from timestamps only."""
    first, last = to_ts(FIRST), to_ts(LAST)
    out = {"deadline": {}, "asof": {}, "volume": {}, "truth": {}}
    for mid in markets:
        bounds = world.task_bounds(world.markets[mid], HORIZON, MARGIN, MIN_HISTORY)
        if bounds is None:
            continue
        out["deadline"][mid] = []
        stamps = world.cache.series[mid][0]
        for t in range(first, last + 1, DAY):
            if not bounds[0] <= t <= bounds[1] or not world.task_open(mid, t):
                continue
            price = world.cache.at(mid, t)
            if price is None or not BAND[0] <= price <= BAND[1]:
                continue
            out["asof"].setdefault(mid, []).append(t)
            if world.cumulative_volume(mid, t) < MIN_CUM_VOLUME:
                continue
            out["volume"].setdefault(mid, []).append(t)
            due = t + HORIZON * DAY
            i = int(np.searchsorted(stamps, due, side="right")) - 1
            if i >= 0 and due - int(stamps[i]) <= 2 * DAY:
                out["truth"].setdefault(mid, []).append(t)
    return out


def funnel_row(name: str, events, markets=None, days=None) -> dict:
    return {"filter": name, "events": len(events), **({} if markets is None else {"markets": len(markets)}),
            **({} if days is None else {"market_days": days})}


# ------------------------------------------------------------------ tasks
def spaced(days: list, n: int) -> list:
    out: list = []
    for d in days:
        if all(abs(d - x) >= SPACING_DAYS * DAY for x in out):
            out.append(d)
        if len(out) == n:
            break
    return out


def draw_tasks(event: str, days_by_market: dict) -> list:
    """Up to 4 ``(market, day)``, days >= 7 apart, as many as the eligible days allow; unused markets first."""
    by_day = defaultdict(list)
    for mid in sorted(days_by_market):
        for d in days_by_market[mid]:
            by_day[d].append(mid)
    days = sorted(by_day)
    best = spaced(days, TASKS_PER_EVENT)  # earliest-first is a maximum set
    rng = seeded(event)
    for _ in range(DATE_TRIES):
        shuffled = days[:]
        rng.shuffle(shuffled)
        pick = spaced(shuffled, TASKS_PER_EVENT)
        if len(pick) == len(best):
            best = pick
            break
    used: Counter = Counter()
    out = []
    for d in best:
        fewest = min(used[m] for m in by_day[d])
        mid = rng.choice([m for m in by_day[d] if used[m] == fewest])
        used[mid] += 1
        out.append((mid, d))
    return out


def select(order: list, drawn: dict, cluster: dict, share: float = CLUSTER_SHARE, size: int = TARGET_EVENTS):
    """Events in ``order`` until ``size``, no cluster above ``share`` of the tasks. Returns (chosen, cap, trimmed)."""
    cap = int(share * size * TASKS_PER_EVENT)
    while True:
        used: Counter = Counter()
        chosen, trimmed = {}, Counter()
        for e in order:
            if len(chosen) == size:
                break
            room = cap - used[cluster[e]]
            take = drawn[e][:max(room, 0)]
            trimmed["tasks_cut_by_cap"] += len(drawn[e]) - len(take)
            if not take:
                trimmed["events_skipped"] += 1
                continue
            trimmed["events_trimmed"] += len(take) < len(drawn[e])
            chosen[e] = take
            used[cluster[e]] += len(take)
        total = sum(map(len, chosen.values()))
        limit = int(share * total)
        if not chosen or max(used.values()) <= limit:
            return chosen, cap, dict(trimmed)
        cap = min(limit, cap - 1)


def make_task(world, builder: TaskBuilder, mid: str, t: int, structure: str):
    stratum, sibs, meta = builder._classify(mid, t)
    task_id = f"masked:{mid}:{from_ts(t)[:10]}:h{HORIZON}"
    hidden: list = []
    if sibs and seeded("hide", task_id).random() < HIDE_FRAC:
        stratum, hidden, meta = "hidden-event", sorted(sibs), {"hidden_stratum": stratum}
    if "ladder_siblings" in meta:
        meta["ladder_siblings"] = sorted(meta["ladder_siblings"])
    m = world.markets[mid]
    stated = world.deadline(mid, t)
    meta.update(event=m.series, category=m.category, structure_class=structure, deadline=stated.date,
                deadline_source=stated.source)
    task = ForecastTask(task_id, mid, t, float(HORIZON), "masked", stratum, hidden, None, meta)
    context = build_context(world, task, k=K)
    keep, removed = [], []
    for c in context.candidates:
        label, why = ks.label(world, mid, c.market_id, t)
        if label is None:
            keep.append({"id": c.market_id, "same_event": c.same_event})
        else:
            removed.append({"id": c.market_id, "label": label, "why": why})
    return task, {"candidates": keep, "removed_keys": removed}


# ------------------------------------------------------------------ exclusion list (D-54, D-56)
# Added after the first run, from titles and stated dates only (KALSHI_COHORT.md 2.7): pm.db events that turn on
# the same outcome as a cohort event and that the K3 rule does not match. Exclusion list only.
HAND_PM_TWINS = {
    "serbia-parliamentary-election-winner-2026": "KXSRBIASTUDENT-26OCT25",
    "republican-senate-seats-after-the-2026-midterm-elections-927": "KXRSENATEWON-26NOV03",
    "republican-senate-seats-after-the-midterms-low-brackets": "KXRSENATEWON-26NOV03",
    "which-party-will-win-the-senate-in-2026": "KXRSENATEWON-26NOV03",
    "which-tossup-senate-states-will-republicans-win-ak-ia-ks-me-mi-oh-tx": "KXRSENATEWON-26NOV03",
    "which-party-will-win-the-house-in-2026": "KXDHOUSEWON-26NOV03",
    "balance-of-power-2026-midterms": "KXDHOUSEWON-26NOV03",
    "nc-03-house-election-winner": "KXHOUSEWINSTATE-NCD",
    "what-will-the-fed-rate-be-at-the-end-of-2026": "KXEFFR-27JAN04",
    "what-will-fed-rate-hit-before-2027": "KXEFFR-27JAN04",
    "another-fed-rate-hike-in-2026": "KXEFFR-27JAN04",
    "fed-rate-cut-by-629": "KXEFFR-27JAN04",
    "how-many-fed-rate-cuts-in-2026": "KXEFFR-27JAN04",
    "how-many-fed-rate-hikes-in-2026-20260623190717369": "KXEFFR-27JAN04",
    "pete-hegseth-impeached-by-june-30": "KXHEGSETHIMPEACHVOTES-26NOV06",
    "will-trump-be-impeached-by-december-31-2026": "KXTRUMPIMPEACHCOUNT-29JAN20",
    "clarity-act-signed-into-law-in-2026": "KXCLARITYVOTE-26JUL",
    "billionaire-one-time-wealth-tax-passes-in-california-election-2026": "KXCAWEALTHTAXMOVD-CAWEALTHTAX26NO",
    "netanyahu-out-before-2027": "KXNETANYAHURETIRE-27JUL01",
    "who-will-be-the-next-prime-minister-of-israel-after-the-next-election": "KXISRFIRSTMANDATE-27",
    "next-press-secretary-2027": "KXPRESSSECANNOUNCE-26OCT",
    "next-press-secretary-announced-byptptpt": "KXPRESSSECANNOUNCE-26OCT",
    "us-imports-russian-diesel-by-october-31": "KXRUSDIESELIMPORT-27",
    "next-prime-minister-of-spain-20260625005215443": "KXSPANISHPM-27AUG22",
    "pedro-snchez-out-as-pm-of-spain-by": "KXSPANISHPM-27AUG22",
    "friedrich-merz-out-as-chancellor-of-germany-before-2027": "KXLEAVEMERZ-29JAN01",
    "next-us-iran-senior-diplomatic-meeting-byptptpt": "KXUSIRANMEETING-27",
    "where-will-the-next-us-iran-diplomatic-meeting-happen-455": "KXUSIRANMEETING-27",
    "where-will-the-next-next-round-of-us-iran-peace-talks-beptptpt-20260623023740663": "KXUSIRANMEETING-27",
    "who-will-attend-a-round-of-us-iran-peace-talks-by-december-31-20260812153824803": "KXUSIRANMEETING-27",
    "ukraine-election-called-in-2025": "KXELECTUKRAINE-30JAN01",
    "ukraine-election-held-in-2025": "KXELECTUKRAINE-30JAN01",
    "next-french-presidential-election": "KXFRPRESBALLOT-27JUN30",
    "indiana-enacts-data-center-moratorium-by-20260929": "KXDATACENTERMORATORIUM-27JAN012",
    "louisiana-enacts-data-center-moratorium-by-20260929": "KXDATACENTERMORATORIUM-27JAN012",
    "missouri-enacts-data-center-moratorium-by-20260929": "KXDATACENTERMORATORIUM-27JAN012",
    "oklahoma-enacts-data-center-moratorium-by-20260929": "KXDATACENTERMORATORIUM-27JAN012",
    "texas-enacts-data-center-moratorium-by-20260928": "KXDATACENTERMORATORIUM-27JAN012",
    "which-company-has-best-ai-model-end-of-2026": "KXLLMH2H-26DEC31METAOPEN",
    "who-will-announce-presidential-run-before-2027": "KXKAMALARUN-28",
    "which-companies-will-be-acquired-before-2027": "KXACQPYPL-27JAN01",
}


def exclusion_list(cohort: list, kalshi: list, k_events: list, pm: dict, X) -> dict:
    nk = len(k_events)
    index = {e.key: i for i, e in enumerate(k_events)}
    slugs = sorted(pm)
    p_events = [pm_event(s, pm[s], with_close=True) for s in slugs]
    everything = k_events + p_events
    reasons: dict = defaultdict(set)
    via: dict = {}

    def add(key, reason, source=None, sim=None):
        reasons[key].add(reason)
        if source is not None and key not in via:
            via[key] = {"event": source, **({} if sim is None else {"cosine": round(sim, 3)})}

    mine = [index[e] for e in cohort]
    for i in mine:
        add(k_events[i].key, "cohort")
    clusters = situation_clusters(k_events, X[:nk])
    home = {}
    for i in mine:
        home.setdefault(clusters[i], k_events[i].key)
    for i in range(nk):
        if clusters[i] in home and k_events[i].key != home[clusters[i]]:
            add(k_events[i].key, "situation_cluster", home[clusters[i]])
    for i, j, s in pairs_above(X, mine, range(nk)):
        if k3_match(everything[i], everything[j], undated_ok=True):
            add(everything[j].key, "k3_neighbour", everything[i].key, s)
    excluded_k = sorted(reasons)
    twins = set()
    for i, j, s in pairs_above(X, [index[e] for e in excluded_k], range(nk, len(everything))):
        if k3_match(everything[i], everything[j], undated_ok=True):
            twins.add(j - nk)
            add("pm:" + slugs[j - nk], "polymarket_twin", everything[i].key, s)
    stale = [s for s, e in HAND_PM_TWINS.items() if s not in pm or e not in cohort]
    if stale:
        sys.exit(f"STOP: hand-listed twins that match no pm.db event or cohort event: {stale}")
    for slug, e in HAND_PM_TWINS.items():
        twins.add(slugs.index(slug))
        add("pm:" + slug, "hand_review", e)
    single = [pm_event(s, pm[s], with_close=False) for s in slugs]
    pm_clusters = situation_clusters(single, X[nk:])
    roots = {}
    for j in sorted(twins):
        roots.setdefault(pm_clusters[j], slugs[j])
    for j in range(len(slugs)):
        if pm_clusters[j] in roots and slugs[j] != roots[pm_clusters[j]]:
            add("pm:" + slugs[j], "polymarket_cluster", roots[pm_clusters[j]])

    ids_of = {e.ticker: e.market_ids for e in kalshi}

    def entry(key, ids):
        return {"reasons": sorted(reasons[key]), **({"via": via[key]} if key in via else {}),
                "market_ids": sorted(ids)}

    k_out = {k: entry(k, ids_of[k]) for k in sorted(reasons) if not k.startswith("pm:")}
    p_out = {k[3:]: entry(k, pm[k[3:]]["ids"]) for k in sorted(reasons) if k.startswith("pm:")}
    return {"kalshi_events": k_out, "polymarket_events": p_out}


# ------------------------------------------------------------------ output
def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def one_per_line(head: dict, **sections) -> str:
    """JSON with one entry of each large section per line, so that diffs and hashes are readable."""
    parts = [f" {dump(k)}: {dump(v)}" for k, v in head.items()]
    for name, body in sections.items():
        if isinstance(body, dict):
            rows = ",\n".join(f"  {dump(k)}: {dump(body[k])}" for k in sorted(body))
            parts.append(f" {dump(name)}: {{\n{rows}\n }}")
        else:
            parts.append(f" {dump(name)}: [\n" + ",\n".join(f"  {dump(r)}" for r in body) + "\n ]")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def write(path: Path, text: str) -> str:
    json.loads(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return sha256(path)


def table(counter: Counter) -> dict:
    return {str(k): counter[k] for k in sorted(counter, key=str)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kalshi-db", default=KALSHI_DB)
    ap.add_argument("--pm-db", default=PM_DB)
    ap.add_argument("--out", default=str(ROOT / "eval" / "signal_confirm"))
    ap.add_argument("--events-cache", help="pickle of load_kalshi_events (scratch only; skips a 7-minute read)")
    ap.add_argument("--stats", help="also write run statistics that are not part of the frozen files")
    args = ap.parse_args()
    out = Path(args.out)
    dbs = {"pm.db": args.pm_db, "kalshi.db": args.kalshi_db}
    check_dbs(dbs, "before")

    if args.events_cache and os.path.exists(args.events_cache):
        with open(args.events_cache, "rb") as f:
            kalshi, universe = pickle.load(f)
        log("events from cache")
    else:
        kalshi, universe = load_kalshi_events(args.kalshi_db)
        if args.events_cache:
            with open(args.events_cache, "wb") as f:
                pickle.dump((kalshi, universe), f)
    log("universe", len(kalshi), universe)
    pm = pm_events(args.pm_db)
    log("pm.db events", len(pm))
    cohort_pm = signal_cohort()
    missing = [s for s in cohort_pm if s not in pm]
    if missing:
        sys.exit(f"STOP: signal cohort events not found in pm.db: {missing}")

    by_ticker = {e.ticker: e for e in kalshi}
    k_events = [kalshi_event(e) for e in kalshi]
    slugs = sorted(pm)
    p_events = [pm_event(s, pm[s], with_close=False) for s in slugs]
    everything = k_events + p_events
    X = tfidf([e.text for e in everything])
    log("tf-idf", X.shape)

    funnel = [funnel_row("F0 D-48 core non-sports events opened before the seal", kalshi,
                         [m for e in kalshi for m in e.market_ids])]
    fresh = [e for e in kalshi if e.open_time >= to_ts(FRESH_FROM)]
    funnel.append(funnel_row("F1 first market opened >= 2026-07-01", fresh, [m for e in fresh for m in e.market_ids]))
    capped = [e for e in fresh if not e.recurring or e.cap_pick]
    funnel.append(funnel_row("F2 recurring cap (cap_pick)", capped, [m for e in capped for m in e.market_ids]))

    world = load_kalshi_world(args.kalshi_db, window=(FIRST, LAST))
    log("window world", world.load_report)
    priced = {e.ticker: world.index.by_series.get(e.ticker, []) for e in capped}
    priced = {k: sorted(v) for k, v in priced.items() if v}
    markets = [m for e in sorted(priced) for m in priced[e]]
    funnel.append(funnel_row("F3 a market with candles in the window world", priced, markets))

    stages = eligible_pairs(world, markets)
    names = {"deadline": "F4 stated deadline", "asof": "F5 as-of eligibility (history, deadline margin, not closed, "
             "fresh price in band)", "volume": "F6 >= 5,000 contracts by the as-of",
             "truth": "F7 truth price exists at t+7"}
    pools = {}
    for stage, name in names.items():
        got = stages[stage]
        events = defaultdict(dict)
        for mid, days in got.items():
            events[world.markets[mid].series][mid] = days
        pools[stage] = events
        funnel.append(funnel_row(name, events, got, None if stage == "deadline" else sum(map(len, got.values()))))
        log(name, funnel[-1])
    eligible = pools["truth"]

    index = {e.ticker: i for i, e in enumerate(kalshi)}
    cohort_cols = [len(kalshi) + slugs.index(s) for s in cohort_pm]
    twins: dict = {}
    for i, j, s in pairs_above(X, [index[e] for e in sorted(eligible)], cohort_cols):
        if k3_match(everything[i], everything[j]) and s > twins.get(everything[i].key, (None, 0.0))[1]:
            twins[everything[i].key] = (everything[j].key, s)
    hand = [e for e in HAND_EXCLUDED if e in eligible and e not in twins]
    pool = sorted(set(eligible) - set(twins) - set(hand))
    n_days = sum(len(d) for e in pool for d in eligible[e].values())
    funnel.append({**funnel_row("F8 no K3 twin in the signal cohort, no hand exclusion", pool,
                                [m for e in pool for m in eligible[e]], n_days),
                   "removed_by_rule": len(twins), "removed_by_hand": len(hand),
                   "signal_cohort_events_hit": len({v[0] for v in twins.values()})})
    log("twins", funnel[-1])

    clusters = situation_clusters(k_events, X[:len(kalshi)])
    cluster_of = {e: kalshi[clusters[index[e]]].ticker for e in pool}
    drawn = {e: draw_tasks(e, eligible[e]) for e in pool}
    chosen, cap, trimmed = select(sorted(pool, key=order_key), drawn, cluster_of)
    cohort = sorted(chosen)
    n_tasks = sum(map(len, chosen.values()))
    funnel.append({**funnel_row("F9 seeded selection under the 2% cluster cap", cohort,
                                {m for e in cohort for m, _ in chosen[e]}),
                   "tasks": n_tasks, "cluster_cap_tasks": cap, **trimmed})
    log("selected", funnel[-1])
    selected = cohort  # the F9 selection: all of it stays on the training exclusion list
    absent = sorted(set(DROPPED_D59) - set(selected))
    if absent:
        sys.exit(f"STOP: events to drop under D-59 that the selection does not hold: {absent}")
    chosen = {e: v for e, v in chosen.items() if e not in DROPPED_D59}
    cohort = sorted(chosen)
    n_tasks = sum(map(len, chosen.values()))
    funnel.append({**funnel_row("F10 D-59: no hand-judged counterpart in the signal cohort", cohort,
                                {m for e in cohort for m, _ in chosen[e]}),
                   "tasks": n_tasks, "removed_events": len(DROPPED_D59),
                   "removed_tasks": funnel[-1]["tasks"] - n_tasks})
    log("D-59", funnel[-1])
    before_d64 = n_tasks
    chosen, dropped_d64 = drop_for_cluster_cap(chosen, cluster_of)
    cohort = sorted(chosen)
    n_tasks = sum(map(len, chosen.values()))
    funnel.append({**funnel_row("F11 D-64a: one task dropped from each cluster above 2%", cohort,
                                {m for e in cohort for m, _ in chosen[e]}),
                   "tasks": n_tasks, "removed_tasks": before_d64 - n_tasks,
                   "dropped": [{"cluster": c, "event": e, "market": m, "as_of": from_ts(t)[:10]}
                               for c, e, m, t in dropped_d64]})
    log("D-64a", funnel[-1])
    if len(cohort) < MIN_EVENTS:
        print(json.dumps(funnel, indent=1))
        sys.exit(f"STOP: {len(cohort)} events, under {MIN_EVENTS}: no freeze")

    builder = TaskBuilder(world, seed=SEED)
    structure = {e: ks.classify_event([world.markets[m] for m in ks.listed_members(world, e, to_ts(LAST))]).kind
                 for e in cohort}
    tasks, contexts = [], {}
    for e in cohort:
        for mid, t in chosen[e]:
            task, context = make_task(world, builder, mid, t, structure[e])
            tasks.append(task)
            contexts[task.task_id] = context
    tasks.sort(key=lambda t: t.task_id)
    log("tasks", len(tasks))

    # pairs for PR 5: every candidate the structure rules leave, labelled once, at its earliest as-of
    pairs: dict = {}
    for t in tasks:
        for c in contexts[t.task_id]["candidates"]:
            key = (t.target_id, c["id"])
            pairs[key] = min(pairs.get(key, t.as_of), t.as_of)
    rows = sum(len(c["candidates"]) for c in contexts.values())
    removed = [k for c in contexts.values() for k in c["removed_keys"]]
    labelling = {
        "unique_target_candidate_pairs": len(pairs), "task_candidate_rows": rows,
        "targets": len({t.target_id for t in tasks}), "unique_candidates": len({c for _, c in pairs}),
        "structural_keys_removed_rows": len(removed),
        "structural_keys_removed_by_label": table(Counter(k["label"] for k in removed)),
        "structural_keys_removed_by_reason": table(Counter(k["why"] for k in removed)),
        "tasks_with_a_structural_key": sum(bool(c["removed_keys"]) for c in contexts.values()),
        "candidates_seen_rows": rows + len(removed),
        "tasks_without_candidates": sum(not c["candidates"] for c in contexts.values()),
        "candidates_per_task_min_median_max": [
            int(f([len(c["candidates"]) for c in contexts.values()])) for f in (min, np.median, max)],
    }

    # a later task's context can show an earlier task's target at or after that task's truth date (for PR 6 batching)
    shows = defaultdict(list)
    for t in tasks:
        for c in contexts[t.task_id]["candidates"]:
            shows[c["id"]].append(t.as_of)
    visible = sum(any(x >= t.eval_time for x in shows.get(t.target_id, ())) for t in tasks)

    per_target = Counter(t.target_id for t in tasks)
    sealed_targets = count_sealed(args.kalshi_db, per_target)
    sealed_tasks = sum(n * count_sealed(args.kalshi_db, [m for m in per_target if per_target[m] == n])
                       for n in sorted(set(per_target.values())))
    series = Counter(by_ticker[t.meta["event"]].series_ticker for t in tasks)
    cluster_tasks = Counter(cluster_of[t.meta["event"]] for t in tasks)
    month_events = defaultdict(set)
    for t in tasks:
        month_events[from_ts(t.as_of)[:7]].add(t.meta["event"])
    sports = sum(is_sports(world.markets[t.target_id]) for t in tasks)
    summary = {
        "events": len(cohort), "tasks": len(tasks), "targets": len(per_target),
        "tasks_per_event": table(Counter(len(chosen[e]) for e in cohort)),
        "mean_tasks_per_event": round(len(tasks) / len(cohort), 3),
        "tasks_by_stratum": table(Counter(t.stratum for t in tasks)),
        "events_by_structure_class": table(Counter(structure.values())),
        "tasks_by_structure_class": table(Counter(t.meta["structure_class"] for t in tasks)),
        "events_by_category": table(Counter(by_ticker[e].category for e in cohort)),
        "tasks_by_category": table(Counter(t.meta["category"] for t in tasks)),
        "tasks_by_as_of_month": table(Counter(from_ts(t.as_of)[:7] for t in tasks)),
        "events_by_as_of_month": {k: len(v) for k, v in sorted(month_events.items())},
        "as_of_range": [from_ts(min(t.as_of for t in tasks))[:10], from_ts(max(t.as_of for t in tasks))[:10]],
        "recurring_events": sum(by_ticker[e].recurring for e in cohort),
        "series": len(series),
        "largest_series": [[s, n, round(n / len(tasks), 4)] for s, n in
                           sorted(series.items(), key=lambda x: (-x[1], x[0]))[:5]],
        "situation_clusters": len(cluster_tasks),
        "largest_clusters": [[c, n, round(n / len(tasks), 4)] for c, n in
                             sorted(cluster_tasks.items(), key=lambda x: (-x[1], x[0]))[:5]],
        "sealed_targets": sealed_targets, "sealed_target_share": round(sealed_targets / len(per_target), 4),
        "sealed_tasks": sealed_tasks, "sealed_task_share": round(sealed_tasks / len(tasks), 4),
        "sports_tasks": sports, "sports_share": round(sports / len(tasks), 4),
        "tasks_whose_target_shows_in_another_task_at_or_after_its_truth_date": visible,
    }

    events_out = [{"event": e, "series_ticker": by_ticker[e].series_ticker, "title": by_ticker[e].title,
                   "category": by_ticker[e].category, "recurring": by_ticker[e].recurring,
                   "structure_class": structure[e], "latest_stated_deadline": by_ticker[e].deadline,
                   "situation_cluster": cluster_of[e], "tasks": sorted(
                       t.task_id for t in tasks if t.meta["event"] == e)} for e in cohort]
    head = {"decisions": ["D-48", "D-52", "D-54", "D-56", "D-59", "D-64"], "rules": "docs/build/KALSHI_COHORT.md", "seed": SEED,
            "window": [FIRST, LAST],
            "inputs_sha256": {**DB_SHA256, "signal_cohort_per_task_csv": sha256(SIGNAL_COHORT)},
            "parameters": {"fresh_from": FRESH_FROM, "min_cum_volume": MIN_CUM_VOLUME, "horizon_days": HORIZON,
                           "margin_days": MARGIN, "min_history_days": MIN_HISTORY, "price_band": list(BAND),
                           "target_events": TARGET_EVENTS, "tasks_per_event": TASKS_PER_EVENT,
                           "as_of_spacing_days": SPACING_DAYS, "cluster_share": CLUSTER_SHARE,
                           "hide_event_frac": HIDE_FRAC, "context_k": K, "twin_cosine": TWIN_SIM,
                           "twin_days": TWIN_DAYS, "hand_excluded": list(HAND_EXCLUDED),
                           "dropped_after_selection_d59": list(DROPPED_D59), "seed_d64": SEED_D64,
                           "dropped_tasks_d64a": [{"cluster": c, "event": e, "market": m, "as_of": from_ts(t)[:10]}
                                                  for c, e, m, t in dropped_d64]},
            "universe_report": universe, "funnel": funnel, "summary": summary, "labelling": labelling}

    shas = {}
    task_rows = [{**json.loads(t.to_json()), } for t in tasks]
    shas["tasks.json"] = write(out / "tasks.json", one_per_line(
        {"note": "Masked tasks without truth. contexts: candidates still needing both LLM labels (D-50), and the "
                 "structural answer keys removed."}, tasks=task_rows, contexts=contexts))
    shas["pairs_to_label.json"] = write(out / "pairs_to_label.json", one_per_line(
        {"columns": ["target_id", "candidate_id", "earliest_as_of"]},
        pairs=[[a, b, from_ts(d)[:10]] for (a, b), d in sorted(pairs.items())]))
    head["tasks_sha256"] = shas["tasks.json"]
    head["pairs_to_label_sha256"] = shas["pairs_to_label.json"]
    shas["cohort.json"] = write(out / "cohort.json", one_per_line(head, events=events_out))
    log("cohort written")

    shas["twins_with_signal_cohort.json"] = write(out / "twins_with_signal_cohort.json", one_per_line(
        {"rule": "K3, stated deadlines (F8); eligible events removed from the pool"},
        removed={e: {"title": by_ticker[e].title, "pm_event": s, "pm_title": pm[s]["title"] or pm[s]["titles"][0],
                     "cosine": round(c, 3)} for e, (s, c) in twins.items()} or {"none": {}}))

    x = exclusion_list(selected, kalshi, k_events, pm, X)
    counts = {"kalshi_events": len(x["kalshi_events"]), "polymarket_events": len(x["polymarket_events"]),
              "kalshi_market_ids": sum(len(v["market_ids"]) for v in x["kalshi_events"].values()),
              "polymarket_market_ids": sum(len(v["market_ids"]) for v in x["polymarket_events"].values()),
              "kalshi_by_reason": table(Counter(r for v in x["kalshi_events"].values() for r in v["reasons"])),
              "polymarket_by_reason": table(Counter(r for v in x["polymarket_events"].values()
                                                    for r in v["reasons"])),
              "signal_cohort_events_listed": sum(s in x["polymarket_events"] for s in cohort_pm)}
    shas["excluded_from_training.json"] = write(out / "excluded_from_training.json", one_per_line(
        {"decisions": ["D-54", "D-56", "D-59", "D-64"], "rules": "docs/build/KALSHI_COHORT.md sections 2.5, 2.7 and 4",
         "cohort_sha256": shas["cohort.json"], "dropped_from_cohort_still_excluded_d59": list(DROPPED_D59),
         "counts": counts},
        kalshi_events=x["kalshi_events"], polymarket_events=x["polymarket_events"]))
    log("exclusion list", counts)

    check_dbs(dbs, "after")
    result = {"funnel": funnel, "summary": summary, "labelling": labelling, "exclusions": counts, "sha256": shas}
    if args.stats:
        Path(args.stats).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
