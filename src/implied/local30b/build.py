"""Snapshot -> the questions (all that fit, 70 to 100), their formula numbers, their packets and the hidden prices. No model.

Order: names that are out, the rows that may be asked, results since the history ends, the formula's world, the draw, evidence, arm C, checks, files.
``trial=True`` is the supply check: another shuffle, counts only, nothing that names a question is written.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from ..outcomes import rules as R
from . import GATE, LEAST, N, SEED, VERSION, WINDOW, digest, draw as W, live as L, news as H, packets as P

HISTORY, PM = "E:/priced-in-pc/kalshi.db", "E:/priced-in-pc/pm.db"
HISTORY_ENDS = R.ts("2026-12-01")
SPARE = 3                                                        # thrown-away questions for the technical check


def _write(path: Path, x) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(x, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def fetcher():
    from ..method.bank.kalshi_live import KALSHI_PUBLIC_URL, MIN_INTERVAL_S, Fetcher
    from ..method.harness.skill_data import USER_AGENT
    return Fetcher(KALSHI_PUBLIC_URL, min_interval=MIN_INTERVAL_S, user_agent=USER_AGENT)


def wording(r: dict) -> str:
    """The question in full: a bare title such as "Above $152,000" says nothing without its event's title. The formula goes on reading what it was fitted on."""
    from ..method.bank.question import build_question
    return R.clean(build_question(r)["text"])


def rules_of(r: dict) -> str:
    """Both parts of Kalshi's rules. The second often decides which way a report points."""
    return R.clean(" ".join(str(r.get(k) or "") for k in ("rules_primary", "rules_secondary")))


def build(snapshot: Path, out: Path, *, trial: bool = False, n: int = N, least: int = LEAST, history=HISTORY, pm=PM, fetch=None, excluded=None, news_parts=None, banned=None, dates=None, words=None,
          window: tuple = WINDOW, say: Callable = print) -> dict:
    """Returns the manifest (or the counts of a trial). ``excluded``: (sets, registry, live events), for tests."""
    from ..method.bank.question import iso_utc
    from ..method.harness import snapshot as S
    from ..method.harness.market import _twin_index, denied_for
    from ..outcomes.links import clusters
    t0, out = time.time(), Path(out)
    log = lambda s: say(f"[{time.time() - t0:4.0f} s] {s}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a draw is made once")
    out.mkdir(parents=True, exist_ok=True)
    snap = S.load(snapshot)
    excl, reg, live = excluded or W.exclusions()
    rows, steps = W.eligible(snap, excl, reg, window)
    log(f"{len(rows)} markets in {len({r['series_ticker'] for r in rows})} series may be asked")
    settled = L.fetch_settled({r["series_ticker"] for r in rows}, HISTORY_ENDS, fetch or fetcher(), log)
    (out / "HIDDEN").mkdir()
    today = L.write_today(out / "HIDDEN" / "today.db", snap, Path(snapshot) / "raw", settled, history)
    log(f"today.db: {today}")
    t = snap.as_of
    with L.known_until(t + 1):                                   # the prices carry the snapshot's own second; every rule below still compares with t
        w, links = L.load_world(history, out / "HIDDEN" / "today.db", pm, banned or L.banned_with(live), dates, log)
        fine, no = [], Counter()
        for r in rows:
            p = L.pick(w, r["market_id"], t)
            if p is None or not window[0] <= p.deadline.isoformat() <= window[1]:
                no["the formula reads no deadline in the window"] += 1
            elif w.events[p.event].dropped:
                no["wording the formula was never fitted on (" + w.events[p.event].dropped + ")"] += 1
            else:
                fine.append({**r, "_pick": p})
        twins = _twin_index(snap)
        steps["the formula can be worked out"] = len(fine)
        got, facts = W.draw(fine, twins.cluster_links, n, "supply check", 0) if trial else W.draw(fine, twins.cluster_links, n, "draw", least)
        log(f"drawn: {facts}")
        used = {r["series_ticker"] for r in got}
        spare = [r for r in sorted(fine, key=lambda r: digest("spare", r["ticker"])) if r["ticker"] not in {x["ticker"] for x in got}]
        everyone = got + ([] if trial else spare[:40])           # the technical check needs three with evidence
        picks = {r["ticker"]: r["_pick"] for r in everyone}
        by_event = {p.event: p for p in (picks[r["ticker"]] for r in got)}
        cluster = clusters(w, {k: [p.market] for k, p in by_event.items()}, {k: p.deadline for k, p in by_event.items()}, {k: w.events[k].topic for k in by_event})
        related = L.OpenRelated(w, links.index, words or L.frozen_words())
        denied = {}
        for r in everyone:
            own = {f"kalshi:{x['ticker']}" for x in snap.events.get(r["event_ticker"], {}).get("markets") or []} | {f"kalshi:{x['ticker']}" for x in snap.by_event[r["event_ticker"]]}
            denied[r["ticker"]] = own | {f"kalshi:{x}" for x in denied_for(snap, r)["tickers"]}
        related.denied = {picks[k].market: v for k, v in denied.items()}
        builder = L.LiveBuilder(w, related, cluster)
        log("formula ready")
        full_text = {f"kalshi:{r['ticker']}": r for r in snap.rows}
        parts = news_parts if news_parts is not None else H.newest_parts(snap)
        news = H.News(parts, t)
        log("headlines ready")
        questions, items, thrown, price = [], {}, 0, {}
        for r in everyone:
            p = picks[r["ticker"]]
            row = builder.row_at(p, t)
            q = {"ticker": r["ticker"], "event": r["event_ticker"], "series": r["series_ticker"], "topic": r["_topic"], "cluster": cluster.get(p.event) or f"spare:{r['ticker']}",
                 "question": wording(r), "rules": rules_of(r), "opened": (iso_utc(r.get("open_time")) or "unknown")[:10], "deadline": p.deadline.isoformat(), "as_of": t, "stratum": r["stratum"],
                 "days_left": (p.deadline - p.as_of).days, "formula": row["formula"], "features": row["features"]}
            price[r["ticker"]] = float(r["price"])
            found, k = news.headlines(q["question"], lambda title: P.shows_a_price(title, q, price[q["ticker"]]))
            thrown += k
            items[r["ticker"]] = P.items_of([{**x, "question": wording(full_text[x["market_id"]]) if x["market_id"] in full_text else x["question"]} for x in row["facts"]["related"]], found)
            questions.append(q)
        main, extra = questions[:len(got)], [q for q in questions[len(got):] if items[q["ticker"]]][:SPARE]
        at = {q["ticker"]: picks[q["ticker"]] for q in main}
        bad = lambda q, x: (x["ref"] in denied[q["ticker"]] or related.barred(w, at[q["ticker"]], w.at[x["ref"]], cluster)) if x["kind"] == "market price" \
            else P.shows_a_price(x["text"], q, price[q["ticker"]])
        donor = P.swap(main, {q["ticker"]: items[q["ticker"]] for q in main}, bad)
    packets = [P.packet(q, "B", items[q["ticker"]]) for q in main]
    packets += [P.packet(q, "C", items[donor[q["ticker"]]] if donor[q["ticker"]] else [], donor[q["ticker"]] or "none") for q in main]
    wrong = {f"{p['arm']} {p['ticker']}": x for p in packets if (x := P.problems(p, denied[p["ticker"]], price[p["ticker"]]))}
    if wrong:
        raise SystemExit(f"{len(wrong)} packets fail their checks, nothing is written: " + ("(trial)" if trial else json.dumps(wrong)[:1500]))
    full = [q for q in main if items[q["ticker"]]]
    kinds = Counter(("market" if any(x["kind"] == "market price" for x in items[q["ticker"]]) else "") + ("+news" if any(x["kind"] == "headline" for x in items[q["ticker"]]) else "")
                    for q in main)
    counts = {"version": VERSION, "snapshot": snap.snapshot_id, "window": list(window), "markets left after each rule": dict(steps), "not for the formula": dict(no), **facts,
              "packets with evidence": len(full), "needed by the gate": round(GATE * len(main), 1), "what is in them": {k or "nothing": v for k, v in sorted(kinds.items())},
              "with evidence by topic": dict(Counter(q["topic"] for q in full)), "median items in a packet with evidence": statistics.median([len(items[q["ticker"]]) for q in full]) if full else 0,
              "headlines thrown out because of odds or prices": thrown, "arm C without a clean donor": sum(donor[q["ticker"]] is None for q in main),
              "more than 60 days left": sum(q["days_left"] > 60 for q in main), "formula has earlier results": sum(q["features"]["has_history"] for q in main),
              "separate groups": len({q["cluster"] for q in main}), "events linked to excluded ones": sum(bool(w.events[at[q["ticker"]].event].banned) for q in main),
              "seconds": round(time.time() - t0), "headline indexes": news.used, "today": today}
    if trial:
        _write(out / "counts.json", counts)
        return counts
    if len(full) < GATE * len(main):
        _write(out / "counts.json", counts)
        raise SystemExit(f"FEASIBILITY GATE: only {len(full)} of {len(main)} packets hold evidence, {GATE:.0%} are needed. Do not run: the problem is the evidence, not the model.")
    files = {"questions.json": _write(out / "questions.json", main), "packets.json": _write(out / "packets.json", packets),
             "technical.json": _write(out / "technical.json", [P.packet(q, "B", items[q["ticker"]]) for q in extra]),
             "HIDDEN/prices.json": _write(out / "HIDDEN" / "prices.json", {q["ticker"]: price[q["ticker"]] for q in main})}
    from .run import made_by
    manifest = {**counts, **made_by(), "seed": SEED, "as_of": t, "files_sha256": files, "exclusions_sha256": P.sha({k: excl[k] for k in ("events", "series", "tickers")}), "exclusion_sources": excl["sources"]}
    _write(out / "manifest.json", manifest)
    return manifest
