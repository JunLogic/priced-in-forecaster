"""Which questions may be asked, and the frozen draw: all that fit, 70 to 100 (plan, "Questions", and version 2).

Left out by code, from the names of events only: everything the live experiment has committed (its own exclusion code; sealed parts are never opened),
the track record, every earlier question bank found on this PC, the big comparison and its repeat, the forecast log, the demos and the D-54 list.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

from . import LEAST, N, TOPICS, WINDOW, digest

ROOT = Path("E:/priced-in-pc")
BANKS = ("priced-in-*/runs/harness/bench/*/tasks.json", "priced-in-*/eval/method_v1/*/tasks.json", "skill_data/track_record/batch-*/questions.json",
         "DEMO/**/record.json", "skill_data/forecast_log.jsonl")
MUST_FIND = ("compare-20261224", "a5-20261223b", "l-20261224", "skill-bench-1", "skill-bench-2", "batch-20261221", "forecast_log")
# Demos and logged questions that carry no market name, read by eye on 25 December against every open Kalshi title: the series that ask about the same event.
# A new one that is not here stops the draw. It can then be added in ``MORE`` ({question: [series]}), which can only leave more out.
NAMELESS = {
    "Will the Reserve Bank of Australia announce an increase in the cash rate target at the conclusion of its February 2027 monetary policy meeting?": ("KXCBDECISIONAUSTRALIA", "KXAUDUSDEVENT"),
    "Will Anthony Albanese be Prime Minister of Australia immediately after the first government is sworn in following the next Australian federal election?":
        ("KXAUSTPM", "KXAUSTRALIAHOUSE", "KXNEXTOUTWM"),
    "Will Xi Jinping hold a formal bilateral meeting with the prime minister of Japan by 31 December 2027?": (),
    "Will China's military announce a new named exercise around Taiwan by 30 June 2027?": (),
    "Will the United States allow Nvidia to sell a Blackwell or newer AI chip to China by 31 December 2027?": ("KXCHIPCEILING",),
    "Will Li Qiang be a member of the new Politburo Standing Committee chosen after China's 21st Communist Party Congress, by 31 December 2027?": (),
    "Will the Communist Party of China's Central Military Commission have at least seven members on 31 December 2027?": (),
    "Will an AUKUS government announce by 31 December 2027 that the joint undersea drone project has made its first delivery?": (),
    "Will China announce by 31 May 2027 that Australia's beef quota for 2027 is used up?": (),
    "Will China's official economic growth target for 2027 be entirely below 5 percent?": (),
    "Will China's suspended October 2025 rare earth export controls take effect by 31 December 2027?": (),
    "Will the treaty between Australia and Solomon Islands signed on 25 November 2026 be in force by 30 June 2027?": (),
    "Will ASEAN and China conclude the South China Sea code of conduct by 31 December 2027?": (),
    "Will the Australian Government announce new sanctions against Russia (new designations of Russian individuals or entities, or new sanctions measures targeting Russia) between 2026-12-17 and 2027-02-15?": (),
    "Will the Australian Government formally move to end Landbridge's lease of Darwin Port by 31 December 2027?": (),
    "Will the first American submarine have started its AUKUS rotation at HMAS Stirling in Western Australia by 31 December 2027?": (),
    "Will China announce a new trade measure aimed at Australian goods by 31 December 2027?": (),
}
MORE = "LOCAL30B_NAMELESS.json"
LIVE_FOLDER = "priced-in-launch74"                               # its questions come from its commits (``live_events``); no file in there is read


class TooFew(SystemExit):
    """Fewer than 70 questions: the plan says stop and tell Arjun."""


def _names(x: dict) -> Optional[tuple]:
    """(event, series, ticker) of one question in any of our files."""
    t = x.get("ticker") or x.get("market_ticker")
    e = x.get("event_ticker") or (t.rsplit("-", 1)[0] if t else None)
    return (e, x.get("series_ticker") or e.split("-")[0], t) if e else None


def used_before(root: Path = ROOT, must: Sequence[str] = MUST_FIND) -> dict:
    """Events, series and tickers of every bank, demo and logged forecast under ``root``. Refuses if one that must exist is not found."""
    ev, se, tk, src, unnamed = set(), set(), set(), [], set()
    if (Path(root) / MORE).is_file():                            # the manifest names it, with its hash
        src.append(f"{MORE} sha256 {hashlib.sha256((Path(root) / MORE).read_bytes()).hexdigest()}")
    more = json.loads((Path(root) / MORE).read_text(encoding="utf-8")) if (Path(root) / MORE).is_file() else {}
    for pattern in BANKS:
        for f in sorted(Path(root).glob(pattern)):
            if LIVE_FOLDER in f.parts:
                continue
            if "left-out" in f.parent.name:                     # a list of series kept out by hand elsewhere, never asked
                continue
            text = f.read_text(encoding="utf-8")
            d = [json.loads(x) for x in text.splitlines() if x.strip()] if f.suffix == ".jsonl" else json.loads(text)
            items = d if isinstance(d, list) else d.get("tasks") or d.get("questions") or [d.get("question") or {}]
            for x in items:
                if n := _names(x):
                    ev.add(n[0]), se.add(n[1]), tk.add(n[2])
                    continue
                text = str(x.get("text") or x.get("question") or x.get("title") or "")
                if text not in NAMELESS and text not in more:
                    unnamed.add(f"{f.name} in {f.parent.name}: {text[:160] or 'no text'}")
                se |= {*NAMELESS.get(text, ()), *more.get(text, ())}
            src.append(str(f.relative_to(root)).replace("\\", "/"))
    gone = [m for m in must if not any(m in s for s in src)]
    if gone:
        raise SystemExit(f"earlier banks not found: {gone}. Refusing to draw without them")
    if unnamed:
        raise SystemExit(f"these earlier questions name no market, so nobody knows what to leave out for them: {sorted(unnamed)}. Read the open markets and add them to {MORE}")
    return {"events": ev, "series": se, "tickers": tk, "sources": src}


def exclusions(root: Path = ROOT) -> tuple[dict, dict, set]:
    """(sets, the live experiment's registry of sealed units, the events the live experiment has committed)."""
    from ..method.harness import track
    x = track.exclusions()
    reg = x.pop("_registry")
    mine = used_before(root)
    return {**{k: sorted(set(x[k]) | mine[k]) for k in ("events", "series", "tickers")}, "sources": [*x["sources"], *mine["sources"]]}, reg, live_events()


def live_events() -> set:
    from ..method.harness import track
    out, pulls = set(), track._git_ls(track.LIVE_PULL_DIR)
    if not pulls:
        raise SystemExit("the live experiment's pulls were not found: start this in the repository's main folder")
    for f in [*track.PILOT_FILES, *pulls]:
        out |= {c["event_ticker"] for c in track._git_show(f)["candidates"]}
    return out | set(track._git_show(track.M5_FILE)["m5"]["events"])


def eligible(snap, excl: dict, reg: Optional[dict], window: tuple = WINDOW) -> tuple[list, Counter]:
    """Rows that may be asked, before the formula has a say, and how many markets and series each rule left. The rules of the earlier banks
    (``harness.track.eligible``) without "has a related market": thin evidence is what the plan's gate is for."""
    from ..method.bank.question import deadline_of
    from ..method.bank.sample import filter_rows, market_derived
    from ..method.bank.twins import TWIN_SIM
    from ..method.harness.market import _wording, keyword_matches
    from ..method.harness.track import _sealed_unit, topic_of
    rows, f = filter_rows(snap.rows)                             # sports, D-54, price from 3% to 97%, wording that links to a market site
    ev, se, tk = (set(excl[k]) for k in ("events", "series", "tickers"))
    view = snap.view()
    n = Counter({"open markets with a price": len(snap.rows), "no sports, not on the D-54 list, price from 3% to 97%": len(rows)})
    out = []
    for r in rows:
        r = {**r, "_topic": topic_of(r)}
        if r["_topic"] not in TOPICS:
            continue
        n["politics, geopolitics, economics"] += 1
        d = deadline_of(r)[0]
        if not d or not window[0] <= d <= window[1]:
            continue
        n["deadline in the window"] += 1
        if r["stratum"] == "untraded":                           # under 1,000 contracts: a market maker's quote, not a crowd's price
            continue
        n["really traded"] += 1
        if market_derived(r):                                    # other markets quote the same number
            continue
        n["not a price of a financial market"] += 1
        if r["ticker"] in tk or r["event_ticker"] in ev or r["series_ticker"] in se or _sealed_unit(r, reg) is not None:
            continue
        n["never used before"] += 1
        if any(s >= TWIN_SIM and x["event_ticker"] in ev for s, x in keyword_matches(view, _wording(r), k=5, skip_events={r["event_ticker"]})):
            continue
        n["not worded like one used before"] += 1
        out.append({**r, "_deadline": d})
    return out, n


def one_event(a: dict, b: dict, links: Callable[[dict], Iterable[str]]) -> bool:
    """Do two questions hang on one event? By the wording rule of the comparison (``bench._kin``) or a shared link of the twin index."""
    from ..method.bank.twins import linked
    from ..method.harness.bench import _kin
    return _kin(a, b) or linked(links(a), links(b), a["event_ticker"], b["event_ticker"])


def draw(rows: Sequence[dict], links: Callable, n: int = N, tag: str = "draw", least: int = LEAST) -> tuple[list, dict]:
    """(questions in the order drawn, facts). One seeded hash order for all topics, no balancing; at most ``n``. Raises ``TooFew`` under ``least``."""
    got, series, supply = [], set(), {g: len({r["series_ticker"] for r in rows if r["_topic"] == g}) for g in TOPICS}
    for r in sorted(rows, key=lambda r: digest(tag, r["ticker"])):   # to the end, so that the real supply is known
        if r["series_ticker"] in series or any(one_event(r, x, links) for x in got):
            continue
        series.add(r["series_ticker"])
        got.append(r)
    facts = {"series that could be asked": supply, "separate questions": len(got), "by topic": dict(Counter(r["_topic"] for r in got))}
    if len(got) < least:
        raise TooFew(f"only {len(got)} separate questions, {least} are needed. Stop and tell Arjun; do not fill up. {json.dumps(facts)}")
    return got[:n], {**facts, "drawn by topic": dict(Counter(r["_topic"] for r in got[:n]))}
