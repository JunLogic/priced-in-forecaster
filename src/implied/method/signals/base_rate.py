"""Base rates from resolved prediction markets (design signal 3): the p0 of a forecast record.

    python -m implied.method base-rate "<question>" --category politics --horizon-days 45
        [--open-price 0.2] [--series KXFED] [--exclude-event KXFED-26DEC] [--as-of 2026-09-01T00:00:00Z]

The service reads one committed table (``eval/method_v1/base_rates/table.json``), never a database, so it runs in CI
and in an agent's sandbox. The table holds one row per source EVENT (its id hashed) with the counts of its markets by
question type, horizon bucket, price bucket and the day they became usable. Every statistic is computed from those
rows at query time, which is what makes three things exact instead of approximate:

* **as-of cut**: a market counts at T only if it had settled AND its stated deadline had passed before T's UTC day;
* **event weighting**: one event = one vote, its vote being the YES share of its own markets in the class;
* **own-event exclusion**: ``--exclude-event`` removes that event's markets from every class before it is counted.

Definitions (reference time, horizon, buckets), filters and limits: ``docs/method/BASE_RATES.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

from implied.method.signals.pilot_refusal import load_refusal

__all__ = ["SCHEMA", "TABLE_FILE", "EPOCH", "HORIZON_LABELS", "PRICE_LABELS", "CATEGORIES", "QUESTION_TYPES",
           "MIN_MARKETS", "MIN_EVENTS", "BaseRateError", "wilson", "horizon_bucket", "price_bucket", "question_type",
           "canonical_category", "event_hash", "load_table", "Table", "query", "main"]

SCHEMA = "base-rates-v1"  # bump on any change to the table layout, the buckets, the types or the category map
ROOT = Path(__file__).resolve().parents[4]
TABLE_FILE = ROOT / "eval" / "method_v1" / "base_rates" / "table.json"
EPOCH = date(2025, 1, 1)  # day 0 of the table's day numbers

# Horizon = days from the reference time to the STATED deadline (both as UTC dates). Upper edges, inclusive.
HORIZON_EDGES = (7, 30, 90, 180, 365)
HORIZON_LABELS = ("0-7d", "8-30d", "31-90d", "91-180d", "181-365d", ">365d")
# Opening price, [lo, hi): upper edges, exclusive.
PRICE_EDGES = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
PRICE_LABELS = ("0.00-0.05", "0.05-0.10", "0.10-0.20", "0.20-0.30", "0.30-0.40", "0.40-0.50", "0.50-0.60",
                "0.60-0.70", "0.70-0.80", "0.80-0.90", "0.90-0.95", "0.95-1.00")

MIN_MARKETS = 20  # the skill's "aim for n >= 20"
MIN_EVENTS = 10   # twenty rungs of one ladder are one situation, not twenty cases
Z95 = 1.959963984540054

CATEGORIES = ("elections", "politics", "geopolitics", "economics", "financials", "commodities", "companies",
              "science and technology", "climate and weather", "culture", "crypto", "other")
_ALIASES = {
    "election": "elections", "political": "politics", "us politics": "politics", "world": "geopolitics",
    "international": "geopolitics", "foreign policy": "geopolitics", "economy": "economics", "economic": "economics",
    "macro": "economics", "financial": "financials", "finance": "financials", "markets": "financials",
    "commodity": "commodities", "oil": "commodities", "company": "companies", "business": "companies",
    "science": "science and technology", "tech": "science and technology", "technology": "science and technology",
    "ai": "science and technology", "climate": "climate and weather", "weather": "climate and weather",
    "entertainment": "culture", "bitcoin": "crypto", "ethereum": "crypto", "health": "other",
    "transportation": "other"}

# Question types by wording, first match wins. Matched on the question (builder: market title + event title).
_TYPES = (
    ("mention", r"\b(?:say|says|said|mentions?|mentioned|tweets?|truth social posts?)\b"),
    ("approval_rating", r"\b(?:approval ratings?|net approval|approve of|favou?rability|disapprov(?:al|e))\b"),
    ("nomination", r"\b(?:nominees?|nominations?|nominated?|primary|primaries|caucus(?:es)?|runoff)\b"),
    ("court", r"\b(?:supreme court|scotus|courts?|judge|ruling|rules? (?:in favor|against|that)|convicted|guilty|"
              r"indicted|charged|sentenced|pardon(?:s|ed)?|lawsuit|arrested)\b"),
    ("appointment", r"\b(?:appoint(?:ed|s)?|confirm(?:ed|s)?|confirmation|next (?:\w+ ){0,2}(?:chair|secretary|"
                    r"director|ceo|prime minister|pope|leader))\b"),
    ("rate_decision", r"\b(?:fomc|fed(?:eral reserve)?|ecb|rate (?:cuts?|hikes?|decision)|federal funds|bps|"
                      r"basis points|bank of (?:england|japan|canada|russia)|central bank)\b"),
    ("data_release", r"\b(?:cpi|pce|inflation|unemployment|jobless|payrolls?|nfp|adp|jobs (?:report|added|be added)|"
                     r"gdp|retail sales|pmi|housing starts|home sales|consumer sentiment|trade deficit|"
                     r"job openings|tsa)\b"),
    ("departure", r"\b(?:resigns?|resignation|leaves? office|fired|steps? down|removed|ousted|impeach(?:ed|ment)?|"
                  r"out as|leave)\b"),
    ("regulatory_approval", r"\b(?:fda|approv(?:al|es?|ed))\b"),
    ("legislation", r"\b(?:bills?|legislation|becomes? law|signed into law|veto(?:es|ed)?|executive orders?|"
                    r"amendment|shutdown|act|tariffs?)\b"),
    ("conflict", r"\b(?:ceasefire|cease-fire|invade|invasion|airstrikes?|strikes?|military|troops|war|peace deal|"
                 r"nuclear|captures?|hostages?|missiles?)\b"),
    ("ranking", r"\b(?:best ai|top (?:[\w-]+ ){0,4}(?:ai|models?|apps?|songs?|artists?)|"
                r"(?:market|token|spend) share|share of)\b"),
    ("election_result", r"\b(?:elections?|elected|electoral|governor(?:ship)?|senate|house seats?|mayor(?:al)?|"
                        r"referendum|vote share|turnout|parliament(?:ary)?|presidential|presidency)\b"),
    ("temperature_weather", r"\b(?:temperatures?|high(?:est)? temp|degrees|rain(?:fall)?|snow(?:fall)?|hurricanes?|"
                            r"tornado(?:es)?|storms?|drought)\b"),
    ("company_metric", r"\b(?:earnings|revenue|deliver(?:ies|y)|market cap|ipo|merger|largest company|inc\.?|corp\.?|"
                       r"corporation|report (?:above|below|at least|between))(?!\w)"),
    ("price_level", r"\b(?:prices?|close (?:above|below|at|between)|s&p|nasdaq|dow|treasury|yields?|oil|wti|brent|"
                    r"gold|silver|gas|bitcoin|btc|ethereum|eth|solana|usd|eur|fdv)\b"),
    ("launch", r"\b(?:releases?|released|launch(?:es|ed)?|announces?|announced)\b"),
)
QUESTION_TYPES = tuple(n for n, _ in _TYPES) + ("other",)
_TYPE_RE = [(n, re.compile(p, re.I)) for n, p in _TYPES]

SELECTION_WARNING = (
    "Selection bias: these are markets an exchange chose to list, had trades in and has settled; they are not a "
    "sample of things that could happen. Many are legs of one ladder or one candidate list, so markets are not "
    "independent: the market-level CI is too narrow, and the event-weighted CI is the honest one. The horizon was "
    "measured when the market opened, so a question that has already stayed open for long differs. Use this as a "
    "weak prior and prefer a case-specific reference class with n >= 20 when you can build one.")
PRICE_WARNING = (
    "--open-price conditions on a market price: the class then mostly returns that price. Never use it in "
    "hidden_price or stale_anchor mode, and do not count the same price again as evidence.")


class BaseRateError(ValueError):
    """A query the service refuses. ``code`` goes into the JSON error."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


# --------------------------------------------------------------------------- definitions shared with the builder
def wilson(k: float, n: float, z: float = Z95) -> Optional[list]:
    """Wilson score interval. With ``k`` = a sum of event shares and ``n`` events it is conservative: shares in
    [0, 1] with mean p have variance <= p(1 - p)."""
    if n <= 0:
        return None
    p, z2 = k / n, z * z
    mid, half = (p + z2 / (2 * n)) / (1 + z2 / n), z / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return [max(0.0, mid - half), min(1.0, mid + half)]


def horizon_bucket(days: float) -> int:
    return next((i for i, e in enumerate(HORIZON_EDGES) if days <= e), len(HORIZON_EDGES))


def price_bucket(price: float) -> int:
    return next((i for i, e in enumerate(PRICE_EDGES) if price < e - 1e-9), len(PRICE_EDGES))


def question_type(text: str) -> str:
    return next((n for n, r in _TYPE_RE if r.search(text or "")), "other")


def canonical_category(name: Optional[str]) -> Optional[str]:
    """One of :data:`CATEGORIES`, or None for a name the table does not know."""
    n = " ".join((name or "").lower().replace("&", "and").replace("_", " ").split())
    return n if n in CATEGORIES else _ALIASES.get(n)


def event_hash(venue: str, event: str) -> str:
    """First 12 hex digits of SHA-256("<venue>:<event>"): the table stores no event id in clear."""
    return hashlib.sha256(f"{venue}:{event}".encode("utf-8")).hexdigest()[:12]


def day_number(d: date) -> int:
    return (d - EPOCH).days


def day_iso(n: int) -> str:
    return (EPOCH + timedelta(days=n)).isoformat()


# --------------------------------------------------------------------------- the table
class Table:
    """Rows: ``[event hash, category, series or None, [[type, horizon, price, day, n, k], ...]]`` (indices into the
    table's own lists). ``price`` is -1 for markets without a quoted opening price (Polymarket). ``day`` is the later
    of the settlement day and the deadline day: the markets may be used from the next day on."""

    def __init__(self, data: dict):
        if data.get("schema") != SCHEMA:
            raise BaseRateError("bad_table", f"table schema {data.get('schema')!r}, this code reads {SCHEMA!r}")
        for key, want in (("horizons", HORIZON_LABELS), ("prices", PRICE_LABELS), ("categories", CATEGORIES),
                          ("types", QUESTION_TYPES)):
            if tuple(data[key]) != tuple(want):
                raise BaseRateError("bad_table", f"table {key} differ from the code's: rebuild the table")
        self.series = data["series"]
        self.events = data["events"]
        self.data_through = data["data_through"]
        self.by_hash = {e[0]: e for e in self.events}

    def find(self, name: str) -> Optional[list]:
        """The table row of an event named by its id, or by the ticker of one of its markets."""
        name = (name or "").strip()
        venues = ("kalshi", "polymarket")
        for v in venues:
            if name.lower().startswith(v + ":"):
                name, venues = name[len(v) + 1:], (v,)
        tries = [(v, name) for v in venues]
        if "kalshi" in venues:  # a Kalshi market ticker is "<event ticker>-<strike>"
            up = name.upper().split("-")
            tries += [("kalshi", "-".join(up[:i])) for i in range(len(up), 1, -1)]
        return next((self.by_hash[h] for h in (event_hash(v, n) for v, n in tries) if h in self.by_hash), None)

    def series_rows(self, series: str) -> list:
        s = (series or "").strip().upper()
        i = self.series.index(s) if s in self.series else None
        return [] if i is None else [e for e in self.events if e[2] == i]

    def count(self, before_day: int, skip: Iterable[str] = (), rows: Optional[list] = None, category=None, qtype=None,
              horizon=None, price=None) -> dict:
        """Counts of one class: markets that became usable before ``before_day`` (None = no condition)."""
        skip, n, k, votes, events, last, top = set(skip), 0, 0, 0.0, 0, None, 0
        c = None if category is None else CATEGORIES.index(category)
        t = None if qtype is None else QUESTION_TYPES.index(qtype)
        for h, cat, _, cells in (self.events if rows is None else rows):
            if h in skip or (c is not None and cat != c):
                continue
            en = ek = 0
            for ty, ho, pr, day, cn, ck in cells:
                if (day < before_day and (t is None or ty == t) and (horizon is None or ho == horizon)
                        and (price is None or pr == price)):
                    en, ek = en + cn, ek + ck
                    last = day if last is None else max(last, day)
            if en:
                n, k, votes, events, top = n + en, k + ek, votes + ek / en, events + 1, max(top, en)
        return {"n": n, "k": k, "n_events": events, "event_votes": votes, "last_day": last, "largest_event": top}


@lru_cache(maxsize=4)
def _load(path: str, stamp: tuple) -> Table:
    with open(path, encoding="utf-8") as f:
        return Table(json.load(f))


def load_table(path: Union[str, Path, None] = None) -> Table:
    p = Path(path) if path is not None else TABLE_FILE
    try:
        s = p.stat()
        return _load(str(p), (s.st_mtime_ns, s.st_size))
    except (OSError, json.JSONDecodeError, KeyError) as e:
        raise BaseRateError("no_table", f"cannot read the base-rate table {p}: {e!r}") from e


# --------------------------------------------------------------------------- the query
def _parse_as_of(as_of: Union[str, datetime, None]) -> datetime:
    if as_of is None:
        return datetime.now(timezone.utc)
    if isinstance(as_of, str):
        try:
            as_of = datetime.fromisoformat(as_of.strip().replace("Z", "+00:00"))
        except ValueError as e:
            raise BaseRateError("bad_as_of", f"--as-of {as_of!r} is not an ISO date or time") from e
    return as_of.replace(tzinfo=timezone.utc) if as_of.tzinfo is None else as_of.astimezone(timezone.utc)


def _stats(c: dict) -> dict:
    n, k, ne, v = c["n"], c["k"], c["n_events"], c["event_votes"]
    r = lambda x: None if x is None else round(x, 6)  # noqa: E731
    return {"n": n, "n_yes": k, "n_events": ne, "frequency": r(k / n) if n else None,
            "ci95": [r(x) for x in wilson(k, n)] if n else None,
            "frequency_event_weighted": r(v / ne) if ne else None,
            "ci95_event_weighted": [r(x) for x in wilson(v, ne)] if ne else None}


def query(question: str, category: Optional[str] = None, horizon_days: Optional[float] = None,
          open_price: Optional[float] = None, series: Optional[str] = None,
          exclude_events: Sequence[str] = (), as_of: Union[str, datetime, None] = None,
          table: Optional[Table] = None, min_markets: int = MIN_MARKETS, min_events: int = MIN_EVENTS,
          pilot_dir: Union[str, Path, None] = None) -> dict:
    """The answer as a dict; raises :class:`BaseRateError` for a query the service refuses."""
    if not (question or "").strip():
        raise BaseRateError("no_question", "the question text is empty")
    if horizon_days is None or not math.isfinite(horizon_days) or horizon_days < 0:
        raise BaseRateError("bad_horizon", "--horizon-days must be a number of days >= 0 from as_of to the deadline")
    if open_price is not None and not 0 < open_price < 1:
        raise BaseRateError("bad_price", "--open-price must be strictly between 0 and 1")
    cat = canonical_category(category)
    if category is not None and cat is None:
        raise BaseRateError("unknown_category", f"unknown category {category!r} (sports are not covered)",
                            categories=list(CATEGORIES))
    table = table or load_table()
    when = _parse_as_of(as_of)
    before = day_number(when.date())  # usable strictly before the as_of day
    hb, pb, qt = horizon_bucket(horizon_days), None if open_price is None else price_bucket(open_price), \
        question_type(question)
    warnings = [SELECTION_WARNING] + ([PRICE_WARNING] if pb is not None else [])

    # ---- pilot targets and their twins (D-85.3): refuse a query that names one, subtract every one in the table
    pilot = load_refusal(pilot_dir)
    hit = pilot.hits(series)
    if hit:
        raise BaseRateError("pilot_target", f"--series {series!r} names a pilot target, twin or cluster member "
                            f"({hit}); the base rates never cover them (D-85.3). Ask for the series ticker or a "
                            "category instead.")
    # ---- own event: subtract it exactly, or refuse
    skip, excluded = set(pilot.table_events(table)), []
    for e in exclude_events:
        row = table.find(e)
        excluded.append({"given": e, "in_table": row is not None,
                         "markets_removed": sum(x[4] for x in row[3] if x[3] < before) if row else 0})
        if row:
            skip.add(row[0])
    series_rows = []
    if series:
        s = series.strip().upper().removeprefix("KALSHI:")
        series_rows = table.series_rows(s)
        if not series_rows and "-" in s:
            own = table.find("kalshi:" + s)
            if own is not None and own[0] not in skip:
                raise BaseRateError("own_event", f"--series {series!r} names one event (or market) that is in the "
                                    "table. If it is the target's own event, pass it as --exclude-event and give "
                                    "the series ticker (the part before the first '-').")
        if len(series_rows) == 1 and series_rows[0][0] not in skip:
            # A one-event series: the series names the event, very likely the target's own.
            row = series_rows[0]
            skip.add(row[0])
            excluded.append({"given": f"--series {s} (its only event in the table)", "in_table": True,
                             "markets_removed": sum(x[4] for x in row[3] if x[3] < before)})
    if not exclude_events:
        warnings.append("Own event not checked: pass --exclude-event <event ticker or slug> so that settled siblings "
                        "of the target (earlier rungs, other candidates) are removed from the class.")

    # ---- classes from narrow to wide; the first one with enough markets AND events is used. With a price, the
    # price is the last condition to go: a market that opened at 0.97 has nothing in common with its category's mean.
    h, p = HORIZON_LABELS[hb], None if pb is None else PRICE_LABELS[pb]
    classes = []
    if series:
        s = series.strip().upper().removeprefix("KALSHI:")
        in_series = [(f"series {s}, {h} to the deadline", dict(rows=series_rows, horizon=hb)),
                     (f"series {s}", dict(rows=series_rows))]
        classes += in_series if pb is None else [(f"series {s}, opening price {p}", dict(rows=series_rows, price=pb))]
    if cat and pb is not None:
        classes += [(f"category {cat}, {h} to the deadline, opening price {p}",
                     dict(category=cat, horizon=hb, price=pb)),
                    (f"category {cat}, opening price {p}", dict(category=cat, price=pb))]
    if pb is not None:
        classes.append((f"all categories, opening price {p}", dict(price=pb)))
    if cat and qt != "other":
        classes.append((f"category {cat}, question type {qt}, {h} to the deadline",
                        dict(category=cat, qtype=qt, horizon=hb)))
    if cat:
        classes += [(f"category {cat}, {h} to the deadline", dict(category=cat, horizon=hb)),
                    (f"category {cat}", dict(category=cat))]
    classes.append(("all categories", {}))
    chain, used = [], None
    for name, cond in classes:
        c = table.count(before, skip, **cond)
        enough = c["n"] >= min_markets and c["n_events"] >= min_events
        why = "used" if enough and used is None else ("not needed" if enough else
                                                      f"too small (needs n >= {min_markets} and n_events >= {min_events})")
        chain.append({"class": name, "status": why, **_stats(c)})
        if enough and used is None:
            used = (name, c)
    if used is None:
        raise BaseRateError("too_few_cases", f"no class has n >= {min_markets} markets and {min_events} events usable "
                            f"before {when.date()}" + (" once the target's own event is removed" if skip else ""),
                            fallback_chain=chain, excluded_events=excluded)
    name, c = used
    st = _stats(c)
    p0, p0e = round((c["k"] + 1) / (c["n"] + 2), 6), round((c["event_votes"] + 1) / (c["n_events"] + 2), 6)
    if c["largest_event"] > 0.2 * c["n"]:
        warnings.append(f"One event supplies {c['largest_event']} of the {c['n']} markets in this class: use the "
                        "event-weighted p0.")
    if abs(p0 - p0e) > 0.05:
        warnings.append(f"Market-level p0 {p0:.3f} and event-weighted p0 {p0e:.3f} differ by more than 0.05: the "
                        "class mixes large ladders or candidate lists with stand-alone questions. For a stand-alone "
                        "yes/no question prefer the event-weighted one.")
    through = day_iso(c["last_day"])
    ref = (f"Resolved non-sports Kalshi and Polymarket markets: {name}, settled and past their deadline before "
           f"{when.date()}" + (", own event removed" if skip else ""))
    source = f"priced-in base-rate table {SCHEMA} (eval/method_v1/base_rates/table.json; markets settled by {through})"
    comp = (f"{c['k']} YES of {c['n']} markets in {c['n_events']} events; p0 = (k + 1) / (n + 2) = ({c['k']} + 1) / "
            f"({c['n']} + 2) = {p0}; frequency {st['frequency']}, Wilson 95% CI [{st['ci95'][0]:.3f}, "
            f"{st['ci95'][1]:.3f}] (markets treated as independent); one event = one vote: "
            f"{st['frequency_event_weighted']} [{st['ci95_event_weighted'][0]:.3f}, "
            f"{st['ci95_event_weighted'][1]:.3f}], smoothed {p0e}. Deterministic lookup: python -m implied.method "
            "base-rate.")
    record = {"reference_class": ref, "p0": p0, "n": c["n"], "source": source, "computation": comp,
              "source_published_at": through}
    q = query_key(question, category, horizon_days, open_price, series, exclude_events, when)
    return {"schema": SCHEMA, "question": question, "as_of": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "query": q, "query_hash": query_hash(q),
            "matched": {"class": name, "category": cat, "horizon_bucket": h, "price_bucket": p, "question_type": qt},
            "p0": p0, "n": c["n"], "n_yes": c["k"], "n_events": c["n_events"], "frequency": st["frequency"],
            "ci95": st["ci95"], "p0_event_weighted": p0e, "frequency_event_weighted": st["frequency_event_weighted"],
            "ci95_event_weighted": st["ci95_event_weighted"], "data_through": through, "fallback_chain": chain,
            "excluded_events": excluded, "pilot_refusal": {"candidate_files": list(pilot.files),
                                                           "names": len(pilot.names),
                                                           "events_removed_from_classes": len(pilot.table_events(table))},
            "source": source, "computation": comp, "base_rate": record,
            "warnings": warnings}


def query_key(question, category, horizon_days, open_price, series, exclude_events, when) -> dict:
    """The canonical query of one answer (method-v0.4, D-88.2): what the runner copies into a record's ``base_rate.tool``."""
    return {"question": str(question), "category": category or None, "horizon_days": float(horizon_days),
            "open_price": None if open_price is None else float(open_price), "series": series or None,
            "exclude_events": sorted({str(e).upper() for e in exclude_events or ()}),
            "as_of": when.strftime("%Y-%m-%dT%H:%M:%SZ")}


def query_hash(q: dict) -> str:
    """SHA-256 (first 16 hex) of the canonical query: L1 matches a record's base-rate block to a logged answer by it."""
    import hashlib
    return hashlib.sha256(json.dumps(q, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- CLI
class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse prints usage to stderr; an agent needs JSON
        raise BaseRateError("usage", message)


def _parser() -> _Parser:
    ap = _Parser(prog="python -m implied.method base-rate", description="Base rate from resolved prediction markets "
                 "(JSON on stdout; exit 2 = refused). Definitions and limits: docs/method/BASE_RATES.md")
    ap.add_argument("question")
    ap.add_argument("--category", help="one of: " + ", ".join(CATEGORIES))
    ap.add_argument("--horizon-days", type=float, required=True, help="days from as_of to the question's deadline")
    ap.add_argument("--open-price", type=float, help="price ~24 h after the market opened (never in hidden_price mode)")
    ap.add_argument("--series", help="Kalshi series ticker, e.g. KXFED")
    ap.add_argument("--exclude-event", action="append", default=[], help="the target's own event (repeatable)")
    ap.add_argument("--as-of", help="use only markets settled before this UTC day (default: now)")
    ap.add_argument("--table", help=argparse.SUPPRESS)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        a = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
        out, code = query(a.question, a.category, a.horizon_days, a.open_price, a.series, a.exclude_event, a.as_of,
                          load_table(a.table)), 0
    except BaseRateError as e:
        out, code = {"error": {"code": e.code, "message": str(e), **e.extra}}, 2
    print(json.dumps(out, indent=1))  # ASCII: a Windows console may not print other characters
    return code


if __name__ == "__main__":
    raise SystemExit(main())
