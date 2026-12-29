"""Small databases with the real columns, for the outcome dataset's tests. All questions, values and prices are made up."""
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from implied.forecaster.exclusions import Exclusions
from implied.outcomes import rules as R
from implied.outcomes.build import make_rows, prepare
from implied.outcomes.facts import Builder
from implied.outcomes.related import Related
from implied.outcomes.source import Banned

DAY = 86400
QUIET = lambda *_: None
BANNED = Banned(Exclusions(frozenset({"KXKEPT-26MAY31"}), frozenset(), frozenset({"kalshi:KXKEPT-26MAY31"})), frozenset(), frozenset({"KXPILOT-26MAY20"}))
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
LONG = "January February March April May June July August September October November December".split()


class Kalshi:
    """Collects events and writes a database."""

    def __init__(self):
        self.series, self.events, self.markets = {}, {}, {}
        self.settlements, self.candles = {}, []

    def event(self, series, event, title, category="politics", recurring=0, exclusive=0, tags=()):
        self.series[series] = (series, title, category, "monthly", json.dumps(list(tags)), "core", recurring, 1)
        self.events[event] = (event, series, title, "", category, exclusive, None, None, None, 1, recurring, 0, 0, "train")

    def market(self, event, name, title, rules, opened, closed, result, settled, value="", sub="", strike="", floor=None, cap=None, price=None):
        mid = f"kalshi:{event}{'-' + name if name else ''}"
        e = self.events[event]
        raw = {"event_ticker": event, "yes_sub_title": sub, "strike_type": strike, "event_title": e[2], "event_sub_title": "", "tags": []}
        raw.update({k: v for k, v in (("floor_strike", floor), ("cap_strike", cap)) if v is not None})
        self.markets[mid] = [mid, "kalshi", title, rules, e[4], R.ts(opened), R.ts(closed) + 3600, None, None, "", "", event, None, None, None, None,
                             json.dumps(raw), e[1], event, 0, "x", 0, "train", 1]
        if settled is not None:
            self.settlements[mid] = [mid, "yes" if result else "no", result, settled if settled > 10 ** 8 else R.ts(closed) + 7200, float(result), value]
        if price is not None:
            d = date.fromisoformat(opened)
            while d <= date.fromisoformat(closed):
                self.candles.append([mid, R.ts(d), None, None, None, 0, 0, price, price, "mid", None])
                d += timedelta(days=1)
        return mid

    def write(self, path):
        con = sqlite3.connect(path)
        con.executescript("""
CREATE TABLE markets (id TEXT PRIMARY KEY, venue TEXT, title TEXT, rules TEXT, category TEXT, open_time INTEGER, close_time INTEGER, resolve_time INTEGER,
 outcome INTEGER, url TEXT, token_id TEXT, series TEXT, last_price REAL, bid REAL, ask REAL, volume REAL, raw TEXT, series_ticker TEXT, event_ticker TEXT,
 sealed INTEGER, route TEXT, priority INTEGER, d32_split TEXT, needs_candles INTEGER);
CREATE TABLE kalshi_series (series_ticker TEXT PRIMARY KEY, title TEXT, category TEXT, frequency TEXT, tags TEXT, scope TEXT, recurring INTEGER, n_events INTEGER);
CREATE TABLE kalshi_events (event_ticker TEXT PRIMARY KEY, series_ticker TEXT, title TEXT, sub_title TEXT, category TEXT, mutually_exclusive INTEGER,
 strike_date INTEGER, open_time INTEGER, close_time INTEGER, n_markets INTEGER, recurring INTEGER, cap_pick INTEGER, priority INTEGER, d32_split TEXT);
CREATE TABLE kalshi_candles (market_id TEXT, ts INTEGER, yes_bid REAL, yes_ask REAL, last_trade REAL, volume REAL, open_interest REAL, rule_price REAL,
 rule_raw REAL, rule_source TEXT, last_trade_ts INTEGER, PRIMARY KEY (market_id, ts));
CREATE TABLE kalshi_settlements (market_id TEXT PRIMARY KEY, result TEXT, outcome INTEGER, settlement_ts INTEGER, settlement_value REAL, expiration_value TEXT);
""")
        for table, rows in (("markets", self.markets.values()), ("kalshi_series", self.series.values()), ("kalshi_events", self.events.values()),
                            ("kalshi_candles", self.candles), ("kalshi_settlements", self.settlements.values())):
            rows = list(rows)
            if rows:
                con.executemany(f"INSERT OR REPLACE INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
        con.commit()
        con.close()
        return Path(path)


def cpi(k, year, month, result, opened=None, closed=None, settled=1, price=None):
    """One month of a made-up price index: three rungs of a ladder, settled on day 12 of the month."""
    code = f"{year % 100}{MONTHS[month - 1]}12"
    day = f"{year}-{month:02d}-12"
    k.event("KXSNACK", f"KXSNACK-{code}", f"Snack price index rise on {LONG[month - 1]} 12, {year}?", "economics", recurring=1)
    opened = opened or (date(year, month, 12) - timedelta(days=45)).isoformat()
    for x in (0.2, 0.3, 0.4):
        k.market(f"KXSNACK-{code}", f"T{x}", f"Will the Ruritania snack price index rise by more than {x}% on {LONG[month - 1]} 12, {year}?",
                 f"If the snack price index rises by more than {x}% in the report of {LONG[month - 1]} 12, {year}, then the market resolves to Yes.",
                 opened, closed or day, None if result is None else int(result > x), None if result is None else settled, "" if result is None else f"{result}",
                 f"Above {x}%", "greater", x, price=price)


def small_world():
    """A world with a numeric ladder (KXSNACK), an exclusive set (KXPARADE), a related market with prices, and excluded events."""
    k = Kalshi()
    for m, v in ((11, 0.1), (12, 0.35)):
        cpi(k, 2025, m, v)
    for m, v in ((1, 0.5), (2, 0.25), (3, 0.3), (4, 0.4)):
        cpi(k, 2026, m, v)
    cpi(k, 2026, 5, 0.35, price=0.61)                                    # the question under test, deadline 12 May 2026
    k.event("KXPARADE", "KXPARADE-26MAY31", "Which town will host the lantern parade in May 2026?", "politics", exclusive=1)
    for name, y in (("Ashford", 0), ("Brackley", 1), ("Corby", 0)):
        k.market("KXPARADE-26MAY31", name[:3].upper(), f"Will {name} host the lantern parade by May 31, 2026?", f"If {name} hosts the lantern parade by May 31, 2026, "
                 "then the market resolves to Yes.", "2026-04-20", "2026-05-31", y, 1, name, name, "custom")
    k.event("KXSNACKTAX", "KXSNACKTAX-26JUN20", "Will Freedonia repeal its snack tax?", "politics")
    k.market("KXSNACKTAX-26JUN20", "", "Will Freedonia repeal its snack tax if the snack price index rises by June 20, 2026?", "If the snack tax is repealed by June 20, 2026, then the "
             "market resolves to Yes.", "2026-03-01", "2026-06-20", 0, 1, "", "Yes", price=0.42)
    # Kept out: one event of the D-54 list, the same question in another event, one pilot candidate.
    for s, e in (("KXKEPT", "KXKEPT-26MAY31"), ("KXTWIN", "KXTWIN-26JUN05"), ("KXPILOT", "KXPILOT-26MAY20")):
        what = "the harbour ferry strike end" if s != "KXPILOT" else "the old lighthouse reopen"
        d = {"KXKEPT": "May 31, 2026", "KXTWIN": "June 5, 2026", "KXPILOT": "May 20, 2026"}[s]
        k.event(s, e, f"Will {what} by {d}?", "politics")
        k.market(e, "", f"Will {what} by {d}?", f"If {what} by {d}, then the market resolves to Yes.", "2026-04-01", "2026-05-20", 1, 1, "", "Yes", price=0.5)
    return k


class Built:
    def __init__(self, k, folder, time_filter=True, name="k.db"):
        self.world, self.picks, self.cluster, self.funnel, links = prepare(k.write(folder / name), None, BANNED, log=QUIET)
        self.related = Related(self.world, links.index)
        self.builder = Builder(self.world, self.related, self.cluster, time_filter=time_filter)
        self.rows = {r["row_id"]: r for r in make_rows(self.world, self.picks, self.cluster, self.builder)}


def as_bytes(row, *without):
    return json.dumps({a: b for a, b in row.items() if a not in without}, ensure_ascii=False).encode()
