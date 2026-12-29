"""``python -m implied.method kalshi-tool ...``: the agent's read-only Kalshi lookups (public API, no key, JSON out).

    search "<words>" [--limit N]                 series whose title, ticker or tags match the words
    series <SERIES>                              one series (title, category, tags, settlement sources)
    event <EVENT>                                one event and its markets (wording only)
    market <TICKER>                              one market (wording, rules, outcome if settled by as_of)
    markets --series S [--status settled|open]   markets of a series with outcomes and YES/NO counts (base rates)
    candlesticks <TICKER> [--days N] [--period 60|1440]   prices up to as_of

The runner writes a per-run **run file** (``IMPLIED_METHOD_RUN_FILE``): the mode, as_of, the denied tickers and events, and
the call log. The rules the tool applies:

* **Denied family** (hidden_price, stale_anchor): the target market, its event and every market of its family are refused in
  every command and dropped from listings.
* **No prices of open markets** in those two modes: only markets settled by as_of have candlesticks (a sister market on the
  same question would give the target away).
* **As of**: nothing after as_of is shown. Candles end at as_of; an outcome is shown only if the market settled by then; live
  quotes and volumes are never shown (they are newer than as_of; use ``candlesticks``).
* **D-54**: the test-only confirmation events are refused and dropped.
* At most ``MAX_CALLS`` calls per run; every call is appended to the run's call log, refusals included.

Exit codes: 0 ok, 1 not found or API error, 2 usage, 3 refused. Without a run file (a person at a terminal) as_of is now and
nothing is denied except D-54.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from ...data.models import to_ts
from ...data.sources.kalshi import parse_candles, rule_prices
from ..bank.kalshi_live import KALSHI_PUBLIC_URL

__all__ = ["RUN_FILE_ENV", "MAX_CALLS", "Refused", "Policy", "KalshiTool", "run_tool", "main"]

RUN_FILE_ENV = "IMPLIED_METHOD_RUN_FILE"
MAX_CALLS = 40
SERIES_CACHE_S = 24 * 3600
DENIED_MODES = ("hidden_price", "stale_anchor")
_WORD = re.compile(r"[a-z0-9]+")


class Refused(Exception):
    """The rules of this run do not allow the lookup."""


def _iso(ts: Optional[int]) -> Optional[str]:
    return None if ts is None else datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Policy:
    """What one run may see (see the module docstring)."""

    def __init__(self, cfg: Optional[dict] = None, now: Optional[int] = None, exclusions=None):
        cfg = cfg or {}
        self.mode = cfg.get("mode", "forecast")
        self.as_of = int(cfg.get("as_of_ts") or now or time.time())
        self.denied_tickers = {t.upper() for t in cfg.get("denied_tickers") or []}
        self.denied_events = {t.upper() for t in cfg.get("denied_events") or []}
        self.log_path = cfg.get("log_path")
        self.cache_dir = cfg.get("cache_dir")
        self.max_calls = int(cfg.get("max_calls") or MAX_CALLS)
        if exclusions is None:
            from ...forecaster.exclusions import load_exclusions
            exclusions = load_exclusions()
        self.exclusions = exclusions

    @classmethod
    def from_env(cls) -> "Policy":
        path = os.environ.get(RUN_FILE_ENV)
        return cls(json.loads(Path(path).read_text(encoding="utf-8")) if path else None)

    def why_denied(self, ticker: str) -> Optional[str]:
        t = (ticker or "").upper()
        if t in self.denied_tickers or any(t == e or t.startswith(e + "-") for e in self.denied_events):
            return f"{t} is the target market or belongs to its family: off limits in {self.mode} mode"
        if self.exclusions.has_id(f"kalshi:{t}") or self.exclusions.has_event(t):
            return f"{t} is in the project's test-only set (D-54)"
        return None

    def settled_at(self, m: dict) -> Optional[int]:
        """Time the outcome was known, if the market has a yes/no result and that was by as_of; else None."""
        if str(m.get("result") or "").lower() not in ("yes", "no"):
            return None
        ts = max((t for t in (to_ts(m.get("settlement_ts")), to_ts(m.get("close_time"))) if t is not None), default=None)
        return ts if ts is not None and ts <= self.as_of else None

    def listed_later(self, m: dict) -> bool:
        opened = to_ts(m.get("open_time"))
        return opened is not None and opened > self.as_of

    def open_prices_allowed(self) -> bool:
        return self.mode not in DENIED_MODES


class KalshiTool:
    def __init__(self, policy: Policy, fetch=None):
        self.p, self._fetch, self.requests = policy, fetch, []

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        if self._fetch is None:
            from ...live.collect import Fetcher
            self._fetch = Fetcher(KALSHI_PUBLIC_URL, min_interval=0.4, timeout=45)
        self.requests.append(path)
        return json.loads(self._fetch.get(path, params))

    def _first(self, *tries: tuple) -> dict:
        """The first route that answers (recently settled markets are on the live route, older ones on /historical)."""
        err = None
        for path, params in tries:
            try:
                return self.get(path, params)
            except RuntimeError as e:
                err = e
        raise err

    def _allow(self, ticker: str) -> None:
        why = self.p.why_denied(ticker)
        if why:
            raise Refused(why)

    # ------------------------------------------------------------ views
    def market_view(self, m: dict) -> dict:
        out = {k: m.get(k) for k in ("ticker", "event_ticker", "title", "yes_sub_title", "no_sub_title", "rules_primary",
                                     "rules_secondary", "strike_type", "floor_strike", "cap_strike") if m.get(k)
               not in (None, "")}
        out["open_time"] = m.get("open_time")
        settled, close = self.p.settled_at(m), to_ts(m.get("close_time"))
        if settled is not None:
            out.update(outcome=str(m["result"]).lower(), settled_at=_iso(settled), close_time=m.get("close_time"))
        else:
            out["outcome"] = None
            # A close time moved by an early close after as_of would say that the event happened.
            if str(m.get("status")) in ("active", "open", "initialized", "unopened", "inactive") or (
                    close is not None and close <= self.p.as_of):
                out["close_time"] = m.get("close_time")
        return out

    def _rows(self, markets: list) -> tuple[list, int]:
        """(markets this run may see, how many were refused). A market listed after as_of is dropped and not counted: that it
        exists is news from after as_of."""
        markets = [m for m in markets if not self.p.listed_later(m)]
        keep = [m for m in markets if not self.p.why_denied(m.get("ticker") or "")]
        return keep, len(markets) - len(keep)

    # ------------------------------------------------------------ commands
    def search(self, words: str, limit: int = 15) -> dict:
        want = [w for w in _WORD.findall(words.lower()) if len(w) > 1]
        if not want:
            raise ValueError("give at least one word")
        hits = []
        for s in self._series_list():
            text = f"{s['ticker']} {s['title']} {' '.join(s['tags'])} {s['category']}".lower()
            n = sum(w in text for w in want)
            if n:
                hits.append((-n, len(s["title"]), s))
        hits.sort(key=lambda h: h[:2])
        return {"query": words, "matches": len(hits), "series": [h[2] for h in hits[:limit]],
                "note": "then: markets --series <TICKER> --status settled"}

    def _series_list(self) -> list:
        cache = Path(self.p.cache_dir) / "kalshi_series.json" if self.p.cache_dir else None
        if cache and cache.exists() and time.time() - cache.stat().st_mtime < SERIES_CACHE_S:
            return json.loads(cache.read_text(encoding="utf-8"))
        rows = [{"ticker": s.get("ticker"), "title": s.get("title") or "", "category": s.get("category") or "",
                 "tags": list(s.get("tags") or []), "frequency": s.get("frequency")}
                for s in self.get("series").get("series") or [] if s.get("ticker")]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            try:
                os.replace(tmp, cache)
            except OSError:
                pass
        return rows

    def series(self, ticker: str) -> dict:
        s = self.get(f"series/{ticker.upper()}").get("series") or {}
        return {k: s.get(k) for k in ("ticker", "title", "category", "tags", "frequency", "settlement_sources",
                                      "contract_url")}

    def event(self, ticker: str) -> dict:
        self._allow(ticker)
        d = self.get(f"events/{ticker.upper()}", {"with_nested_markets": "true"})
        e = d.get("event") or {}
        listed = e.get("markets") or d.get("markets") or []
        if listed and all(self.p.listed_later(m) for m in listed):
            raise RuntimeError(f"no event {ticker.upper()} at as_of")   # its title alone would be news from after as_of
        markets, dropped = self._rows(listed)
        return {**{k: e.get(k) for k in ("event_ticker", "series_ticker", "title", "sub_title", "mutually_exclusive",
                                         "category")},
                "markets": [self.market_view(m) for m in markets], "refused_markets": dropped}

    def _market(self, ticker: str) -> dict:
        t = ticker.upper()
        m = self._first((f"markets/{t}", None), (f"historical/markets/{t}", None)).get("market") or {}
        if self.p.listed_later(m):
            raise RuntimeError(f"no market {t} at as_of")
        return m

    def market(self, ticker: str) -> dict:
        self._allow(ticker)
        m = self._market(ticker)
        self._allow(m.get("event_ticker") or ticker)
        return self.market_view(m)

    def markets(self, series: str, status: str = "settled", limit: int = 100) -> dict:
        s, limit = series.upper(), max(1, min(int(limit), 200))
        rows = list(self.get("markets", {"series_ticker": s, "status": status, "limit": limit}).get("markets") or [])
        if status == "settled" and len(rows) < limit:
            try:
                rows += self.get("historical/markets", {"series_ticker": s, "limit": limit}).get("markets") or []
            except RuntimeError:
                pass
        rows = list({m.get("ticker"): m for m in reversed(rows)}.values())
        rows, dropped = self._rows(rows)
        if status == "settled":
            rows = [m for m in rows if self.p.settled_at(m) is not None]
        rows.sort(key=lambda m: str(m.get("close_time")), reverse=True)
        rows = rows[:limit]
        views = [{k: v for k, v in self.market_view(m).items() if k not in ("rules_secondary", "rules_primary")} for m in rows]
        out = {"series": s, "status": status, "n": len(views), "refused_markets": dropped, "markets": views}
        if status == "settled":
            yes = sum(v["outcome"] == "yes" for v in views)
            out.update(outcome_counts={"yes": yes, "no": len(views) - yes},
                       events=len({v.get("event_ticker") for v in views}),
                       note="markets of one event are not independent cases: count events, not markets" if views else
                       "nothing settled under this series ticker, so it gives NO counts: do not make any up; check the ticker "
                       "with search (a series, not an event) or use another reference class")
        return out

    def candlesticks(self, ticker: str, days: int = 30, period: int = 1440) -> dict:
        self._allow(ticker)
        m = self._market(ticker)
        event = m.get("event_ticker") or ""
        self._allow(event or ticker)
        if self.p.settled_at(m) is None and not self.p.open_prices_allowed():
            raise Refused(f"{ticker.upper()} was not settled at as_of: no prices of open markets in {self.p.mode} mode")
        if period not in (60, 1440):
            raise ValueError("--period is 60 (hourly) or 1440 (daily)")
        days = max(1, min(int(days), 120 if period == 1440 else 14))
        end = min(self.p.as_of, to_ts(m.get("close_time")) or self.p.as_of)
        params = {"start_ts": end - days * 86400, "end_ts": end, "period_interval": period}
        t, series = ticker.upper(), event.split("-")[0] or ticker.upper().split("-")[0]
        body = self._first((f"series/{series}/markets/{t}/candlesticks", params),
                           (f"historical/markets/{t}/candlesticks", params))
        candles = [c for c in parse_candles(body) if c.ts <= self.p.as_of]
        prices = [{"at": _iso(r.ts), "price": round(float(r.price), 4), "source": r.source}
                  for r in rule_prices(candles) if r.price is not None]
        return {"ticker": t, "period_min": period, "until": _iso(end), "n": len(prices), "prices": prices[-200:]}


def _count_calls(path) -> int:
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for x in f if x.strip())
    except OSError:
        return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m implied.method kalshi-tool",
                                 description="Read-only Kalshi lookups, limited to what was known at as_of.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("search")
    p.add_argument("words", nargs="+")
    p.add_argument("--limit", type=int, default=15)
    for name in ("series", "event", "market"):
        sub.add_parser(name).add_argument("ticker")
    p = sub.add_parser("markets")
    p.add_argument("--series", required=True)
    p.add_argument("--status", choices=("settled", "open"), default="settled")
    p.add_argument("--limit", type=int, default=100)
    p = sub.add_parser("candlesticks")
    p.add_argument("ticker")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--period", type=int, default=1440)
    return ap


def run_tool(argv: Sequence[str], policy: Policy, fetch=None) -> tuple[int, dict]:
    """(exit code, JSON payload) of one call; appends it to the run's call log."""
    tool = KalshiTool(policy, fetch)
    status = "ok"
    try:
        a = _parser().parse_args([str(x) for x in argv])
    except SystemExit as e:
        return (0, {}) if e.code in (0, None) else (2, {"error": "usage: see kalshi-tool --help"})
    call: Callable[[], dict] = {
        "search": lambda: tool.search(" ".join(a.words), a.limit), "series": lambda: tool.series(a.ticker),
        "event": lambda: tool.event(a.ticker), "market": lambda: tool.market(a.ticker),
        "markets": lambda: tool.markets(a.series, a.status, a.limit),
        "candlesticks": lambda: tool.candlesticks(a.ticker, a.days, a.period)}[a.cmd]
    try:
        if policy.log_path and _count_calls(policy.log_path) >= policy.max_calls:
            raise Refused(f"the limit of {policy.max_calls} Kalshi lookups per run is used up")
        code, out = 0, call()
    except Refused as e:
        code, status, out = 3, "refused", {"refused": str(e)}
    except (RuntimeError, ValueError, KeyError) as e:
        code, status, out = 1, "error", {"error": str(e)[:300]}
    out = {"as_of": _iso(policy.as_of), **out}
    if policy.log_path:
        rec = {"at": _iso(time.time()), "argv": list(argv), "status": status, "requests": tool.requests,
               "detail": out.get("refused") or out.get("error"), "n": out.get("n")}
        with open(policy.log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return code, out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    code, out = run_tool(args, Policy.from_env())
    if out:
        sys.stdout.buffer.write((json.dumps(out, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        sys.stdout.flush()
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
