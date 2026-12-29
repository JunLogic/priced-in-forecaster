"""Polymarket reader for the bank, with ``kalshi_live``'s interface (WS-7d). Public, read-only, no key.

``rows_from_events(events, now)`` -> (market rows, events, counts) and ``pull(fetch, ...)`` -> (rows, events, funnel): the same
fields as the Kalshi rows, so ``sample.filter_rows`` and ``sample.draw`` take them unchanged. ``implied.live.collect`` does the
parsing, the sports rule (D-48) and the D-49 price.

**No live read before the G3 pull (D-85.2): ``LIVE_FROM``.** Before that time ``pull`` takes only a ``RecordedPages`` (saved pages; it
has no address), whatever a caller passes, and ``live.collect.Fetcher`` itself refuses the site. So far this code has seen fixtures only. Two steps are left
for after the G3 pull: task ids and links say ``kalshi:`` (``tasks.task_id_for``), and Polymarket is blocked on this network (D-70).

Differences from Kalshi: an event is the family; ``negRisk`` marks a mutually exclusive set; there is no strike field, so a
ladder is only found by ``families`` when its labels are dates ("by March 31, 2027"); open interest is not given (0.0), and the volumes are in
dollars, not contracts, so the liquidity strata of the two venues are not comparable.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from ...data.models import to_ts
from ...data.sources import polymarket as pm_src
from ...live.collect import POLYMARKET_LIVE_FROM as LIVE_FROM, Fetcher, LiveReadRefused, RawStore, polymarket_rows
from .kalshi_live import _f, _sha

__all__ = ["LIVE_FROM", "LiveReadRefused", "RecordedPages", "rows_from_events", "pull"]

MIN_INTERVAL_S = 0.4
LAST_MAX_AGE_S = 7 * 86400                                       # D-49: a last trade counts for 7 days


class RecordedPages:
    """Saved ``/events`` pages in place of the network: a folder with ``polymarket_events_NNNNN.json``, or a list of bodies."""

    def __init__(self, source):
        self.pages = [bytes(b) for b in source] if isinstance(source, (list, tuple)) else [
            p.read_bytes() for p in sorted(Path(source).glob("polymarket_events_*.json"))]

    def get(self, path: str, params: Optional[dict] = None) -> bytes:
        k = params["offset"] // params["limit"]
        return self.pages[k] if k < len(self.pages) else b"[]"


def rows_from_events(events: list, now: int, page_name: str = "", page_sha256: str = "") -> tuple[list, dict, dict]:
    """(priced in-scope rows, events, counts) of one ``/events`` page."""
    base, counts = polymarket_rows(events, now)
    by_id, out_events = {}, {}
    for e in events:
        parsed = pm_src.parse_event(e, keep_raw=False)
        if not parsed:
            continue
        raw = [x for x in e.get("markets") or [] if pm_src.parse_market(x) is not None]
        et = str(parsed[0].series)
        out_events[et] = {"event_ticker": et, "series_ticker": et, "title": e.get("title") or "", "sub_title": "",
                          "mutually_exclusive": bool(e.get("negRisk")), "category": parsed[0].category, "tags": _tags(e),
                          "settlement_sources": _sources(e),
                          "markets": [{"ticker": _ticker(m.id), "status": "closed" if d.get("closed") else "open",
                                       "market_type": "binary", "strike_type": None, "floor_strike": None, "cap_strike": None,
                                       "yes_sub_title": d.get("groupItemTitle") or "", "title": d.get("question") or ""}
                                      for m, d in zip(parsed, raw)]}
        for m, d in zip(parsed, raw):
            by_id[m.id] = (d, e, et)
    rows = []
    for r in base:
        d, e, et = by_id[r["market_id"]]
        bid, ask = r["bid"], r["ask"]
        spread = round(ask - bid, 6) if bid is not None and ask is not None else None
        changed = to_ts(d.get("updatedAt"))
        if not (spread is not None and 0 <= spread <= 0.10 + 1e-9) and changed is not None and now - changed > LAST_MAX_AGE_S:
            counts["stale_last_trade"] = counts.get("stale_last_trade", 0) + 1      # no update for 7 days: no trade either
            continue
        rows.append({
            "venue": "polymarket", "market_id": r["market_id"], "ticker": _ticker(r["market_id"]), "event_ticker": et,
            "series_ticker": et, "category": r["category"], "tags": _tags(e), "title": r["title"],
            "market_title": d.get("question") or "", "yes_sub_title": d.get("groupItemTitle") or "", "no_sub_title": "",
            "rules_primary": r["rules"] or "", "rules_secondary": "", "open_time": r["open_time"], "close_time": r["close_time"],
            "expiration_time": r["expiry_time"], "can_close_early": True, "early_close_condition": "",
            "event_title": e.get("title") or "", "event_sub_title": "", "mutually_exclusive": bool(e.get("negRisk")),
            "strike_type": None, "floor_strike": None, "cap_strike": None, "settlement_sources": out_events[et]["settlement_sources"],
            "price": round(r["price"], 6), "price_source": "mid" if spread is not None and 0 <= spread <= 0.10 + 1e-9 else "last",
            "bid": bid, "ask": ask, "spread": spread, "last_price": r["last_price"], "volume": r["volume"] or 0.0,
            "volume_24h": _f(d, "volume24hr", "volume24hrClob") or 0.0, "open_interest": 0.0,
            "updated_time": to_ts(d.get("updatedAt")), "raw_file": page_name, "raw_sha256": page_sha256})
    return rows, out_events, counts


def _ticker(market_id: str) -> str:
    return str(market_id).split(":", 1)[-1]


def _tags(e: dict) -> list:
    return [t.get("label") or t.get("slug") or "" for t in e.get("tags") or [] if isinstance(t, dict)][:6]


def _sources(e: dict) -> list:
    url = e.get("resolutionSource") or next((m.get("resolutionSource") for m in e.get("markets") or [] if m.get("resolutionSource")), "")
    return [{"name": "", "url": url}] if url else []


def pull(fetch=None, store: Optional[RawStore] = None, now: Optional[int] = None, max_pages: int = 400, page_size: int = 100,
         say: Callable = print) -> tuple[list, dict, dict]:
    """Every open event with its markets. ``fetch``: a ``RecordedPages``, else the live API after ``LIVE_FROM``."""
    if type(fetch) is not RecordedPages and datetime.fromtimestamp(time.time(), timezone.utc) < LIVE_FROM:
        raise LiveReadRefused(f"no live Polymarket read before {LIVE_FROM:%Y-%m-%d %H:%M} UTC (D-85.2); give RecordedPages")
    fetch = fetch or Fetcher(pm_src.GAMMA_URL, min_interval=MIN_INTERVAL_S)
    now = int(now if now is not None else time.time())
    rows, events, seen = [], {}, set()
    funnel = {"events": 0, "markets": 0, "out_of_scope": 0, "not_binary": 0, "no_price": 0, "closed": 0, "stale_last_trade": 0, "pages": 0,
              "complete": False}
    for page in range(1, max_pages + 1):
        body = fetch.get("events", {"closed": "false", "active": "true", "limit": page_size, "offset": (page - 1) * page_size,
                                    "order": "volume", "ascending": "false"})
        name = f"polymarket_events_{page:05d}.json"
        if store is not None:
            store.save(name, body)
        payload = json.loads(body)
        if not isinstance(payload, list):                         # an error object with status 200 is not the end of the list
            raise RuntimeError(f"polymarket page {page}: expected a list, got {str(payload)[:200]}")
        if not payload:
            funnel["complete"] = True
            break
        r, ev, c = rows_from_events(payload, now, name, _sha(body))
        for x in r:
            if x["market_id"] not in seen:                        # pages shift while they are read
                seen.add(x["market_id"])
                rows.append(x)
        events.update(ev)
        for k, v in c.items():
            funnel[k] += v
        funnel["pages"] = page
        if page % 25 == 0:
            say(f"polymarket page {page}: {funnel['events']} events, {len(rows)} priced in-scope markets")
    if not funnel["complete"]:
        say(f"WARNING: stopped at max_pages = {max_pages}: the list of events is not complete")
    funnel["priced_in_scope_markets"] = len(rows)
    return rows, events, funnel
