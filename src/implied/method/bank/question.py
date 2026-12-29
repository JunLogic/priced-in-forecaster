"""Question text from a Kalshi market's wording: the question, resolution criteria, deadline and edge cases.

Only wording fixed at listing goes in (title, yes/no sub-titles, ``rules_primary``, ``rules_secondary``, the early
close condition, close and expiration times, the event's named settlement sources). Never a price, volume or
anything learned after listing. Links to kalshi.com are dropped (the event lists kalshi.com as a placeholder URL for
some sources; the agent must not be pointed at the market's own page).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

from ...data.kalshi_deadlines import stated_deadline

__all__ = ["build_question", "deadline_of", "iso_utc", "split_sentences", "is_market_site_url", "MARKET_LINK",
           "links_market_site"]

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_MARKET_SITES = re.compile(r"(?:^|[/.])(?:kalshi\.com|polymarket\.com)(?:[/:?#]|$)", re.I)


MARKET_LINK = re.compile(r"https?://(?:[\w-]+\.)*(?:kalshi\.com|polymarket\.com)\b|kalshi\.com/markets", re.I)
_WORDING = ("title", "market_title", "yes_sub_title", "event_title", "rules_primary", "rules_secondary",
            "early_close_condition")


def iso_utc(ts: Optional[int]) -> Optional[str]:
    return None if ts is None else datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def split_sentences(text: str) -> list[str]:
    text = " ".join((text or "").split())
    return [s.strip() for s in _SENT.split(text) if s.strip()] if text else []


def is_market_site_url(url: str) -> bool:
    return bool(_MARKET_SITES.search(url or ""))


def links_market_site(row: dict) -> bool:
    """Whether any wording field that reaches the agent links to kalshi.com or polymarket.com (the leak guard would
    refuse the task)."""
    words = [row.get(k) or "" for k in _WORDING] + [s.get("name") or "" for s in row.get("settlement_sources") or []]
    return any(is_market_site_url(w) or MARKET_LINK.search(w) for w in words)


def deadline_of(row: dict) -> tuple[Optional[str], str]:
    """(ISO date, source): the EARLIER of the deadline the wording states (``kalshi_deadlines.stated_deadline``, the
    parser behind the cohort and the live log) and the close time's date. The source names the one used:
    ``wording:<rule>``, ``close_time`` (the wording states none), or ``close_time (before the stated <date>,
    wording:<rule>)``: a title's "in 2028" can be an event the market does not wait for ("run for the 2028 nomination
    before Jan 1, 2028")."""
    title = (row.get("market_title") or row.get("title") or "").strip()
    sub = (row.get("yes_sub_title") or "").strip()
    rules = " ".join(x for x in ((row.get("rules_primary") or "").strip(), (row.get("rules_secondary") or "").strip()) if x)
    d, src = stated_deadline(title + (f" — {sub}" if sub else ""), rules, row.get("event_ticker") or "",
                             row.get("open_time"))
    close = (iso_utc(row.get("close_time")) or "")[:10] or None
    if d is None:
        return close, "close_time"
    stated = d.isoformat()
    if close and close < stated:
        return close, f"close_time (before the stated {stated}, wording:{src})"
    return stated, f"wording:{src}"


def build_question(row: dict) -> dict:
    """A market row (``kalshi_live`` fields) -> {text, resolution_criteria, edge_cases, deadline, deadline_source,
    close_time, expiration_time, settlement_sources, event_title}."""
    title = (row.get("market_title") or row.get("title") or "").strip()
    sub = (row.get("yes_sub_title") or "").strip()
    event_title = (row.get("event_title") or "").strip()
    text = title
    if "?" not in title and event_title and event_title.lower() not in title.lower():
        text = f"{event_title}: {title}"  # bare rung titles ("Above $1.12 million") need the event's question
    if sub and sub.lower() not in title.lower() and sub.lower() not in ("yes", "no"):
        text = f"{text} (this market's YES outcome: \"{sub}\")"
    rules_primary = (row.get("rules_primary") or "").strip()
    rules_secondary = (row.get("rules_secondary") or "").strip()
    edge = split_sentences(rules_secondary)
    if row.get("can_close_early") and (row.get("early_close_condition") or "").strip():
        edge.append(f"Early close: {row['early_close_condition'].strip()}")
    close, expiry = iso_utc(row.get("close_time")), iso_utc(row.get("expiration_time"))
    if close:
        edge.append(f"Trading closes at {close}" + (f"; the market expires (is settled) by {expiry} at the latest."
                                                    if expiry and expiry != close else "."))
    deadline, deadline_source = deadline_of(row)
    sources = []
    for s in row.get("settlement_sources") or []:
        name, url = (s.get("name") or "").strip(), (s.get("url") or "").strip()
        if not name:
            continue
        sources.append({"name": name, "url": None if (not url or is_market_site_url(url)) else url})
    return {"text": text, "resolution_criteria": rules_primary, "edge_cases": edge, "deadline": deadline,
            "deadline_source": deadline_source, "close_time": close, "expiration_time": expiry,
            "settlement_sources": sources, "event_title": event_title or None}
