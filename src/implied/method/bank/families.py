"""Families: the markets of one Kalshi event that ask related questions (strike ladders, outcome sets).

A family is every open binary market of an event with at least two of them. The relation comes from the fields
Kalshi sets at listing (``kalshi_structure`` reads the same ones; no price, no settlement fact):

* ``mutually_exclusive``: the event's ``mutually_exclusive`` flag (at most one member resolves YES; bucket ladders
  and candidate lists). Ordered by numeric strike when every member has one, else by label.
* ``ladder_above``: every member's ``strike_type`` is ``greater``/``greater_or_equal`` with a numeric
  ``floor_strike``; ordered by strike ascending, so P(YES) should not rise along the list.
* ``ladder_below``: every member is ``less``/``less_or_equal`` with a numeric ``cap_strike``; ordered ascending, so
  P(YES) should not fall along the list. Date ladders count here too: every member's YES label reads "Before <date>"
  or "By <date>" ("Before 2027", "Before Jul 1, 2027"); the event happens before the cap, so P(YES) should not fall
  as the date moves later. Their ``strikes`` are ISO dates ("Before 2027" = before 2027-01-01; "By Dec 31, 2026" =
  on or before, stored as the next day 2027-01-01 so both read as "strictly before").
* ``other``: anything else (mixed strike types, custom strikes, unrelated questions under one event).

Coherence checks (method step 7, the L1 checker) read ``relation`` and ``members``. Hidden-price and stale-anchor
tasks deny the agent every member of the target's family.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional

__all__ = ["RELATIONS", "LADDER_ABOVE", "LADDER_BELOW", "MUTUALLY_EXCLUSIVE", "OTHER", "family_id_for", "family_of",
           "families_of"]

LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE, OTHER = "ladder_above", "ladder_below", "mutually_exclusive", "other"
RELATIONS = (LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE, OTHER)
_ABOVE = ("greater", "greater_or_equal")
_BELOW = ("less", "less_or_equal")


_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                        "dec"), 1)}
_DATE_LABEL = re.compile(r"^(?P<op>before|by)\s+(?:(?P<mon>[a-z]{3})[a-z]*\.?\s+(?:(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+)?)?"
                         r"(?P<year>20\d\d)$", re.I)


def date_cap(label: str) -> Optional[str]:
    """ISO date D such that the label means "strictly before D", for "Before <date>" / "By <date>" labels; else None.
    "Before 2027" -> 2027-01-01; "Before Jul 1, 2027" -> 2027-07-01; "Before March 2027" -> 2027-03-01;
    "By Dec 31, 2026" -> 2027-01-01; "By 2027" -> 2028-01-01 (by the end of 2027)."""
    m = _DATE_LABEL.match((label or "").strip())
    if not m:
        return None
    try:
        year, mon = int(m["year"]), _MONTHS.get((m["mon"] or "jan").lower()[:3])
        if mon is None:
            return None
        d = date(year, mon, int(m["day"] or 1))
    except ValueError:
        return None
    if m["op"].lower() == "by":
        if m["day"]:
            d += timedelta(days=1)
        elif m["mon"]:
            d = date(year + (mon == 12), mon % 12 + 1, 1)
        else:
            d = date(year + 1, 1, 1)
    return d.isoformat()


def family_id_for(event_ticker: str) -> str:
    return f"kalshi-family:{event_ticker}"


def _num(v) -> Optional[float]:
    try:
        return None if v is None or v == "" or isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        return None


def family_of(event: dict) -> Optional[dict]:
    """``event``: ``event_ticker``, ``mutually_exclusive`` and ``markets`` (dicts with ``ticker``, ``status``,
    ``market_type``, ``strike_type``, ``floor_strike``, ``cap_strike``, ``yes_sub_title``, ``title``).
    Returns None for an event with fewer than two open binary markets."""
    members = [m for m in event.get("markets") or []
               if m.get("market_type", "binary") == "binary" and m.get("status", "active") in ("active", "open")
               and m.get("ticker")]
    if len(members) < 2:
        return None
    types = {m.get("strike_type") for m in members}
    floors = [_num(m.get("floor_strike")) for m in members]
    caps = [_num(m.get("cap_strike")) for m in members]
    label = {m["ticker"]: (m.get("yes_sub_title") or m.get("title") or m["ticker"]).strip() for m in members}
    if event.get("mutually_exclusive"):
        relation = MUTUALLY_EXCLUSIVE
        keys = [f if f is not None else c for f, c in zip(floors, caps)]
        if all(k is not None for k in keys):
            order = [m for _, m in sorted(zip(keys, members), key=lambda x: (x[0], x[1]["ticker"]))]
            strikes = dict(zip([m["ticker"] for m in members], keys))
        else:
            order, strikes = sorted(members, key=lambda m: (label[m["ticker"]].lower(), m["ticker"])), {}
    elif types <= set(_ABOVE) and all(f is not None for f in floors):
        relation = LADDER_ABOVE
        order = [m for _, m in sorted(zip(floors, members), key=lambda x: (x[0], x[1]["ticker"]))]
        strikes = dict(zip([m["ticker"] for m in members], floors))
    elif types <= set(_BELOW) and all(c is not None for c in caps):
        relation = LADDER_BELOW
        order = [m for _, m in sorted(zip(caps, members), key=lambda x: (x[0], x[1]["ticker"]))]
        strikes = dict(zip([m["ticker"] for m in members], caps))
    elif all(date_cap(label[m["ticker"]]) for m in members) and \
            len({date_cap(label[m["ticker"]]) for m in members}) == len(members):
        relation = LADDER_BELOW
        caps_d = [date_cap(label[m["ticker"]]) for m in members]
        order = [m for _, m in sorted(zip(caps_d, members), key=lambda x: (x[0], x[1]["ticker"]))]
        strikes = dict(zip([m["ticker"] for m in members], caps_d))
    else:
        relation, order, strikes = OTHER, sorted(members, key=lambda m: m["ticker"]), {}
    tickers = [m["ticker"] for m in order]
    return {"family_id": family_id_for(event["event_ticker"]), "event_ticker": event["event_ticker"],
            "relation": relation, "members": tickers, "labels": {t: label[t] for t in tickers},
            "strikes": {t: strikes[t] for t in tickers} if strikes else {}}


def families_of(events: dict) -> dict:
    """{event_ticker: family} for every event (a dict of event dicts) that has one."""
    out = {}
    for et, e in events.items():
        f = family_of({**e, "event_ticker": et})
        if f is not None:
            out[et] = f
    return out
