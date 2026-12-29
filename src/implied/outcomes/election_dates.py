"""Election days for markets that state no date, or only a year end. The table is ``docs/model/election_dates.csv``: dates only, each with
its source, never a result.

Columns: ``country, state, kind, date, known_from, match, source_url``. ``known_from`` is the day from which the election day was public
(snap elections, by-elections; empty = fixed by law long before). No row is made before that day. ``match`` is a pattern for the event
title; a row with one is tried before the plain rows for a US state.
"""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path
from typing import Optional

TABLE = Path(__file__).resolve().parents[3] / "docs" / "model" / "election_dates.csv"
_POSTAL = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado", "CT": "Connecticut",
           "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
           "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
           "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
           "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
           "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
           "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
           "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
_NAMES = sorted(_POSTAL.values(), key=len, reverse=True)
_DISTRICT = re.compile(r"\b(" + "|".join(_POSTAL) + r")-?(?:\d{1,2}|AL)\b")
# These hang on somebody's decision or on a count over many races, not on one election day.
_NOT_A_DAY = re.compile(r"\bannounce|\brun for\b|\bwho will run\b|\bsnap election\b(?!.*winner)|\bswitch\b|\brallies\b|\bnext (?:head|.*secretary|.*chancellor)|"
                        r"\bpoll\b|\bcombo\b|\boutcome\b|\bcoalition|part of the next|\bpolls\b|\bad spend|spent on|\bcall the\b|\bwhen will\b|"
                        r"\bgovernment of\b|\bdebate", re.I)
_PRIMARY = re.compile(r"\bprimar(?:y|ies)\b|\bnominee\b|\bnomination\b|\bwho will advance\b", re.I)
_RUNOFF = re.compile(r"\brun-?off\b", re.I)
_GENERAL = re.compile(r"\bhouse (?:winner|race|election)|\bsenate (?:winner|race|election)|\bgovernor (?:winner|race|election)|\bgeneral election\b|"
                      r"\bvote percent\b|\bmargin of victory\b|\bturnout\b|\bstate (?:senate|house|assembly)\b|\bballot measures?\b|"
                      r"\bwhich counties\b|\bmidterm|\blose re-?election\b|\bgovernorship\b|\bmayoral election winner\b|\bvote to\b", re.I)
_ODD = re.compile(r"\bspecial\b|\bby-election\b|\b(?:first|1st) round\b", re.I)


class ElectionDates:
    def __init__(self, path=TABLE):
        with open(path, encoding="utf-8", newline="") as f:
            self.rows = [{**r, "date": date.fromisoformat(r["date"]), "known_from": date.fromisoformat(r["known_from"]) if r["known_from"] else None,
                          "match": re.compile(r["match"], re.I) if r["match"] else None} for r in csv.DictReader(f)]

    def look_up(self, text: str, year: Optional[int]) -> Optional[dict]:
        if _NOT_A_DAY.search(text):
            return None
        runoff, primary = bool(_RUNOFF.search(text)), bool(_PRIMARY.search(text))
        for r in self.rows:
            if r["match"] and r["match"].search(text) and ("runoff" in r["kind"]) == runoff:
                if "primary" in r["kind"] and not (primary or "Los Angeles" in text):
                    continue
                return r
        m = _DISTRICT.search(text)
        state = _POSTAL[m[1]] if m else next((n for n in _NAMES if re.search(rf"\b{n}\b", text)), None)
        if state == "Virginia" and "West Virginia" in text:
            state = "West Virginia"
        kind = "runoff" if runoff else "primary" if primary else "general" if _GENERAL.search(text) else None
        if kind is None or _ODD.search(text) and not primary:
            return None
        for r in self.rows:
            if r["match"] or r["country"] != "US" or r["kind"] != kind:
                continue
            if kind == "general":
                if state and r["date"].year == (year or 2026):
                    return r
            elif state and r["state"] == state and year in (None, 2026) and not (state == "Alabama" and re.search(r"\bAL-0?[1267]\b", text)):
                return r
        return None

    def resolve(self, ev, title: str, stated: Optional[date], source: Optional[str]) -> tuple[Optional[date], Optional[date]]:
        """(deadline, known_from). The table is used when the wording gives no day of its own."""
        no_day = stated is None or source in ("ticker", "ticker_release", "election_year") or (stated.month, stated.day) in ((12, 31), (1, 1), (1, 3))
        if not no_day:
            return stated, None
        text = f"{ev.title} | {title}"
        years = set(re.findall(r"\b(20[23]\d)\b", ev.title)) or set(re.findall(r"\b(20[23]\d)\b", title))
        code = re.search(r"-(2[5-9])(?:\D|$)|(2[5-9])$", ev.id)
        year = int(min(years)) if len(years) == 1 else 2000 + int(code[1] or code[2]) if code else None
        r = self.look_up(text, year)
        return (r["date"], r["known_from"]) if r else (stated, None)
