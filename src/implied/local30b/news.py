"""At most ten dated headlines a question, first seen in the 60 days before the snapshot.

Two public-news indexes are read as one, both opened read-only: the newest complete index of the live experiment's refresh (from 1 January 2026) and
the daily index of ``skill_data`` for the days after it. The rule for a relevant headline is the dataset's own (``relevance-v2``), one a site.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import urlsplit

import numpy as np

from ..news.fastsearch import FastIndex
from ..news.relevance_v2 import relevant_v2
from ..news.textnorm import key_terms
from ..outcomes import rules as R
from ..outcomes.facts import HEADLINE_CHARS
from . import DAY

DAYS, MOST, TOP = 60, 10, 80
SNAPSHOTS = Path("E:/priced-in-pc/ccnews/snapshots")


class Part(FastIndex):
    """One index, cut to ``lo <= first_seen < hi``."""

    def __init__(self, path, lo: int, hi: int):
        con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        got = con.execute("SELECT id, first_seen, dl FROM docs WHERE first_seen >= ? AND first_seen < ? ORDER BY id", (lo, hi)).fetchall()
        super().__init__(con, tuple(np.array(got, dtype=np.int64).reshape(-1, 3).T))
        self.lo, self.hi = lo, hi


class News:
    def __init__(self, parts: Sequence[tuple], as_of: int):
        """``parts``: (index file, covered from, covered until), epoch seconds. They must cover all 60 days but the last six hours."""
        lo, at, self.as_of, self.parts, self.used = as_of - DAYS * DAY, as_of - DAYS * DAY, as_of, [], []
        for path, start, end in sorted(parts, key=lambda x: x[2]):
            end = min(end, as_of)
            if end <= at:
                continue
            if start > at:
                raise SystemExit(f"no headlines from {R.day_of(at)} to {R.day_of(start)}: the evidence would have a hole")
            self.parts.append(Part(path, max(at, lo), end))
            self.used.append({"index": str(path), "from": at, "until": end})
            at = end
        if at < as_of - 6 * 3600:
            raise SystemExit(f"the headlines end at {datetime.fromtimestamp(at, timezone.utc):%Y-%m-%d %H:%M}: too old for this snapshot")

    def headlines(self, question: str, refuse: Callable[[str], bool] = lambda title: False) -> tuple[list, int]:
        """(headlines, newest first; how many ``refuse`` threw out). ``refuse``: a title that shows odds or a price on the question."""
        terms = list(dict.fromkeys(key_terms(question)))
        found, df = [], {}
        for part in self.parts:
            hits, info = part.search(terms, datetime.fromtimestamp(part.hi, timezone.utc), TOP)
            for t, n in info["df"].items():
                df[t] = df.get(t, 0) + n
            found += list(zip(hits, info["title_terms"]))
        found.sort(key=lambda x: (-x[0].score, x[0].first_seen, x[0].url))
        best, sites, thrown = [], set(), 0
        for hit, in_title in found:
            title, site = R.clean(hit.title)[:HEADLINE_CHARS].rstrip(), urlsplit(hit.url).netloc.lower().removeprefix("www.")
            if not title or site in sites or title.lower() in {x["title"].lower() for x in best} or not relevant_v2(terms, in_title, hit.matched_core, df):
                continue
            if refuse(title):
                thrown += 1
                continue
            sites.add(site)
            best.append({"title": title, "site": site, "url": hit.url, "known_at": int(datetime.fromisoformat(hit.first_seen.replace("Z", "+00:00")).timestamp())})
            if len(best) == MOST:
                break
        return sorted(best, key=lambda x: (-x["known_at"], x["url"])), thrown


def newest_parts(snap, snapshots: Path = SNAPSHOTS) -> list[tuple]:
    """The two indexes to read for this snapshot: only finished ones."""
    ts = lambda s: int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
    parts = []
    for p in sorted(Path(snapshots).glob("refresh-*/snapshot.json"), reverse=True):
        if (p.parent / "index.sqlite").is_file():
            con = sqlite3.connect((p.parent / "index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
            lo, hi = con.execute("SELECT min(first_seen), max(first_seen) FROM docs").fetchone()
            con.close()
            if hi < snap.as_of:
                parts.append((p.parent / "index.sqlite", lo, hi + 1))
                break
    if snap.news:
        parts.append((Path(snap.news["index"]), ts(snap.news["covered_from"]), ts(snap.news["covered_until"])))
    return parts
