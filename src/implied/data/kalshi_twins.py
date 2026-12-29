"""K3 twin and situation-cluster rules between Kalshi events and Polymarket events.

The tokenizer, TF-IDF weighting and cosine are those of ``scripts/kalshi_scope/analyze.py`` (kalshi-scope
``5c3fc16``, ``docs/build/KALSHI_SCOPE.md`` K2 and K3), moved here and vectorised so that they run over every event.

* **K3 twin:** title cosine >= 0.5, activity overlap >= 1 day, dates within 45 days.
* **Situation cluster** (K2 step 3): union-find, linking two events with cosine >= 0.5 and dates within 45 days.

The one change from K3 is the date (D-56 item 4): an event's latest *stated* deadline, never Kalshi's
``close_time``. Callers pass the dates in; this module reads no database.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import numpy as np

__all__ = ["TWIN_SIM", "TWIN_DAYS", "DAY", "Event", "toks", "tfidf", "pairs_above", "k3_match", "situation_clusters"]

DAY = 86400
TWIN_SIM = 0.50
TWIN_DAYS = 45
STOP = set("the a an of in on at to for by will be is are what who which how many much than more less with "
           "and or from before after end this that does do 2025 2026 2027 2028 above below between over under "
           "yes no market price".split())


def toks(s: str) -> list[str]:
    s = re.sub(r"[^a-z0-9%$. ]", " ", (s or "").lower())
    return [t.strip(".") for t in s.split() if t.strip(".") and t.strip(".") not in STOP and len(t.strip(".")) > 1]


def tfidf(texts: Sequence[str]):
    """Unit rows of ``(1 + log tf) * log((1 + n) / (1 + df))`` over ``texts``, as a CSR matrix."""
    from scipy.sparse import csr_matrix

    docs = [toks(t) for t in texts]
    df = Counter(t for d in docs for t in set(d))
    vocab = {t: i for i, t in enumerate(sorted(df))}
    n = len(docs)
    data, cols, ptr = [], [], [0]
    for d in docs:
        v = {t: (1 + math.log(c)) * math.log((1 + n) / (1 + df[t])) for t, c in Counter(d).items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        for t in sorted(v):
            cols.append(vocab[t])
            data.append(v[t] / norm)
        ptr.append(len(cols))
    return csr_matrix((np.array(data), np.array(cols, dtype=np.int64), np.array(ptr, dtype=np.int64)),
                      shape=(n, max(len(vocab), 1)))


def pairs_above(X, rows: Sequence[int], cols: Sequence[int], threshold: float = TWIN_SIM,
                batch: int = 500) -> Iterator[tuple[int, int, float]]:
    """``(i, j, cosine)`` for i in ``rows``, j in ``cols``, i != j, with cosine >= ``threshold``. In order."""
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    if not len(rows) or not len(cols):
        return
    right = X[cols].T.tocsr()
    for a in range(0, len(rows), batch):
        S = (X[rows[a:a + batch]] @ right).tocsr()
        S.data[S.data < threshold - 1e-12] = 0
        S.eliminate_zeros()
        S.sort_indices()
        for k in range(S.shape[0]):
            i = int(rows[a + k])
            for p in range(S.indptr[k], S.indptr[k + 1]):
                j = int(cols[S.indices[p]])
                if i != j:
                    yield i, j, float(S.data[p])


@dataclass(frozen=True)
class Event:
    """One event as the rules see it. ``dates`` are epoch seconds of the stated deadline day (for Polymarket in the
    exclusion set, also ``close_time``): the 45-day test passes if any pair of dates is close enough. ``start`` and
    ``end`` bound its activity."""

    key: str
    text: str
    start: Optional[int]
    end: Optional[int]
    dates: tuple = ()
    recurring: bool = False


def _near(a: Event, b: Event) -> bool:
    return any(abs(x - y) <= TWIN_DAYS * DAY for x in a.dates for y in b.dates)


def _overlap(a: Event, b: Event) -> bool:
    if None in (a.start, b.start):
        return False
    ends = [e for e in (a.end, b.end) if e is not None]  # no end known: still open
    return not ends or min(ends) - max(a.start, b.start) >= DAY


def k3_match(a: Event, b: Event, undated_ok: bool = False) -> bool:
    """Activity overlap and dates for a pair whose cosine already passed. ``undated_ok`` lets a pair in which one
    side has no date pass the date test (used only where the aim is to exclude more)."""
    if not _overlap(a, b):
        return False
    if not a.dates or not b.dates:
        return undated_ok
    return _near(a, b)


def situation_clusters(events: Sequence[Event], X) -> list[int]:
    """A cluster id per event (the smallest index in its component). Recurring and undated events stay alone."""
    parent = list(range(len(events)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linkable = [i for i, e in enumerate(events) if not e.recurring and e.dates]
    for i, j, _ in pairs_above(X, linkable, linkable):
        if i < j and _near(events[i], events[j]):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(events))]
