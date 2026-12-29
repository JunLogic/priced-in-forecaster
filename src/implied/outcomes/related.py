"""Prices of other questions: TF-IDF word overlap on title and event title, at most five, one per event.

Barred: the question's own event, any market linked to it (twin, same situation, same named person, same US presidential race, same
deadline day in economics, markets and weather, same election day in one country), and everything in its cluster. The own price of a
question is never shown (training plan, section 3).
"""

from __future__ import annotations

from datetime import date

import numpy as np

from ..method.bank import twins as T
from . import rules as R
from .links import UnitIndex, _strike, _strikes_ok, country, named_links
from .select import Pick
from .source import World

FIT_BEFORE = R.ts("2026-07-01")
MIN_SIMILARITY, MOST = 0.25, 5


class Related:
    """Fitted once per build on wordings of markets that opened before 1 July 2026 (no outcome or price goes in)."""

    def __init__(self, w: World, index: UnitIndex = None, vectorizer=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        has = np.diff(w.price_at) > 0
        self.markets = np.array([i for i in np.flatnonzero(has) if w.ids[i].startswith("kalshi:")], dtype=np.int64)
        self.text = {int(i): f"{w.question(int(i))} {w.events[w.ev[i]].title}" for i in self.markets}
        if vectorizer is None:
            docs = sorted({self.text[int(i)] for i in self.markets if w.opened[i] < FIT_BEFORE})
            vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, token_pattern=r"(?u)\b[A-Za-z][\w&'-]+\b")
            vectorizer.fit(docs or ["none none"])
        self.vectorizer = vectorizer
        self.x = vectorizer.transform([self.text[int(i)] for i in self.markets]).tocsr()
        self.index = index or UnitIndex(w.units)
        self.named = named_links(w, self.index)
        self.strike = _strike(w.floor, w.cap)
        self._pair: dict = {}
        self._places: dict = {}

    def cut_to(self, w: World) -> None:
        """Keep only the markets that have a price in ``w`` (a truncated world). For the rebuild check."""
        has = np.diff(w.price_at)[self.markets] > 0
        self.markets, self.x = self.markets[has], self.x[np.flatnonzero(has)]

    def _units(self, a: int, b: int) -> tuple:
        """(twin wording?, same situation?) of two units, cached."""
        key = (min(a, b), max(a, b))
        if key not in self._pair:
            got = [x for x in self.index.pairs(np.array([key[0]]), np.array([key[1]]))] or [x for x in self.index.pairs(np.array([key[1]]), np.array([key[0]]))]
            self._pair[key] = (got[0][2], got[0][3]) if got else (False, False)
        return self._pair[key]

    def _place(self, w, k):
        if k not in self._places:
            self._places[k] = country(w, k)
        return self._places[k]

    def barred(self, w: World, p: Pick, j: int, cluster: dict) -> bool:
        """Would market j give the question away?"""
        k, m, i = p.event, int(w.ev[j]), p.market
        if k == m or (m in cluster and cluster[m] == cluster.get(k)) or self.named[k] & self.named[m]:
            return True
        a, b = w.events[k], w.events[m]
        if a.topic == b.topic and w.deadline[j] == p.deadline.toordinal() and (
                a.topic in R.SAME_DAY_TOPICS or a.topic == "elections" and self._place(w, k) == self._place(w, m)):
            return True
        twin, near = self._units(int(w.unit[i]), int(w.unit[j]))
        if not (twin or near):
            return False
        close = not w.deadline[j] or abs(int(w.deadline[j]) - p.deadline.toordinal()) <= T.TWIN_DAYS
        return close and bool(near or _strikes_ok(self.strike[i], self.strike[[j]])[0])

    def find(self, w: World, p: Pick, t: int, cluster: dict, max_age: int = 7 * R.DAY) -> list[dict]:
        q = self.vectorizer.transform([f"{w.question(p.market)} {w.events[p.event].title}"])
        sim = np.asarray((self.x @ q.T).todense()).ravel()
        cand = np.flatnonzero(sim >= MIN_SIMILARITY)
        at = R.ts(p.as_of)
        cand = [c for c in cand if w.open_at(self.markets[c], at)]
        out, seen = [], set()
        for c in sorted(cand, key=lambda c: (-round(float(sim[c]), 6), R.h("related", w.ids[self.markets[c]]))):
            j = int(self.markets[c])
            if w.ev[j] in seen:
                continue
            price = w.last_price(j, t, max_age)
            if price is None or self.barred(w, p, j, cluster):
                continue
            seen.add(w.ev[j])
            out.append({"market_id": w.ids[j], "event_id": w.events[w.ev[j]].id, "question": w.question(j), "price": round(price[0], 4),
                        "similarity": round(float(sim[c]), 4), "known_at": price[1]})
            if len(out) == MOST:
                break
        return out
