"""Resolved questions of the same kind: a starting point that fits the question (harness-v0.4, worklist item 3b).

    python -m implied.method.signals.same_kind --kalshi-db E:/priced-in-pc/kalshi.db --pm-db E:/priced-in-pc/pm.db

The base-rate table (``base_rate.py``) answers "how often do election markets resolve YES". This index holds the TITLES of the
same resolved markets, so that a forecast can use the few that are really alike ("does a sitting prime minister lead the
party into the next election?"). Three steps, in this order, so that nobody can pick by outcome:

1. ``search`` finds similar titles (code; an IDF-weighted word overlap, names of the question left out by the caller);
2. the model says which are the same kind of question. It sees titles only, never an outcome (``public``);
3. ``count`` reveals the outcomes of the chosen ones: one event, one vote, its vote being the YES share of its chosen markets.

The rows come from ``build_base_rates.collect``: the same filters in the same order as the table (no sports, no test-only
events (D-54), no TUNE events, nothing settled on or after 2026-12-01 (D-49)). A market counts at T only if it had settled AND
its deadline had passed before T's day. The question's own event and every pilot event are left out at query time.

The file holds outcomes in clear, so it stays outside git: ``IMPLIED_SAME_KIND`` or ``DEFAULT_FILE``. Without the file there
is no same-kind start, and the forecast falls back to the table.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

from ..bank.twins import tokens
from ..harness.home import project_path
from . import base_rate as br
from .pilot_refusal import load_refusal

__all__ = ["SCHEMA", "DEFAULT_FILE", "build", "load", "SameKind", "MIN_EVENTS", "MIN_FIRM"]

SCHEMA = "same-kind-v1"
DEFAULT_FILE = Path(os.environ.get("IMPLIED_SAME_KIND") or project_path("skill_index") / "same_kind-v1.json.gz")
MIN_EVENTS = 4   # fewer chosen events than this are no count at all
MIN_FIRM = 10    # under this the count is used but called weak
PER_EVENT = 2    # titles shown per event: an event is one vote, so more rungs of it add nothing
MIN_SIM = 0.18


def _norm_event(e: str) -> str:
    return (e or "").strip().upper()


# ------------------------------------------------------------------ building
def _titles(db, ids: Iterable[str]) -> dict:
    from .build_base_rates import _ro
    want, out = set(ids), {}
    for mid, title, raw in _ro(db).execute("SELECT id, title, raw FROM markets"):
        if mid in want:
            meta = json.loads(raw or "{}")
            out[mid] = ((title or "").strip(), (meta.get("event_title") or "").strip(), (meta.get("yes_sub_title") or "").strip())
    return out


def build(kalshi_db=None, pm_db=None, out=DEFAULT_FILE) -> dict:
    """Write the index; returns {"n", "events", "sha256", "file"}."""
    from .build_base_rates import available_day, collect, in_cohort
    obs, _ = collect(kalshi_db, pm_db)
    obs = [o for o in obs if in_cohort(o)]
    titles = {}
    for venue, db in (("kalshi", kalshi_db), ("polymarket", pm_db)):
        if db:
            titles.update(_titles(db, [o.market for o in obs if o.venue == venue]))
    rows = []
    for o in obs:
        t, ev, sub = titles[o.market]
        rows.append({"venue": o.venue, "event": o.event, "series": o.series, "title": t, "event_title": ev, "outcome_name": sub,
                     "category": o.category, "type": o.qtype, "horizon": o.horizon_days, "day": available_day(o), "yes": int(o.outcome)})
    rows.sort(key=lambda r: (r["venue"], r["event"], r["title"], r["outcome_name"]))
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = gzip.compress(json.dumps({"schema": SCHEMA, "rows": rows}, ensure_ascii=False).encode("utf-8"), mtime=0)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, p)
    return {"n": len(rows), "events": len({(r["venue"], r["event"]) for r in rows}), "file": str(p),
            "sha256": hashlib.sha256(blob).hexdigest()}


# ------------------------------------------------------------------ reading
def _wording(r: dict) -> str:
    t, ev, sub = r["title"], r["event_title"], r["outcome_name"]
    text = t if "?" in t or not ev or ev.lower() in t.lower() else f"{ev}: {t}"
    return text + (f" [{sub}]" if sub and sub.lower() not in text.lower() and sub.lower() not in ("yes", "no") else "")


class SameKind:
    def __init__(self, rows: Sequence[dict]):
        self.rows = list(rows)
        self.text = [_wording(r) for r in self.rows]
        self.toks = [frozenset(tokens(t)) for t in self.text]
        df = Counter(w for t in self.toks for w in t)
        n = max(1, len(self.rows))
        self.idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
        self.post = defaultdict(list)
        for i, t in enumerate(self.toks):
            for w in t:
                self.post[w].append(i)

    def _usable(self, as_of: str, exclude_events: Iterable[str]) -> tuple:
        before = br.day_number(br._parse_as_of(as_of).date())
        skip = {_norm_event(e) for e in exclude_events if e}
        pilot = load_refusal()
        return before, skip, pilot

    def search(self, phrases: Sequence[str], as_of: str, *, exclude_events: Iterable[str] = (), drop_words: Iterable[str] = (),
               horizon_days: Optional[float] = None, k_events: int = 24) -> list:
        """[{"id", "title", "sim", "row"}]: the most similar resolved titles, best first, at most ``PER_EVENT`` per event.
        ``drop_words``: names in the question (they would find the same people instead of the same kind of event)."""
        before, skip, pilot = self._usable(as_of, exclude_events)
        drop = set(tokens(" ".join(drop_words)))
        best: dict = {}
        for ph in phrases:
            q = set(tokens(ph)) - drop
            q = {w for w in q if w in self.idf}
            if not q:
                continue
            wq = sum(self.idf[w] for w in q)
            hits: dict = defaultdict(float)
            for w in q:
                for i in self.post[w]:
                    hits[i] += self.idf[w]
            for i, s in hits.items():
                sim = s / math.sqrt(wq * (sum(self.idf[w] for w in self.toks[i]) or 1.0))
                if sim >= MIN_SIM and sim > best.get(i, 0.0):
                    best[i] = sim
        per, events, out, seen = Counter(), [], [], set()
        for i in sorted(best, key=lambda i: (-self._rank(best[i], i, horizon_days), i)):
            r = self.rows[i]
            ev = (r["venue"], r["event"])
            if r["day"] >= before or _norm_event(r["event"]) in skip or per[ev] >= PER_EVENT or \
                    (r["venue"] == "kalshi" and pilot.hits(r["event"])):
                continue
            key = " ".join(sorted(self.toks[i]))
            if (ev, key) in seen:  # two rungs of one ladder read the same
                continue
            if ev not in events:
                if len(events) >= k_events:
                    continue
                events.append(ev)
            seen.add((ev, key))
            per[ev] += 1
            out.append({"id": f"r{len(out) + 1}", "title": self.text[i][:180], "days_open": r["horizon"],
                        "sim": round(best[i], 4), "row": i})
        return out

    def _rank(self, sim: float, i: int, horizon: Optional[float]) -> float:
        """Similar time left counts a little: up to 15% less for a very different horizon."""
        if not horizon:
            return sim
        gap = abs(math.log((self.rows[i]["horizon"] + 7) / (float(horizon) + 7)))
        return sim * (1 - 0.05 * min(3.0, gap))

    def count(self, chosen: Sequence[dict], opposite: Sequence[dict] = ()) -> dict:
        """{"n", "k", "n_events", "event_votes", "p", "lo", "hi", "weak"} of the chosen hits (``search`` items). ``opposite``:
        hits that ask the reverse (their NO counts as a YES). One event is one vote."""
        votes = defaultdict(list)
        for h, flip in [(h, False) for h in chosen] + [(h, True) for h in opposite]:
            r = self.rows[h["row"]]
            votes[(r["venue"], r["event"])].append(1 - r["yes"] if flip else r["yes"])
        n, k, ne = sum(map(len, votes.values())), sum(map(sum, votes.values())), len(votes)
        v = sum(sum(x) / len(x) for x in votes.values())
        ci = br.wilson(v, ne) if ne else None
        return {"n": n, "k": k, "n_events": ne, "event_votes": round(v, 6), "p": round((v + 1) / (ne + 2), 6) if ne else None,
                "lo": round(ci[0], 6) if ci else None, "hi": round(ci[1], 6) if ci else None, "weak": ne < MIN_FIRM,
                "enough": ne >= MIN_EVENTS}


@lru_cache(maxsize=2)
def _load(path: str, stamp: tuple) -> SameKind:
    d = json.loads(gzip.decompress(Path(path).read_bytes()))
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r}, this code reads {SCHEMA!r}")
    return SameKind(d["rows"])


def load(path=None) -> Optional[SameKind]:
    """The index, or None when the file is not there."""
    p = Path(path or DEFAULT_FILE)
    if not p.is_file():
        return None
    s = p.stat()
    return _load(str(p), (s.st_mtime_ns, s.st_size))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kalshi-db", required=True)
    ap.add_argument("--pm-db", required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_FILE)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.kalshi_db, a.pm_db, a.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
