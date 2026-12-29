"""Which events, markets and dates become rows (DATASET_SPEC section 3).

Nothing here reads an outcome (only whether there is one, and when it came), a price, or the market's own closing time, except for
"was it open on that date?". Every choice between equals is made by hash.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import numpy as np

from . import rules as R
from .links import clusters
from .source import NUMERIC, STRIKES, World

_NUMERIC = frozenset(STRIKES.index(s) for s in NUMERIC)


@dataclass(frozen=True)
class Pick:
    """One row to build."""
    market: int
    event: int
    split: str
    as_of: date
    deadline: date
    bucket: int


def pool(w: World, markets: list) -> list:
    """The markets a question may be picked from: all of them, or the middle half of a numeric ladder in strike order."""
    ladder = [i for i in markets if int(w.strike[i]) in _NUMERIC and not (np.isnan(w.floor[i]) and np.isnan(w.cap[i]))]
    if len(ladder) < 2 or len(ladder) < len(markets) * 0.8:
        return markets
    def strike(i):
        f, c = w.floor[i], w.cap[i]
        return (f if not np.isnan(f) else c, c if not np.isnan(c) else f, w.ids[i])
    ladder.sort(key=strike)
    return [ladder[j] for j in R.middle_half(len(ladder))]


def pick_markets(w: World, group: list, as_of: date, n: int, kept: list) -> list:
    """Up to ``n`` markets open at as_of. ``kept``: those of the event's earlier dates, which stay if they are still open."""
    t = R.ts(as_of)
    is_open = [i for i in group if w.opened[i] + R.DAY <= t and w.open_at(i, t)]
    out = [i for i in kept if i in is_open][:n]
    for i in sorted(pool(w, is_open), key=lambda i: R.h("market", w.ids[i])):
        if len(out) >= n:
            break
        if i not in out:
            out.append(i)
    return out


def event_rows(w: World, k: int, funnel: dict) -> list[Pick]:
    """The rows of one event, or [] with the reason counted."""
    e = w.events[k]
    groups, late, dated = defaultdict(list), Counter(), False
    planned = {}
    for d in sorted({int(w.deadline[i]) for i in e.markets if w.deadline[i]}):
        dated = True
        dl = date.fromordinal(d)
        s = R.split_of(dl)
        if s is None or (e.venue == "polymarket" and s.name != "train"):
            continue
        every = [i for i in e.markets if w.deadline[i] == d]
        first = s.first if e.known_from is None else max(s.first, e.known_from + timedelta(days=1))
        dates = R.planned_dates(e.id, dl, int(min(w.opened[i] for i in every)), first)
        if not dates:
            continue
        planned[d] = (s, dates)
        for i in every:
            if w.outcome[i] in (0, 1) and w.settled[i] < s.settled_before:
                groups[d].append(i)
            else:
                late[s.name] += 1
    if not planned:
        funnel["no stated deadline" if not dated else "deadline or opening does not fit a split"].append((None, e.topic, k))
        return []
    last = max((planned[d][0].name for d in planned), key=[s.name for s in R.SPLITS].index)
    if not groups:
        funnel["not settled yes or no by the split's limit"].append((last, e.topic, k))
        return []
    order = [s.name for s in R.SPLITS]
    name = max((planned[d][0].name for d in groups), key=order.index)                       # the later split wins
    d = min((d for d in groups if planned[d][0].name == name), key=lambda d: R.h("deadline", f"{e.id}|{d}"))
    split, dates = planned[d]
    out, kept = [], []
    for b, day in sorted(dates.items(), key=lambda x: x[1]):
        got = pick_markets(w, groups[d], day, split.markets_per_event, kept)
        kept = kept + [i for i in got if i not in kept]
        out += [Pick(i, k, split.name, day, date.fromordinal(d), b) for i in got]
    if not out:
        funnel["no longer open on any planned date"].append((split.name, e.topic, k))
    return out


def _cap(order: list, limit: int, key) -> tuple[list, list]:
    seen, keep, drop = Counter(), [], []
    for k in order:
        seen[key(k)] += 1
        (keep if seen[key(k)] <= limit else drop).append(k)
    return keep, drop


def choose(w: World, log=print, cluster_rule: str = "plan") -> tuple[dict, dict, dict]:
    """({event: [Pick]}, {event: cluster id}, funnel). The funnel lists (split, topic, event) for every drop, in order."""
    funnel: dict = defaultdict(list)
    rows: dict = {}
    for k, e in enumerate(w.events):
        if e.banned:
            funnel["linked to an excluded event" if e.banned.startswith("twin") else e.banned].append((None, e.topic, k))
        elif e.dropped:
            funnel[e.dropped].append((None, e.topic, k))
        elif got := event_rows(w, k, funnel):
            rows[k] = got
    split = {k: r[0].split for k, r in rows.items()}
    day = {k: r[0].deadline for k, r in rows.items()}
    topic = {k: w.events[k].topic for k in rows}
    stages = {"usable rows": Counter(split.values())}
    order = sorted(rows, key=lambda k: R.h("event", w.events[k].id))

    def drop(why, ks):
        for k in ks:
            funnel[why].append((split[k], topic[k], k))
            rows.pop(k)

    month = lambda k: (w.events[k].venue, w.events[k].series, day[k].year, day[k].month)
    _, out = _cap([k for k in order if w.events[k].recurring], 1, month)
    drop("recurring series: one event a month (D-49)", out)
    _, out = _cap([k for k in order if k in rows and not w.events[k].recurring], 4, month)
    drop("other series: at most four events a month", out)
    stages["after the series rule"] = Counter(split[k] for k in rows)

    group = clusters(w, {k: sorted({p.market for p in r}) for k, r in rows.items()}, day, topic, cluster_rule)
    names = [s.name for s in R.SPLITS]
    latest = {}
    for k in rows:
        latest[group[k]] = max(latest.get(group[k], 0), names.index(split[k]))
    drop("cluster also in a later split", [k for k in list(rows) if names.index(split[k]) < latest[group[k]]])
    stages["after the cluster rule"] = Counter(split[k] for k in rows)

    for s in names:
        while True:
            mine = [k for k in order if k in rows and split[k] == s]
            before = len(mine)
            mine, out = _cap(mine, max(R.CLUSTER_FREE, int(R.CLUSTER_CAP * len(mine))), lambda k: group[k])
            drop("cluster cap (2%)", out)
            for t, share in R.TOPIC_CAP.items():
                here = [k for k in mine if topic[k] == t]
                limit = int(share / (1 - share) * (len(mine) - len(here)))
                if len(here) > limit:
                    gone = set(here[limit:])
                    drop(f"topic cap ({t} {share:.0%})", here[limit:])
                    mine = [k for k in mine if k not in gone]
            if len(mine) == before:
                break
    stages["after the caps"] = Counter(split[k] for k in rows)
    w.funnel["stages"] = {a: dict(b) for a, b in stages.items()}
    log(str(w.funnel["stages"]))
    return rows, {k: group[k] for k in rows}, dict(funnel)


def primary(w: World, picks: list, row_id) -> Optional[Pick]:
    """The event's one official row, by hash."""
    return min(picks, key=lambda p: R.h("primary", row_id(p)))
