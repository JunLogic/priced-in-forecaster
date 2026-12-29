"""What a row shows, and when each part of it became known (DATASET_SPEC sections 5 and 6).

One rule: every fact has ``known_at`` before ``as_of`` (``<=`` for prices). ``Builder.row`` checks that at the end and raises
:class:`~implied.outcomes.rules.LeakError` otherwise. ``time_filter=False`` switches the filters (and that check) off. It exists for the
leak tests only: a planted future fact must then change the row, or the test would prove nothing.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Optional

import numpy as np

from . import rules as R
from .select import Pick, pool
from .source import STRIKES, World

RESULTS, RELATED_MAX, HEADLINES_MAX, RULES_CHARS, HEADLINE_CHARS = 6, 5, 5, 600, 140
SYSTEM_DIRECT = ("You estimate how likely it is that a question resolves YES. Use only the message below. Everything in it was known on the "
                 "date shown. Do not use knowledge of later events. Will it resolve YES? Answer with one word: Yes or No.")
SYSTEM_REASONED = ("You estimate how likely it is that a question resolves YES. Use only the message below. Everything in it was known on the "
                   "date shown. Do not use knowledge of later events. Reason in at most four short sentences. Then write a last line exactly "
                   "like this: Probability: 0.37")
_VALUE = re.compile(r"^\s*(?P<neg>[-−])?\s*\$?\s*(?P<n>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(?:%|percent|bps|K|M|B|million|billion|trillion|thousand)?\s*$", re.I)


def number(value) -> Optional[float]:
    """The settled value as a number, or None if it is words, a range or a date."""
    m = _VALUE.match(str(value or "").replace("$-", "-$"))
    return None if m is None else float(m["n"].replace(",", "")) * (-1 if m["neg"] else 1)


def fmt(x: float) -> str:
    s = f"{x:,.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def meets(kind: str, floor: float, cap: float, x: float) -> Optional[bool]:
    """Would the result x resolve this condition YES? "Above" is not "at least"."""
    if kind == "greater":
        return None if math.isnan(floor) else x > floor
    if kind == "greater_or_equal":
        return None if math.isnan(floor) else x >= floor
    if kind == "less":
        return None if math.isnan(cap) else x < cap
    if kind == "less_or_equal":
        return None if math.isnan(cap) else x <= cap
    if kind == "between":
        return None if math.isnan(floor) or math.isnan(cap) else floor <= x <= cap
    return None


def condition(kind: str, floor: float, cap: float) -> Optional[str]:
    if meets(kind, floor, cap, 0.0) is None:
        return None
    return {"greater": f"above {fmt(floor)}", "greater_or_equal": f"at least {fmt(floor)}", "less": f"below {fmt(cap)}",
            "less_or_equal": f"at most {fmt(cap)}", "between": f"from {fmt(floor)} to {fmt(cap)}"}[kind]


def distance(kind: str, floor: float, cap: float, x: float) -> float:
    """How far x is from the line, positive on the YES side. For a range: from its nearer edge."""
    if kind.startswith("greater"):
        return x - floor
    if kind.startswith("less"):
        return cap - x
    return min(x - floor, cap - x)


def logit(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def _plain(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


_BY = re.compile(r"\b(?:before|by|until|no later than)\b", re.I)


class Earlier:
    """Past questions, as they were known at a given moment. Built from allowed events only."""

    def __init__(self, w: World):
        self.w = w
        self.by_series = defaultdict(list)
        cells = []                               # (topic, bucket, series-month key, hash, known_at, deadline ordinal, share, n)
        self.known: dict = {}
        for k, e in enumerate(w.events):
            if e.banned or e.dropped or not e.markets:
                continue
            groups = defaultdict(list)
            for i in e.markets:
                if w.deadline[i]:
                    groups[int(w.deadline[i])].append(i)
            if not groups:
                continue
            known = int(max(w.settled[i] for i in e.markets))        # every market of the event has a result
            if known < R.NEVER:
                self.known[k] = known
                self.by_series[(e.venue, e.series)].append(k)
            d = min(groups, key=lambda d: R.h("deadline", f"{e.id}|{d}"))
            g = groups[d]
            known = int(max(w.settled[i] for i in g))
            if known >= R.NEVER:
                continue
            for b, day in R.planned_dates(e.id, date.fromordinal(d), int(min(w.opened[i] for i in g))).items():
                t = R.ts(day)
                live = [i for i in g if w.opened[i] + R.DAY <= t and w.open_at(i, t)]
                ys = [int(w.outcome[i]) for i in pool(w, live) if w.outcome[i] >= 0]
                if ys:
                    dl = date.fromordinal(d)
                    cells.append((e.topic, b, (e.venue, e.series, dl.year, dl.month), R.h("event", e.id), known, d, sum(ys) / len(ys), len(ys),
                                  1 if e.recurring else 4, k))
        cells.sort(key=lambda c: (str(c[2]), c[3], c[1]))
        self.topic = np.array([R.TOPICS.index(c[0]) for c in cells], dtype=np.int64)
        self.bucket = np.array([c[1] for c in cells], dtype=np.int64)
        self.value = {k: self._value(k) for k in self.known}
        self._rates: dict = {}
        names = {}
        self.month = np.array([names.setdefault(c[2], len(names)) for c in cells], dtype=np.int64)
        self.cell_known = np.array([c[4] for c in cells], dtype=np.int64)
        self.cell_deadline = np.array([c[5] for c in cells], dtype=np.int64)
        self.share = np.array([c[6] for c in cells], dtype=float)
        self.count = np.array([c[7] for c in cells], dtype=np.int64)
        self.limit = np.array([c[8] for c in cells], dtype=np.int64)
        self.cell_event = np.array([c[9] for c in cells], dtype=np.int64)

    def _value(self, k: int) -> Optional[float]:
        """The event's result as a number, if all its markets name the same one and it explains how each of them was settled. (A value in
        other units than the strikes, "215K" against 215000, fails that test and is not shown.)"""
        w, x = self.w, None
        for m in w.events[k].markets:
            if w.outcome[m] < 0:
                continue
            v = number(w.value[m])
            if v is None or (x is not None and v != x):
                return None
            x = v
            y = meets(STRIKES[w.strike[m]], float(w.floor[m]), float(w.cap[m]), v)
            if y is not None and y != bool(w.outcome[m]):
                return None
        return x

    def usable(self, k: int, t: int) -> bool:
        """All results of the event known before t, and its last deadline over."""
        return self.known.get(k, R.NEVER) < t and max(int(self.w.deadline[i]) for i in self.w.events[k].markets) < R.day_of(min(t, R.CUTOFF)).toordinal()

    def series(self, k: int, t: int) -> list:
        """Earlier events of the same series, newest first. The question's own event cannot be among them: its market is open at t, so its
        result comes later. ``check_known`` makes sure."""
        e = self.w.events[k]
        out = [j for j in self.by_series[(e.venue, e.series)] if self.known[j] < t]
        return sorted(out, key=lambda j: (-self.known[j], self.w.events[j].id))

    def share_of(self, k: int) -> Optional[tuple]:
        ys = [int(self.w.outcome[i]) for i in pool(self.w, self.w.events[k].markets) if self.w.outcome[i] >= 0]
        return (sum(ys) / len(ys), len(ys)) if ys else None

    def topic_rate(self, topic: str, bucket: int, t: int) -> dict:
        """The rate among comparable questions: one event per recurring series and month, at most four of another series (the rule that also
        chooses our rows), each asked on its own planned date in the same horizon bucket. Only events settled, and over, before t."""
        key = (topic, bucket, t)
        if key not in self._rates:
            today = R.day_of(min(t, R.CUTOFF)).toordinal()
            fine = (self.cell_known < t) & (self.cell_deadline < today)
            tid = R.TOPICS.index(topic)
            for level, mask in (("topic and time left", fine & (self.topic == tid) & (self.bucket == bucket)), ("topic", fine & (self.topic == tid)),
                                ("all", fine)):
                at = self._thin(np.flatnonzero(mask))
                events = np.unique(self.cell_event[at])
                if len(events) >= 3 or level == "all":
                    break
            k = sum(float(self.share[at][self.cell_event[at] == e].mean()) for e in events)
            self._rates[key] = {"level": level, "events": len(events), "yes": round(k, 6), "rate": round((k + 1) / (len(events) + 2), 6),
                                "questions": int(sum(self.count[at][self.cell_event[at] == e].max() for e in events)),
                                "known_at": int(self.cell_known[at].max()) if len(at) else 0}
        return dict(self._rates[key])

    def _thin(self, at: np.ndarray) -> np.ndarray:
        """At most ``limit`` events of one series and month, the first ones by hash. Cells are sorted by series-month, then hash."""
        if not len(at):
            return at
        month, event = self.month[at], self.cell_event[at]
        new_event = np.r_[True, (month[1:] != month[:-1]) | (event[1:] != event[:-1])]
        order = np.cumsum(new_event)
        first = np.r_[True, month[1:] != month[:-1]]
        base = np.maximum.accumulate(np.where(first, order, 0))
        return at[order - base < self.limit[at]]


class Builder:
    """Builds rows without headlines for one world. ``related``: a :class:`~implied.outcomes.related.Related`. Headlines are added to finished
    rows by :func:`assemble` (see ``news``), so that adding them cannot change which rows there are."""

    def __init__(self, w: World, related, cluster: dict, time_filter: bool = True, count_tokens=None):
        self.w, self.related, self.cluster, self.time_filter, self.count_tokens = w, related, cluster, time_filter, count_tokens
        self.earlier = Earlier(w)
        self.trims = defaultdict(int)

    # -- the four parts -------------------------------------------------------------------------------------------------------------

    def plain_words(self, p: Pick, t: int) -> dict:
        w, i, e = self.w, p.market, self.w.events[p.event]
        kind, floor, cap = STRIKES[w.strike[i]], float(w.floor[i]), float(w.cap[i])
        out = {"condition": condition(kind, floor, cap), "results": [], "same_name": None, "outcomes": None}
        past = self.earlier.series(p.event, t)
        if out["condition"]:
            for j in past:
                x = self.earlier.value[j]
                if x is not None:
                    out["results"].append({"event": w.events[j].id, "value": x, "yes": meets(kind, floor, cap, x),
                                           "distance": round(distance(kind, floor, cap, x), 6), "known_at": self.earlier.known[j]})
                if len(out["results"]) == RESULTS:
                    break
        elif past:
            sub = _plain(w.sub[i])
            title = self.template(i)
            hits = []
            for j in past:
                same = [m for m in w.events[j].markets if w.outcome[m] >= 0 and (
                    _plain(w.sub[m]) == sub if sub and sub != "yes" and not _BY.search(w.sub[i]) else self.template(m) == title)]
                if len(same) == 1:
                    hits.append((int(w.outcome[same[0]]), self.earlier.known[j]))
            if hits:
                out["same_name"] = {"n": len(hits), "yes": sum(y for y, _ in hits), "latest_yes": hits[0][0], "known_at": max(k for _, k in hits)}
        if e.exclusive:
            listed = [int(w.opened[m]) for m in e.markets if w.opened[m] <= t and w.opened[m] < R.NEVER]
            if len(listed) > 1:
                out["outcomes"] = {"n": len(listed), "known_at": max(listed)}
        return out

    def template(self, i: int) -> str:
        """The wording without dates and numbers: the same question asked in another month."""
        return "u%d" % self.w.unit[i]

    def text_block(self, f: dict, p: Pick) -> str:
        w, i, lines = self.w, p.market, []
        if f["condition"]:
            lines.append(f"This resolves YES if the result is {f['condition']}.")
        elif _BY.search(self.w.question(i)):
            lines.append(f"This resolves YES only if it happens by {p.deadline.isoformat()}.")
        if f["outcomes"]:
            lines.append(f"This is one of {f['outcomes']['n']} listed outcomes. Only one of them can win.")
        r = f["results"]
        if r:
            last, d = r[0], r[0]["distance"]
            edge = "that line" if STRIKES[w.strike[i]] != "between" else "the edge of that range"
            x, kind = last["value"], STRIKES[w.strike[i]]
            up = (d > 0) == (not kind.startswith("less")) if kind != "between" else x > float(w.cap[i])
            if kind == "between" and d >= 0:
                where = "inside that range"
            elif d == 0:
                where = "exactly on that line"
            else:
                where = f"{fmt(abs(d))} {'above' if up else 'below'} {edge}"
            lines.append(f"The latest earlier result was {fmt(x)} (known since {R.day_of(last['known_at'])}), which is {where}. "
                         f"It would have resolved {'YES' if last['yes'] else 'NO'}.")
            if len(r) > 1:
                lines.append(f"Of the last {len(r)} results, {sum(x['yes'] for x in r)} would have resolved YES.")
        elif f["same_name"]:
            s = f["same_name"]
            if s["n"] == 1:
                lines.append(f"The same outcome was asked about once before: it resolved {'YES' if s['yes'] else 'NO'}.")
            else:
                lines.append(f"The same outcome was asked about {s['n']} times before: {s['yes']} resolved YES. "
                             f"The latest one resolved {'YES' if s['latest_yes'] else 'NO'}.")
        else:
            lines.append("No earlier results.")
        return "IN PLAIN WORDS\n" + "\n".join("- " + x for x in lines)

    def starting_rate(self, p: Pick, t: int) -> dict:
        e = self.w.events[p.event]
        got = [(j, s) for j in self.earlier.series(p.event, t) if self.earlier.usable(j, t) and (s := self.earlier.share_of(j))]
        series = None
        if len(got) >= 3:
            k = sum(s[0] for _, s in got)
            series = {"events": len(got), "questions": sum(s[1] for _, s in got), "yes": round(k, 6), "rate": round((k + 1) / (len(got) + 2), 6),
                      "known_at": max(self.earlier.known[j] for j, _ in got)}
        return {"series": series, "topic": self.earlier.topic_rate(e.topic, p.bucket, t)}

    def text_rate(self, f: dict, p: Pick) -> str:
        lines, s, r, topic = [], f["series"], f["topic"], self.w.events[p.event].topic
        n = lambda x: f"({x['questions']:,} question{'s' if x['questions'] != 1 else ''} in {x['events']:,} event{'s' if x['events'] != 1 else ''})"
        if s:
            lines.append(f"Questions in this series that were settled before this date: {s['rate']:.0%} YES {n(s)}.")
        label = {"topic and time left": f"{TOPIC_WORDS[topic]}, {R.BUCKET_WORDS[p.bucket]}", "topic": TOPIC_WORDS[topic], "all": "all topics"}[r["level"]]
        lines.append(f"Similar questions ({label}): {r['rate']:.0%} YES {n(r)}." if r["events"] else "No similar question was settled before this date.")
        return "STARTING RATE\n" + "\n".join("- " + x for x in lines)

    # -- the row ----------------------------------------------------------------------------------------------------------------------

    def row(self, p: Pick) -> dict:
        w, i, e = self.w, p.market, self.w.events[p.event]
        as_of = R.ts(p.as_of)
        t = as_of if self.time_filter else R.CUTOFF
        words = w.words(i)
        facts = {"plain_words": self.plain_words(p, t), "starting_rate": self.starting_rate(p, t),
                 "related": self.related.find(w, p, t, self.cluster, 7 * R.DAY if self.time_filter else R.NEVER), "news": []}
        days = (p.deadline - p.as_of).days
        out = {"row_id": f"{R.VERSION}:{w.ids[i]}:{p.as_of.isoformat()}", "venue": e.venue, "market_id": w.ids[i], "event_id": e.id, "series": e.series,
               "cluster_id": self.cluster[p.event], "split": p.split, "topic": e.topic,
               "about_world": R.about_world(e.topic, f"{e.title} {w.question(i)}"), "as_of": p.as_of.isoformat(),
               "deadline": p.deadline.isoformat(), "horizon_days": days, "horizon_bucket": R.BUCKET_NAMES[p.bucket], "question": w.question(i),
               "rules_short": words["rules"][:RULES_CHARS], "facts": facts, "text_block": self.text_block(facts["plain_words"], p),
               "text_rate": self.text_rate(facts["starting_rate"], p), "features": self.features(p, facts, days)}
        assemble(out, None, self.count_tokens, self.trims)
        if self.time_filter:
            check_known(out, as_of)
            if e.id in {x["event"] for x in facts["plain_words"]["results"]} | {x["event_id"] for x in facts["related"]}:
                raise R.LeakError(f"{out['row_id']}: its own event is among its facts")
        return out

    def features(self, p: Pick, facts: dict, days: int) -> dict:
        w, e, b, s = self.w, self.w.events[p.event], facts["plain_words"], facts["starting_rate"]
        r, name = b["results"], b["same_name"]
        x = [v["value"] for v in r]
        steps = [abs(a - c) for a, c in zip(x, x[1:])]
        typical = float(np.mean(steps)) if steps and np.mean(steps) > 0 else None
        clip = lambda v: max(-5.0, min(5.0, v))
        kind, floor, cap = STRIKES[w.strike[p.market]], float(w.floor[p.market]), float(w.cap[p.market])
        life = (R.ts(p.deadline) - int(w.opened[p.market])) / R.DAY
        rel = facts["related"]
        out = {
            "series_rate_logit": logit(s["series"]["rate"]) if s["series"] else 0.0, "has_series_rate": int(bool(s["series"])),
            "topic_rate_logit": logit(s["topic"]["rate"]), "log_earlier_questions": math.log1p(s["series"]["questions"] if s["series"] else 0),
            "log_topic_events": math.log1p(s["topic"]["events"]),
            "share_yes": sum(v["yes"] for v in r) / len(r) if r else name["yes"] / name["n"] if name else 0.0,
            "latest_yes": int(r[0]["yes"]) if r else name["latest_yes"] if name else 0, "n_results": len(r) or (min(name["n"], RESULTS) if name else 0),
            "has_history": int(bool(r or name)),
            "distance_latest": clip(r[0]["distance"] / typical) if typical else 0.0,
            "distance_average": clip(distance(kind, floor, cap, float(np.mean(x))) / typical) if typical else 0.0,
            "last_change": clip((x[0] - x[1]) / typical) if typical else 0.0, "has_distance": int(bool(typical)), "numeric": int(bool(b["condition"])),
            "one_of_n": int(bool(b["outcomes"])), "log_n_outcomes": math.log(b["outcomes"]["n"]) if b["outcomes"] else 0.0,
            "log_days_left": math.log(days), "share_of_life": round(1 - days / life, 6) if life > 0 else 0.0,
            "related_logit": sum(logit(v["price"]) for v in rel) / len(rel) if rel else 0.0, "n_related": len(rel),
            "related_similarity": max((v["similarity"] for v in rel), default=0.0), "has_related": int(bool(rel)), "n_headlines": 0,
            "topic": e.topic}
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in out.items()}


NEWS_FROM = date(2026, 1, 6)
MAX_TOKENS = 1600
TOPIC_WORDS = {"politics": "politics", "elections": "elections", "economics": "economics", "world": "world affairs", "science": "science and technology",
               "companies": "companies", "markets": "financial markets", "weather": "weather", "other": "other topics"}


def pct(p: float) -> str:
    return "under 1%" if p < 0.01 else "over 99%" if p > 0.99 else f"{p:.0%}"


def text_related(f: list) -> str:
    head = "RELATED MARKETS (prices of other questions on this date)\n"
    if not f:
        return head + "- None found."
    n = len(f)
    return head + "\n".join([f"- {pct(x['price'])}: {x['question']}" for x in f]
                            + [f"- Average of {n} related price{'s' if n > 1 else ''}: {pct(sum(x['price'] for x in f) / n)}."])


def text_news(f: list, as_of: str) -> str:
    head = "HEADLINES (first seen before this date)\n"
    if date.fromisoformat(as_of) < NEWS_FROM:
        return head + "- No headline archive exists for this date."
    return head + ("\n".join(f"- {R.day_of(x['known_at'])}: {x['title']}" for x in f) if f else "- None found.")


def assemble(row: dict, news: Optional[list], count_tokens=None, trims=None) -> dict:
    """Puts the parts of a row together, in place. ``news``: headlines, or None for the version without a headline part. Over
    ``MAX_TOKENS``: headlines go first, from the end, then related markets. ``facts`` always lists everything that was found."""
    days, trims = row["horizon_days"], trims if trims is not None else defaultdict(int)
    head = (f"DATE: {row['as_of']}\nQUESTION: {row['question']}\nRULES: {row['rules_short']}\n"
            f"DEADLINE: {row['deadline']} ({days} day{'s' if days != 1 else ''} left)")

    def join(related, news, middle=True):
        parts = [head] + ([row["text_block"], row["text_rate"]] if middle else []) + [text_related(related)]
        return "\n\n".join(parts + ([] if news is None else [text_news(news, row["as_of"])]))

    def fit(related, news):
        while count_tokens and (related or news) and count_tokens(join(related, news)) > MAX_TOKENS:
            trims["headlines" if news else "related markets"] += 1
            related, news = (related, news[:-1]) if news else (related[:-1], news)
        return related, news
    row["facts"]["news"] = news or []
    row["features"]["n_headlines"] = len(news or [])
    related, shown = fit(row["facts"]["related"], news)
    row["text_related"], row["text_news"] = text_related(related), "" if shown is None else text_news(shown, row["as_of"])
    row["prompt"], row["prompt_plain"] = join(related, shown), join(related, shown, middle=False)
    row["prompt_nonews"] = join(fit(row["facts"]["related"], None)[0], None) if news is not None else row["prompt"]
    row["n_chars"] = len(row["prompt"])
    return row


def known_times(facts: dict) -> list[tuple[str, int]]:
    """Every (kind, known_at) in a row's facts."""
    out = [("results", x["known_at"]) for x in facts["plain_words"]["results"]]
    for k in ("same_name", "outcomes"):
        if facts["plain_words"][k]:
            out.append((k, facts["plain_words"][k]["known_at"]))
    for k in ("series", "topic"):
        if facts["starting_rate"][k]:
            out.append((k + " rate", facts["starting_rate"][k]["known_at"]))
    return out + [("related price", x["known_at"]) for x in facts["related"]] + [("headline", x["known_at"]) for x in facts["news"]]


def check_known(row: dict, as_of: int) -> None:
    for kind, at in known_times(row["facts"]):
        if at > as_of or (at == as_of and kind not in ("related price", "outcomes")):
            raise R.LeakError(f"{row['row_id']}: {kind} known at {at}, as_of {as_of}")
