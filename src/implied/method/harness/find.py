"""harness-v0.4: find the markets that bear on a question, and hide the ones that ask it (no model, no price).

**Search** (``search_events``). One query per sub-question, per search phrase and per named person, party, country or
organisation. Words are the project's normal ones (``bank.twins.tokens``) with one addition: "Australian" and "Australia" are
the same word. An event scores by its best query, and a little more for each further query it answers. Every listed outcome of a found
event comes along (the other possible winners are evidence too). ``offer`` turns the events into the numbered list that the
model chooses from: titles, outcomes, rules and dates, never a price or a volume.

**Hiding the answer** (45-S1, ``same_question``). A market that asks the question itself never reaches the model:

* a Kalshi ticker: the market, its twins (``market.denied_for``), and the other side of a two-outcome event;
* free text: every market that passes the project's twin rule against the question's own text (``text_twins``). The rule is
  used in full, except that a deadline further away than ``TWIN_DAYS`` is accepted when the wording is very close and the
  market is not a date ladder: "after the next election" is one question, whatever its last possible date. A second rule
  (``NAMED_TWIN``) catches other wordings of a question about a named person or party ("still be PM after the next election");
* the opposite question: the same two rules with the question's negation taken out ("someone other than X", "fail to", "lose"), because the
  price of "X wins" is one minus the answer to "X loses" (``opposite_text``);
* the model's own price-blind check (``choice.same_question``, ``choice.opposite_question``) adds to these and can never take one away.

A likeness of words is enough to HIDE a market, and for nothing else (review A6, M2: "Will the Fed cut rates in January?" was matched with a market on emergency
meetings, which then capped the forecast at 0.5%). Which market really asks the question, and so may set limits or be shown as "what the market says", is decided by the model's
check, which sees the titles of the hidden ones too (``plan.choose_prompt``), or by the ticker the user gave.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence

import numpy as np

from ..bank.families import date_cap
from ..bank.twins import TWIN_SIM, TWIN_SIM_NARROWER, _CAPITAL, _CONDITIONS, _MONTHS, _clean, _deadline_ts, tokens
from .market import _twin_index, _wording, denied_for

__all__ = ["words", "search_events", "offer", "text_twins", "same_question", "opposite_text", "MAX_EVENTS", "MAX_OUTCOMES"]

MAX_EVENTS = 18      # events offered to the model
MAX_OUTCOMES = 8     # outcomes listed per event
MAX_PER_SERIES = 2   # events of one series (monthly repeats of one question)
MIN_SCORE = 0.20
TEXT_TWIN_FAR = 0.70  # a free-text twin whose deadline is far away needs at least this title similarity
NAMED_TWIN = 0.70    # the second rule: same named outcome, and this similarity once "Australian" and "Australia" are one word
NEAREST_MIN = 0.60
DAY = 86400
_EXIT = re.compile(r"\b(?:leaves?|resigns?|steps? down|out|ousted|stops?|ceases?|departs?)\b", re.I)  # leaving office is not holding it
_BY_DATE = re.compile(r"\b(?:before|by)\b.{0,24}\b20\d\d\b", re.I)

_DEMONYMS = {w: c for c, ws in {
    "australia": "australian australians", "china": "chinese", "russia": "russian russians", "ukraine": "ukrainian",
    "israel": "israeli israelis", "iran": "iranian", "japan": "japanese", "india": "indian", "taiwan": "taiwanese",
    "germany": "german", "france": "french", "canada": "canadian", "mexico": "mexican", "brazil": "brazilian", "turkey": "turkish",
    "poland": "polish", "hungary": "hungarian", "italy": "italian", "spain": "spanish", "korea": "korean", "venezuela": "venezuelan",
    "argentina": "argentine argentinian", "zealand": "zealander", "philippine": "philippines filipino", "indonesia": "indonesian",
    "pakistan": "pakistani", "syria": "syrian", "cuba": "cuban", "colombia": "colombian", "chile": "chilean", "peru": "peruvian",
    "netherland": "dutch netherlands", "denmark": "danish", "greenland": "greenlandic", "sweden": "swedish", "norway": "norwegian",
    "finland": "finnish", "romania": "romanian", "bulgaria": "bulgarian", "greece": "greek", "egypt": "egyptian",
    "uk": "british britain", "europe": "european eu", "vietnam": "vietnamese", "thailand": "thai", "malaysia": "malaysian",
    "usa": "american americans"}.items() for w in ws.split()}
_COUNTRY = set(_DEMONYMS.values())


def sisters_of(tickers, known) -> dict:
    """{hidden market: the other markets whose names begin with its name}. "KXHUANGREFERRAL-27" is also the beginning of "KXHUANGREFERRAL-27-JAN01", and 337 markets of the
    snapshot of 22 December have such a sister; taking one for the other stopped a forecast of A5 with a false alarm."""
    out = {t: sorted((k for k in known if k != t and k.startswith(t)), key=len, reverse=True) for t in tickers}
    return {t: v for t, v in out.items() if v}


def names_ticker(ticker: str, text: str, sisters: Optional[dict] = None) -> bool:
    """Whether the text names this market, in any case and with anything around the name. Only the full names of markets that exist (``sisters_of``) are not taken for it."""
    text = text.lower()
    for k in (sisters or {}).get(ticker, []):
        text = text.replace(k.lower(), " ")
    return bool(ticker) and ticker.lower() in text


def words(text: str) -> frozenset:
    return frozenset(_DEMONYMS.get(t, t) for t in tokens(text or ""))


# ------------------------------------------------------------------ the search
def _event_index(snap) -> dict:
    """Per event: the words of its title and of its outcomes; IDF over events (built once, kept on the snapshot)."""
    ix = getattr(snap, "_find_index", None)
    if ix is not None:
        return ix
    ev, head = [], []
    for e, rows in snap.by_event.items():
        t = words(" ".join(dict.fromkeys((r.get("event_title") or r.get("market_title") or r.get("title") or "") for r in rows[:1])))
        per = [words(_wording(r)) for r in rows]
        ev.append((e, rows, t, per))
        head.append(frozenset().union(t, *per))
    df = Counter(w for t in head for w in t)
    n = max(1, len(ev))
    idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
    post = defaultdict(list)
    for i, t in enumerate(head):
        for w in t:
            post[w].append(i)
    snap._find_index = {"ev": ev, "idf": idf, "post": post}
    return snap._find_index


def _cos(q: frozenset, d: frozenset, idf: dict) -> float:
    if not q or not d:
        return 0.0
    w = lambda s: sum(idf.get(t, 0.0) for t in s)  # noqa: E731
    a, b = w(q), w(d)
    return 0.0 if a <= 0 or b <= 0 else w(q & d) / math.sqrt(a * b)


def queries_of(question_text: str, parts: Sequence[dict]) -> list:
    """[(part id, kind, text)]: the whole question, each sub-question, its search phrases, its entities."""
    out = [(None, "question", question_text)]
    for p in parts:
        if p.get("question") and p["question"] != question_text:
            out.append((p["id"], "question", p["question"]))
        out += [(p["id"], "phrase", s) for s in p.get("market_searches") or []]
        out += [(p["id"], "entity", s) for s in p.get("entities") or []]
    seen, uniq = set(), []
    for q in out:
        k = (q[0], tuple(sorted(words(q[2]))))
        if k[1] and k not in seen:
            seen.add(k)
            uniq.append(q)
    return uniq


def _entity_score(q: frozenset, d: frozenset, idf: dict) -> float:
    """A name counts only when all of it is there: "Anthony Albanese" is not "Francesca Albanese" (a country is one word)."""
    return _cos(q, d, idf) if q and q <= d else 0.0


def search_events(snap, queries: Sequence[tuple], denied: Iterable[str] = (), max_events: int = MAX_EVENTS) -> list:
    """[{"event", "score", "parts", "rows"}], best first. Denied tickers are not in ``rows``."""
    ix, no = _event_index(snap), set(denied)
    best: dict = {}
    named = frozenset().union(*[words(t) for _, k, t in queries if k == "entity"] or [frozenset()])
    for part, kind, text in queries:
        q = words(text)
        cand = Counter()
        for w in q:
            if len(ix["post"].get(w, ())) <= 0.2 * len(ix["ev"]):
                cand.update(ix["post"].get(w, ()))
        for i in cand:
            e, rows, title, per = ix["ev"][i]
            if kind == "entity":
                s = max([_entity_score(q, title, ix["idf"])] + [_entity_score(q, d, ix["idf"]) for d in per[:60]])
                s *= 0.8  # a name alone says less than the subject
            else:
                s = max([_cos(q, title, ix["idf"])] + [_cos(q, d, ix["idf"]) for d in per[:60]])
            if s > 0:
                b = best.setdefault(i, {"s": {}, "parts": set()})
                key = (kind, tuple(sorted(q)))
                b["s"][key] = max(s, b["s"].get(key, 0.0))
                if part:
                    b["parts"].add(part)
    scored = []
    for i, b in best.items():
        e, rows, title, per = ix["ev"][i]
        vals = sorted(b["s"].values(), reverse=True)
        score = vals[0] + 0.25 * sum(vals[1:4])
        if named and not (named & frozenset().union(title, *per)):
            score *= 0.5  # about nobody and nowhere in the question: "the next prime minister of Israel" for Australia
        if score >= MIN_SCORE:
            scored.append((score, e, rows, sorted(b["parts"])))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out, per_series = [], Counter()
    for score, e, rows, parts in scored:
        keep = [r for r in rows if r["ticker"] not in no]
        s = rows[0].get("series_ticker") or e
        if not keep or per_series[s] >= MAX_PER_SERIES:
            continue
        per_series[s] += 1
        out.append({"event": e, "score": round(score, 4), "parts": parts, "rows": keep})
        if len(out) >= max_events:
            break
    return out


def _pick_outcomes(rows: Sequence[dict], named: frozenset, k: int) -> list:
    """At most ``k`` outcomes: those that name someone in the question first, then evenly over a ladder, else by name. Never by
    price or volume."""
    if len(rows) <= k:
        return list(rows)
    first = [r for r in rows if words(r.get("yes_sub_title") or "") & named][:k // 2]
    rest = [r for r in rows if r not in first]
    num = [r for r in rest if r.get("floor_strike") is not None or r.get("cap_strike") is not None]
    if len(num) == len(rest):
        rest.sort(key=lambda r: float(r.get("floor_strike") if r.get("floor_strike") is not None else r.get("cap_strike")))
    room = k - len(first)
    step = len(rest) / room
    return first + [rest[int(i * step)] for i in range(room)]


def _close_date(r: dict) -> Optional[str]:
    return datetime.fromtimestamp(int(r["close_time"]), timezone.utc).strftime("%Y-%m-%d") if r.get("close_time") else None


def offer(events: Sequence[dict], named: Iterable[str] = ()) -> tuple[list, dict]:
    """(what the model sees, {id: ticker}). No ticker, price or volume in the first."""
    nm = words(" ".join(named))
    shown, ids, k = [], {}, 0
    for e in events:
        rows = _pick_outcomes(e["rows"], nm, MAX_OUTCOMES)
        outs = []
        for r in rows:
            k += 1
            i = f"c{k}"
            ids[i] = r["ticker"]
            sub = (r.get("yes_sub_title") or "").strip()
            title = (r.get("market_title") or r.get("title") or "").strip()
            outs.append({"id": i, "outcome": sub if sub.lower() not in ("", "yes", "no") else title, "asks": title[:200]})
        r0 = rows[0]
        rule = " ".join((r0.get("rules_primary") or "").split())
        d = {"event": (r0.get("event_title") or r0.get("market_title") or r0.get("title") or "").strip(),
             "closes": _close_date(r0), "rule_of_first": rule[:260], "outcomes": outs}
        if len(e["rows"]) > len(rows):
            d["more_outcomes_not_listed"] = len(e["rows"]) - len(rows)
        if all(o["asks"] == outs[0]["asks"] for o in outs):
            d["asks"] = outs[0]["asks"]
            for o in outs:
                o.pop("asks")
        shown.append(d)
    return shown, ids


# ------------------------------------------------------------------ the same question
def _vec(ix, toks: Iterable[str]) -> tuple:
    big = math.log(1 + len(ix.rows))
    idf = {t: ix.idf.get(t, big) for t in toks}
    norm = math.sqrt(sum(v * v for v in idf.values())) or 1.0
    v = np.zeros(max(len(ix._col), 1))
    for t, w in idf.items():
        if t in ix._col:
            v[ix._col[t]] = w / norm
    return v


_NEGATIONS = [(re.compile(p, re.I), r) for p, r in (
    (r"\b(?:someone|somebody|anyone|anybody|(?:a|any|another) (?:person|party|candidate|team|company|country))\s+(?:other than|else than|besides|but|except(?: for)?)\s+", ""),
    (r"\b(?:someone|somebody|anyone|anybody) else\b", ""), (r"\bfails? to\s+", ""), (r"\bwon['’]t\b", "will"), (r"\b(?:cannot|can['’]t)\b", "can"),
    (r"\b(?:not|never)\s+", ""), (r"\blose\b", "win"), (r"\bloses\b", "wins"), (r"\b(?:stop|cease)s? (?:being|to be)\b", "be"), (r"\bno longer\s+", ""))]


def opposite_text(text: str) -> Optional[str]:
    """The question without its negation, or None if it has none (or two, which cancel out)."""
    out, n = text, 0
    for pat, rep in _NEGATIONS:
        out, k = pat.subn(rep, out)
        n += k
    return " ".join(out.split()) if n == 1 else None


_NEGATED = re.compile(r"\b(?:other than|else than|besides|except|someone else|somebody else|anyone else|anybody else|fail(?:s|ed)? to|cannot|not|never|loses?|losing|no longer|stops? being)\b|n['’]t\b", re.I)


def carries_negation(row: dict) -> bool:
    """Does the market's own title already say "not", "lose" or "other than"? Then it is not the opposite of a question that says it too (re-review A6b, R1)."""
    return bool(_NEGATED.search(_own_words(row)))


def _own_words(row: dict) -> str:
    """The market's own question. The event's title only stands in when there is no other: "Which vaccines will the CDC no longer recommend?" is
    the heading over "Will the CDC end its recommendation?", and its "no longer" is not the market's (third review, S1)."""
    return " ".join(str(x) for x in (row.get("market_title") or row.get("title") or row.get("event_title"), row.get("yes_sub_title")) if x)


# A negation that code sees but cannot take out safely: "without" may be a side condition, and "remain" is the opposite of leaving only
_LOOSE = re.compile(r"\b(?:without|no(?!\.)|nobody|no one|none|neither|avoid(?:s|ed)?)\b", re.I)
_LOOSELY = [(re.compile(p, re.I), r) for p, r in (
    (r"\bwithout\s+", ""), (r"\bno (?=[a-z])", "a "), (r"\b(?:nobody|no one|none)\b", "anyone"), (r"\bneither\b", ""), (r"\bavoid(?:s|ed)?\s+", ""),
    (r"\b(is|are|was|were|has|have|had|do|does|did|would|could|should)n['’]t\b", r"\1"), (r"\b(?:(?:remain|stay|continue|survive|last)s?(?: (?:as|on as|to be))?|(?:retain|keep|hold on to|hold onto|cling to|hang on to)s?)\s+(?:(?:the|his|her|their) (?:post|job|office|role|position|seat) (?:of|as)\s+)?", "leave as "),
    (r"\bstill be\b", "leave as"))]


def loose_texts(text: str) -> list:
    """Wordings of the reverse question that may be wrong. Good enough to hide a market, never to turn a price round (third review, S2)."""
    out = []
    for pat, rep in _LOOSELY:
        t, k = pat.subn(rep, text)
        if k:
            t = " ".join(t.split())
            out += [t] + ([re.sub(r"\bleave as\b", "be out as", t)] if "leave as" in t else [])
    return out


def _negated_words(s: str) -> set:
    """What each negation is about: {"win"} for "not win", "fails to win" and "lose"; {"under"} for "not under its rule"."""
    s = re.sub(r"\b(?:lose[sd]?|losing|lost)\b", "not win", s, flags=re.I)
    out = set()
    for pat in (_NEGATED, _LOOSE):
        for m in pat.finditer(s):
            after = re.sub(r"^\W*(?:(?:the|a|an|any|be|being)\b\W*)*", "", s[m.end():], flags=re.I)
            w = re.match(r"[\w'’-]+", after)
            out.add((pat is _LOOSE, next(iter(words(w[0])), w[0].lower()) if w else ""))
    return out


def direction_unclear(text: str, row: dict) -> bool:
    """A "same question" from the model shows a price only if both ask the same way round: the same thing is negated in both or nothing is in either, and both or
    neither are about leaving. So "not acquire any territory" is not "acquire territory not under its rule" (reviews 3 and 3b). In doubt no price is shown."""
    own = _own_words(row)
    return _negated_words(text) != _negated_words(own) or bool(_EXIT.search(text)) != bool(_EXIT.search(own))


def text_twins(snap, question: dict) -> dict:
    """{ticker: similarity}: markets that ask the free-text question, by the twin rule (module docstring)."""
    ix = _twin_index(snap)
    text, rules = re.sub(r"\bPM\b", "Prime Minister", question["text"]), question.get("resolution_criteria") or ""
    text = re.sub(r"\bcandidate for (?=(?:vice )?president)|\b(?<=presidential )candidate\b", lambda m: "nominee for " if " for " in m.group(0) else "nominee", text, flags=re.I)
    text = re.sub(r"\bwin (the .{0,40}?)nomination\b", r"be \1nominee", text, flags=re.I)
    t, rl = frozenset(tokens(text)), frozenset(tokens(rules))
    if not t:
        return {}
    qw = t | rl
    proper = frozenset(tokens(" ".join(_CAPITAL.findall(_clean(text))))) - _MONTHS
    vt, vf = _vec(ix, t), _vec(ix, qw)
    sim = np.maximum.reduce([np.asarray(m @ v).ravel() for m, v in ((ix._title, vt), (ix._full, vf), (ix._both, vt), (ix._event, vt))])
    title_sim = np.maximum(np.asarray(ix._title @ vt).ravel(), np.asarray(ix._both @ vt).ravel())
    cond = tuple(bool(p.search(_clean(text))) for p in _CONDITIONS)
    when = _deadline_ts({"title": text, "rules_primary": rules, "event_ticker": "", "open_time": snap.as_of,
                         "close_time": int(datetime.fromisoformat(question["deadline"][:10]).replace(tzinfo=timezone.utc).timestamp())})
    out = {}
    from ..bank.twins import TWIN_DAYS
    leaves = bool(_EXIT.search(text))
    for j in np.flatnonzero(sim >= TWIN_SIM - 1e-9):
        j = int(j)
        if bool(_EXIT.search(_wording(ix.rows[j]))) != leaves:
            continue
        s = float(sim[j])
        row = ix.rows[j]
        if ix._conditions(j) != cond:
            continue
        if ix.name[j] and max(ix.name[j], key=lambda w: (ix.idf[w], w)) not in qw:
            continue  # a named outcome that the question does not mention
        a, b = proper - ix.words[j], ix.proper[j] - qw
        if (a and b) or ((a or b) and s < TWIN_SIM_NARROWER and title_sim[j] < TEXT_TWIN_FAR):
            continue
        d = ix._deadline(j)
        near = d is not None and when is not None and abs(d - when) <= TWIN_DAYS * DAY
        dated = bool(date_cap((row.get("yes_sub_title") or "").strip())) or bool(_BY_DATE.search(row.get("market_title") or ""))
        if not near and (dated or title_sim[j] < TEXT_TWIN_FAR):
            continue
        out[row["ticker"]] = round(s, 3)
    if not _BY_DATE.search(text):
        idf, qn = _event_index(snap)["idf"], words(text)
        for j, row in enumerate(ix.rows):
            if row["ticker"] in out or not ix.name[j] or ix._conditions(j) != cond or _BY_DATE.search(row.get("market_title") or "") \
                    or bool(_EXIT.search(_wording(row))) != leaves:
                continue
            rare = max(ix.idf[w] for w in ix.name[j])  # one of the telling words of the name: "Albanese" does without "Anthony"
            if not any(w in t for w in ix.name[j] if ix.idf[w] >= rare - 1.0) or (ix.name[j] - qw and proper - ix.words[j]):
                continue
            c = _cos(qn, words(_wording(row)), idf)
            if c >= NAMED_TWIN:
                out[row["ticker"]] = round(c, 3)
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def _closest(snap, text: str, tickers: Iterable[str]) -> Optional[str]:
    """The hidden market that the reader is shown at the very end: the closest wording, or none if even that is loose."""
    idf, q = _event_index(snap)["idf"], words(re.sub(r"\bPM\b", "Prime Minister", text))
    sim = lambda a, w: _cos(a, w, idf)  # noqa: E731
    got = []
    for t in tickers:
        w = words(_wording(snap.by_ticker[t]))
        total = sum(idf.get(x, 0.0) for x in w) or 1.0
        got.append((sim(q, w) + sum(idf.get(x, 0.0) for x in w & q) / total, sim(q, w), t))
    got.sort(key=lambda x: (-x[0], x[2]))
    return got[0][2] if got and got[0][1] >= NEAREST_MIN else None


def other_side(snap, ticker: str) -> list:
    """The other member of a two-outcome, mutually exclusive event: its price is one minus the answer."""
    row = snap.by_ticker[ticker]
    e = snap.events.get(row["event_ticker"]) or {}
    members = [m["ticker"] for m in e.get("markets") or [] if m.get("ticker")] or [r["ticker"] for r in snap.by_event[row["event_ticker"]]]
    return [t for t in members if t != ticker] if e.get("mutually_exclusive") and len(members) == 2 else []


def near_deadline(snap, ticker: str, question: dict) -> bool:
    from ..bank.twins import TWIN_DAYS
    a = _deadline_ts(snap.by_ticker[ticker])
    b = datetime.fromisoformat(question["deadline"][:10]).replace(tzinfo=timezone.utc).timestamp()
    return a is not None and abs(a - b) <= TWIN_DAYS * DAY


def same_question(snap, question: dict, target_row: Optional[dict]) -> dict:
    """{"tickers": [...], "twins": {ticker: why}, "best": the closest wording or None, "opposite": [tickers that ask the reverse]}: what code hides before the
    model sees anything. ``best`` of a free-text question is a likeness of words only, never "the market's price" (module docstring)."""
    opposite: set = set()
    if target_row is not None:
        d = denied_for(snap, target_row)
        best = target_row["ticker"]
        twins = dict(d["twins"])
    else:
        tw, pos = text_twins(snap, question), opposite_text(question["text"])
        turned = text_twins(snap, {**question, "text": pos, "resolution_criteria": ""}) if pos else {}
        tw = {**tw, **{t: v for t, v in turned.items() if t not in tw}}
        opposite = {t for t in turned if not carries_negation(snap.by_ticker[t])}
        for loose in loose_texts(question["text"]):  # hidden to be safe; which way round it asks is for the model to say
            tw.update({t: v for t, v in text_twins(snap, {**question, "text": loose, "resolution_criteria": ""}).items() if t not in tw})
        d = {"tickers": sorted(tw)}
        twins = {t: str(v) + (", asks the opposite" if t in opposite else "") for t, v in tw.items()}
        best = _closest(snap, question["text"], tw)
    extra = [x for t in d["tickers"] if t in snap.by_ticker for x in other_side(snap, t)]
    twins.update({x: "the other side of a two-outcome market" for x in extra if x not in twins})
    return {"tickers": sorted({*d["tickers"], *extra}), "twins": twins, "best": best, "opposite": sorted(opposite)}
