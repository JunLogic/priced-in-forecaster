"""Relation labels: how each candidate market relates to the question.

Two stages, so the LLM does language and code does structure (D-13):

1. **Event judgement** (one batched LLM call, or rules in no-LLM mode): candidates are grouped
   by event; for each event the LLM says whether it prices the question's event (``same``), is a
   field of mutually exclusive alternatives containing it (``field``), is merely ``related``, or
   ``unrelated``, and which part of an and/or question it belongs to. It may also point at one
   market that asks exactly the question (``exact``) or its negation (``complement``). The LLM
   sees short refs (E1, M3), never raw ids, and refs it was not shown are ignored (invariant 4).
   Output is a few lines, which keeps a 4B model inside the latency budget (§3.3).
2. **Rung labelling** (rules, always): inside accepted events each market's date / threshold
   key is parsed and compared with the question's, giving ``exact``,
   ``same_event_other_deadline``, ``same_event_other_threshold``, ``exclusive_sibling`` or
   ``complement``, plus a rules side-by-side check (``rule_match``) for exact and rung markets.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .data import AppView, LeakError
from .parse import content_tokens, numeric_literals, parse_bucket, parse_rules, threshold_period
from .retrieve import Hit
from .schemas import ParsedQuestion, RelationLabel

__all__ = ["label_candidates", "EventJudgement", "LABEL_SYSTEM", "render_events"]

_NEG_WORDS = {"not", "no", "never", "won't", "fail"}
_TOUCH = re.compile(r"\b(hit|hits|reach|reaches|touch|touches|dip|dips)\b", re.I)


def _kdate(ts: Optional[float]) -> Optional[date]:
    return None if ts is None else datetime.fromtimestamp(ts, tz=timezone.utc).date()


def _overlap(q: list[str], m: list[str]) -> float:
    if not q:
        return 0.0
    ms = set(m)
    return sum(1 for t in set(q) if t in ms or any(len(t) > 4 and x.startswith(t[:5]) for x in ms)) / len(set(q))


def _is_neg(title: str) -> bool:
    return bool({w.strip("?.,").lower() for w in title.split()} & _NEG_WORDS)


def _core_tokens(view: AppView, mid: str) -> list[str]:
    m = view.market(mid)
    k = view.key(mid)
    t = k.template.replace("<DATE>", " ").replace("<X>", " ").replace("<MONTH>", " ")
    return content_tokens(t) + content_tokens((m.raw or {}).get("event_title", ""))[:6]


# ------------------------------------------------------------------ LLM event judgement
class _EventMatch(BaseModel):
    ref: str = Field(description="event ref, e.g. E1")
    part: Optional[int] = Field(None, description="for both/either questions: 1 or 2, else null")


class EventJudgement(BaseModel):
    matches: list[_EventMatch] = Field(description="only the events about the question's own subject; [] if none")
    exact: Optional[str] = Field(None, description="market ref (M#) asking exactly the question, else null")


LABEL_SYSTEM = """You match a forecasting question to prediction-market events. Return JSON only.
matches: list ONLY the events whose markets are about the question's own subject (the same thing happening,
possibly with other dates or price levels, or the list of candidates/outcomes the question is about).
Leave out events that merely share a topic or a country. If nothing matches, return an empty list.
For "both A and B" / "either A or B" questions give part=1 for events about A and part=2 for events about B.
exact: the one market ref (M#) that asks exactly the question (same event, date and level), or null."""


def render_events(q: ParsedQuestion, groups: list[tuple[str, list[str]]], view: AppView,
                  max_titles: int = 3) -> tuple[str, dict, dict]:
    """Prompt text plus ref maps (E# -> event key, M# -> market id)."""
    eref, mref = {}, {}
    lines = [f"QUESTION: {q.raw}"]
    if q.parts:
        lines.append("PARTS: " + " | ".join(f"{i + 1}: {p.raw if p.raw != q.raw else p.event_text}"
                                            for i, p in enumerate(q.parts)))
    lines.append("EVENTS:")
    n = 0
    for i, (ev, mids) in enumerate(groups, start=1):
        eref[f"E{i}"] = ev
        m0 = view.market(mids[0])
        et = (m0.raw or {}).get("event_title") or m0.title
        lines.append(f"E{i}: {et} ({len(mids)} markets)")
        for mid in mids[:max_titles]:
            n += 1
            mref[f"M{n}"] = mid
            p = view.price(mid)
            lines.append(f"  M{n}: {view.market(mid).title}" + (f" [{p:.2f}]" if p is not None else ""))
    return "\n".join(lines), eref, mref


def _group(view: AppView, hits: list[Hit], max_events: int = 12) -> list[tuple[str, list[str]]]:
    groups: dict[str, list[str]] = {}
    for h in hits:
        ev = view.market(h.market_id).series or h.market_id
        groups.setdefault(ev, []).append(h.market_id)
    return list(groups.items())[:max_events]


# ------------------------------------------------------------------ rules
def _rule_event_relation(q: ParsedQuestion, view: AppView, mids: list[str]) -> tuple[str, Optional[int], float]:
    """(relation, part, score) for an event from token overlap with the question (no-LLM)."""
    targets = q.parts if q.kind in ("and", "or") and q.parts else [q]
    best = ("unrelated", None, 0.0)
    for pi, part in enumerate(targets):
        qt = content_tokens(part.event_text)
        if part.kind == "one_of" or q.kind == "one_of":
            ents = {t for e in q.excluded for t in content_tokens(e)}
            qt = [t for t in qt if t not in ents]
        if not qt:
            continue
        sc = max(_overlap(qt, _core_tokens(view, m)) for m in mids[:10])
        if sc > best[2]:
            best = ("unrelated", pi if len(targets) > 1 else None, sc)
    rel, part, sc = best
    tgt = targets[part] if part is not None and part < len(targets) else targets[0]
    ents = [t for e in (tgt.entities or q.entities) for t in content_tokens(e)]
    if q.kind == "one_of":
        ents = [t for t in ents if t not in {x for e in q.excluded for x in content_tokens(e)}]
    if ents and sc >= 0.6:
        core = set()
        for m in mids[:10]:
            core |= set(_core_tokens(view, m))
        if _overlap(ents, list(core)) < 0.99:
            sc = min(sc, 0.5)  # a named entity of the question is missing: at most "related"
    if sc >= 0.6:
        neg_risk = any((view.market(m).raw or {}).get("negRisk") for m in mids)
        if q.kind == "one_of":
            rel = "field" if (neg_risk or len(mids) > 2) else "same"
        else:
            rel = "same"
    elif sc >= 0.34:
        rel = "related"
    return rel, part, sc


def _target_for(q: ParsedQuestion, part: Optional[int]) -> ParsedQuestion:
    if q.kind in ("and", "or") and q.parts and part is not None and part < len(q.parts):
        return q.parts[part]
    if q.kind == "complement" and q.parts:
        return q.parts[0]
    return q


def _label_market(view: AppView, mid: str, q: ParsedQuestion, target: ParsedQuestion, ev_rel: str,
                  part: Optional[int], source: str) -> RelationLabel:
    m = view.market(mid)
    k = view.key(mid)
    base = dict(market_id=mid, venue=m.venue, part=part, source=source)
    target_bucket, _ = parse_bucket(target.raw)
    market_bucket, _ = parse_bucket(m.title)
    if target_bucket or market_bucket:
        if (target_bucket and market_bucket and target_bucket.scope == market_bucket.scope
                and target_bucket.unit == market_bucket.unit):
            return RelationLabel(relation="exclusive_sibling", note="outcome bucket", **base)
        return RelationLabel(relation="unrelated" if ev_rel == "unrelated" else "related",
                             note="different numeric outcome bucket", **base)
    if ev_rel in ("related", "unrelated"):
        return RelationLabel(relation=ev_rel, **base)
    if ev_rel == "field" or q.kind == "one_of":
        excl = [e for e in q.excluded if _overlap(content_tokens(e), content_tokens(m.title)) >= 0.99]
        note = f"named in the question ({excl[0]})" if excl else "alternative in a mutually exclusive field"
        return RelationLabel(relation="exclusive_sibling", note=note, rule_match="unclear", **base)
    qneg = q.kind == "complement"
    mneg = _is_neg(m.title)
    kd = _kdate(k.date)
    as_of = view.as_of_dt().date()
    market_as_of = _kdate(view.first_price_at(mid)) or as_of
    market_threshold = parse_rules(m.title, market_as_of).threshold if target.threshold is not None else None
    if target.threshold is not None and market_threshold is not None:
        up = target.threshold.comparator in (">", ">=")
        if (market_threshold.comparator in (">", ">=")) != up:
            return RelationLabel(relation="related", note="opposite direction (above vs below)", **base)
        if target.threshold.unit != market_threshold.unit:
            return RelationLabel(relation="related", note="different threshold unit", **base)
        qp = threshold_period(target.raw, as_of)
        mp = threshold_period(m.title, market_as_of)
        if (qp[0] != "date" or mp[0] != "date") and qp != mp:
            return RelationLabel(relation="related", note="different measurement period", **base)
        kd = kd or (mp[1] if mp[0] == "date" else None)
        if target.deadline and kd and abs((kd - target.deadline).days) > 2:
            return RelationLabel(relation="related", note=f"different date ({kd.isoformat()})", **base)
        v = market_threshold.value
        same = abs(v - target.threshold.value) <= 1e-9 * max(1.0, abs(v))
        strict_q = target.threshold.comparator in (">", "<")
        mm = "match" if same else "unclear"
        note = ""
        if same and strict_q:
            mm, note = "unclear", "question uses a strict comparator; market may resolve at-or-above"
        touch_m = bool(_TOUCH.search(m.title))
        touch_q = bool(_TOUCH.search(target.raw or q.raw))
        on_q = bool(re.search(r"\bon\s+(?:the\s+)?\d|\bon\s+[A-Z][a-z]+\s+\d|\bat the end of\b|\bclose\b", target.raw or q.raw))
        if touch_m and not touch_q and on_q:
            mm, note = "mismatch", ("market resolves if the level is touched any time before the date; the question "
                                    "asks about the level on the date (the market price is an upper bound)")
        elif touch_q and not touch_m:
            mm, note = "mismatch", ("question asks about touching the level; the market resolves on the level at one "
                                    "time (the market price is a lower bound)")
        if same and (market_threshold.comparator == target.threshold.comparator or mm == "mismatch"):
            return RelationLabel(relation="exact", rung=v, rule_match=mm, note=note, **base)
        if same:
            return RelationLabel(relation="related", note="different strictness at the same threshold", **base)
        if mm == "mismatch":
            note = ("These markets price touching a level by the deadline. The question asks about the level on that date."
                    if touch_m else
                    "These markets price the level at a single time. The question asks about touching it by the deadline.")
            return RelationLabel(relation="same_event_other_threshold", rung=v, rule_match=mm, note=note, **base)
        return RelationLabel(relation="same_event_other_threshold", rung=v, rule_match="unclear", **base)
    if target.threshold is not None:
        return RelationLabel(relation="related", note="no price level in this market", **base)
    if target.deadline is not None and kd is not None and not k.numbers:
        same = kd == target.deadline
        qfull = content_tokens(q.raw if part is None else target.raw)
        if same and _overlap(_core_tokens(view, mid)[:8], qfull) < 0.5:
            return RelationLabel(relation="related", rung=kd, note="same date, different event wording", **base)
        if same:
            rel = "complement" if (mneg != qneg and not k.survival) else "exact"
            return RelationLabel(relation=rel, rung=kd, rule_match="match", **base)
        rel = "same_event_other_deadline"
        note = "survival ladder (prices fall with the date)" if k.survival else ""
        return RelationLabel(relation=rel, rung=kd, rule_match="unclear", note=note, **base)
    if target.deadline is None and target.threshold is None:
        qt, mt = content_tokens(target.event_text), content_tokens(m.title)
        if numeric_literals(target.raw) != numeric_literals(m.title):
            return RelationLabel(relation="related", note="different numeric condition", **base)
        if (k.numbers or k.bucket) and not re.search(r"\d", target.raw or q.raw):
            return RelationLabel(relation="related", note="market has a number the question lacks", **base)
        if _overlap(qt, mt) >= 0.75 and _overlap(mt, qt) >= 0.6:
            rel = "complement" if mneg != qneg else "exact"
            return RelationLabel(relation=rel, rule_match="unclear", note="title match; check the rules", **base)
    if k.window and target.deadline:
        return RelationLabel(relation="related", note="a window (in <month>), not a deadline", **base)
    if k.date is not None and target.deadline is None and target.threshold is None:
        return RelationLabel(relation="same_event_other_deadline", rung=kd, note="question has no date", **base)
    return RelationLabel(relation="related", note="same event, different key", **base)


_MEMBER = re.compile(r"will (.+?) ((?:win|become|be) .+)")
_COLLECTIVE = re.compile(r"\b(?:other|someone|anyone|either|neither|or|and|not)\b")


def _member_title(text):
    normalized = " ".join(text.casefold().strip().rstrip("?").split())
    return _MEMBER.fullmatch(normalized)


def _unlisted_member(q, view, mids):
    """Match the event predicate verbatim, varying only the named subject."""
    if q.kind not in ("exact", "by_deadline", "at_date") or len(mids) < 2:
        return False
    target = _member_title(q.raw)
    if not target or _COLLECTIVE.search(target[1]):
        return False
    names = set()
    for mid in mids:
        market = view.market(mid)
        member = _member_title(market.title)
        if (not market.series or (market.raw or {}).get("negRisk") is not True or not member
                or member[2] != target[2] or _COLLECTIVE.search(member[1])):
            return False
        names.add(member[1])
    # A truncated retrieval set could inflate the residual. Check only siblings visible to this view.
    return (len(names) == len(mids) and target[1] not in names
            and set(mids) == {mids[0], *view.siblings(mids[0])})


def label_candidates(q: ParsedQuestion, view: AppView, hits: list[Hit], llm=None) -> tuple[list[RelationLabel], dict]:
    """Labels for every candidate, plus info {source, llm_error, events}."""
    groups = _group(view, hits)
    info: dict = {"source": "rules", "events": len(groups)}
    verdicts: dict[str, tuple[str, Optional[int]]] = {}
    exact_ids, comp_ids = set(), set()
    for ev, mids in groups:
        rel, part, _ = _rule_event_relation(q, view, mids)
        verdicts[ev] = (rel, part)
    if llm is not None and llm.available() and groups:
        text, eref, mref = render_events(q, groups, view)
        try:
            out = llm.chat_json("label", LABEL_SYSTEM, text, EventJudgement)
            matched = {}
            ev_of_m = {r: (view.market(mid).series or mid) for r, mid in mref.items()}
            for e in out.matches:
                ev = eref.get(e.ref) or ev_of_m.get(e.ref)  # event or market ref; refs not shown are ignored
                if ev is None or ev not in verdicts:
                    continue
                part = (e.part - 1) if (e.part in (1, 2) and q.kind in ("and", "or")) else verdicts[ev][1]
                matched[ev] = part
            strong = [ev for ev, mids in groups if _rule_event_relation(q, view, mids)[2] >= 0.8]
            if matched or not strong:
                info["source"] = "llm"
                for ev, _ in groups:
                    if ev in matched:
                        # the LLM says *whether* an event is about the question; code says *how* (ladder/field)
                        rel = "field" if q.kind == "one_of" else "same"
                        verdicts[ev] = (rel, matched[ev])
                    else:
                        verdicts[ev] = ("related" if verdicts[ev][0] != "unrelated" else "unrelated", verdicts[ev][1])
                if out.exact in mref:
                    exact_ids.add(mref[out.exact])
            else:
                info["llm_note"] = "LLM matched nothing but rules found a strong lexical match: kept rules"
        except LeakError:
            raise
        except Exception as ex:  # invalid / unavailable -> rules
            info["llm_error"] = str(ex)[:200]
    fields = [ev for ev, mids in groups if _unlisted_member(q, view, mids)]
    if len(fields) == 1:
        verdicts[fields[0]] = ("field", None)
    labels = []
    src = "llm" if info["source"] == "llm" else "rules"
    for ev, mids in groups:
        rel, part = verdicts[ev]
        target = _target_for(q, part)
        for mid in mids:
            lab = _label_market(view, mid, q, target, rel, part, src)
            if mid in exact_ids and lab.relation in ("related", "same_event_other_deadline", "same_event_other_threshold"):
                lab.note = (lab.note + "; " if lab.note else "") + "LLM says exact, but keys differ"
            labels.append(lab)
    # candidates beyond the grouped events (rare): unrelated
    seen = {l.market_id for l in labels}
    for h in hits:
        if h.market_id not in seen:
            labels.append(RelationLabel(market_id=h.market_id, venue=view.market(h.market_id).venue,
                                        relation="unrelated", source="rules"))
    info["verdicts"] = {ev: v[0] for ev, v in verdicts.items()}
    return labels, info
