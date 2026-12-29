"""The drawing of "How we got here" comes from the shape of the question; the river (graphics.py) is the home style and the answer to every doubt.

    figure(view) -> html                     code picks a form with ``choose`` and draws it
    figure(view, proposal) -> html           a model's JSON picked it (drawing_idea.py); off unless a caller passes one
    apart(view) -> html                      our path next to the market's price, for the last section of the page only

* ``ladder``  basins side by side, one for every bar people bet on; ours is the bold one, with the level where we started;
* ``clue``    the river as wide as the page, built around the one fact that did most of the work;
* ``window``  what we learned, and then the time that is left until the last day, drawn to scale with the things to watch;
* ``record``  every past case by name, when the past decides and the news hardly matters;
* ``river``   everything else;
* ``delta``   the futures split into one arm for every possible winner. Never picked: it shows who else could win, not how we got to our answer.

A form is a pure function of the finished view: it runs after the forecast and cannot change it. Code places every figure. Before a drawing is used, ``check``
looks up each printed number in the view and refuses scripts, links and outside resources, and ``check_places`` compares the figures and the water levels one by one with the
value that belongs in that place; whatever fails becomes the river. The market's price for this very
question is never an input of these forms. Only ``apart`` shows it, and the page puts that at its very end, where the reader is told the price anyway.
"""

from __future__ import annotations

import datetime as dt
import html
import re
import sys
from typing import Optional

from .counts import same_case, same_other_year
from .drawing_css import DRAWING_CSS
from .explain import _MONTHS, _count, day, pct_text
from .graphics import graphic, summary as river_summary
from .report import _chapters, _e, _from_to, _move, _r, _stop

__all__ = ["DRAWING_CSS", "FORMS", "apart", "check", "choose", "figure", "possible", "summary", "when_span"]


class CannotDraw(ValueError):
    """The view does not hold what this form needs."""


# ------------------------------------------------------------------ small pieces
def _svg(paths: str, h: str = "") -> str:
    return f'<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" focusable="false"{h}>{paths}</svg>'


def _flow(a: float, b: float) -> str:
    """A stretch of water as wide as the drawing: the dividing line goes from a to b (shares of all futures)."""
    a, b = 100 * a, 100 * b
    line = f"{a:.2f} 0C{a:.2f} 55 {b:.2f} 45 {b:.2f} 100"
    return _svg(f'<path class="no" d="M100 0L{line}L100 100Z"/><path class="yes" d="M0 0L{line}L0 100Z"/><path class="edge" d="M{line}"/>')


def _mv(a: float, b: float) -> str:
    g, w, _ = _move(a, b)
    return f'<span class="mv"><span aria-hidden="true">{g}</span> {w}</span>'


def _run(r: dict) -> str:
    return f'<div class="run">{_from_to(r["a"], r["b"])}{_mv(r["a"], r["b"])}</div>'


def _steps(v: dict) -> list:
    return [r for _, rows in _chapters(v) for r in rows]


def _say(plan: dict) -> str:
    return _e(plan["why"]) + " " if plan.get("why") else ""


def _single(v: dict) -> dict:
    if v["structure"]["kind"] != "single":
        raise CannotDraw("a question in several parts")
    return v["parts"][0]


def _told(v: dict, end: bool = True) -> str:
    """Start, steps and end as a short list next to a drawing."""
    p = _single(v)
    li = f'<li class="d-start"><div class="run"><span class="n">{pct_text(p["start"]["p"])}</span></div><h5>Where we started</h5></li>'
    li += "".join(f'<li>{_run(r)}<h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5></li>' for r in _steps(v))
    if end:
        li += f'<li class="d-end"><p class="big3 n">{pct_text(v["q"])}</p><h5>Our forecast</h5></li>'
    return f'<ol class="d-told">{li}</ol>'


# ------------------------------------------------------------------ ladder: basins
def _basins(v: dict) -> list:
    """The six nearest neighbours of our own bar, in order, with ours among them."""
    lad = (v.get("neighbours") or {}).get("ladder")
    if not lad:
        raise CannotDraw("no ladder")
    lo = [r for r in lad["rungs"] if r["at"] < lad["at"]]
    hi = [r for r in lad["rungs"] if r["at"] > lad["at"]]
    n_lo, n_hi = min(3, len(lo)), min(3, len(hi))
    n_hi = min(len(hi), 5 if not lo else 6 - n_lo if n_lo < 3 else 3)
    n_lo = min(len(lo), 5 if not hi else 6 - n_hi if n_hi < 3 else 3)
    lo, hi = lo[len(lo) - n_lo:], hi[:n_hi]
    if len(lo) + len(hi) < 2:
        raise CannotDraw("fewer than two neighbours")
    ours, falls = _r(v["q"]), lad.get("relation") != "ladder_below"  # a higher bar, or an earlier date, cannot be likelier
    if any((_r(r["p"]) - ours) * (1 if falls else -1) <= -5 for r in lo) or any((_r(r["p"]) - ours) * (1 if falls else -1) >= 5 for r in hi):
        raise CannotDraw("our forecast contradicts the prices next to it, which a reader would take for a mistake")
    near = sorted([(i, "hi") for i in range(len(hi))] + [(i, "lo") for i in range(len(lo))])[:4]  # a phone has room for four
    return ([{**r, "far": (len(lo) - 1 - i, "lo") not in near} for i, r in enumerate(lo)] + [{"text": lad["text"], "p": v["q"], "ours": True}]
            + [{**r, "far": (i, "hi") not in near} for i, r in enumerate(hi)])


def _ladder(v: dict, plan: dict) -> str:
    p, lad, cells = _single(v), (v.get("neighbours") or {}).get("ladder"), _basins(v)
    a, q, dates = p["start"]["p"], v["q"], lad["dates"]
    out = ""
    for c in cells:
        fill = f'<i class="fill" style="height:{100 * c["p"]:.2f}%"></i>'
        if c.get("ours"):
            inside = q >= .3
            clash = (inside and q - .30 < a < q) or (not inside and q < a < q + .30)
            mark = "" if _r(a) == _r(q) else (f'<i class="from{" on" if a < q else ""}" style="bottom:{100 * a:.2f}%"></i>'
                                              + ("" if clash else f'<span class="was{" on" if a < q else ""}" style="bottom:{100 * a:.2f}%">started at <b class="n">{pct_text(a)}</b></span>'))
            out += (f'<li class="ours"><div class="basin">{fill}{mark}<b class="n lvl{" on" if inside else ""}" style="bottom:{100 * q:.2f}%">{pct_text(q)}</b></div>'
                    f'<p class="bar"><b>{_e((lad["word"] + " " if lad.get("word") else "") + c["text"])}</b></p><p class="who"><b>our question</b></p></li>')
        else:
            out += (f'<li class="{"far" if c["far"] else ""}"><div class="basin">{fill}<b class="n lvl" style="bottom:{100 * c["p"]:.2f}%">{pct_text(c["p"])}</b></div>'
                    f'<p class="bar">{_e(c["text"])}</p></li>')
    how = "How likely is it that it happens before each of these dates?" if dates else "How likely is it that the result stays below each of these bars?" if lad.get("relation") == "ladder_below" else "How likely is it that the result clears each of these bars?"
    evened = " Where these prices contradict each other a little, we evened them out." if any(c.get("evened") for c in cells) else ""
    fewer = '<p class="g-note fewer">This screen is narrow, so it shows only the four nearest questions.</p>' if any(c.get("far") for c in cells) else ""
    return (f'<p class="g-lead">{_say(plan)}{how} The bold water is our own forecast. The faint water shows what people pay for a Yes on the questions next to it.{evened}</p>'
            f'<div class="d-two"><div><ol class="d-basins">{out}</ol>{fewer}</div>{_told(v)}</div>')


def _say_ladder(v: dict) -> str:
    lad, cells = v["neighbours"]["ladder"], _basins(v)
    near = [c for c in cells if not c.get("ours")]
    return (f"We started at {pct_text(v['parts'][0]['start']['p'])} for {lad['text']}, and the evidence brought us to {pct_text(v['q'])}. "
            f"People who bet on the questions next to it say " + ", ".join(f"{pct_text(c['p'])} for {c['text']}" for c in near) + ".")


def _fits_ladder(v: dict) -> bool:
    return len(_basins(v)) >= 3 and v["structure"]["kind"] == "single"


# ------------------------------------------------------------------ clue: one great bend
def _hero(v: dict, sid: Optional[str] = None) -> dict:
    _single(v)
    rows = _steps(v)
    if not rows:
        raise CannotDraw("no evidence")
    if sid:
        got = [r for r in rows if r["id"] == sid]
        if not got:
            raise CannotDraw("no such clue")
        top = got[0]
    else:
        top = max(rows, key=lambda r: abs(r["b"] - r["a"]))
    if abs(_r(top["b"]) - _r(top["a"])) < 10:
        raise CannotDraw("no clue moved it by ten points")
    return top


def _share(v: dict, h: dict) -> str:
    rows, whole, mine = _steps(v), _r(v["q"]) - _r(v["parts"][0]["start"]["p"]), _r(h["b"]) - _r(h["a"])
    same = all((r["b"] - r["a"]) * whole >= 0 for r in rows)
    if len(rows) == 1:
        return "It is the only fact that we counted."
    return f"This one fact did {abs(mine)} of the {abs(whole)} points." if same and abs(mine) < abs(whole) else "No other fact moved the forecast as much."


def _in_water(b: float, a: float, inner: str, cls: str = "", names: bool = False) -> str:
    """Words inside the water, on the side of the dividing line that has more room, under the bend that they explain."""
    left = b >= .5
    room = f"width:{100 * b:.2f}%" if left else f"margin-left:{100 * b:.2f}%;width:{100 - 100 * b:.2f}%"
    bend = f'<div class="flow">{_flow(a, b)}</div>' if a != b else ""
    sides = f'<b class="side on" style="right:{100 - 100 * b:.2f}%">Yes</b><b class="side" style="left:{100 * b:.2f}%">No</b>' if names and .12 < b < .88 else ""
    return f'<li class="{cls}">{bend}<div class="pool">{_flow(b, b)}<div class="in{" on" if left else ""}" style="{room}">{inner}</div>{sides}</div></li>'


def _clue(v: dict, plan: dict) -> str:
    h, a, q, rows = _hero(v, plan.get("hero")), v["parts"][0]["start"]["p"], v["q"], ""
    for r in _steps(v):
        name = f'<h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5>'
        if r["n"] == h["n"]:
            rows += _in_water(r["b"], r["a"], f'{_run(r)}<h4>{_e(r["name"])}</h4><p class="t">{_e(_stop(r["learned"]))}</p><p class="t"><b>{_share(v, r)}</b></p>', "hero")
        else:
            rows += _in_water(r["b"], r["a"], f"{_run(r)}{name}", "small")
    left = q >= .5
    x = 100 * q
    mouth = (f'<li class="mouth"><div class="pool">{_flow(q, q)}<div class="in{" on" if left else ""}" style="{f"width:{x:.2f}%" if left else f"margin-left:{x:.2f}%;width:{100 - x:.2f}%"}">'
             f'<p class="big3 n">{pct_text(q)}</p><h5>Our forecast</h5></div></div>'
             f'<div class="tip">{_svg(f"""<path class="yes" d="M0 0H{x:.2f}L{x / 2:.2f} 100Z"/><path class="stop" d="M{min(x + .6, 99.4):.2f} 0H100"/>""")}</div></li>')
    return (f'<p class="g-lead">{_say(plan)}All possible futures flow down the page. The bold water is a Yes, the faint water is a No, and evidence moves the line between them.</p>'
            f'<ol class="d-flood">{_in_water(a, a, f"""<div class="run"><span class="n">{pct_text(a)}</span></div><h5>Where we started</h5>""", "begin", True)}{rows}{mouth}</ol>')


def _say_clue(v: dict, hero: Optional[str] = None) -> str:
    h = _hero(v, hero)
    return (f"We started at {pct_text(v['parts'][0]['start']['p'])}. One fact, “{h['name']}”, moved us from {pct_text(h['a'])} to {pct_text(h['b'])}, and "
            f"{'the rest of the evidence brought us to' if len(_steps(v)) > 1 else 'that is our forecast:'} {pct_text(v['q'])}{', our forecast' if len(_steps(v)) > 1 else ''}.")


def _fits_clue(v: dict) -> bool:
    h, rows = _hero(v), _steps(v)
    moved = sum(abs(r["b"] - r["a"]) for r in rows)
    return h["kind"] == "news" and abs(h["b"] - h["a"]) >= .2 and abs(h["b"] - h["a"]) >= .6 * moved


# ------------------------------------------------------------------ window: the time that is left
_MON = {m.lower(): i + 1 for i, m in enumerate(_MONTHS)}
_M = "(" + "|".join(_MON) + ")"


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(str(s)[:10])


def _end_of(y: int, m: int) -> dt.date:
    return dt.date(y + m // 12, m % 12 + 1, 1) - dt.timedelta(days=1)


def when_span(when: Optional[str], now: dt.date, last: dt.date) -> Optional[tuple]:
    try:
        return _when(when, now, last)
    except ValueError:  # 31 February
        return None


def _when(when: Optional[str], now: dt.date, last: dt.date) -> Optional[tuple]:
    """(first day, last day) of a "when" that names a time, cut to the window; None for "any time" and for words that this list does not know."""
    t = re.sub(r"\s+", " ", (when or "").strip().lower().rstrip("."))
    by = bool(re.match(r"(by|before|until) ", t))
    t = re.sub(r"^(by|before|until|in|during|on|around|about|from) ", "", t)
    t = re.sub(r"^(" + _M[1:-1] + r") (\d{4}) (?!to\b|or\b|and\b|at\b)[a-z][a-z ]*$", r"\1 \2", t)  # "June 2027 European Council"
    a = b = None
    m = re.fullmatch(r"(\d{4}-\d\d-\d\d)", t)
    if m:
        a = b = _date(m.group(1))
    m = re.fullmatch(r"(\d{1,2}) " + _M + r" (\d{4})", t) or re.fullmatch(_M + r" (\d{1,2}),? (\d{4})", t)
    if m:
        x, y = m.group(1), m.group(2)
        a = b = dt.date(int(m.group(3)), _MON[y if x.isdigit() else x], int(x if x.isdigit() else y))
    m = re.fullmatch(r"(?:" + _M + r" to )?" + _M + r" (\d{4})", t)
    if m:
        a, b = dt.date(int(m.group(3)), _MON[m.group(1) or m.group(2)], 1), _end_of(int(m.group(3)), _MON[m.group(2)])
    m = re.fullmatch(r"(early|mid|late|the first half of|first half of|the second half of|second half of)[- ](\d{4})", t)
    if m:
        k = m.group(1).replace("the ", "")
        lo, hi = {"early": (1, 4), "mid": (5, 8), "late": (9, 12), "first half of": (1, 6), "second half of": (7, 12)}[k]
        a, b = dt.date(int(m.group(2)), lo, 1), _end_of(int(m.group(2)), hi)
    m = re.fullmatch(r"(\d{4})", t)
    if m:
        a, b = dt.date(int(m.group(1)), 1, 1), dt.date(int(m.group(1)), 12, 31)
    if a is None:
        return None
    a = now if by else max(a, now)
    b = min(b, last)
    return (a, b) if a <= b else None


def _left(now: dt.date, last: dt.date) -> tuple:
    """("12", "months left"): the time until the last day, in the unit a person would use."""
    d = (last - now).days
    if d < 63:
        return str(d), "day left" if d == 1 else "days left"
    m = d / 30.44
    return (f"{m:.0f}", "months left") if m < 24 else (f"{d / 365.25:.0f}", "years left")


def _ticks(now: dt.date, last: dt.date) -> list:
    """[(place in percent, label)] of the calendar: weeks, months or quarters."""
    d, out = (last - now).days, []
    if d < 63:
        x = now + dt.timedelta(days=(7 - now.weekday()) % 7 or 7)
        while x < last:
            out.append((100 * (x - now).days / d, f"{x.day} {_MONTHS[x.month - 1][:3]}"))
            x += dt.timedelta(days=7 if d < 40 else 14)
        return out
    by = 1 if d < 200 else 3 if d < 800 else 12
    y, m = now.year, now.month
    while True:
        m += 1
        if m > 12:
            y, m = y + 1, 1
        x = dt.date(y, m, 1)
        if x > last:
            return out
        if (m - 1) % by == 0:
            out.append((100 * (x - now).days / d, str(y) if by == 12 else _MONTHS[m - 1][:3] + (f" {y}" if m == 1 else "")))


def _ahead(v: dict, order=None) -> list:
    now, last = _date(v["as_of"]), _date(v["question"]["deadline"])
    out = [{**w, "id": f"a{i + 1}", "span": when_span(w["when"], now, last)} for i, w in enumerate(v["would_change"])]
    known = [w for w in out if w["span"]]
    known.sort(key=lambda w: (w["span"][1], w["span"][0]))
    out = known + [w for w in out if not w["span"]]
    if order:
        out.sort(key=lambda w: order.index(w["id"]) if w["id"] in order else len(order))
    return out


def _window(v: dict, plan: dict) -> str:
    p, q, rows = _single(v), v["q"], _steps(v)
    now, last = _date(v["as_of"]), _date(v["question"]["deadline"])
    if last <= now:
        raise CannotDraw("the last day has passed")
    span = (last - now).days
    n = len(rows) + 2.6
    y = lambda x: 100 - 100 * x  # noqa: E731
    line, x = f"0 {y(p['start']['p']):.2f}", 0.0
    dots = ""
    for i, r in enumerate(rows):
        x = 100 * (i + 2.3) / n
        w = 30 / n
        line += f"L{x - w:.2f} {y(r['a']):.2f}C{x:.2f} {y(r['a']):.2f} {x:.2f} {y(r['b']):.2f} {x + w:.2f} {y(r['b']):.2f}"
        dots += f'<b class="mark" style="left:{x:.2f}%;bottom:{50 * (r["a"] + r["b"]):.2f}%">{r["n"]}</b>'
    line += f"L100 {y(q):.2f}"
    start = p["start"]["p"]
    under = start >= .85 or (start >= .2 and not (rows and rows[0]["b"] < rows[0]["a"]))  # the start stands on the side of the line that the first step leaves
    past = (f'<div class="past" aria-hidden="true">{_svg(f"""<path class="yes" d="M{line}L100 100L0 100Z"/><path class="rim" d="M{line}"/>""")}{dots}'
            f'<b class="n lab{" on" if under else ""}" style="bottom:{100 * start:.2f}%">{pct_text(start)}</b></div>')
    num, unit = _left(now, last)
    ticks = [(t, w) for t, w in _ticks(now, last) if t < 90]  # no line without its label; the end has a label of its own
    grid = "".join(f'<i style="left:{t:.2f}%"></i>' for t, _ in ticks)
    by_month = (last - now).days >= 63
    cal = "".join(f'<span class="{"edge" if t < 6 else ""}" style="left:{t:.2f}%">{w.split(" ")[0] if by_month else w}{f"<b> {w[4:]}</b>" if by_month and w[4:] else ""}</span>' for t, w in ticks)
    big = f'<b class="n q{" on" if q >= .4 else ""}" style="bottom:{100 * q:.2f}%">{pct_text(q)}</b>'
    frame = (f'<div class="pane"><i class="fill" style="height:{100 * q:.2f}%"></i>{grid}<p class="togo{" on low" if q > .7 else ""}"><b class="n">{num}</b> {unit}</p>{big}</div>')
    lanes = ""
    for w in _ahead(v, plan.get("order"))[:4]:
        up = w["direction"] == "up"
        if w["span"]:
            a, b = (100 * (d - now).days / span for d in w["span"])
            bar = f'<i style="left:{min(a, 98.5):.2f}%;width:{max(b - a, 1.5):.2f}%"></i>'
        else:  # a full bar only for "any time"; words that we cannot place get no place
            bar = '<i style="left:0;width:100%"></i>' if re.match(r"(at )?any time|^$", (w["when"] or "").strip().lower()) else ""
        when = w["when"] or "any time"
        lanes += (f'<li class="{"up" if up else "down"}"><div class="lane" aria-hidden="true">{bar}</div><p><span class="mv"><span aria-hidden="true">{"▲" if up else "▼"}</span> '
                  f'{"would raise it" if up else "would lower it"}, {_e(when)}</span> {_e(_stop(w["event"]))}</p></li>')
    ahead = f'<h4>What could still come</h4><p class="t dimmed">Each bar shows when. The thin line under it runs from today to the last day.</p><ol class="lanes">{lanes}</ol>' if lanes else ""
    return (f'<p class="g-lead">{_say(plan)}On the left is what we have learned so far. On the right is the window that is still open: it closes on {day(v["question"]["deadline"])}. '
            f'The height of the bold water is the chance of a Yes.</p>'
            f'<div class="d-win{"" if by_month and len(ticks) < 7 else " dense"}"><div class="hd"><p>What we learned</p><p>Today, {day(v["as_of"])}</p></div>{past}{frame}<div class="cal" aria-hidden="true">{cal}<span class="lastday">last day</span></div>'
            f'<div class="d-list">{_told(v, False)}</div><div class="d-next">{ahead}</div></div>')


def _say_window(v: dict) -> str:
    num, unit = _left(_date(v["as_of"]), _date(v["question"]["deadline"]))
    n = len(_steps(v))
    return (f"We started at {pct_text(v['parts'][0]['start']['p'])}, and {_count(n).lower()} piece{'s' if n != 1 else ''} of evidence brought us to {pct_text(v['q'])}. "
            f"The window closes on {day(v['question']['deadline'])}: {num} {unit}.")


def _fits_window(v: dict) -> bool:
    now, last = _date(v["as_of"]), _date(v["question"]["deadline"])
    span = (last - now).days
    known = [w for w in _ahead(v) if w["span"] and (w["span"][1] - w["span"][0]).days < .8 * span]
    return v["structure"]["kind"] == "single" and len(_steps(v)) >= 2 and 14 <= span <= 1830 and len(known) >= 2 \
        and bool(re.search(r"\b(by|before)\b[^?]*\d{4}", v["question"]["text"]))


# ------------------------------------------------------------------ record: the past cases by name
def doubles(cases: list) -> Optional[tuple]:
    """The first two entries that are one case. Lists joined before harness-v0.4.9 can hold a person by first and by last year ("Churchill 1940", "Churchill 1955"): a wall
    of those would show more past cases than there are. counts.py takes "May" for the month, which leaves Theresa May without a name, so here a May before a year is a person."""
    cases = [{**c, "as": c["case"], "case": re.sub(r"(?<!\d )\bMay(?= \d{4}\b)", "Mayperson", c["case"])} for c in cases]
    for i, a in enumerate(cases):
        for b in cases[i + 1:]:
            if same_case(a["case"], b["case"]) or same_other_year(a, b):
                return a["as"], b["as"]
    return None


_ENDS = re.compile(r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\b(?:St|Mr|Dr|vs|Jr|Sr|No)\.)(?<!\b(?:Mrs|Gen|Sen|Gov|Rep)\.)\s+(?=[A-Z0-9“\"])")
_OURS = re.compile(r"(?:We|So we|With|Together|The other|The prediction|A second|Among \d+ past questions)\b")


def about(sentence: Optional[str]) -> str:
    """The sentence of a start that says which cases were counted: the first one that is not our own standard wording. "" if there is none."""
    for s in _ENDS.split((sentence or "").strip()):
        s = re.sub(r"^One search found some: ", "", s)
        if s and not _OURS.match(s):
            return s
    return ""


def _in_a_row(v: dict) -> str:
    """Start, steps and end next to each other, with figures, names and arrows each on one line; more than three steps go below each other."""
    if len(_steps(v)) > 3:
        return _told(v)
    li = [f'<li><p class="n">{pct_text(v["parts"][0]["start"]["p"])}</p><h5>Where we started</h5></li>']
    li += [f'<li><p>{_from_to(r["a"], r["b"])}</p><h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5>{_mv(r["a"], r["b"])}</li>' for r in _steps(v)]
    return f'<ol class="d-row">{"".join(li)}<li><p class="big3 n">{pct_text(v["q"])}</p><h5>Our forecast</h5></li></ol>'


def _record(v: dict, plan: dict) -> str:
    p = _single(v)
    s = p["start"]
    cases = s.get("cases") or []
    if len(cases) < 8 or s.get("k") is None or s.get("n") != len(cases) or sum(1 for c in cases if c["yes"]) != s["k"]:
        raise CannotDraw("no list of past cases that adds up")
    twice = doubles(cases)
    if twice:
        raise CannotDraw(f"a past case stands in the list twice: {twice[0]} and {twice[1]}")
    li = ""
    for c in cases:
        how = f' <small>{_e(c["how"])}</small>' if c.get("how") else ""
        li += f'<li class="{"yes" if c["yes"] else "no"}"><i aria-hidden="true"></i><span class="nm"><b class="vh">{"Yes:" if c["yes"] else "No:"}</b> {_e(c["case"])}{how}</span></li>'
    what = about(s["sentence"])
    joined = "This list joins two counts. The first one: " if len(s.get("counts") or []) > 1 else ""  # its sentence has a smaller number than the wall
    lead = f'{_say(plan)}Every square is one past case. A filled square ended in a Yes, an empty square in a No.'
    return (f'<p class="g-lead">{lead}</p><div class="d-of"><p class="n">{s["k"]}<span> of </span>{s["n"]}</p><p class="t"><b>past cases ended in a Yes.</b> {joined + _e(what) if what else ""}</p></div>'
            f'<ol class="d-wall">{li}</ol>{_in_a_row(v)}')


def _say_record(v: dict) -> str:
    s = v["parts"][0]["start"]
    return (f"Of {s['n']} past cases, {s['k'] or 'none'} ended in a Yes, so we started at {pct_text(s['p'])}. "
            f"{'The news hardly changed that' if _steps(v) else 'No evidence moved it'}: our forecast is {pct_text(v['q'])}.")


def _fits_record(v: dict) -> bool:
    s, q, rows = _single(v)["start"], v["q"], _steps(v)
    a = s["p"]
    small = abs(q - a) < .01 or (abs(q - a) < .05 and abs(q - a) < .5 * min(q, a, 1 - q, 1 - a))  # from 4% to 9% is more than double, although it is only five points
    return (s["kind"] == "history" and not doubles(s.get("cases") or []) and not s["weak"] and (s.get("n") or 0) >= 20 and small
            and len(rows) <= 3 and all(abs(r["b"] - r["a"]) < .05 for r in rows))


# ------------------------------------------------------------------ delta: one arm for every winner
def _arms(v: dict, order=None) -> list:
    """The rivals whose price gives an arm that can be seen, largest first; together with ours they must fit into 100."""
    rivals = [{**r, "id": f"r{i + 1}"} for i, r in enumerate((v.get("neighbours") or {}).get("rivals") or [])]
    if v["q"] + sum(r["p"] for r in rivals) > 1.0:
        raise CannotDraw("the arms do not fit into one stream")
    big = [r for r in rivals if r["p"] >= .08][:3]
    if len(big) < 2:
        raise CannotDraw("fewer than two real rivals")
    if order:
        big.sort(key=lambda r: order.index(r["id"]) if r["id"] in order else len(order))
    return big


def _delta(v: dict, plan: dict) -> str:
    q, big = v["q"], _arms(v, plan.get("order"))
    rest = 1.0 - q - sum(r["p"] for r in big)
    arms = [("ours", "Yes", q)] + [("", r["name"], r["p"]) for r in big] + ([("rest", "Anybody else", rest)] if rest >= .01 else [])
    gap, own = 5.0, (v["neighbours"].get("own") or "")
    wide = 100 + gap * (len(arms) - 1)
    first = _steps(v)[0]["whole"][0] if _steps(v) else q  # the whole forecast before any evidence, also in a chain
    since = f'<span class="since">started at <b class="n">{pct_text(first)}</b></span>' if _r(first) != _r(q) else ""
    top, x, shapes, labels = (wide - 100) / 2, 0.0, "", ""
    for i, (cls, name, p) in enumerate(arms):
        w, a, b = 100 * p, top + x, x + gap * i
        end = 100 if cls == "ours" else 78
        shapes += (f'<path class="{"yes" if cls == "ours" else "no"}" d="M{a:.2f} 0V12C{a:.2f} 50 {b:.2f} 35 {b:.2f} {end}H{b + w:.2f}C{b + w:.2f} 35 {a + w:.2f} 50 {a + w:.2f} 12V0Z"/>')
        if cls != "ours":
            shapes += f'<path class="stop" d="M{b:.2f} {end}H{b + w:.2f}"/>'
        num = "" if cls == "rest" else f'<b class="n">{pct_text(p)}</b>'
        labels += f'<li class="{cls}" style="left:{100 * b / wide:.2f}%;width:{100 * (w + gap) / wide:.2f}%">{num}<span>{f"{_e(own)}: our forecast" if cls == "ours" and own else "Our forecast" if cls == "ours" else _e(name)}</span>{since if cls == "ours" else ""}</li>'
        x += w
    water = f'<svg viewBox="0 0 {wide:.2f} 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">{shapes}</svg>'
    many, cols = len(v["parts"]) > 1, ""
    for i, (p, rows) in enumerate(_chapters(v)):
        li = "".join(f'<li>{_mv(r["a"], r["b"])}<h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5></li>' for r in rows)
        head = f'<h4>{_e(p["name"])}</h4>' if many else ""
        op = f'<span class="op" aria-hidden="true">{"×" if v["structure"]["kind"] == "chain" else "+"}</span>' if i else ""
        cols += f'<li>{op}{head}<div class="run">{_from_to(p["start"]["p"], p["p"])}</div><ol class="small">{li}</ol></li>'
    how = (f'<h4 class="g-sub">What makes our arm {pct_text(q)} wide</h4><p class="g-lead">'
           + ("Both of these must happen, so we multiply. " if len(v["parts"]) == 2 and v["structure"]["kind"] == "chain" else "All of these must happen, so we multiply. " if v["structure"]["kind"] == "chain" else "")
           + "The first figure is where we started, before the news. The second is where the evidence brought us.</p>")
    return (f'<p class="g-lead">{_say(plan)}All possible futures start as one stream at the top. The bold arm is our own forecast. The width of each faint arm is what people who bet on that '
            f'outcome pay for it; we did not forecast those.{" The last arm, anybody else, is no price: it is simply what is left." if arms[-1][0] == "rest" else ""}</p><div class="d-delta"><div class="flow">{water}</div><ol class="arms">{labels}</ol></div>{how}<ol class="d-links n{len(v["parts"])}">{cols}</ol>')


def _say_delta(v: dict) -> str:
    first = _steps(v)[0]["whole"][0] if _steps(v) else v["q"]
    return (f"We started at {pct_text(first)}, and our forecast is {pct_text(v['q'])} for a Yes. People who bet on the other outcomes pay " + ", ".join(f"{pct_text(r['p'])} for {r['name']}" for r in _arms(v)) + ".")


def _fits_delta(v: dict) -> bool:
    """Whether it could be drawn. ``choose`` and ``possible`` leave it out: a reader found the start and the movement faster in the river."""
    return len(_arms(v)) >= 2 and v["structure"]["kind"] != "routes"


# ------------------------------------------------------------------ apart: the last section of the page
def apart(v: dict) -> str:
    """Our path and the market's price on one scale. Only for "What the market says": it shows the hidden price. "" when there is nothing to draw."""
    m, rows = v.get("market_says"), _steps(v)
    if not m or not rows or m.get("seen"):
        return ""
    many = len(v["parts"]) > 1
    pts = [(rows[0]["whole"][0], None)] + [(r["whole"][1], r) for r in rows]  # the whole forecast, not one link of it
    k, q = float(m["p"]), v["q"]
    out = ""
    for i, (b, r) in enumerate(pts):
        a = pts[i - 1][0] if i else b
        x0, x1, mk = 100 * a, 100 * b, 100 * k
        line = f"{x0:.2f} 0C{x0:.2f} 55 {x1:.2f} 45 {x1:.2f} 100"
        art = _svg(f'<path class="no" d="M{mk:.2f} 0L{line}L{mk:.2f} 100Z"/><path class="us" d="M{line}"/><path class="them" d="M{mk:.2f} 0V100"/>')
        text = (f'{_from_to(a, b)}<h5>{_e(r["name"])}</h5>' if r else f'<span class="n">{pct_text(b)}</span><h5>{"Where we started, all links together" if many else "Where we started"}</h5>')
        out += f'<li><div class="flow">{art}</div><div class="tx">{text}</div></li>'
    d = abs(_r(q) - _r(k))
    ends = (f'<li class="ends2"><div class="flow"><i class="us" style="left:{100 * q:.2f}%"></i><i class="them" style="left:{100 * k:.2f}%"></i></div><div class="tx"><p class="pair"><span><b class="n">{pct_text(q)}</b> us</span> '
            f'<span><b class="n">{pct_text(k)}</b> the market</span></p></div></li>')
    first, away = abs(pts[0][0] - k), sorted(((abs(r["whole"][1] - k) - abs(r["whole"][0] - k), r) for r in rows), key=lambda t: -t[0])
    if d == 0:
        say = "The two lines end in the same place."
    elif d < 5:
        say = "The two lines end close together."
    elif first < .05:
        say = f"We started close to the market’s price and moved away from it. The step that took us furthest away is “{away[0][1]['name']}”." if away[0][0] > 0 else "The two lines do not meet."
    elif abs(q - k) > first and away[0][0] >= .05:
        say = f"The two lines move apart. The step that took us furthest away from the market is “{away[0][1]['name']}”."
    elif abs(q - k) < first:
        say = "The evidence brought us closer to the market’s price, but the two lines do not meet."
    else:
        say = "The two lines do not meet."
    lead = "The solid line is our forecast after each step. The dashed line is the market’s price, which we compared only after our forecast was finished."
    alt = f"We started at {pct_text(pts[0][0])} and ended at {pct_text(q)}. The market’s price is {pct_text(k)}. {say}"
    page = (f'<figure class="g d-apart"><figcaption class="vh">{_e(alt)}</figcaption><p class="g-say">{_e(say)}</p><p class="t dimmed">{lead}</p>'
            f'<div class="scale0" aria-hidden="true"><div><span>0%</span><span>50%</span><span>100%</span></div></div><ol>{out}{ends}</ol></figure>')
    check(page, v, [0.5, k] + [b for b, _ in pts])  # raises; the page then leaves this drawing out
    check_places(page, v, {"form": "apart"})
    return page


# ------------------------------------------------------------------ choosing
FORMS = {
    "clue": {"fits": _fits_clue, "draw": _clue, "say": _say_clue, "why": "One fact did most of the work, so this drawing is built around it."},
    "ladder": {"fits": _fits_ladder, "draw": _ladder, "say": _say_ladder, "why": "This question is one rung of a ladder: people also bet on other bars, so we draw them side by side."},
    "delta": {"fits": _fits_delta, "draw": _delta, "say": _say_delta, "why": "Only one of several people or sides can win, so the futures split into arms.", "aside": True},
    "record": {"fits": _fits_record, "draw": _record, "say": _say_record, "why": "Here the past decides and the news hardly matters, so we show every past case that we counted."},
    "window": {"fits": _fits_window, "draw": _window, "say": _say_window, "why": "This question has a last day, so we draw the time that is left as a window."},
}
RIVER_WHY = "The river is our home style: it works for every kind of question."


def choose(v: dict) -> dict:
    """The first form whose rule is met, in this order; the river if none is, or if a rule cannot be worked out."""
    for name, f in FORMS.items():
        try:
            if not f.get("aside") and f["fits"](v):
                why = f["why"]
                if name == "ladder" and v["neighbours"]["ladder"]["dates"]:
                    why = "People also bet on other dates for this event, so we draw the dates side by side."
                return {"form": name, "why": why, "by": "code"}
        except Exception:  # noqa: BLE001 - a doubt is a no
            continue
    return {"form": "river", "why": RIVER_WHY, "by": "code"}


def possible(v: dict) -> list:
    """The forms that this view has the data for (more than ``choose`` would pick), without those that answer another question; the river always."""
    out = []
    for name in [k for k, f in FORMS.items() if not f.get("aside")]:
        try:
            draw(v, {"form": name, "why": FORMS[name]["why"], "by": "code"})
            out.append(name)
        except Exception:  # noqa: BLE001
            continue
    return out + ["river"]


# ------------------------------------------------------------------ the checks, on every drawing, every time
UNSAFE = re.compile(r"<\s*/?\s*(script|style|link|iframe|object|embed|image|img|a|use|foreignobject|base|meta|form|input|button|video|audio)\b|\bon[a-z]+\s*=|\bhref\b|\bsrc\s*=|url\s*\(|javascript:|@import|data:", re.I)
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _tags_only(page: str) -> str:
    return " ".join(re.findall(r"<[^>]*>", page))


def view_strings(v: dict) -> list:
    """Every sentence of the view that a drawing may repeat as it is. The market's own price and title are not among them."""
    out = [v["question"]["text"]]
    for p in v["parts"]:
        out += [about(p["start"].get("sentence"))]
        out += [p["name"]] + [str(c[k]) for c in p["start"].get("cases") or [] for k in ("case", "how") if c.get(k)]
        out += [x for s in p["steps"] for x in (s["name"], _stop(s["learned"]))]
    for w in v["would_change"]:
        out += [str(w[k]) if k == "when" else _stop(str(w[k])) for k in ("event", "when") if w.get(k)]
    n = v.get("neighbours") or {}
    lad = n.get("ladder")
    out += ([lad["text"]] + [r["text"] for r in lad["rungs"]] if lad else []) + [r["name"] for r in n.get("rivals") or []] + [n.get("own")]
    now, last = _date(v["as_of"]), _date(v["question"]["deadline"])
    out += [day(v["as_of"]), day(v["question"]["deadline"])]
    if last > now:
        out += [" ".join(_left(now, last))] + [w for _, w in _ticks(now, last)]
    return sorted({re.sub(r"\s+", " ", html.unescape(_e(x))).strip() for x in out if x}, key=len, reverse=True)


def view_figures(v: dict) -> set:
    """Every number that code may print: the view's own chances as the report writes them, the numbers of the steps, whole points and counts."""
    from .graphics import left_after
    ps = [v["q"]] + left_after(v)
    pts = {0, 100}
    for p, rows in _chapters(v):
        ps += [p["p"], p["start"]["p"]] + [x for r in rows for x in (r["a"], r["b"])]
        pts |= {r["n"] for r in rows} | {abs(_r(r["b"]) - _r(r["a"])) for r in rows} | {abs(_r(p["p"]) - _r(p["start"]["p"]))}
        pts |= {x for x in (p["start"].get("n"), p["start"].get("k"), len(v["parts"])) if x is not None}
    n = v.get("neighbours") or {}
    ps += [r["p"] for r in (n.get("ladder") or {}).get("rungs") or []] + [r["p"] for r in n.get("rivals") or []] + [s["whole"][0] for s in _steps(v)[:1]]
    left = [_r(x) for x in left_after(v)]
    pts |= {100 - x for x in left} | {a - b for a, b in zip([100] + left, left)}  # what the river lets go
    return {str(x) for x in pts} | {m for p in ps for m in _NUM.findall(pct_text(p))}


def words_of(page: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", page)))


def check(page: str, v: dict, also=()) -> None:
    """Raises if a drawing holds anything but safe shapes and the view's own numbers. ``also``: more chances that it may print (``apart``: the market's)."""
    bad = UNSAFE.search(_tags_only(page))
    if bad:
        raise CannotDraw(f"unsafe markup: {bad.group(0)}")
    if "nan" in _tags_only(page).lower().split() or re.search(r"[:\" ](?:nan|-?inf)\b", _tags_only(page)):
        raise CannotDraw("a position that is no number")
    text = " " + words_of(page) + " "
    for s in view_strings(v):  # whole words only: a bar of "7%" must not eat the end of "97%"
        text = re.sub(r"(?<![\w%])(?<!\d[.,])" + re.escape(s) + r"(?![\w%])", " ", text)
    ok = view_figures(v) | {m for p in also for m in _NUM.findall(pct_text(p))}
    stray = [x for x in _NUM.findall(text) if x not in ok]
    if stray:
        raise CannotDraw(f"a number that is not in the view: {stray[0]}")


# ------------------------------------------------------------------ every figure and every level in its own place
_FIGURE = re.compile(r'<(p|b|span) class="(?:[^"]* )?(?:n|num|mark|bar)(?: [^"]*)?"[^>]*>(.*?)</\1>|<span class="mv"><span[^>]*>[^<]*</span> (up|down) ([^<]*)</span>')


def shown(page: str) -> list:
    """The figures of a drawing in the order of the page: chances, step numbers, points and the bars of a ladder. Not the sentences and not the names, which ``check`` covers."""
    out = []
    for m in _FIGURE.finditer(page):
        out.append(words_of(m.group(2)).strip().rstrip(".") if m.group(1) else " ".join(words_of(f"{m.group(3)} {m.group(4)}").split()))
    return out


def _pair(a: float, b: float) -> list:
    return [pct_text(a), pct_text(b)] if pct_text(a) != pct_text(b) else [f"stays at {pct_text(b)}"]


def _moved(r: dict) -> list:
    d = _r(r["b"]) - _r(r["a"])
    return [f"{'up' if d > 0 else 'down'} {abs(d)} point{'s' if abs(d) != 1 else ''}"] if d else []


def _figures(v: dict, plan: dict, page: str) -> list:
    """What ``shown`` must find, worked out from the view."""
    form, q, a, rows = plan["form"], pct_text(v["q"]), pct_text(v["parts"][0]["start"]["p"]), _steps(v)
    told = [a] + [x for r in rows for x in _pair(r["a"], r["b"]) + _moved(r) + [str(r["n"])]]
    if form == "ladder":
        was = [a] if 'started at <b class="n">' in page else []  # left out where it would stand on our own figure
        bar = lambda c: " ".join(((v["neighbours"]["ladder"].get("word") or "") + " " if c.get("ours") else "").split() + c["text"].split())  # noqa: E731
        return [x for c in _basins(v) for x in (was if c.get("ours") else []) + [pct_text(c["p"]), bar(c)]] + told + [q]
    if form == "clue":
        h = _hero(v, plan.get("hero"))
        return [a] + [x for r in rows for x in _pair(r["a"], r["b"]) + _moved(r) + ([str(r["n"])] if r["n"] != h["n"] else [])] + [q]
    if form == "window":
        return [str(r["n"]) for r in rows] + [a, _left(_date(v["as_of"]), _date(v["question"]["deadline"]))[0], q] + told
    if form == "record":
        s = v["parts"][0]["start"]
        return [f"{s['k']} of {s['n']}"] + ([a] + [x for r in rows for x in _pair(r["a"], r["b"]) + [str(r["n"])] + _moved(r)] if len(rows) <= 3 else told) + [q]
    first = pct_text(rows[0]["whole"][0]) if rows else q
    if form == "delta":
        since = [first] if 'started at <b class="n">' in page else []
        return [q] + since + [pct_text(r["p"]) for r in _arms(v, plan.get("order"))] + [x for p, rs in _chapters(v) for x in _pair(p["start"]["p"], p["p"]) + [y for r in rs for y in _moved(r) + [str(r["n"])]]]
    return [first] + [x for r in rows for x in _pair(*r["whole"])] + [q, pct_text(float(v["market_says"]["p"]))]  # apart


def _levels(v: dict, plan: dict, page: str) -> tuple:
    """(what the drawing holds, what it must hold): the heights, widths and lines that stand for a chance, in percent."""
    form, q, a, rows = plan["form"], 100 * v["q"], 100 * v["parts"][0]["start"]["p"], _steps(v)
    got = lambda rx: [float(x) for m in re.findall(rx, page) for x in ([m] if isinstance(m, str) else m)]  # noqa: E731
    n = r"(-?[\d.]+)"
    if form == "ladder":
        old = [a] * (_r(a / 100) != _r(q / 100)) + [a] * ('started at <b class="n">' in page)  # its line and its label
        want = [x for c in _basins(v) for x in [100 * c["p"]] + (old if c.get("ours") else []) + [100 * c["p"]]]
        return got(rf'class="(?:fill|n lvl[^"]*|from[^"]*|was[^"]*)" style="(?:height|bottom):{n}%'), want
    if form == "clue":
        ways = [(a, a)] + [w for r in rows for w in ([(100 * r["a"], 100 * r["b"])] if r["a"] != r["b"] else []) + [(100 * r["b"], 100 * r["b"])]] + [(q, q)]
        return got(rf"{n} 0C{n} 55 {n} 45 {n} 100") + got(rf'd="M0 0H{n}L'), [x for x0, x1 in ways for _ in range(3) for x in (x0, x0, x1, x1)] + [q]
    if form == "window":
        rim = re.search(r'class="rim" d="M([^"]*)"', page)
        line = [float(x) for x in re.findall(r"-?[\d.]+", rim.group(1))][1::2] if rim and f'class="yes" d="M{rim.group(1)}L100 100L0 100Z"' in page else []  # the water ends at its rim
        now, last = _date(v["as_of"]), _date(v["question"]["deadline"])
        bars = [100 * (w["span"][0] - now).days / (last - now).days for w in _ahead(v, plan.get("order"))[:4] if w["span"]]
        return (line + got(rf'class="mark" style="[^"]*bottom:{n}%') + got(rf'class="(?:fill|n lab[^"]*|n q[^"]*)" style="(?:height|bottom):{n}%') + got(rf'<i style="left:{n}%;width:'),
                [100 - a] + [100 - 100 * x for r in rows for x in (r["a"], r["a"], r["b"], r["b"])] + [100 - q] + [50 * (r["a"] + r["b"]) for r in rows] + [a, q, q] + [min(b, 98.5) for b in bars])
    if form == "record":
        return [float(x == "yes") for x in re.findall(r'<li class="(yes|no)">', page)], [float(bool(c["yes"])) for c in v["parts"][0]["start"]["cases"]]
    if form == "delta":
        arms = [v["q"]] + [r["p"] for r in _arms(v, plan.get("order"))]
        arms += [1 - sum(arms)] if 1 - sum(arms) >= .01 else []
        x = got(rf'd="M{n} 0V12C{n} 50 {n} 35 {n} [\d.]+H{n}C{n} 35 {n} 50 {n} 12V0Z"')
        return [y for i in range(0, len(x), 8) for y in (x[i + 7] - x[i], x[i + 4] - x[i + 3])], [100 * p for p in arms for _ in range(2)]
    k = 100 * float(v["market_says"]["p"])  # apart
    pts = [100 * rows[0]["whole"][0]] * 2 + [100 * x for r in rows for x in r["whole"]]
    return got(rf'class="us" d="M{n} 0C[^"]* {n} 100"') + got(rf'class="(?:them|no)" d="M{n} 0[VL]') + got(rf'<i class="(?:us|them)" style="left:{n}%'), pts + [k] * (2 * len(rows) + 2) + [q, k]


def check_places(page: str, v: dict, plan: dict) -> None:
    """Raises if a figure or a level is not the one that belongs in its place."""
    got, want = shown(page), _figures(v, plan, page)
    if got != want:
        i = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        raise CannotDraw(f"a figure in the wrong place: {(got + ['nothing'])[i]} instead of {(want + ['nothing'])[i]}")
    got, want = _levels(v, plan, page)
    if len(got) != len(want) or any(abs(x - y) > .021 for x, y in zip(got, want)):
        raise CannotDraw("a level that is not the stored value")


# ------------------------------------------------------------------ the figure
def summary(v: dict, plan: dict) -> str:
    """One or two plain sentences for people who cannot see the drawing."""
    if plan["form"] == "river":
        return river_summary(v)
    return _say_clue(v, plan.get("hero")) if plan["form"] == "clue" else FORMS[plan["form"]]["say"](v)


def draw(v: dict, plan: dict) -> str:
    """One form, checked. Raises if it cannot be drawn."""
    if plan["form"] == "river":
        return graphic(v, "river")
    note = f'<p class="g-note d-cap">{_e(plan["caption"])}</p>' if plan.get("caption") else ""
    page = f'<figure class="g d-{plan["form"]}"><figcaption class="vh">{_e(summary(v, plan))}</figcaption>{FORMS[plan["form"]]["draw"](v, plan)}{note}</figure>'
    check(page, v)
    check_places(page, v, plan)
    return page


def figure(v: dict, proposal=None) -> tuple:
    """(html, plan that was used). A proposal that fails falls back to what code would choose, and that falls back to the river."""
    plans = []
    if proposal is not None:
        from .drawing_idea import read
        try:
            plans.append(read(proposal, v))
        except Exception as e:  # noqa: BLE001
            print(f"NOTE: the model's idea for the drawing was not used ({e})", file=sys.stderr)
    plans.append(choose(v))
    for plan in plans:
        try:
            return draw(v, plan), plan
        except Exception as e:  # noqa: BLE001 - a report never fails because of its drawing
            print(f"NOTE: the drawing “{plan['form']}” was not used ({type(e).__name__}: {e})", file=sys.stderr)
    return graphic(v, "river"), {"form": "river", "why": RIVER_WHY, "by": "fallback"}
