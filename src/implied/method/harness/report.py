"""The report that explains itself: one self-contained HTML page (no external loads) from an ``explain-v1`` view.

    render_page(view, design="broadsheet") -> html

The story is static HTML (numbers from ``explain.py``), so it reads and prints without JavaScript. Two places recalculate live with
``explain.ARITH_JS``: "Where do you disagree?" (in words) and the folded expert section (sliders). "Where do you disagree?" shows the facts
and never our answers, on the screen or to a screen reader, until the reader has answered everything and asks for the comparison; the link
"Make your own forecast first" hides our number everywhere else too. Three designs of the same content:

* ``broadsheet``  to read: a newspaper explainer in one column, the running total in the margin;
* ``path``        to see: the forecast as a line that moves down the page, one bend per step;
* ``brief``       to take to a meeting: a numbered note with one table, made for A4 paper.

Internal codes and log-odds appear only inside ``<details id="experts">``; tests/method/test_report.py checks the visible text.
"""

from __future__ import annotations

import html
import json
import math
import re
import sys
from typing import Optional
from urllib.parse import unquote, urlsplit

from .explain import (ARITH_JS, CHOICE_WORDS, CHOICES, _count, build_view, day, pct_text, strength_words)
from ..arithmetic import logit
from .report_css import BASE, DESIGN_CSS

__all__ = ["DESIGNS", "DEFAULT_DESIGN", "render_page", "report_html"]

DESIGNS = {"broadsheet": "To read: a newspaper explainer, one column, the number in the margin.",
           "path": "To see: the forecast is a line that bends at every step.",
           "brief": "To take to a meeting: a numbered note with one table, made for paper."}
DEFAULT_DESIGN = "broadsheet"
DEFAULT_GRAPHIC = "auto"  # drawing.py picks a form from the shape of the question, and the river (Arjun's choice of 24 Dec 2026) whenever it is in doubt; "river" here switches that off
CHECKED = "The format and sums were checked. This does not mean that the forecast is right."
START_CHOICES = ((3, "almost never"), (10, "rarely"), (25, "sometimes"), (50, "half of the time"), (75, "often"), (90, "usually"),
                 (97, "almost always"))


def _e(x) -> str:
    """Text for a reader (a straight apostrophe inside a word becomes a typographic one)."""
    return html.escape(re.sub(r"(?<=\w)'(?=\w)", "’", "" if x is None else str(x)))


def _r(p: float) -> int:
    return int(math.floor(100 * p + 0.5))


def _link(url: Optional[str], text: str) -> str:
    if url and re.match(r"https?://", url):
        return f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">{_e(text)}</a>'
    return _e(text)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _stop(s: str) -> str:
    return s if not s or s.endswith((".", "!", "?", "”")) else s + "."


def _move(a: float, b: float) -> tuple:
    """("▼", "down 3 points", "down"), from the rounded numbers the reader sees."""
    d = _r(b) - _r(a)
    if d == 0:
        return ("▲" if b > a else "▼" if b < a else "■", "less than a point " + ("up" if b > a else "down") if a != b else "no change", "flat")
    return ("▲" if d > 0 else "▼", f"{'up' if d > 0 else 'down'} {abs(d)} point{'s' if abs(d) != 1 else ''}", "up" if d > 0 else "down")


def _from_to(a: float, b: float) -> str:
    if pct_text(a) == pct_text(b):
        return f'<span class="n">stays at {pct_text(b)}</span>'
    return f'<span class="n was">{pct_text(a)}</span> <span class="arr" aria-hidden="true">→</span><span class="vh"> to </span> <span class="n">{pct_text(b)}</span>'


def _chapters(v: dict) -> list:
    """[(part, [row, ...])]; a row is the start or a step, numbered through the whole page."""
    out, n = [], 0
    for p in v["parts"]:
        rows = []
        for s in p["steps"]:
            n += 1
            a, b = s["link"]
            src = _start_links(s)
            if s["kind"] == "news" and s["published_at"]:
                src += f", {'last edited on ' if 'wikipedia.org' in (s['source_url'] or '') else ''}{day(s['published_at'])}"  # a wiki's date says nothing about how far its list goes
            if s.get("weak_source"):
                src += ". Weak source: this site repackages other people’s stories"
            rows.append({**s, "n": n, "a": a, "b": b, "src": src})
        out.append((p, rows))
    return out


def _sign(v: dict) -> str:
    return "×" if v["structure"]["kind"] == "chain" else "+"


def _maker(m: Optional[str]) -> str:
    m = (m or "").lower()
    if any(x in m for x in ("claude", "sonnet", "opus", "haiku")):
        return "Claude, an AI model, judged the evidence. Ordinary code did the sums."
    if any(x in m for x in ("qwen", "ollama", "llama", "gemma")):
        return "A small AI model on our own computer judged the evidence. Ordinary code did the sums."
    return "An AI model judged the evidence. Ordinary code did the sums."


# ------------------------------------------------------------------ shared pieces
def _dateline(v: dict) -> str:
    nw = (v.get("expert") or {}).get("news") or {}
    until = nw.get("covered_until") if nw.get("source") == "gkg" else None
    got = "with prices up to {}, but without any news" if nw.get("no_index") or nw.get("failed") else "with news and prices up to {}"
    if until and day(until) != day(v["as_of"]) and until < v["as_of"] and "without" not in got:
        got = "with prices up to {} and news up to " + day(until)
    return (f'<p class="dateline"><span>{_e(v.get("label") or "Forecast")}</span> <span>Made on {day(v["made_at"])}, '
            f'{got.format(day(v["as_of"]))}</span></p>')


def _notices(v: dict) -> str:
    out = "".join(f'<p class="alert{" seen" if "%" in a else ""}"><strong>Warning.</strong> {_e(a)}</p>' for a in v.get("alerts") or [])  # "seen": hidden while a reader makes a forecast first
    if v.get("fact"):  # a bare fact that no step holds; it stays visible while a reader makes a forecast first
        out += f'<p class="notice{" seen" if "%" in v["fact"] else ""}"><strong>Also good to know.</strong> {_e(v["fact"])}</p>'
    if v.get("notice"):
        out += f'<p class="notice seen"><strong>Please note.</strong> {_e(v["notice"])}</p>'
    return out


def _yes_if(v: dict) -> str:
    q = v["question"]
    text = re.sub(r"\s+", " ", q["yes_if"]).strip()
    edge = "".join(f"<li>{_e(x)}</li>" for x in q["edge_cases"])
    return (f'<details class="yesif" data-print><summary>What exactly counts as Yes?</summary><p>{_e(text)}</p>'
            f'<p>Last day: {day(q["deadline"])}.</p>' + (f"<p>Cases near the line:</p><ul>{edge}</ul>" if edge else "") + "</details>")


def _what_moves(v: dict) -> str:
    r = v["range"]
    w = [logit(b) - logit(a) for a, b in (r["start_only"], r["strength_only"])]
    if w[0] > 2.5 * w[1]:
        return f"Most of that comes from the choice of the starting point{'s' if len(v['parts']) > 1 else ''}."
    if w[1] > 2.5 * w[0]:
        return "Most of that comes from how strongly we count the evidence."
    return f"The starting point{'s' if len(v['parts']) > 1 else ''} and the strength of the evidence both matter."


UNSTABLE = 0.15  # answers further apart than this: the page says that the forecast is not stable


def _votes(v: dict) -> str:
    """What every run said, when the evidence was weighed more than once. It opens the text about how much the answer depends on our choices."""
    q = sorted(v["range"].get("votes") or [])
    asked = v["range"].get("asked") or len(q)
    bad = asked - len(q)
    lost = f"{_count(bad)} of the {_count(asked).lower()} answers {'was' if bad == 1 else 'were'} missing or failed our checks and {'does' if bad == 1 else 'do'} not count. " if bad > 0 and q else ""
    if len(q) < 2:
        return f"We asked the AI model to weigh the evidence {_count(asked).lower()} times. {lost}So this forecast rests on a single answer. " if lost else ""
    xs = [pct_text(x) for x in q]
    same = f"each time from the same starting point{'s' if len(v.get('parts') or []) > 1 else ''}"  # so the spread is less than between whole new runs
    if len(set(v["range"].get("vote_starts") or [])) > 1:  # harness-v0.4.8, --starts three
        same = "each time from another starting point: the count of past cases, our rougher first start, or halfway between the two"
    if len(set(xs)) == 1:
        return f"We had the AI model weigh the evidence {_count(asked).lower()} times, {same}. {lost}{'The others all' if lost else 'It'} gave <b>{xs[0]}</b>{'' if lost else ' each time'}. "
    s = f"We had the AI model weigh the evidence {_count(asked).lower()} times, {same}. {lost}Its {'other ' if lost else ''}answers: <b>{', '.join(xs)}</b>. We show the {'middle' if len(q) % 2 else 'lower' if len(q) == 2 else 'second'} one. "
    return s + (f"<b>The answers are far apart, so this forecast is not stable. Read it as a range, {xs[0]} to {xs[-1]} or wider, not as one number.</b> " if q[-1] - q[0] > UNSTABLE else "")


def _range_text(v: dict) -> str:
    r = v["range"]
    return (f'{_votes(v)}With other sensible choices, the answer would be anywhere from <b>{pct_text(r["lo"])}</b> to <b>{pct_text(r["hi"])}</b>. '
            f'We tried lower and higher starting points, and weaker and stronger evidence. {_what_moves(v)} '
            "This is not a margin of error. It only shows what our own choices do to the number.")


def _ruler(v: dict) -> str:
    r, q = v["range"], v["q"]
    lab = f"On a scale from 0% to 100%: the forecast is {pct_text(q)}; with other choices it runs from {pct_text(r['lo'])} to {pct_text(r['hi'])}"
    ticks = "".join(f'<i style="left:{t}%"></i>' for t in range(0, 101, 10))
    return (f'<div class="ruler" role="img" aria-label="{lab}"><div class="track">{ticks}<b class="band" style="left:{100 * r["lo"]:.2f}%;'
            f'width:{100 * (r["hi"] - r["lo"]):.2f}%"></b><b class="mark" style="left:{100 * q:.2f}%"></b></div>'
            '<div class="ends"><span>0% never</span><span>50%</span><span>100% certain</span></div></div>')


_BRACE = ('<svg class="brace" viewBox="0 0 100 12" preserveAspectRatio="none" aria-hidden="true"><path d="M.6 .8C.6 5 1.6 6 5 6L45 6C48.6 6 50 7 50 11.2C50 7 51.4 6 55 6L95 6C98.4 6 99.4 5 99.4 .8"/></svg>')
_OPS = {"×": "times", "+": "plus", "=": "is"}


def _op(sign: str) -> str:
    return f'<li class="op"><span aria-hidden="true">{sign}</span><span class="vh"> {_OPS[sign]} </span></li>'


def _start_short(s: dict, given: bool = False) -> str:
    """Where a start comes from, in one sentence for the sum."""
    at = pct_text(s["p"])
    if s["kind"] == "market":
        return f"The price of a similar question on a prediction market puts the start at {at}." + (" That price does not take the link before it for granted." if given else "")
    if s["kind"] == "category":
        m = re.search(r"Of ([\d,]+) past questions about (.+?), (\d+%) ended", s["sentence"])
        if m and "shared equally over" in s["sentence"]:
            what = "routes" if "routes" in s["sentence"] else "steps"
            return f"Of {m[1]} past questions about {m[2]}, {m[3]} ended in Yes. Shared over all our {what}, that gives {at} for this one."
        return f"We start at {at}, from how often past questions on the same broad subject ended in Yes."
    if s["kind"] == "same_kind":  # made from events, not from the k and n of the markets in them; the record says so in its sentence
        m = re.search(r"Among (\d+) past questions of the same kind, (\d+%) ended", s["sentence"])
        return f"Among {m[1]} past questions of the same kind, {m[2]} ended in Yes. We start at {at}." if m else f"We start at {at}, from past questions of the same kind."
    k, n = s.get("k"), s.get("n")
    if n and k is not None:
        share = k / n
        if pct_text(share) == at:
            return f"We start at {at}, because {k:g} of {n} similar past cases ended in Yes."
        near = "a little closer to 50%, because there are only a few" if abs(s["p"] - 0.5) < abs(share - 0.5) else "after a correction for how few there are"
        return f"{k:g} of {n} similar past cases ended in Yes. We start at {at}, {near}."
    return f"We start at {at}."


def _part_why(p: dict, rows: list) -> str:
    """Why a part has its number: the start, the step that moved it most (with its reason), and the strongest one the other way."""
    out = _e(_start_short(p["start"], bool(p.get("given"))))
    moving = [r for r in rows if strength_words(r["log_lr"]) != "no effect"]
    if not moving:
        return out + (" Nothing that we found moved it much." if rows else "")
    top = max(moving, key=lambda r: abs(r["log_lr"]))
    name = lambda r: f'<a href="#step-{r["n"]}">{_e(r["name"].rstrip("."))}</a>'  # noqa: E731
    out += f' What {"raised" if top["log_lr"] > 0 else "lowered"} it most: {name(top)}. {_e(_stop(top["why"]))}'
    other = [r for r in moving if r["log_lr"] * top["log_lr"] < 0]
    if other:
        o = max(other, key=lambda r: abs(r["log_lr"]))
        out += f' What {"raised" if o["log_lr"] > 0 else "lowered"} it most: {name(o)}.'
    return out


def _if_given(p: dict) -> str:
    """"if Anthony Albanese is still Prime Minister": a link's number holds only when the one before it has happened."""
    g = (p.get("given") or "").strip().rstrip(".")
    if not g:
        return ""
    return f'<span class="if">if {_e(g[:1].lower() + g[1:] if g.startswith(("It ", "The ", "A ", "An ", "There ", "This ", "That ")) else g)}</span>'


def _rounded(v: dict) -> str:
    """One short line when the printed numbers do not give the printed result. No number is changed to make them fit."""
    ps, q = [_r(p["p"]) for p in v["parts"]], _r(v["q"])
    chain = v["structure"]["kind"] == "chain"
    got = _r(math.prod(x / 100 for x in ps) + 1e-9) if chain else sum(ps)
    if got == q:
        return ""
    return (f'<p class="eqnote">The numbers above are rounded. {"Multiplied" if chain else "Added up"} as printed they give {got}%; '
            f'with the exact numbers it is {pct_text(v["q"])}.</p>')


def _term(n: str, name: str, why: str = "", cls: str = "", more: str = "") -> str:
    return (f'<li class="term{cls}"><span class="n">{n}</span>{_BRACE}<span class="t">{name}</span>{more}' + (f'<p class="tw">{why}</p>' if why else "") + "</li>")


def _signed(d: int) -> str:
    return f'<span aria-hidden="true">{"+" if d > 0 else "−"}{abs(d)}</span><span class="vh">{"plus" if d > 0 else "minus"} {abs(d)} point{"s" if abs(d) != 1 else ""}</span>'


def _equation(v: dict) -> str:
    """The sum, large: a chain as a product, routes as a sum, and a question with one part as its start and the points that each step moved it."""
    ch = _chapters(v)
    if len(ch) > 1:
        cells = _op(_sign(v)).join(_term(pct_text(p["p"]), f'<a href="#part-{i + 1}">{_e(p["name"])}</a>', _part_why(p, rows), more=_if_given(p)) for i, (p, rows) in enumerate(ch))
        return f'<div class="eq many"><ol class="terms">{cells}{_op("=")}{_term(pct_text(v["q"]), "Our forecast", cls=" total")}</ol>{_rounded(v)}</div>'
    p, rows = ch[0]
    if not rows:
        return ""
    cells, small = _term(pct_text(p["start"]["p"]), '<a href="#start-1">Where we started</a>', _e(_start_short(p["start"])), " begin"), []
    for r in rows:
        d = _r(r["b"]) - _r(r["a"])
        if d == 0:
            small.append(r)
            continue
        cells += _term(_signed(d), f'<a href="#step-{r["n"]}">{_e(r["name"])}</a>', _e(_stop(r["why"])), " up" if d > 0 else " down")
    cells += _term(f'<span class="is" aria-hidden="true">=</span>{pct_text(v["q"])}', "Our forecast", cls=" total")
    note = "The changes are in percentage points, in the order below. They depend on that order: a step that comes earlier or later would show a somewhat different change, but the forecast would be the same."
    if small:
        names = " and ".join(f'<a href="#step-{r["n"]}">{_e(r["name"].rstrip("."))}</a>' for r in small)
        note += f' Less than a point, so not in the sum: {names}.'
    return f'<div class="eq one"><ol class="terms">{cells}</ol><p class="eqnote">{note}</p></div>'


def _futures(v: dict) -> list:
    """[(name, how many of 100 futures are left)] of a chain; for routes, how many each one adds."""
    left, out = 1.0, []
    for p in v["parts"]:
        left = left * p["p"] if v["structure"]["kind"] == "chain" else p["p"]
        out.append((p["name"], left))
    return out


def _funnel(v: dict) -> str:
    if len(v["parts"]) < 2:
        return ""
    chain = v["structure"]["kind"] == "chain"
    rows, off = [f'<li><span class="bar"><i style="width:100%"></i></span><span class="lab"><b>100</b> possible futures</span></li>'], 0.0
    for name, x in _futures(v):
        rows.append(f'<li><span class="bar"><i style="margin-left:{100 * off:.1f}%;width:{max(100 * x, .6):.1f}%"></i></span>'
                    f'<span class="lab"><b>{_r(x)}</b> {"in which also: " if chain and len(rows) > 1 else "in which: "}{_e(name)}</span></li>')
        off += 0 if chain else x
    if not chain:
        rows.append(f'<li class="sum"><span class="bar"><i style="width:{100 * v["q"]:.1f}%"></i></span><span class="lab"><b>{_r(v["q"])}</b> in all</span></li>')
    return f'<ol class="funnel">{"".join(rows)}</ol>'


def _how_it_combines(v: dict) -> str:
    n = _count(len(v["parts"]))
    if v["structure"]["kind"] == "chain":
        t = (f"{n} things must {'both' if len(v['parts']) == 2 else 'all'} happen, one after the other. So we work out how likely each one is, assuming that the ones before it have "
             "happened, and multiply. The answer can never be higher than the weakest link.")
    elif v["structure"]["kind"] == "routes":
        t = f"There are {n.lower()} separate ways to a Yes, and only one of them can happen. So we work out how likely each one is, and add."
    else:
        return ""
    return f'<p class="combine">{t}{" " + _e(_stop(v["structure"]["note"])) if v["structure"].get("note") else ""}</p>'


def _part_head(v: dict, i: int, p: dict) -> str:
    if len(v["parts"]) < 2:
        return ""
    word = "Link" if v["structure"]["kind"] == "chain" else "Route"
    given = f' <span class="given">This assumes: {_e(_stop(p["given"][:1].lower() + p["given"][1:] if p["given"].startswith(("It ", "The ", "A ", "An ")) else p["given"]))}</span>' \
        if p.get("given") else ""
    return (f'<header class="parthead" id="part-{i + 1}"><h3><span class="k">{word} {i + 1} of {len(v["parts"])}</span> {_e(p["name"])}</h3>'
            f'<p>{_e(p["question"])}{given}</p></header>')


def _start_words(s: dict) -> str:
    """The start's sentence, which code wrote into the record, in the words that first-time readers understood. No number changes."""
    t = re.sub(r"With (?:so few|only (\d+)) cases we start a little closer to the middle", lambda m: f"With {'only ' + m.group(1) if m.group(1) else 'so few'} cases luck plays a part, "
               "so we start a little closer to 50%", s["sentence"])
    m = re.search(r"Together that is (\d+) of (\d+) different cases", t)
    if m:
        both = sum(c["n"] or 0 for c in s.get("counts") or []) - int(m.group(2))
        t = t.replace(m.group(0), (f"{both} of the cases are in both counts. Counting every case once" if both > 0 else "No case is in both counts. Together") + f", that gives {m.group(1)} of {m.group(2)}")
        t = t.replace("We counted past cases twice, each time with a rule of its own.", "We looked for past cases twice, separately, so that the start does not hang on one search.")
    return _e(t.replace("but does not assume what comes before in the chain", "but it does not take for granted that the earlier link has already happened"))


def _weight_note(note: str) -> str:
    """"Counts half: ... Counts half: ..." is a quarter, and says of what."""
    note = note.replace("this page retells another outlet's report", "this page repeats what others reported first")
    why = re.findall(r"Counts half: (.*?)\.(?= |$)", note)
    if not why:
        return note
    rest = re.sub(r"Counts half: .*?\.(?: |$)", "", note).strip()
    return f"We give this only {'half' if len(why) == 1 else 'a quarter'} of its weight, because {' and because '.join(why)}." + (f" {rest}" if rest else "")


def _start_links(s: dict) -> str:
    """The source of a start, or of both counts behind it."""
    seen = {c["source_url"]: c["source_label"] for c in s.get("counts") or []}
    same = len(set(seen.values())) < len(seen)
    return " and ".join(_link(u, f"{x} ({w} count)" if same else x) for (u, x), w in zip(seen.items(), ("first", "second"))) if len(seen) > 1 else _link(s["source_url"], s["source_label"])


def _page_name(u: str) -> str:
    """"15th Politburo Standing Committee of the ..." from an address that says it, else the site."""
    x = urlsplit(u)
    name = unquote(x.path.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")
    return name if "wikipedia.org" in x.netloc and name else x.netloc.removeprefix("www.") or u


def _pages(s: dict) -> str:
    """A count that rests on several pages names them all."""
    if not s.get("pages"):
        return ""
    links = ", ".join(f"{_link(u, _page_name(u))}" for u in s["pages"])
    what = "its beginning or some of its dates stand on" if s.get("kind") == "record" else "name some of the cases"
    return f"<p>Other pages that it opened for this count, and that {what}: {links}.</p>"


def _cases(s: dict) -> str:
    """Every case of a count, folded, so that a reader can check it."""
    if not s.get("cases"):
        return ""
    if s["kind"] == "record":
        li = "".join(f'<li><b>{"Yes" if c["yes"] else "No"}</b> {_e(c["case"])}{". " + _e(c["how"]) if c.get("how") else ""}</li>' for c in s["cases"])
        two = "".join(f'<details class="cases"><summary>The second search: {c["k"]} of {c["n"]} periods</summary><p>{_e(c["rule"] or "")}</p><p>Source: {_link(c["source_url"], c["source_label"])}. The dates were checked in the same way.</p></details>'
                      for c in s["counts"][1:])
        return (f'<details class="cases"><summary>The {s["counts"][0]["n"]} periods we counted</summary><p>{_e(s["rule"] or "")}</p><ul>{li}</ul>'
                f'<p>An AI model read the dates from the page. Ordinary code looked for the dates there, made the periods and counted. Nobody has checked whether the list is complete, or what happened on each date.</p>{_pages(s)}</details>{two}')
    li = "".join(f'<li><b>{"Yes" if c["yes"] else "No"}</b> {_e(c["case"])}{", " + _e(c["how"]) if c.get("how") else ""}</li>' for c in s["cases"])
    return (f'<details class="cases"><summary>The {len(s["cases"])} cases we counted</summary>{"<p>What we counted: " + _e(_stop(s["rule"])) + "</p>" if s.get("rule") else ""}'
            f'<ul>{li}</ul><p>An AI model read this list from the page and decided which cases are a Yes. Ordinary code added them up.</p>{_pages(s)}</details>')


def _refused(p: dict) -> str:
    """The counts that the program did not accept for this part, and why (harness-v0.4.13)."""
    li = "".join(f'<li>{_e(_stop(r["what"]))} <b>Why not:</b> {_e(r["why"])}</li>' for r in p.get("refused") or [])
    n = len(p.get("refused") or [])
    return f'<details class="cases refused" data-print open><summary>{"A count" if n == 1 else f"{_count(n)} counts"} that we found but did not use</summary><ul>{li}</ul></details>' if n else ""


def _weak(s: dict) -> str:
    return ' <span class="tag">weak starting point</span>' if s["weak"] else ""


def _weigh(v: dict, r: dict) -> str:
    """Why a step moved the number this much, as far as code knows it: our judgement in words, the weight, and that numbers near 0% or 100% move less."""
    if r["kind"] == "record":
        return f'<p class="stepnote">{_e(r["note"])}</p>{_cases(r)}'
    w = strength_words(r["log_lr"])
    what = {"chain": "this link", "routes": "this route"}.get(v["structure"]["kind"], "the forecast")
    if w == "no effect":
        t = f"In our judgement it says very little about this question, so it hardly moves {what}."
    else:
        how, way = w.split(" ")
        t = f"In our judgement it points {how} to {way}."
        if how != "slightly" and max(r["a"], r["b"]) < 0.15:
            t += " Close to 0%, a push like this moves the number by less than it would near 50%."
        elif how != "slightly" and min(r["a"], r["b"]) > 0.85:
            t += " Close to 100%, a push like this moves the number by less than it would near 50%."
    note = _e(_weight_note(r["note"])) + " " if r.get("note") else ""
    return f'<p class="stepnote">{note}{_e(t)}</p>'


def _without(v: dict, r: dict) -> str:
    return f'Without this step, the {"whole " if len(v["parts"]) > 1 else ""}forecast would {"still " if pct_text(r["without"]) == pct_text(v["q"]) else ""}be <b>{pct_text(r["without"])}</b>.'


def _about_without(v: dict) -> str:
    """Readers compared "up 5 points" with "without this step" and took the difference for a mistake."""
    if sum(len(p["steps"]) for p in v["parts"]) < 2:
        return ""
    return ('<p class="aumann">“Without this step” takes out one step and keeps all the others. The result can differ by a few points from the change shown next to the step, '
            'because it also depends on where the other steps have brought the forecast.</p>')


def _most(v: dict) -> str:
    steps = [r for p, rows in _chapters(v) for r in rows]
    if len(steps) < 2:
        return ""
    top = max(steps, key=lambda r: abs(logit(v["q"]) - logit(r["without"])))
    return (f'<p class="most">After the starting point{"s" if len(v["parts"]) > 1 else ""}, the step that counts most is “{_e(top["name"])}”. '
            f'Without it, the forecast would be {pct_text(top["without"])} instead of {pct_text(v["q"])}.</p>')


def _left_out(v: dict) -> str:
    """What was looked at and left out. The automatic search's stray headlines and a market's other outcomes are only counted: a list of them helped nobody."""
    if not v["not_used"]:
        return ""
    stray = [x for x in v["not_used"] if x.get("auto") and re.search(r"nothing to do with|unrelated|does not (?:bear|concern)|not concern|no (?:clear )?bearing", x["why"] or "", re.I)]
    twin = [x for x in v["not_used"] if x["name"] == "Another outcome of a market already used"]
    show = [x for x in v["not_used"] if x not in stray and x not in twin]
    li = "".join(f'<li><b>{_link(x["source_url"], x["name"])}</b>{" " + _e(_stop(x["why"])) if x["why"] else ""}</li>' for x in show)
    if twin:
        li += f'<li>{_count(len(twin))} other price{"s" if len(twin) > 1 else ""} from a market that we already use. {"They" if len(twin) > 1 else "It"} would say the same thing twice.</li>'
    if stray:
        li += f'<li>{_count(len(stray))} headline{"s" if len(stray) > 1 else ""} from our automatic news search that turned out to be about something else.</li>'
    return f'<details class="leftout"><summary>What we looked at but did not use ({len(v["not_used"])})</summary><ul>{li}</ul></details>'


def _would_change(v: dict) -> str:
    if not v["would_change"]:
        return '<p class="none">This run did not record what would change it. Newer ones do.</p>'
    out = []
    for w in v["would_change"]:
        up = w["direction"] == "up"
        out.append(f'<li class="{"up" if up else "down"}"><span class="dir"><span aria-hidden="true">{"▲" if up else "▼"}</span> {"Up" if up else "Down"}</span>'
                   f'<div><p class="ev">{_e(_stop(w["event"]))}</p><p>{_e(_stop(w["why"]))}</p>'
                   + (f'<p class="when">When: {_e(_stop(w["when"][:1].lower() + w["when"][1:] if not re.match(r"(I |[A-Z][a-z]+ [0-9]|[0-9])", w["when"]) else w["when"]))}</p>' if w.get("when") else "")
                   + "</div></li>")
    return f'<ul class="changes">{"".join(out)}</ul>'


def _unknowns(v: dict) -> str:
    if not v["unknowns"]:
        return "<p>Nothing stands out. That does not mean that nothing is missing.</p>"
    return '<ul class="unknowns">' + "".join(
        f'<li>{"<b>" + _e(_stop(u["title"])) + "</b> " if u["title"] else ""}{_e(_stop(u["text"]))}</li>' for u in v["unknowns"]) + "</ul>"


def _market(v: dict, picture: str = "") -> str:
    m = v.get("market_says")
    if not m:
        return ""
    d = _r(v["q"]) - _r(m["p"])
    gap = "The two numbers are the same." if d == 0 else \
        f'Our forecast is {abs(d)} point{"s" if abs(d) != 1 else ""} {"higher" if d > 0 else "lower"}.'
    return (f'<section id="market" class="sec"><h2>What the market says</h2><div class="body"><p class="mk"><span class="n">{pct_text(m["p"])}</span> '
            f'<span>is what people who bet on this question pay for a Yes. {gap}</span></p>'
            f'<p>{_e(m["note"])} A market price is not the truth either: the question is still open.</p>'
            f'<p class="src">Source: {_link(m.get("url"), m.get("title") or "Kalshi")}, price on {day(v["as_of"])}.</p>{picture}</div></section>')


# ------------------------------------------------------------------ where do you disagree?
AUMANN = ("This part is inspired by Aumann’s agreement theorem (1976), a result about two people who share the same first beliefs and know each other’s conclusions. You and a "
          "computer model are not in that position, so nothing here says that you should agree with us. We only borrow the idea of laying both views side by side, to see exactly "
          "where they part.")


def _split_note(v: dict) -> str:
    if v["structure"]["kind"] == "single":
        return "The pieces add up to the whole difference."
    return ("In a question with several links, one change makes the others count more or less. So we move all your answers from our view to "
            "yours together, in small steps, and note how much each one moved the result on the way. The pieces add up to the whole difference.")


_OWN_FIRST = '''<p class="ownfirst needjs"><button type="button" class="quiet" data-own>Make your own forecast first</button> <span class="dim">This hides our number until you have yours.</span></p>'''
_BLIND_BAR = ('''<div class="blindbar blindonly" id="blindbar" tabindex="-1"><p><strong>Your forecast first.</strong> Our number, our sum and our reading of the news are hidden. '''
              '''Read what counts as Yes, then answer the questions below from the facts.</p><button type="button" data-show>Show our forecast instead</button></div>''')


def _start_fact(s: dict) -> str:
    """What is known about a start, without the number we took from it."""
    if s["kind"] == "market":
        return "People bet on a similar question on a prediction market. We used its price, so we show it only when you compare."
    ours = re.compile(r"\bwe (?:start|took|take)\b|Questions like this usually|So this alone|closer to 50%|starts? at \d|shared equally", re.I)
    keep = [x for x in re.split(r"(?<=[.!?]) (?=[A-Z])", html.unescape(_start_words(s))) if not ours.search(x)]
    return " ".join(keep) or "We found no count of past cases for this."


def _ask_start(i: int, p: dict, many: bool) -> str:
    s = p["start"]
    chips = "".join(f'<label class="chip"><input type="radio" name="b{i}" value="{c}" autocomplete="off"><span>{w} ({c}%)</span></label>' for c, w in START_CHOICES)
    what = f"Before any news: how often would you expect “{_e(p['name'])}”{', if the links before it have happened' if p.get('given') else ''}?" if many else "Before any news: how often do things like this happen?"
    src = f' <span class="src">Source: {_start_links(s)}.</span>' if s.get("source_label") and s["kind"] != "market" else ""
    return (f'<fieldset class="ask start"><legend>{what}</legend><p class="fact">{_e(_start_fact(s))}{src}</p><div class="chips">{chips}'
            f'<label class="own needjs">or your own number: <input type="number" min="1" max="99" step="1" inputmode="numeric" data-start="{i}" autocomplete="off" '
            f'aria-label="Your own starting point, in percent">%</label></div><p class="said" data-said="b{i}" hidden></p></fieldset>')


def _ask_step(r: dict) -> str:
    """The fact and the question what it says. Our own answer, and our name for the step, are written in by the page's script only when the reader compares."""
    dots = "".join(f'<label><input type="radio" name="s{r["n"]}" value="{c:g}" autocomplete="off"><span class="dot"></span><span class="w">{w}</span></label>' for c, w in zip(CHOICES, CHOICE_WORDS))
    return (f'<fieldset class="ask"><legend><span class="num">{r["n"]}</span> <span class="vh">Which way does this point, and how strongly? </span>{_e(_stop(r["learned"]))}</legend>'
            f'<p class="src">Source: {r["src"]}.</p><div class="scale">{dots}</div>'
            f'<label class="chip dk"><input type="radio" name="s{r["n"]}" value="dk" autocomplete="off"><span>I don’t know (counts as no effect)</span></label>'
            f'<p class="said" data-said="s{r["n"]}" hidden></p></fieldset>')


def _disagree(v: dict) -> str:
    many = len(v["parts"]) > 1
    asks, n = "", 0
    for i, (p, rows) in enumerate(_chapters(v)):
        n += 1 + len(rows)
        if many:
            asks += f'<h3 class="asktitle">{_e(p["name"])} <span data-part="{i}"></span></h3>'
        asks += _ask_start(i, p, many) + "".join(_ask_step(r) for r in rows)
    return (f'<section id="disagree" class="sec"><h2><span class="seen">Where do you disagree?</span><span class="blindonly">Make your own forecast</span></h2><div class="body">'
            f'<p class="lede">Say what each fact tells you: does it point to Yes or to No, and how strongly? Your number appears when you have answered all {n} questions. '
            'Then you can compare it with ours and see which answers make the difference.</p>'
            '<p class="pull seen needjs">Our number is at the top of this page. If you have seen it, it can pull yours towards it. '
            '<button type="button" class="quiet" data-own>Make your own forecast first</button> hides it, but nobody can unsee a number.</p>'
            '<p class="pull blindonly">Our answers stay hidden until you compare. We did choose which facts are on this list, so it is not a neutral list.</p>'
            '<noscript><p class="pull">Your browser runs no JavaScript, so this page cannot add up your answers. You can still use the questions as a worksheet, and compare with “How we got here”.</p></noscript>'
            f'<div class="table"><div class="asks">{asks}</div><aside class="verdict needjs"><div class="score" aria-live="polite"><div class="two"><div class="you"><span class="t">Your number</span>'
            f'<span class="n" id="yq">?</span></div><div class="we" id="we" hidden><span class="t">Our number</span><span class="n" id="oq"></span></div></div>'
            f'<p id="gap"></p><button type="button" class="main" id="compare" hidden>Compare with ours</button></div><div class="detail" id="detail" hidden><ul id="pieces"></ul>'
            f'<p class="split" id="split">{_split_note(v)}</p><button type="button" id="again">Clear my answers and start again</button></div></aside></div>'
            f'<p class="aumann">{AUMANN}</p></div></section>')


# ------------------------------------------------------------------ for experts
def _x(v, n: int = 3) -> str:
    return "—" if v is None else f"{v:.{n}f}"


def _experts(v: dict) -> str:
    x = v["expert"]
    sn, nw = x.get("snapshot") or {}, x.get("news") or {}
    when = lambda s: f"{s[:10]} {s[11:16]} UTC" if s and len(s) >= 16 else str(s)  # noqa: E731
    snap = f"Prices from the snapshot of {when(sn.get('as_of') or x['as_of'])}"
    snap += f", {sn['age_hours']:.0f} h old when this forecast was made" if sn.get("age_hours") is not None else ""
    snap += f"; news index to {when(nw['covered_until'])}" if nw.get("source") == "gkg" and nw.get("covered_until") else \
        "; no news was searched: this computer has no news index" if nw.get("no_index") else ""
    meta = [("Record", x["record_id"]), ("Mode", x["mode"]), ("Model of the judgement step", x["model"]), ("Method", x["method_version"]),
            ("As of", x["as_of"]), ("Data", snap), ("Market", x["ticker"]), ("Formula", {"single": "logit q = logit p0 + sum of log_lr",
             "chain": "q = product of the parts", "routes": "q = sum of the parts"}[v["structure"]["kind"]]),
            ("q", f"{x['q']:.7f}"), ("p0 of the category", f"{x['p0']:.6f} (n = {x['n']})"), ("Reference class", x["reference_class"]),
            ("Source of p0", x["source"]), ("Computation of p0", x["computation"]), ("Wall time", f"{x['wall_s']} s" if x.get("wall_s") else None)]
    dl = "".join(f"<div><dt>{_e(a)}</dt><dd>{_e(b)}</dd></div>" for a, b in meta if b not in (None, ""))
    starts = "".join(
        f'<div class="xrow"><label for="xp{i}">{"start of " + _e(p["id"]) + ", " + _e(p["name"]) if len(v["parts"]) > 1 else "p0, the prior"} '
        f'<output id="xpv{i}"></output></label><input type="range" id="xp{i}" min="0.01" max="0.99" step="0.0001" value="{p["start"]["p"]}">'
        f'<span class="dim">own interval {_x(p["start"]["own_lo"])} to {_x(p["start"]["own_hi"])}; used in the range {_x(p["start"]["lo"])} to {_x(p["start"]["hi"])}; {_e(p["start"]["kind"])}'
        f'{", weak" if p["start"]["weak"] else ""}</span></div>' for i, p in enumerate(v["parts"]))
    rows = ""
    for i, it in enumerate(x["items"]):
        more = [f'part {it["part"]}' if len(v["parts"]) > 1 else "", f'implied {_x(it["implied_p"])}' if it["implied_p"] is not None else "",
                f'liquidity w {_x(it["weight"], 2)}' if it["weight"] is not None else "",
                f'code default log_lr {_x(it["default_log_lr"])}' if it["default_log_lr"] is not None else "",
                f'model’s log_lr {_x(it["log_lr_model"])}' if it.get("log_lr_model") is not None else "",
                f'published {_e((it["published_at"] or "")[:16])}']
        rows += (f'<div class="xitem"><div class="xh"><label><input type="checkbox" id="xo{i}"{" checked" if it["on"] else ""}> <b>{_e(it["id"])}</b></label> '
                 f'<span class="dim">{_e(it["kind"])}; {"; ".join(m for m in more if m)}</span></div>'
                 f'<p>{_link(it["url"], it["claim"])}</p><p class="dim">{_e(it["reason"])}{" " + _e(it["note"]) if it.get("note") else ""}</p>'
                 f'<div class="xrow"><label for="xl{i}">log_lr <output id="xlv{i}"></output></label><input type="range" id="xl{i}" min="-3" max="3" step="0.01" '
                 f'value="{it["log_lr"]}"></div></div>')
    bounds = "".join(f'<li>{_e(b["item"])}: market bound {_x(b["lo"])} to {_x(b["hi"])}, {"kept" if b["ok"] else "broken"}</li>' for b in x["bounds"])
    checks = "".join(f'<li><b>{"ok" if c["ok"] else "FAILED"}</b> {_e(c["name"])}<span class="dim"> {_e(c["detail"])}</span></li>' for c in x["checks"])
    checks += "".join(f'<li><b>warning</b> {_e(c["name"])}<span class="dim"> {_e(c["detail"])}</span></li>' for c in x["warnings"])
    checks += "".join(f'<li><b>flag</b> {_e(f)}</li>' for f in x["flags"])
    r = v["range"]
    return (f'<section class="sec xsec"><details id="experts"><summary>For experts: codes, strengths and checks</summary><div class="xbody">'
            f'<p>The model answers in log-odds. A strength (log_lr) is a judgement, not an estimate from data, and no outcome has tested it. Move the sliders to recompute q.</p>'
            f'<p class="xq">q = <output id="xq"></output> <button type="button" id="xreset">Reset</button></p><div id="xwf"></div>{starts}{rows}'
            f'<p class="dim">Range over start (lo, p, hi) and strength (0.5, 1, 1.5): {_x(r["lo"], 4)} to {_x(r["hi"], 4)}. Start only: {_x(r["start_only"][0], 4)} to '
            f'{_x(r["start_only"][1], 4)}. Strength only: {_x(r["strength_only"][0], 4)} to {_x(r["strength_only"][1], 4)}. The split of the gap is the Aumann-Shapley value on logit q.</p>'
            f'<h3>Checks</h3><ul class="checks">{checks or "<li>none recorded</li>"}{bounds}</ul><h3>Record</h3><dl>{dl}</dl><p class="dim">{_e(x["notes"])}</p></div></details></section>')


def _foot(v: dict) -> str:
    ok = CHECKED if v.get("valid") else ""
    return f'<footer class="foot"><p>{_e(_maker(v.get("model")))} {ok}</p></footer>'


# ------------------------------------------------------------------ design 1: broadsheet
def _fig(p: float) -> str:
    return f'<span class="n">{pct_text(p)}</span>'


def _broadsheet(v: dict, picture: str = "", at_the_end: str = "") -> str:
    """``picture``: a drawing that already prints every figure of the way. Then the list below it only says how far each step moved, and does not print the figures twice."""
    a = v["answer"]
    top = (f'<header class="top">{_dateline(v)}<h1>{_e(v["question"]["text"])}</h1>{_notices(v)}<div class="answer"><p class="big">{pct_text(v["q"])}</p>'
           f'<div><p class="words">{_e(a["words"])}: {_e(a["odds"])}.</p>' + (f'<p class="because">{_e(_stop(a["because"]))}</p>' if a["because"] else "")
           + f'{_OWN_FIRST}</div></div>{_BLIND_BAR}<div class="depends"><h2>How much this depends on our choices</h2>{_ruler(v)}<p>{_range_text(v)}</p></div>{_yes_if(v)}</header>')
    body = ""
    many = len(v["parts"]) > 1
    for i, (p, rows) in enumerate(_chapters(v)):
        s = p["start"]
        src = f'<p class="src">Source: {_start_links(s)}.</p>' if s.get("source_label") else ""
        at = ", " + pct_text(s["p"]) if picture else ""
        lis = (f'<li class="first" id="start-{i + 1}"><div class="run">{"" if picture else _fig(s["p"])}</div><div class="txt"><h4>Where we started{at}{_weak(s)}</h4>'
               f'<p>{_start_words(s)}</p>{src}{_cases(s)}{_refused(p)}</div></li>')
        for r in rows:
            g, w, _ = _move(r["a"], r["b"])
            lis += (f'<li id="step-{r["n"]}"><div class="run">{"" if picture else _from_to(r["a"], r["b"])}<span class="mv"><span aria-hidden="true">{g}</span> {w}</span></div><div class="txt">'
                    f'<h4><span class="num">{r["n"]}.</span> {_e(r["name"])}</h4><p class="fact">{_e(_stop(r["learned"]))}</p><p class="why">{_e(_stop(r["why"]))}</p>{_weigh(v, r)}'
                    f'<p class="src">{_without(v, r)} Source: {r["src"]}.</p></div></li>')
        end = "This link" if v["structure"]["kind"] == "chain" else "This route" if many else "Our forecast"
        lis += "" if picture else f'<li class="last"><div class="run">{_fig(p["p"])}</div><div class="txt"><h4>{end}</h4></div></li>'
        body += f'{_part_head(v, i, p)}<ol class="steps{" told" if picture else ""}">{lis}</ol>'
    if picture:
        body = f'<h3 class="told">The same steps in words</h3>{body}'
    how = f'{_how_it_combines(v)}{_equation(v)}{picture}{body}'
    return top + f'<section id="how" class="sec"><h2>How we got here</h2><div class="body">{how}{_most(v)}{_about_without(v)}{_left_out(v)}</div></section>' + _rest(v, at_the_end)


def _rest(v: dict, at_the_end: str = "") -> str:
    return (_disagree(v) + f'<section id="change" class="sec"><h2>What would change our mind</h2><div class="body">{_would_change(v)}</div></section>'
            f'<section id="unknown" class="sec"><h2>What we don’t know</h2><div class="body">{_unknowns(v)}</div></section>' + _experts(v) + _market(v, at_the_end) + _foot(v))


# ------------------------------------------------------------------ design 2: path
def _axis(vals: list) -> tuple:
    lo, hi = 100 * min(vals), 100 * max(vals)
    step = 5 if hi - lo < 18 else 10
    a, b = max(0, step * math.floor((lo - 2) / step)), min(100, step * math.ceil((hi + 2) / step))
    a = 0 if lo <= 15 else a
    while b - a < 3 * step:
        a, b = max(0, a - step), min(100, b + step)
    return a, b, step


def _path(v: dict) -> str:
    a = v["answer"]
    side = "left" if v["q"] <= 0.5 else "right"
    top = (f'<header class="top">{_dateline(v)}<h1>{_e(v["question"]["text"])}</h1>{_notices(v)}<div class="hero {side}"><div class="flag" style="--x:{100 * v["q"]:.2f}">'
           f'<span class="big">{pct_text(v["q"])}</span></div>{_ruler(v)}</div><p class="words">{_e(a["words"])}: {_e(a["odds"])}.</p>'
           + (f'<p class="because">{_e(_stop(a["because"]))}</p>' if a["because"] else "")
           + f'<p class="depends"><b>How much this depends on our choices.</b> {_range_text(v)} The striped band on the scale shows it.</p>{_OWN_FIRST}{_BLIND_BAR}{_yes_if(v)}</header>')
    body = ""
    many = len(v["parts"]) > 1
    for i, (p, rows) in enumerate(_chapters(v)):
        s = p["start"]
        lo, hi, st = _axis([s["p"]] + [r["b"] for r in rows])
        x = lambda q: 100 * (100 * q - lo) / (hi - lo)  # noqa: E731
        grid = "".join(f'<i style="left:{100 * (t - lo) / (hi - lo):.2f}%"></i>' for t in range(lo, hi + 1, st))
        axis = "".join(f'<span style="left:{100 * (t - lo) / (hi - lo):.2f}%">{t}%</span>' for t in range(lo, hi + 1, st))

        def cell(x0, x1, cls=""):
            bend = f'<b class="h" style="left:{min(x0, x1):.2f}%;width:{abs(x1 - x0):.2f}%"></b>' if x0 is not None else ""
            return f'<div class="chart {cls}" aria-hidden="true">{grid}{bend}<b class="v" style="left:{x1:.2f}%"></b><b class="d" style="left:{x1:.2f}%"></b></div>'
        src = f'<p class="src">Source: {_start_links(s)}.</p>' if s.get("source_label") else ""
        lis = (f'<li class="axis"><div class="chart" aria-hidden="true">{axis}</div><div class="txt"></div></li>'
               f'<li class="first" id="start-{i + 1}">{cell(None, x(s["p"]))}<div class="txt"><p class="run"><span class="n">{pct_text(s["p"])}</span></p><h4>Where we started{_weak(s)}</h4>'
               f'<p>{_start_words(s)}</p>{src}{_cases(s)}{_refused(p)}</div></li>')
        for r in rows:
            g, w, _ = _move(r["a"], r["b"])
            lis += (f'<li id="step-{r["n"]}">{cell(x(r["a"]), x(r["b"]))}<div class="txt"><p class="run">{_from_to(r["a"], r["b"])} <span class="mv"><span aria-hidden="true">{g}</span> {w}</span></p>'
                    f'<h4>{_e(r["name"])}</h4><p>{_e(_stop(r["learned"]))}</p><p class="why">{_e(_stop(r["why"]))}</p>{_weigh(v, r)}<p class="src">{_without(v, r)}<br>Source: {r["src"]}.</p></div></li>')
        end = "This link" if v["structure"]["kind"] == "chain" else "This route" if many else "Our forecast"
        lis += (f'<li class="last">{cell(None, x(p["p"]), "end")}<div class="txt"><p class="run"><span class="n hl">{pct_text(p["p"])}</span> <span class="mv">{end}</span></p></div></li>')
        body += f'{_part_head(v, i, p)}<ol class="steps">{lis}</ol>'
    how = f'{_how_it_combines(v)}{_equation(v)}{_funnel(v)}{body}'
    return top + f'<section id="how" class="sec"><h2>How we got here</h2><div class="body">{how}{_most(v)}{_about_without(v)}{_left_out(v)}</div></section>' + _rest(v)


# ------------------------------------------------------------------ design 3: brief
def _brief(v: dict) -> str:
    a = v["answer"]
    many = len(v["parts"]) > 1
    top = (f'<header class="top"><p class="kind">Forecast note</p><h1>{_e(v["question"]["text"])}</h1>{_dateline(v)}{_notices(v)}</header>'
           f'<section class="sec bottomline"><h2>The answer</h2><div class="body"><p class="ans"><span class="big">{pct_text(v["q"])}</span> <span class="words">{_e(a["words"])}: {_e(a["odds"])}.</span></p>'
           + (f'<p class="because">{_e(_stop(a["because"]))}</p>' if a["because"] else "")
           + f'<p class="depends"><b>How much this depends on our choices.</b> {_range_text(v)}</p>{_ruler(v)}{_OWN_FIRST}{_BLIND_BAR}{_yes_if(v)}</div></section>')
    body = ""
    for i, (p, rows) in enumerate(_chapters(v)):
        s = p["start"]
        tr = (f'<tr class="first" id="start-{i + 1}"><td class="num"></td><td class="what"><b>Where we started</b>{_weak(s)}<p>{_start_words(s)}</p>'
              f'<p class="src">{"Source: " + _start_links(s) + "." if s.get("source_label") else ""}</p>{_cases(s)}{_refused(p)}</td><td class="eff"><span class="n">{pct_text(s["p"])}</span></td><td class="wo"></td></tr>')
        for r in rows:
            g, w, _ = _move(r["a"], r["b"])
            tr += (f'<tr id="step-{r["n"]}"><td class="num">{r["n"]}</td><td class="what"><b>{_e(r["name"])}</b><p>{_e(_stop(r["learned"]))} {_e(_stop(r["why"]))}</p>{_weigh(v, r)}<p class="src">Source: {r["src"]}.</p></td>'
                   f'<td class="eff">{_from_to(r["a"], r["b"])}<span class="mv"><span aria-hidden="true">{g}</span> {w}</span></td>'
                   f'<td class="wo"><span class="lab">{"Whole forecast without" if many else "Without"} this step: </span>{pct_text(r["without"])}</td></tr>')
        end = "This link" if v["structure"]["kind"] == "chain" else "This route" if many else "Our forecast"
        tr += f'<tr class="last"><td class="num"></td><td class="what"><b>{end}</b></td><td class="eff"><span class="n">{pct_text(p["p"])}</span></td><td class="wo"></td></tr>'
        body += (f'{_part_head(v, i, p)}<table><thead><tr><th scope="col"><span class="vh">Number</span></th><th scope="col">What we learned, and why it matters</th>'
                 f'<th scope="col">Moves the {"link" if v["structure"]["kind"] == "chain" else "route" if many else "forecast"}</th><th scope="col">{"Whole forecast without" if many else "Without"} this step</th></tr></thead><tbody>{tr}</tbody></table>')
    how = f'{_how_it_combines(v)}{_equation(v)}{body}'
    return top + f'<section id="how" class="sec"><h2>How we got here</h2><div class="body">{how}{_most(v)}{_about_without(v)}{_left_out(v)}</div></section>' + _rest(v)


# ------------------------------------------------------------------ the live parts
PAGE_JS = r"""
(function () {
  const D = JSON.parse(document.getElementById('data').textContent), $ = id => document.getElementById(id);
  const pct = p => p < 0.005 ? 'less than 1%' : p >= 0.995 ? 'more than 99%' : Math.floor(100 * p + 0.5) + '%';
  const r100 = p => Math.floor(100 * p + 0.5);
  const ours = D.parts.map(p => [logit(p.p), p.steps.map(s => s.x)]);
  const words = x => { const a = Math.abs(x); if (a < 0.05) return 'no effect'; return (a < 0.25 ? 'slightly ' : a < 0.6 ? 'somewhat ' : 'strongly ') + (x > 0 ? 'Yes' : 'No'); };
  const B = document.body, all = s => [...document.querySelectorAll(s)], total = D.parts.reduce((a, p) => a + 1 + p.steps.length, 0), title = document.title;
  let compared = false;
  B.classList.add('js');
  const picked = n => { const e = document.querySelector('input[name="' + n + '"]:checked'); return e ? e.value : ''; };
  // whole points that add up to the rounded difference (largest remainder)
  function wholePoints(v, total) {
    const f = v.map(Math.floor); let left = total - f.reduce((a, b) => a + b, 0);
    v.map((x, i) => [x - Math.floor(x), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { f[i] += 1; left -= 1; } });
    return f;
  }
  // the reader's answers; null where there is none yet. The same word as ours, or the same whole number, is the same answer
  function yours() {
    return D.parts.map((p, i) => {
      const own = document.querySelector('[data-start="' + i + '"]').value, b = own !== '' ? own : picked('b' + i), n = Number(b);
      const st = b === '' || !(n > 0 && n < 100) ? null : n === r100(p.p) ? ours[i][0] : logit(n / 100);
      return [st, p.steps.map(s => { const c = picked('s' + s.n); if (c === '') return null; if (c === 'dk') return 0; const x = Number(c); return words(x) === words(s.x) ? s.x : x; })];
    });
  }
  function draw() {
    const y = yours(), done = y.reduce((a, [s, xs]) => a + (s !== null) + xs.filter(x => x !== null).length, 0), full = done === total;
    $('yq').textContent = '?'; $('yq').classList.remove('long'); $('we').hidden = !compared; $('oq').textContent = compared ? pct(D.q) : ''; $('detail').hidden = !compared; $('compare').hidden = compared || !full;
    $('pieces').textContent = ''; $('split').hidden = true; B.classList.toggle('compared', compared);
    D.parts.forEach((p, i) => {
      const said = (k, t) => { const e = document.querySelector('[data-said="' + k + '"]'); e.hidden = !t; e.textContent = t; };
      const st = y[i][0]; said('b' + i, !compared ? '' : 'We started at ' + pct(p.p) + (st === null ? '.' : st === ours[i][0] ? ', and so did you.' : ', you start at ' + pct(1 / (1 + Math.exp(-st))) + '.'));
      p.steps.forEach((s, k) => {
        const w = words(s.x), x = y[i][1][k], dk = picked('s' + s.n) === 'dk';
        said('s' + s.n, !compared ? '' : '“' + s.name + '.” We said ' + w + (x === null ? '.' : dk ? ', you don’t know.' : x === s.x ? ', and so did you.' : ', you say ' + words(x) + '.'));
        all('input[name="s' + s.n + '"]').forEach(e => { if (e.value !== 'dk') e.parentNode.classList.toggle('ours', compared && words(Number(e.value)) === w); });
      });
      const t = document.querySelector('[data-part="' + i + '"]');
      if (t) { const b = full ? pct(partP(y[i][0], y[i][1])) : '', a = pct(partP(ours[i][0], ours[i][1])); t.textContent = !full ? '' : !compared ? 'you ' + b : 'you ' + b + ', we ' + a; }
    });
    if (!full) { $('gap').textContent = done === 0 ? (total === 1 ? 'Answer the question' : 'Answer all ' + total + ' questions') + ' to see your number.' : done + ' of ' + total + ' answered. Your number appears after the last one.'; return; }
    const g = gapShares(D.kind, ours, y), changed = JSON.stringify(y) !== JSON.stringify(ours); $('yq').textContent = pct(g.q1); $('yq').classList.toggle('long', pct(g.q1).length > 4); $('oq').classList.toggle('long', pct(D.q).length > 4);
    const over = g.capped ? ' Your routes add up to more than 100%, which cannot be: only one of them can happen.' : '';
    if (!compared) { $('gap').textContent = 'This is what your answers add up to.' + over; return; }
    if (!changed) { $('gap').textContent = 'You gave the same answers as we did, so you get the same number.'; return; }
    $('split').hidden = false;
    const it = []; D.parts.forEach((p, i) => {
      it.push({ref: D.parts.length > 1 ? 'the starting point of “' + p.name + '”' : 'the starting point', name: D.parts.length > 1 ? 'Starting point: ' + p.name : 'The starting point', v: 100 * g.points[i][0], d: y[i][0] !== ours[i][0]});
      p.steps.forEach((s, k) => it.push({ref: 'step ' + s.n + ', “' + s.name + '”', name: s.n + '. ' + s.name, v: 100 * g.points[i][k + 1], d: y[i][1][k] !== s.x}));
    });
    const mine = it.filter(x => x.d), diff = r100(g.q1) - r100(g.q0), w = wholePoints(mine.map(x => x.v), diff);
    mine.forEach((x, i) => { x.w = w[i]; }); mine.sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
    const pts = n => Math.abs(n) + (Math.abs(n) === 1 ? ' point' : ' points');
    let t = diff === 0 ? 'Your other answers ' + (mine.length > 1 ? 'cancel out: you' : 'hardly matter: you') + ' get about the same number as we do.'
      : 'You are ' + pts(diff) + (diff > 0 ? ' higher' : ' lower') + ' than we are.';
    if (diff !== 0) {
      // only a change that goes the way of the difference can cause it; the largest one that goes the other way is named after it
      const along = mine.filter(x => x.v * diff > 0), against = mine.filter(x => x.v * diff < 0), same = along.reduce((a, x) => a + Math.abs(x.v), 0);
      t += mine.length === 1 ? ' All of the difference comes from ' + mine[0].ref + '.'
        : (along.length === 1 ? ' It comes from ' : Math.abs(along[0].v) > 0.5 * same ? ' Most of the difference comes from ' : ' The biggest part of the difference comes from ') + along[0].ref
          + (along.length > 1 && !against.length ? ', then from ' + along[1].ref + '.' : along.length > 1 && Math.abs(along[0].v) <= 0.5 * same ? ', then from ' + along[1].ref + '.' : '.')
          + (against.length ? ' ' + against[0].ref[0].toUpperCase() + against[0].ref.slice(1) + (against[0].ref.startsWith('step') ? ',' : '') + ' pulls the other way.' : '');
    }
    $('gap').textContent = t + over;
    const top = Math.max(...mine.map(x => Math.abs(x.v)), 1e-9), list = $('pieces');
    mine.forEach(x => {
      const li = document.createElement('li'), up = x.v > 0, b = document.createElement('span'), n = document.createElement('span'), m = document.createElement('span');
      n.className = 'pn'; n.textContent = x.name; m.className = 'pv'; m.textContent = (x.w === 0 ? 'under 1 point ' + (up ? 'up' : 'down') : pts(x.w) + (x.w > 0 ? ' up' : ' down'));
      b.className = 'pb ' + (up ? 'up' : 'down'); b.innerHTML = '<i style="width:' + (50 * Math.abs(x.v) / top).toFixed(1) + '%"></i>';
      li.append(n, m, b); list.append(li);
    });
  }
  all('#disagree input').forEach(e => e.addEventListener('input', () => {
    if (e.type === 'radio' && e.name[0] === 'b') { document.querySelector('[data-start="' + e.name.slice(1) + '"]').value = ''; }
    if (e.type === 'number') { all('input[name="b' + e.dataset.start + '"]').forEach(r => { r.checked = false; }); }
    draw();
  }));
  function reset() {
    compared = false; all('#disagree input[type=radio]').forEach(e => { e.checked = false; }); all('#disagree input[type=number]').forEach(e => { e.value = ''; }); draw();
  }
  // "Make your own forecast first": our number, sum, drawing and reading are gone from the screen, the title and the screen reader's text
  function blind(on) {
    B.classList.toggle('blind', on); document.title = on ? 'Your forecast: ' + D.question : title;
    try { history.replaceState(null, '', on ? '#own' : location.pathname + location.search); } catch (e) { /* a page inside a page has no address of its own */ }
  }
  all('[data-own]').forEach(b => b.addEventListener('click', () => { reset(); blind(true); const r = document.querySelector('.yesif'); if (r) r.open = true; scrollTo(0, 0); $('blindbar').focus({preventScroll: true}); }));
  all('[data-show]').forEach(b => b.addEventListener('click', () => { blind(false); scrollTo(0, 0); }));
  $('compare').addEventListener('click', () => { compared = true; draw(); if (B.classList.contains('blind')) { blind(false); } $('disagree').scrollIntoView(); $('gap').tabIndex = -1; $('gap').focus({preventScroll: true}); });
  $('again').addEventListener('click', () => { reset(); $('disagree').scrollIntoView(); }); reset();
  if (location.hash === '#own') { blind(true); }
  // inside the phone file a page has no address, so its own links are followed by hand
  if (location.protocol === 'about:') { document.addEventListener('click', e => { const a = e.target.closest('a[href^="#"]'), to = a && $(a.getAttribute('href').slice(1)); if (to) { e.preventDefault(); to.scrollIntoView(); } }); }

  // for experts
  const X = D.expert, st = {p: X.starts.slice(), it: X.items.map(i => ({on: i.on, x: i.x}))};
  function parts(upto) { return X.ids.map((id, i) => [logit(st.p[i]), X.items.map((t, k) => t.part === id && st.it[k].on && k < upto ? st.it[k].x : 0)]); }
  function wf() {
    const seq = [['start', wholeQ(D.kind, parts(0))]];
    X.items.forEach((t, k) => { if (st.it[k].on) { seq.push([t.id, wholeQ(D.kind, parts(k + 1))]); } });
    const W = 720, H = 190, b = Math.min(52, (W - 60) / (seq.length + 1) - 8), y = p => H - 24 - p * (H - 44); let s = '', prev = null;
    [0, 0.25, 0.5, 0.75, 1].forEach(g => { s += '<line x1="36" x2="' + W + '" y1="' + y(g) + '" y2="' + y(g) + '" class="gl"/><text x="0" y="' + (y(g) + 4) + '">' + g.toFixed(2) + '</text>'; });
    seq.concat([['q', seq[seq.length - 1][1]]]).forEach(([l, p], i, all) => {
      const x = 42 + i * (b + 8), whole = prev === null || i === all.length - 1, lo = whole ? 0 : Math.min(prev, p), hi = whole ? p : Math.max(prev, p);
      s += '<rect x="' + x + '" y="' + y(hi) + '" width="' + b + '" height="' + Math.max(1.5, y(lo) - y(hi)) + '" class="' + (whole ? 'wh' : 'wm') + '"/><text x="' + (x + b / 2) + '" y="' + (H - 8) + '" text-anchor="middle">' + l + (whole ? '' : p >= prev ? ' ▲' : ' ▼') + '</text>'; prev = p;
    });
    $('xwf').innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Waterfall from the start to q">' + s + '</svg>';
  }
  function xdraw() {
    $('xq').textContent = wholeQ(D.kind, parts(X.items.length)).toFixed(4); st.p.forEach((p, i) => { $('xpv' + i).textContent = p.toFixed(4); });
    st.it.forEach((t, k) => { $('xlv' + k).textContent = t.x.toFixed(3); }); wf();
  }
  X.starts.forEach((p, i) => $('xp' + i).addEventListener('input', e => { st.p[i] = Number(e.target.value); xdraw(); }));
  X.items.forEach((t, k) => {
    $('xo' + k).addEventListener('change', e => { st.it[k].on = e.target.checked; xdraw(); });
    $('xl' + k).addEventListener('input', e => { st.it[k].x = Number(e.target.value); xdraw(); });
  });
  $('xreset').addEventListener('click', () => {
    st.p = X.starts.slice(); st.it = X.items.map(i => ({on: i.on, x: i.x}));
    X.starts.forEach((p, i) => { $('xp' + i).value = p; }); X.items.forEach((t, k) => { $('xo' + k).checked = t.on; $('xl' + k).value = t.x; }); xdraw();
  });
  xdraw();
  let opened = [];
  addEventListener('beforeprint', () => { opened = [...document.querySelectorAll('details[data-print]:not([open])')]; opened.forEach(d => { d.open = true; }); });
  addEventListener('afterprint', () => opened.forEach(d => { d.open = false; }));
})();
"""


def _data(v: dict) -> str:
    ch = _chapters(v)
    d = {"kind": v["structure"]["kind"], "q": v["q"], "question": v["question"]["text"],
         "parts": [{"name": p["name"], "p": p["start"]["p"], "steps": [{"n": r["n"], "name": r["name"].rstrip("."), "x": r["log_lr"]} for r in rows]} for p, rows in ch],
         "expert": {"ids": [p["id"] for p in v["parts"]], "starts": [p["start"]["p"] for p in v["parts"]],
                    "items": [{"id": i["id"], "part": i["part"], "on": i["on"], "x": i["log_lr"]} for i in v["expert"]["items"]]}}
    return json.dumps(d, ensure_ascii=False).replace("<", "\\u003c")


def render_page(view: dict, design: str = DEFAULT_DESIGN, graphic: Optional[str] = None, proposal=None) -> str:
    """``graphic``: "auto" (drawing.py chooses the form; ``proposal`` is a model's idea for it, checked there) or one of ``graphics.GRAPHICS``, drawn in place of the written-out sum (broadsheet only). None: ``DEFAULT_GRAPHIC`` in the broadsheet, and if that cannot be
    drawn the page without a drawing. "none": no drawing, the page as it was until harness-v0.4.8."""
    if design not in DESIGNS:
        raise ValueError(f"unknown design {design!r}: one of {', '.join(DESIGNS)}")
    css = DESIGN_CSS[design]
    body = None
    if graphic not in (None, "none") and design != "broadsheet":
        raise ValueError("a graphic can only be drawn in the broadsheet design")
    if design == "broadsheet" and graphic != "none":
        from . import graphics as G  # here, because it uses this module's own rounding and words
        try:
            name = graphic or DEFAULT_GRAPHIC
            if name == "auto":
                from . import drawing as D
                pic, _ = D.figure(view, proposal)
                try:
                    end = D.apart(view)
                except Exception as e:  # noqa: BLE001
                    end = ""
                    print(f"NOTE: the drawing next to the market's price was left out ({type(e).__name__}: {e})", file=sys.stderr)
                body, css = _broadsheet(view, pic, end), css + G.GRAPHICS_CSS + (D.DRAWING_CSS if "g d-" in pic + end else "")
            else:
                body, css = _broadsheet(view, (G.SQUARE_DEFS if name == "squares" else "") + G.graphic(view, name)), css + G.GRAPHICS_CSS
        except Exception as e:  # noqa: BLE001 - a report never fails because of its drawing
            if graphic:
                raise
            print(f"WARNING: the drawing failed ({type(e).__name__}: {e}); the page is without one", file=sys.stderr)
    if body is None:
        body = {"broadsheet": _broadsheet, "path": _path, "brief": _brief}[design](view)
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="color-scheme" content="light dark"><title>{_e(pct_text(view["q"]) + ": " + view["question"]["text"])}</title>'
            f'<style>{BASE}{css}</style></head><body class="{design}"><main>{body}</main>'
            f'<script type="application/json" id="data">{_data(view)}</script><script>{ARITH_JS}{PAGE_JS}</script></body></html>')


def report_html(record: dict, result: Optional[dict] = None, pack: Optional[dict] = None, judgement: Optional[dict] = None, *,
                story: Optional[dict] = None, label: Optional[str] = None, design: str = DEFAULT_DESIGN, proposal=None) -> str:
    """The explaining report (its top line says "Forecast" unless a caller names a label of its own). A page that cannot be built never costs the forecast: the classic page is written instead."""
    if label and label.startswith("LIVE DEMO"):  # the classic page's banner
        label = None
    try:
        return render_page(build_view(record, result, pack, story=story, judgement=judgement, label=label), design, proposal=proposal)
    except Exception as e:  # noqa: BLE001 - the forecast itself is done and saved
        print(f"WARNING: the explaining report failed ({type(e).__name__}: {e}); wrote the classic page", file=sys.stderr)
        from .page import render_page as classic
        return classic(record, result, pack)
