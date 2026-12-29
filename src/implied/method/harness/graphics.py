"""Three ways to draw "How we got here", from the same ``explain-v1`` view that the report uses.

    graphic(view, "squares" | "track" | "river") -> html      (options 1, 2 and 3; needs GRAPHICS_CSS and, for the squares, SQUARE_DEFS once on the page)
    report.render_page(view)                                  the report with the river, which Arjun chose on 24 Dec 2026 (graphic="squares" or "track" for the others)

* ``squares``  100 small squares, one per possible future: which ones are left after each step, and which ones a piece of evidence moved;
* ``track``    one marker on a true 0 to 100 scale, pushed left or right by each piece of evidence;
* ``river``    all possible futures as one stream down the page: the evidence moves its dividing line, and every link lets the No part flow away.

Positions are drawn from the exact numbers of the view; every printed number, and every count of squares, is rounded by the report's own rule (``report._r``,
``explain.pct_text``), so a drawing can never disagree with the text next to it. The words are ordinary HTML text and the shapes are hidden from screen
readers. No JavaScript. Movement only happens on a screen, only while a row scrolls into view, and never for people who ask for less of it.
"""

from __future__ import annotations

from .explain import _count, pct_text
from .report import _chapters, _e, _from_to, _move, _r

__all__ = ["GRAPHICS", "GRAPHICS_CSS", "SQUARE_DEFS", "graphic", "left_after", "lit", "squares", "summary"]


# ------------------------------------------------------------------ numbers and words
def left_after(v: dict) -> list:
    """The share of all futures that is still on the way to a Yes after each part (routes: the share that has reached one)."""
    out, x = [], 1.0 if v["structure"]["kind"] != "routes" else 0.0
    for p in v["parts"]:
        x = x + p["p"] if v["structure"]["kind"] == "routes" else x * p["p"]
        out.append(x)
    out[-1] = v["q"]  # the forecast itself, not a second sum of it
    return out


def lit(p: float) -> int:
    """How many of 100 squares are solid: the whole percentage that the report prints."""
    return max(0, min(100, _r(p)))


def _of100(p: float) -> str:
    return pct_text(p).rstrip("%")


def _kind(v: dict) -> str:
    return v["structure"]["kind"]



def summary(v: dict) -> str:
    """The whole drawing in one or two sentences, for people who cannot see it."""
    if _kind(v) == "single":
        p = v["parts"][0]
        n = len(p["steps"])
        return (f"We started at {pct_text(p['start']['p'])}. " + (f"{_count(n)} piece{'s' if n != 1 else ''} of evidence moved that to {pct_text(v['q'])}, our forecast." if n
                else f"No evidence moved it, so our forecast is {pct_text(v['q'])}."))
    cum = left_after(v)
    if _kind(v) == "chain":
        steps = "; ".join(f"{_of100(x)} are left after “{p['name']}”" for p, x in zip(v["parts"], cum))
        return f"Of 100 possible futures, {steps}. Our forecast is {pct_text(v['q'])}."
    steps = "; ".join(f"“{p['name']}” brings {_of100(p['p'])}" for p in v["parts"])
    return f"Of 100 possible futures, these routes lead to a Yes: {steps}. Together that is our forecast, {pct_text(v['q'])}."


def _mv(a: float, b: float) -> str:
    g, w, _ = _move(a, b)
    return f'<span class="mv"><span aria-hidden="true">{g}</span> {w}</span>'


def _within(v: dict, i: int) -> str:
    """What a link's percentages are a share of."""
    if _kind(v) != "chain" or i == 0:
        return ""
    return f'<p class="g-within">Counted only among the futures in which this has already happened: {_e(v["parts"][i - 1]["name"])}.</p>'


def _head(v: dict, i: int, p: dict) -> str:
    if len(v["parts"]) < 2:
        return ""
    word = "Link" if _kind(v) == "chain" else "Route"
    return f'<header class="g-head"><h4><span class="k">{word} {i + 1} of {len(v["parts"])}</span>{_e(p["name"])}</h4>{_within(v, i)}</header>'


# ------------------------------------------------------------------ 1: squares
SQUARE_DEFS = ('<svg width="0" height="0" class="g-defs" aria-hidden="true" focusable="false"><defs>'
               '<g id="sq-y"><rect x=".6" y=".6" width="8.8" height="8.8" class="s-y"/></g>'
               '<g id="sq-n"><rect x="1" y="1" width="8" height="8" class="s-n"/></g>'
               '<g id="sq-l"><path d="M1 5L5 1M1 9L9 1M5 9L9 5" class="s-h"/><rect x="1" y="1" width="8" height="8" class="s-l"/></g>'
               '<g id="sq-g"><rect x=".6" y=".6" width="8.8" height="8.8" class="s-y"/><path d="M5 2.6V7.4M2.6 5H7.4" class="s-p"/></g></defs></svg>')


def squares(now: int, before: int = None, cols: int = 10) -> str:
    """100 squares: ``now`` of them solid. The ones between ``before`` and ``now`` are drawn as just lost (striped) or just added (with a plus).

    10 columns fill row by row. 20 columns fill column by column, so that five rows of squares read as a bar.
    """
    before = now if before is None else before
    rows, out = 100 // cols, []
    for i in range(100):
        k = ("g" if i >= before else "y") if i < now else "l" if i < before else "n"
        x, y = (i % 10, i // 10) if cols == 10 else (i // rows, i % rows)
        out.append(f'<use href="#sq-{k}" x="{10 * x}" y="{10 * y}"/>')
    return f'<svg class="g-sq" viewBox="0 0 {10 * cols} {10 * rows}" aria-hidden="true" focusable="false">{"".join(out)}</svg>'


def _sample(k: str) -> str:
    return f'<svg class="g-one" viewBox="0 0 10 10" aria-hidden="true" focusable="false"><use href="#sq-{k}"/></svg>'


def _legend(used: set) -> str:
    words = {"y": "still on course for a Yes", "n": "a No", "l": "just lost", "g": "just added"}
    return '<p class="g-legend">' + "".join(f"<span>{_sample(k)} {words[k]}</span>" for k in "ylgn" if k in used) + "</p>"


def _panel(now: float, before, text: str, last: bool) -> str:
    return (f'<li class="g-panel{" total" if last else ""}"><p class="g-fig"><span class="n">{_of100(now)}</span> <span class="of">of 100</span></p>'
            f'{squares(lit(now), before)}<p class="t">{text}</p></li>')


def _moved(a: int, b: int) -> str:
    if a == b:
        return "The evidence moved no whole square"
    n = abs(a - b)
    return f"The evidence added {n} square{'s' if n != 1 else ''}" if b > a else f"The evidence took {n} square{'s' if n != 1 else ''} away"


def _squares(v: dict) -> str:
    parts, kind = v["parts"], _kind(v)
    ours = f"<b>Our forecast: {pct_text(v['q'])}</b>"
    if kind == "single":
        a, q = parts[0]["start"]["p"], v["q"]
        if parts[0]["steps"]:
            hero = [_panel(a, None, "Where we started, before the news", False), f'<li class="g-go"><span aria-hidden="true"><i>→</i></span><p>{_moved(lit(a), lit(q))}</p></li>',
                    _panel(q, lit(a), f"After the evidence. {ours}", True)]
        else:
            hero = [_panel(q, None, f"Where we started. No evidence moved it. {ours}", True)]
        say = ""
    else:
        hero, prev = [], 100 if kind == "chain" else 0
        cum = left_after(v)
        for i, (p, x) in enumerate(zip(parts, cum)):
            last = i == len(parts) - 1
            if i:
                hero.append(f'<li class="g-go"><span aria-hidden="true"><i>→</i></span><p>' + (f"{pct_text(p['p'])} of these {_of100(cum[i - 1])} go on" if kind == "chain"
                            else f"{_of100(p['p'])} more") + "</p></li>")
            hero.append(_panel(x, prev, f"{'And then: ' if i and kind == 'chain' else 'Or: ' if i else ''}{_e(p['name'])}" + (f". {ours}" if last else ""), last))
            prev = lit(x)
        nums = [pct_text(p["p"]) for p in parts]
        listed = ", ".join(nums[:-1]) + " and " + nums[-1]
        say = (f'<p class="g-say">Every link can only take squares away. That is why {listed} together leave just {_of100(v["q"])} of 100.</p>' if kind == "chain"
               else f'<p class="g-say">Every route adds squares of its own. {_cap_list(nums)} together make {_of100(v["q"])} of 100.</p>')
    used = set()
    rows = ""
    for i, (p, steps) in enumerate(_chapters(v)):
        s = p["start"]
        rows += f'{_head(v, i, p)}<ol class="g-rows"><li><div class="run"><span class="n">{pct_text(s["p"])}</span></div><h5>Where we started</h5>{squares(lit(s["p"]), None, 20)}</li>'
        for r in steps:
            rows += (f'<li class="mvd"><div class="run">{_from_to(r["a"], r["b"])}{_mv(r["a"], r["b"])}</div><h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5>'
                     f'{squares(lit(r["b"]), lit(r["a"]), 20)}</li>')
        rows += "</ol>"
    body = "".join(hero)
    for k in "ynlg":
        if f"#sq-{k}" in body + rows:
            used.add(k)
    title = '<h4 class="g-sub">What each piece of evidence moved</h4>' if any(p["steps"] for p in parts) else ""
    return (f'<p class="g-lead">Picture 100 ways the future could go. Each square is one of them.</p>{_legend(used)}<ol class="g-hero n{len(hero) // 2 + 1}">{body}</ol>{say}{title}{rows}')


def _cap_list(nums: list) -> str:
    return ", ".join(nums[:-1]) + " and " + nums[-1]


# ------------------------------------------------------------------ 2: track
_GRID = '<span class="g-grid" aria-hidden="true">' + "".join(f'<i style="left:{t}%"></i>' for t in (0, 25, 50, 75, 100)) + "</span>"
_AXIS = '<div class="g-axis" aria-hidden="true"><span>0% never</span><span style="left:25%">25%</span><span style="left:50%">50%</span><span style="left:75%">75%</span><span>100% certain</span></div>'


def _label(a: float, b: float) -> str:
    """The new figure next to the marker, on the side it moved to; near an edge it goes to the other side of the move (on a phone "near" is further away)."""
    right = b >= a
    room = 1.0 - b if right else b
    side = ("r" if right else "l") + (" flip" if room < .07 else " tight" if room < .17 else "")
    return f'<b class="fig {side}" style="--lo:{100 * min(a, b):.2f}%;--hi:{100 * max(a, b):.2f}%">{pct_text(b)}</b>'


def _track_row(a, b: float, last: bool = False) -> str:
    if a is None:
        return f'<div class="g-track first" aria-hidden="true">{_GRID}<i class="v2" style="left:{100 * b:.2f}%"></i><i class="spot start" style="left:{100 * b:.2f}%"></i>{_label(b, b)}</div>'
    x, w = 100 * min(a, b), 100 * abs(b - a)
    way = "up" if b > a else "down"
    return (f'<div class="g-track" aria-hidden="true">{_GRID}<i class="v1" style="left:{100 * a:.2f}%"></i>'
            + ("" if last else f'<i class="v2" style="left:{100 * b:.2f}%"></i>')
            + f'<i class="was" style="left:{100 * a:.2f}%"></i><i class="push {way}" style="left:{x:.2f}%;width:{w:.2f}%"></i>'
            f'<i class="spot" style="left:{100 * b:.2f}%;--from:{100 * (a - b):.2f}cqw"></i>{_label(a, b)}</div>')


def _telescope(v: dict) -> str:
    """The sum of a chain as rulers: each next ruler is only as long as what the one before it left. Routes are laid end to end."""
    if len(v["parts"]) < 2:
        return ""
    chain, rows, base = _kind(v) == "chain", "", 0.0
    cum = left_after(v)
    for i, (p, x) in enumerate(zip(v["parts"], cum)):
        left, width = (0.0, 1.0 if i == 0 else cum[i - 1]) if chain else (base, x - base)
        ticks = "".join(f'<i class="tk" style="left:{t}%"></i>' for t in (25, 50, 75)) if chain else ""
        fill = 100 * (p["p"] if chain else 1.0)
        note = "" if i == 0 or not chain else f'<span class="of">of the {_of100(cum[i - 1])} that were left</span>'
        rows += (f'<li><div class="nm"><span class="n">{pct_text(p["p"])}</span><span class="t">{_e(p["name"])} {note}</span></div>'
                 f'<div class="g-track rod" aria-hidden="true">{_GRID}<span class="frame" style="left:{100 * left:.2f}%;width:{100 * width:.2f}%">'
                 f'<i class="fill" style="width:{fill:.2f}%"></i>{ticks}</span><i class="drop" style="left:{100 * x:.2f}%"></i></div></li>')
        base = x
    q = 100 * v["q"]
    rows += (f'<li class="total"><div class="nm"><span class="n">{pct_text(v["q"])}</span><span class="t">Our forecast</span></div>'
             f'<div class="g-track" aria-hidden="true">{_GRID}<i class="v1" style="left:{q:.2f}%"></i><i class="spot" style="left:{q:.2f}%"></i></div></li>')
    say = ("Each ruler is only as long as what the ruler above it left over. So the answer always ends up shorter than any single link." if chain
           else "Each route adds its own length, end to end.")
    return f'<p class="g-lead">{say}</p><div class="g-lane"><div></div>{_AXIS}</div><ol class="g-tel">{rows}</ol>'


def _track(v: dict) -> str:
    many, out = len(v["parts"]) > 1, _telescope(v)
    if any(p["steps"] for p in v["parts"]):
        lead = "Every piece of evidence pushes one marker, on the full scale from never to certain. A small push looks small."
        out += (f'<h4 class="g-sub">What each piece of evidence did</h4>' if many else "") + f'<p class="g-lead">{lead}</p>'
    for i, (p, steps) in enumerate(_chapters(v)):
        a, end = p["start"]["p"], ("This link" if _kind(v) == "chain" else "This route") if many else "Our forecast"
        out += f'{_head(v, i, p)}<div class="g-lane"><div></div>{_AXIS}</div><ol class="g-tr"><li><div class="nm"><h5>Where we started</h5><span class="vh">{pct_text(a)}</span></div>{_track_row(None, a)}</li>'
        for r in steps:
            out += (f'<li><div class="nm"><h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5><span class="vh">{pct_text(r["a"])} to {pct_text(r["b"])}</span>{_mv(r["a"], r["b"])}</div>'
                    f'{_track_row(r["a"], r["b"])}</li>')
        out += (f'<li class="end"><div class="nm"><h5>{end}</h5><span class="n">{pct_text(p["p"])}</span></div><div class="g-track" aria-hidden="true">{_GRID}'
                f'<i class="v1" style="left:{100 * p["p"]:.2f}%"></i><i class="flag" style="left:{100 * p["p"]:.2f}%"></i></div></li></ol>')
    return out


# ------------------------------------------------------------------ 3: river
def _water(d_yes: str, d_no: str, edge: str = "", extra: str = "") -> str:
    """One stretch of the stream: x is the true share of all futures (0 to 100, with room to its right for the part that turns away)."""
    return (f'<svg viewBox="0 0 112 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">'
            + (f'<path class="no" d="{d_no}"/>' if d_no else "") + f'<path class="yes" d="{d_yes}"/>' + (f'<path class="edge" d="{edge}"/>' if edge else "") + extra + "</svg>")


def _bend(f0: float, f1: float, bank: float) -> str:
    """The dividing line runs from f0 at the top to f1 at the bottom, inside a stream that is ``bank`` wide."""
    line = f"{f0:.2f} 0C{f0:.2f} 50 {f1:.2f} 50 {f1:.2f} 100"
    return _water(f"M0 0L{line}L0 100Z", f"M{bank:.2f} 0L{line}L{bank:.2f} 100Z", f"M{line}")


def _fork(f: float, bank: float, last: bool) -> str:
    """The No part turns away and stops; the Yes part flows on, or arrives."""
    s = 8.0
    no = f"M{f:.2f} 0C{f:.2f} 35 {f + s:.2f} 30 {f + s:.2f} 62L{bank + s:.2f} 62C{bank + s:.2f} 30 {bank:.2f} 35 {bank:.2f} 0Z"
    stop = f'<path class="stop" d="M{f + s:.2f} 62H{bank + s:.2f}"/>'
    yes = f"M0 0H{f:.2f}V{72 if last else 100}" + (f"L{f / 2:.2f} 98L0 72Z" if last else "H0Z")
    return _water(yes, no, f"M{f:.2f} 0V72" + (f"L{f / 2:.2f} 98" if last else "V100"), stop)


def _lost(f: float, bank: float, n: int) -> str:
    """The count under the bar where the No part stops, in the place where it stops."""
    x = (f + 8 + (bank - f) / 2) / 1.12
    return f'<span class="gone{" far" if x > 82 else ""}" style="left:{x:.2f}%" aria-hidden="true"><b class="n">{n}</b> No</span>' if n else ""


def _bend_mark(f0: float, f1: float) -> str:
    """A pin on the dividing line, and a hairline from it to the words."""
    x = (f0 + f1) / 2 / 1.12
    return f'<i class="pin" style="left:{x:.2f}%" aria-hidden="true"></i><i class="lead" style="left:{x:.2f}%" aria-hidden="true"></i>'


def _river(v: dict) -> str:
    kind, parts = _kind(v), v["parts"]
    many, cum = len(parts) > 1, left_after(v)
    out = ('<p class="g-lead">All possible futures flow down the page as one stream. The bold water can still become a Yes, and the faint water is a No. Evidence moves the line between them, '
           + ("and after each link the faint water turns away and stops. What reaches the end is our forecast.</p>" if kind == "chain" else "and the bold water that arrives at the end is our forecast.</p>"))
    rows, prev, n_before = "", 100.0, 100
    src = ('<li class="src0"><div class="flow"><p class="span"><span class="n">100</span> possible futures</p></div><div></div></li>')
    for i, (p, steps) in enumerate(_chapters(v)):
        bank = prev if kind == "chain" else 100.0
        at = lambda x: bank * x  # noqa: E731,B023 - used at once
        last, a = i == len(parts) - 1, p["start"]["p"]
        if i == 0 or kind == "routes":
            rows += src
        head = _head(v, i, p)
        top = at(a) if i == 0 or kind == "routes" else bank  # a full stream that narrows would read as a first movement; only a later link takes over the water that is left
        rows += (f'<li class="begin"><div class="flow">{_bend(top, at(a), bank)}</div><div class="tx">{head}<div class="run"><span class="n">{pct_text(a)}</span></div><h5>Where we started</h5></div></li>')
        for r in steps:
            rows += (f'<li class="bend"><div class="flow">{_bend(at(r["a"]), at(r["b"]), bank)}{_bend_mark(at(r["a"]), at(r["b"]))}</div><div class="tx">'
                     f'<div class="run">{_from_to(r["a"], r["b"])}{_mv(r["a"], r["b"])}</div><h5><span class="num">{r["n"]}.</span> {_e(r["name"])}</h5></div></li>')
        if kind == "chain":
            gone = n_before - lit(cum[i])
            n_before = lit(cum[i])
        else:
            gone = 100 - lit(p["p"])
        x = 100 * cum[i] if kind == "chain" else 100 * p["p"]
        arrives = last or kind == "routes"
        if x < .5:  # a "less than 1%" keeps a thread of water: never say that all 100 end here
            stops, gone = "Almost all of what was left ends here, as a No.", 0
        else:
            stops = f"{'Another ' if i and kind == 'chain' and gone else ''}{gone or 'Less than 1'} of the 100 end{'s' if gone < 2 else ''} here, as a No."
        if arrives and kind != "routes":
            words = f'<p class="big3 n">{pct_text(v["q"])}</p><h5>Our forecast</h5><p class="g-note">' + (f"{pct_text(p['p'])} of what was left arrives. " if many and i else "") + f"{stops}</p>"
        else:
            words = f'<p class="big2 n">{pct_text(p["p"])}</p><h5>{_e(p["name"])}</h5><p class="g-note">{stops}' + (f" {_of100(cum[i])} flow on.</p>" if kind == "chain" else "</p>")
        rows += f'<li class="fork{" mouth" if arrives else ""}"><div class="flow">{_fork(x, bank, arrives)}{_lost(x, bank, gone)}</div><div class="tx">{words}</div></li>'
        prev = 100 * cum[i]
    if kind == "routes":
        q = v["q"]
        rows += (f'<li class="fork mouth"><div class="flow">{_water(f"M0 0H{100 * q:.2f}V72L{50 * q:.2f} 98L0 72Z", "")}</div><div class="tx"><p class="big3 n">{pct_text(v["q"])}</p>'
                 "<h5>Our forecast</h5><p class=\"g-note\">All routes together.</p></div></li>")
    return f'{out}<ol class="g-river">{rows}</ol>'


# ------------------------------------------------------------------ the three together
GRAPHICS = {"squares": _squares, "track": _track, "river": _river}


def graphic(v: dict, name: str) -> str:
    """One drawing of a view, as a figure. Unknown names fail loudly."""
    if name not in GRAPHICS:
        raise ValueError(f"unknown graphic {name!r}: one of {', '.join(GRAPHICS)}")
    return f'<figure class="g g-{name}"><figcaption class="vh">{_e(summary(v))}</figcaption>{GRAPHICS[name](v)}</figure>'


GRAPHICS_CSS = r"""
:root{--yes:#1f5c99;--no:#dbe4ed;--line:#8d96a0;--halo:var(--bg)}
@media screen and (prefers-color-scheme:dark){:root{--yes:#8fbbe8;--no:#2b3643;--line:#737b85}}
.g{margin:0;font-family:var(--ui)} .body>.g{margin:30px 0 8px calc(-1*var(--g) - 40px);max-width:none} .g-defs{position:absolute}
.g h4{font-family:var(--display);font-size:25px;line-height:1.2;font-weight:600;margin:0} .g h4 .k{display:block;font:400 14px/1.4 var(--ui);color:var(--dim);margin-bottom:.2em}
.g h5{margin:0;font-family:var(--display);font-size:20px;line-height:1.25;font-weight:600} .g h5 .num{font-weight:400;color:var(--dim)}
.g .n{letter-spacing:-.02em;font-weight:600} .g .run{font-size:30px;text-align:left} .g .run .was{font-weight:400} .g .mv{font-size:14px;color:var(--dim)}
.g-lead,.g-say{font-family:var(--text);font-size:19px;line-height:1.5;max-width:38em} .g-say{font-size:20px;margin:26px 0 0}
.g-sub{margin-top:46px!important;padding-top:14px;border-top:1px solid var(--ink)} .g-sub+.g-lead{margin-top:6px}
.g-head{margin:34px 0 14px} .g-within{font-size:15px;line-height:1.45;color:var(--dim);margin-top:.3em;max-width:38em}
.g .t{font-size:16px;line-height:1.35} .g .of{color:var(--dim)}
h3.told{font-family:var(--display);font-size:30px;line-height:1.2;font-weight:600;margin:52px 0 20px} .steps.told .mv{font-size:16px;margin:0;white-space:nowrap} .steps.told .run{padding-top:.35em}
@media screen and (max-width:720px){h3.told{font-size:25px;margin-top:40px} .steps.told .first .run{display:none}}
/* 1 squares */
.s-y{fill:var(--yes)} .s-n{fill:none;stroke:var(--line);stroke-width:.7} .s-l{fill:none;stroke:var(--dim);stroke-width:.8} .s-h{stroke:var(--dim);stroke-width:.9;fill:none} .s-p{stroke:var(--bg);stroke-width:1.7;fill:none}
.g-sq{display:block;width:100%;height:auto} .g-one{width:17px;height:17px;vertical-align:-3px}
.g-legend{display:flex;flex-wrap:wrap;gap:.3em 1.6em;font-size:15px;margin:14px 0 26px}
.g-hero{display:flex;gap:22px;align-items:flex-start} .g-panel{flex:0 1 400px;min-width:0} .g-panel .t{margin-top:12px} .g-fig{margin-bottom:10px;white-space:nowrap} .g-fig .n{font-size:76px;line-height:.95} .g-panel.total .n{font-size:76px} .g-fig .of{font-size:16px}
.g-go{flex:1 1 90px;max-width:170px;text-align:center;font-size:15px;line-height:1.35;color:var(--dim);align-self:center} .g-go i{font-style:normal} .g-go>span{display:block;font-family:var(--display);font-size:44px;line-height:1.1}
.g-hero.n3{gap:14px} .g-hero.n3 .g-panel{flex-basis:270px} .g-hero.n3 .g-fig .n{font-size:58px}
.g-rows>li{display:grid;grid-template-columns:200px minmax(0,1fr) 340px;gap:0 34px;align-items:center;padding:15px 0;border-top:1px solid var(--rule)}
.g .g-panel.total .t{font-weight:400}
/* 2 track */
.g-lane,.g-tr>li,.g-tel>li{display:grid;grid-template-columns:320px minmax(0,1fr);gap:0 44px} .g-lane{margin-top:20px} .g-tr,.g-tel{padding-right:0}
.g-axis{position:relative;height:24px;font-size:14px;color:var(--dim);display:flex;justify-content:space-between} .g-axis span[style]{position:absolute;transform:translateX(-50%)}
.g-track{position:relative;min-height:66px;container-type:inline-size} .g-track i,.g-grid,.g-track .fig,.g-track .frame{position:absolute}
.g-grid{inset:0} .g-grid i{top:0;bottom:0;width:1px;background:var(--rule)} .g-grid i:nth-child(3){background:var(--line)}
.g-tr .nm{padding:13px 0;align-self:center} .g-tr .mv{margin-top:2px} .g-tr>li+li .nm{border-top:1px solid var(--rule);align-self:stretch}
.g-track .v1,.g-track .v2{width:2px;margin-left:-1px;background:var(--ink);top:0;height:50%} .g-track .v2{top:50%}
.g-track .push{top:50%;height:8px;margin-top:-4px;background:var(--yes)} .g-track .push.down{background:repeating-linear-gradient(90deg,var(--yes) 0 3px,var(--bg) 3px 5px);outline:1px solid var(--yes);outline-offset:-1px}
.g-track .was{top:50%;width:10px;height:10px;margin:-5px 0 0 -5px;border-radius:50%;background:var(--bg);border:2px solid var(--ink)}
.g-track .spot{top:50%;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;background:var(--ink)} .g-track .spot.start{background:var(--bg);border:3px solid var(--ink)}
.g-track .fig{top:50%;font:600 25px/1 var(--display);letter-spacing:-.02em;font-variant-numeric:lining-nums;text-shadow:0 0 3px var(--bg),0 0 3px var(--bg),0 0 5px var(--bg);white-space:nowrap} .g-track .fig.r,.g-track .fig.l.flip{left:var(--hi);transform:translate(14px,-50%)} .g-track .fig.l,.g-track .fig.r.flip{left:var(--lo);transform:translate(-100%,-50%) translateX(-14px)}
@container (max-width:480px){.g-track .fig.l.tight{left:var(--hi);transform:translate(14px,-50%)} .g-track .fig.r.tight{left:var(--lo);transform:translate(-100%,-50%) translateX(-14px)}}
.g-tr .end{border-top:3px double var(--ink)} .g-tr .end .nm{display:flex;align-items:baseline;justify-content:space-between;gap:1em;border:0} .g-tr .end .n{font-size:46px;line-height:1.1}
.g-track .flag{top:50%;width:0;height:0;margin:-3px 0 0 -11px;border:11px solid transparent;border-top:15px solid var(--ink);border-bottom:0}
.g-tel{margin-bottom:8px} .g-tel .nm{display:flex;gap:14px;align-items:center;padding:8px 0} .g-tel .nm .n{font-size:46px;line-height:1.1;min-width:2em} .g-tel .rod{min-height:78px}
.g-track .frame{top:50%;height:30px;margin-top:-15px;border:1.5px solid var(--ink);background:var(--bg)} .frame .fill{left:0;top:0;bottom:0;background:var(--yes)} .frame .tk{width:1px;top:0;height:7px;background:var(--line)}
.g-track .drop{top:calc(50% + 15px);bottom:calc(-50% + 15px);width:0;border-left:2px dashed var(--ink);margin-left:-1px;z-index:1} .g-tel>li:nth-last-child(2) .drop{bottom:0}
.g-tel .total{border-top:1px solid var(--ink)} .g-tel .total .t{font-weight:600}
/* 3 river */
.g-river{margin-top:26px} .g-river>li{display:grid;grid-template-columns:minmax(0,46%) minmax(0,1fr);gap:0 12px} .g-river .flow{position:relative;min-height:92px} .g-river svg{position:absolute;inset:0;width:100%;height:calc(100% + 1px);display:block}
.g-river .yes{fill:var(--yes)} .g-river .no{fill:var(--no)} .g-river .edge{fill:none;stroke:var(--bg);stroke-width:3;vector-effect:non-scaling-stroke} .g-river .gone{position:absolute;top:calc(62% + 6px);transform:translateX(-50%);font-size:14px;line-height:1.1;text-align:center;white-space:nowrap} .g-river .gone .n{font-size:26px;font-family:var(--display)}
.g-river .stop{fill:none;stroke:var(--ink);stroke-width:4;vector-effect:non-scaling-stroke}
.g-river .src0 .flow{min-height:0} .g-river .span{font-size:16px;padding:0 0 9px;width:89.29%;white-space:nowrap} .g-river .span .n{font-size:58px;line-height:1}
.g-river .tx{padding:14px 0;align-self:center} .g-river .tx .run{display:flex;align-items:baseline;gap:.3em;flex-wrap:wrap;margin:0 0 3px} .g-river .tx .mv{margin:0 0 0 .5em;display:inline}
.g-river .begin .flow{min-height:130px} .g-river .g-head{margin:4px 0 16px} .g-river .fork .flow{min-height:170px} .g-river .mouth .flow{min-height:210px}
.g-river .big2{font-size:58px;line-height:1} .g-river .big3{font-size:112px;line-height:.9;letter-spacing:-.045em;margin-bottom:8px} .g-note{font-size:16px;line-height:1.45;color:var(--dim);margin-top:.35em;max-width:26em}
.g-river .pin{position:absolute;top:50%;width:11px;height:11px;margin:-5.5px 0 0 -5.5px;border-radius:50%;background:var(--bg);border:2.5px solid var(--ink)} .g-river .lead{position:absolute;top:50%;right:0;height:0;border-top:1px dotted var(--ink);margin-left:8px}
@media screen and (max-width:900px){.g-rows>li{grid-template-columns:150px minmax(0,1fr) 280px;gap:0 20px} .g .run{font-size:26px} .g-lane,.g-tr>li,.g-tel>li{grid-template-columns:230px minmax(0,1fr);gap:0 26px}}
@media screen and (max-width:720px){
 .body>.g{margin-left:0}
 .g-lead,.g-say{font-size:18px} .g h4{font-size:23px} .g h5{font-size:19px}
 .g-hero,.g-hero.n3{flex-direction:column;gap:14px} .g-panel{display:grid;grid-template-columns:minmax(0,172px) 1fr;grid-template-rows:auto 1fr;gap:2px 18px;flex:none!important;width:100%} .g-panel .g-sq{grid-row:1/3;grid-column:1} .g-fig{grid-column:2;margin:0} .g-fig .n,.g-panel.total .n,.g-hero.n3 .g-fig .n{font-size:58px} .g-panel .t{margin:4px 0 0;grid-column:2}
 .g-go{max-width:none;flex:none;display:flex;gap:12px;align-items:center;align-self:flex-start;text-align:left} .g-go>span{font-size:30px;width:172px;flex:none;text-align:center} .g-go i{display:inline-block;transform:rotate(90deg)} .g-tel .total .g-track{min-height:46px} .g-river .gone .n{font-size:21px} .g-river .gone.far{display:none}
 .g-rows>li{grid-template-columns:minmax(0,1fr);gap:7px} .g-rows .run{margin:0;font-size:28px}
 .g-lane,.g-tr>li,.g-tel>li{grid-template-columns:minmax(0,1fr)} .g-lane>div:first-child{display:none} .g-tr .nm{padding:12px 0 2px;display:flex;flex-wrap:wrap;gap:0 .7em;align-items:baseline} .g-tr .mv{margin:0} .g-tr .g-track:not(.first){min-height:50px} .g-tr .v1,.g-tr .v2{display:none} .g-grid i:first-child,.g-grid i:last-child{background:var(--line)}
 .g-axis span[style*="25%"],.g-axis span[style*="75%"]{display:none} .g-tel .rod{min-height:56px} .g-tel .nm{padding:12px 0 0} .g-track .drop{display:none} .g-tr .g-track.first{min-height:44px} .g-tel .nm .n{font-size:38px}
 .g-river>li{grid-template-columns:minmax(0,41%) minmax(0,1fr);gap:0 10px} .g-river .tx .run{font-size:26px;margin:0 0 2px} .g-river .tx .mv{margin:0;flex-basis:100%} .g-river .big3{font-size:80px} .g-river .g-head h4{font-size:21px} .g-river .span .n{font-size:44px}
}
@media screen and (prefers-reduced-motion:no-preference){@supports (animation-timeline:view()){
 .g-track .spot[style*="--from"]{animation:g-slide linear both;animation-timeline:view();animation-range:entry 70% cover 18%} @keyframes g-slide{from{transform:translateX(var(--from))}to{transform:none}}
 .g-rows .mvd use[href="#sq-l"],.g-rows .mvd use[href="#sq-g"],.g-panel use[href="#sq-l"]{animation:g-in linear both;animation-timeline:view();animation-range:entry 70% cover 18%} @keyframes g-in{from{opacity:.4}to{opacity:1}}
}}
@media print{.body>.g{margin-left:-140px} .g-rows>li,.g-tr>li,.g-tel>li,.g-river>li,.g-hero,.g-panel{break-inside:avoid} .g-head,.g-sub,.g-lead,.g-lane{break-after:avoid} .g-lead,.g-say{font-size:10.5pt} .g h4{font-size:14pt} .g h5{font-size:11.5pt} .g .run{font-size:15pt} .g .mv,.g .t,.g-legend,.g-note,.g-within{font-size:8.5pt}
 .g-rows>li{grid-template-columns:118px minmax(0,1fr) 210px;gap:0 18px;padding:7px 0} .g-lane,.g-tr>li,.g-tel>li{grid-template-columns:200px minmax(0,1fr);gap:0 24px} .g-panel{flex-basis:190px} .g-fig .n{font-size:34pt!important} .g-track{min-height:46px} .g-track .fig{font-size:14pt} .g-tel .nm .n,.g-tr .end .n{font-size:24pt}
 .g-river .flow{min-height:58px} .g-river .begin .flow{min-height:84px} .g-river .fork .flow{min-height:100px} .g-river .mouth .flow{min-height:140px} .g-river .big3{font-size:64pt} .g-river .big2{font-size:32pt} .g-river .tx{padding:7px 0}}
"""
