"""DEMO/graphic_gallery.html: real saved forecasts of different kinds, each in the form that its question asks for and as the plain river.

    python scripts/method/drawing_gallery.py --out FILE NAME=FOLDER ...     (NAME: a key of ``CARDS``; FOLDER: a forecast with record.json, result.json, pack.json, judgement.json)

Everything between the headings is drawn by code from the saved forecasts (drawing.py). The page is one file with no outside resources.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from implied.method.harness import drawing as D, graphics as G
from implied.method.harness.explain import build_view, pct_text
from implied.method.harness.report import _e
from implied.method.harness.report_css import BASE, DESIGN_CSS

# name: (kind of question, the idea in a few words, who or what it is about, why the form fits)
CARDS = {
    "ladder": ("A bar to clear", "Basins side by side", "Morena is the party that governs Mexico.",
               "People also bet on 210 seats, 220 seats and so on. Their prices were our best clue, so our question stands next to its neighbours."),
    "clue": ("One strong clue", "One great bend", "Remittances are the money that people who work abroad send home.",
             "A single fact settled most of this question, so the whole drawing is built around it."),
    "window": ("By a certain date", "A window that closes", None,
               "Here the question is whether there is enough time. So the time that is left is drawn to scale, with what could still happen in it."),
    "record": ("The past decides", "A wall of past cases", "At the time of this forecast only nine days of the year were left.",
               "The news moved this forecast by less than a point. What decides it is that nobody in the past left in those nine days, so you can see everybody we counted. "
               "The forecast itself used a longer list that named some people twice (most of that is repaired since), so the wall shows only its first count."),
    "delta": ("Several people can win", "A delta with one arm for each", None,
              "Only one person can be Prime Minister. So a Yes for one is a No for the others, and the stream splits. This drawing answers another question: who else could win? "
              "For how we got here, our choice for this page is the river below. Our first reader, which was another AI model, found the start and the biggest steps faster there, and it shows how the two links work together."),
    "apart": ("We and the market disagree", "Two lines that part", "This one stands at the very end of a report, because the market’s price stays hidden until our own answer is finished.",
              "We began almost exactly where the market is. The drawing shows which step took us away from it."),
}

CSS = r"""
.intro{font-size:21px;line-height:1.5;max-width:36em} .intro+.intro{margin-top:.8em} .ask3{border-left:4px solid var(--accent);padding:.2em 0 .2em 1em;margin-top:26px;font-size:21px;line-height:1.5;max-width:35em}
.toc{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0 34px;margin:40px 0 0} .toc a{display:block;text-decoration:none;border-top:1px solid var(--ink);padding:12px 0 20px} .toc b{display:block;font-family:var(--display);font-size:52px;line-height:1.05;letter-spacing:-.03em} .toc span{display:block;font-family:var(--ui);font-size:16px;line-height:1.35} .toc .f{color:var(--dim)}
.card{margin-top:110px;border-top:6px solid var(--ink);padding-top:14px} .card>.kind{font-family:var(--ui);font-size:16px} .card h2{font-family:var(--display);font-weight:600;font-size:clamp(28px,3.8vw,44px);line-height:1.12;letter-spacing:-.012em;margin:20px 0 14px;max-width:22em} .about{color:var(--dim);font-family:var(--ui);font-size:16px;max-width:44em}
.why{font-size:20px;line-height:1.5;margin:18px 0 0;max-width:36em} .why b{font-weight:600} .card>.g{margin-top:34px}
.plain{margin-top:70px;border-top:1px solid var(--ink);padding-top:14px} .plain h3{font-family:var(--display);font-size:26px;line-height:1.2;font-weight:600;margin-bottom:6px} .plain>p{font-family:var(--ui);font-size:16px;color:var(--dim);margin-bottom:6px} .plain>.g{max-width:760px;zoom:.86} .end{margin-top:90px;border-top:3px solid var(--ink);padding-top:16px;font-size:18px;max-width:40em}
@media screen and (max-width:720px){main{padding:20px 20px 60px} .toc{grid-template-columns:1fr 1fr;gap:0 18px} .toc b{font-size:40px} .card{margin-top:80px} .plain>.g{zoom:1} .intro,.ask3{font-size:19px}}
@media print{.card{break-before:page;margin-top:0} .toc b{font-size:28pt} .intro,.ask3,.why{font-size:11pt} .plain{break-before:page;margin-top:0} .plain>.g{zoom:.8}}
"""


def load(folder: str) -> dict:
    d = Path(folder)
    rec, res, pack, judged = (json.loads((d / f"{n}.json").read_text(encoding="utf-8")) for n in ("record", "result", "pack", "judgement"))
    if not res.get("valid"):
        sys.exit(f"{folder}: this run failed its own checks, so it is not shown")
    return build_view(rec, res, pack, judgement=judged)


def first_count(v: dict) -> dict:
    """A list that was joined from two counts before harness-v0.4.9 can name a person twice, and drawing.py refuses it. Its first count alone is what the page may still show;
    the start and the forecast stay what they were, and the card says so."""
    s = v["parts"][0]["start"]
    if len(s.get("counts") or []) != 2 or not D.doubles(s["cases"]):
        return v
    v = copy.deepcopy(v)
    s, c = v["parts"][0]["start"], s["counts"][0]
    s.update(cases=s["cases"][:c["n"]], n=c["n"], k=c["k"], sentence=c["sentence"], counts=[c])
    return v


def card(name: str, v: dict) -> str:
    kind, idea, about, why = CARDS[name]
    v = first_count(v) if name == "record" else v
    if name == "apart":
        drawn = D.apart(v)
    else:
        picked = D.choose(v)["form"]
        if picked != ("river" if D.FORMS[name].get("aside") else name):
            sys.exit(f"{name}: code would pick {picked}")
        drawn = D.draw(v, {"form": name, "why": "", "by": "code"})  # the card says why
    return (f'<section class="card" id="{name}"><p class="kind">{_e(kind)}</p><h2>{_e(v["question"]["text"])}</h2>' + (f'<p class="about">{_e(about)}</p>' if about else "")
            + f'<p class="why"><b>{"What it shows" if D.FORMS.get(name, {}).get("aside") else "Why this form"}:</b> {_e(why)}</p>{drawn}<div class="plain"><h3>The same forecast as the plain river</h3><p>{"This is what the page shows." if D.FORMS.get(name, {}).get("aside") else "This is the drawing for every question without a shape of its own."}</p>{G.graphic(v, "river")}</div></section>')


def page(views: dict) -> str:
    toc = "".join(f'<a href="#{n}"><b class="n">{pct_text(v["q"])}</b><span>{_e(CARDS[n][0])}</span><span class="f">{_e(CARDS[n][1])}</span></a>' for n, v in views.items())
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">'
            f'<title>The shape of the question</title><style>{BASE}{DESIGN_CSS["broadsheet"]}{G.GRAPHICS_CSS}{D.DRAWING_CSS}{CSS}</style></head><body class="broadsheet"><main>'
            '<header class="top"><p class="dateline"><span>Drawings</span> <span>Our own saved forecasts of 23 December 2026. None of them is scored: every question is still open.</span></p>'
            '<h1>The shape of the question</h1>'
            '<p class="intro">You liked the river best, and asked for more freedom when a question has a shape of its own. Here are six real forecasts of ours. Each is drawn twice: first in a form '
            'that follows its question, then as the plain river.</p>'
            '<p class="intro">Nothing in the forecasts changed. Ordinary code puts in every figure and every position. A second piece of code then compares the figures and the water levels one by one with the saved forecast. For numbers inside sentences it only checks that they belong to this forecast. If something does not fit, the page shows the river.</p>'
            '<p class="ask3"><b>What we need from you:</b> for each of the six, say “keep it”, “change it” or “the river is better”. A good test: within ten seconds, can you say where we started, '
            f'what moved us and where we ended? Your answer decides what stays. We have not tried those ten seconds on strangers yet.</p><nav class="toc">{toc}</nav></header>'
            + "".join(card(n, v) for n, v in views.items())
            + '<p class="end">Questions that have none of these shapes keep the river. Of the seventeen forecasts that we tried, nine do.</p></main></body></html>')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cards", nargs="+", metavar="NAME=FOLDER")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    views = {n: load(f) for n, f in (c.split("=", 1) for c in a.cards)}
    Path(a.out).write_text(page(views), encoding="utf-8")
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
