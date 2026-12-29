"""The Asia brief: one page for a set of forecasts and one printable A4 page for each.

    python -m implied.method.brief --questions eval/asia_brief/questions.json --facts eval/asia_brief/facts.json \\
        --review eval/asia_brief/review.json --runs E:\\priced-in-pc\\DEMO\\asia_brief --out E:\\priced-in-pc\\DEMO

Reads the harness output of each question in ``<runs>/<slug>/`` and writes ``<out>/asia_brief.html`` and ``<out>/asia_brief/<slug>.html``.

* Every forecast number comes from ``result.json`` (and the steps from the record, through ``explain.build_view``). Nothing is typed in by hand. If the
  record and ``result.json`` disagree, the question is shown as having no valid forecast.
* A question without a finished run, or whose run failed its checks, says "No valid forecast" and why. It is never left out.
* The facts were found by hand and each needs a link and a date; the page says that the model did not see them.
* ``review.json`` holds what a critical reader found wrong. A page without a review says so. Its ``verdict`` on the whole set stands at the top of the page.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Optional

from .harness.explain import build_view, day, odds_words, pct_text
from .harness.report import _cap, _e, _link, _stop
from .harness.report_css import BASE, DESIGN_CSS

__all__ = ["DISCLAIMER", "load", "forecast_of", "set_page", "one_page", "build", "main"]

DISCLAIMER = "Experimental forecasts by a student project, made with a small AI model on a home PC. Nobody named here has endorsed them. Not advice."
DISCLAIMER_WEB = "Experimental forecasts by a student project, made with an AI model (Claude Sonnet) and ordinary code. Nobody named here has endorsed them. Not advice."
NONE = "No valid forecast"
GRADES = {"weak": "Weak", "mixed": "Mixed", "sound": "Holds together"}

CSS = r"""
main{max-width:1120px} .warn{font-family:var(--ui);font-size:15px;line-height:1.5;margin:0;padding:12px 0;border-bottom:1px solid var(--ink)}
.lead{font-size:1.12em;max-width:36em;margin-bottom:.6em} h1{margin:32px 0 16px}
.jump{display:flex;flex-wrap:wrap;gap:.3em 1.2em;font-family:var(--ui);font-size:15px;margin-top:1.2em}
.theme{font-family:var(--ui);font-size:15px;font-weight:600;color:var(--dim);margin-bottom:.35em}
.q{display:grid;grid-template-columns:290px minmax(0,1fr);gap:0 44px;padding:34px 0 36px;border-top:1px solid var(--rule);align-items:start} .set{margin-top:40px;border-top:3px solid var(--ink)} .q:first-child{border-top:0}
.q .big{font-size:clamp(84px,11vw,132px);line-height:.86;letter-spacing:-.045em;font-weight:600;white-space:nowrap;font-family:var(--display)} .q .big.word{font-size:52px;white-space:normal;letter-spacing:-.01em;line-height:.95}
.q .odds{font-family:var(--ui);font-size:14px;color:var(--dim);margin-top:12px} .q h2{font-family:var(--display);font-size:clamp(24px,2.6vw,31px);line-height:1.17;font-weight:600;margin-bottom:.4em;letter-spacing:-.005em} .q h2 a{text-decoration:none} .q h2 a:hover{text-decoration:underline;text-decoration-thickness:2px}
.q p+p{margin-top:.5em} .check{font-size:.92em;border-left:4px solid var(--rule);padding-left:.8em;margin-top:.9em!important} .check.weak{border-left:8px double var(--accent)}
.more{font-family:var(--ui);font-size:15px;margin-top:.9em!important;display:flex;flex-wrap:wrap;gap:.2em 1.4em}
.plain{padding:0} .plain>*{max-width:40em} .plain>p+p{margin-top:.7em} .plain ul{list-style:disc;padding-left:1.2em;max-width:42em} .plain li{padding:.3em 0}
.end{border-top:1px solid var(--ink);margin-top:60px;padding-top:12px;font-family:var(--ui);font-size:14px;color:var(--dim)} .end p+p{margin-top:.4em}
@media screen and (max-width:720px){.q{grid-template-columns:minmax(0,1fr);gap:14px;padding:26px 0} .q .big{font-size:88px}}
@media print{.q{grid-template-columns:150px minmax(0,1fr);gap:0 20px;padding:9pt 0;break-inside:avoid} .q .big{font-size:44pt} .q .big.word{font-size:19pt} .q h2{font-size:13pt} .jump,.more{display:none} h1{margin:10pt 0 6pt}.set{margin-top:10pt} .end{margin-top:14pt} .sec{margin-top:14pt} .warn{font-size:8.5pt;padding:5pt 0}}
"""

ONE_CSS = r"""
.one h1{font-size:clamp(28px,3.9vw,44px);margin:22px 0 18px;max-width:24em} .one .answer{margin:20px 0 22px;gap:34px} .one .answer .big{font-size:clamp(96px,14vw,150px)} .one .answer .big.word{font-size:clamp(40px,6vw,64px);letter-spacing:-.01em;line-height:.95;max-width:5em}
.cols{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:0 48px;border-top:3px solid var(--ink);padding-top:18px} .cols h2{font-family:var(--display);font-size:25px;line-height:1.2;font-weight:600;margin:0 0 .55em} .cols section+section{margin-top:30px} .cols p,.cols li{font-size:.93em;line-height:1.5}
.cols p.src{font-size:14px;margin-top:.8em} .go .part{display:block;font-family:var(--ui);font-weight:600;font-size:14px;color:var(--dim)} .go li{display:grid;grid-template-columns:6.7em minmax(0,1fr);gap:0 14px;padding:.6em 0;border-top:1px solid var(--rule)} .go li:first-child{border-top:0;padding-top:0} .go .n{font-family:var(--display);font-size:25px;line-height:1.15;font-weight:600;text-align:right;white-space:nowrap} .go .was{font-weight:400;color:var(--dim);font-size:.72em} .go b{font-weight:600} .go .end-row{border-top:3px double var(--ink)}
.go .sub{display:block;font-family:var(--ui);color:var(--dim);font-size:14px}
.facts li,.dots li{padding:.5em 0;border-top:1px solid var(--rule)} .facts li:first-child,.dots li:first-child{border-top:0;padding-top:0} .facts .s{display:block;font-family:var(--ui);font-size:14px;color:var(--dim)}
.one .check{max-width:46em;margin:0 0 22px!important} .rule{font-size:.9em;max-width:52em;margin-bottom:20px}
@media screen and (max-width:820px){.cols{grid-template-columns:minmax(0,1fr)} .cols>div+div{margin-top:30px}}
@media screen and (max-width:560px){.go li{grid-template-columns:minmax(0,1fr);gap:.25em 0} .go .n{text-align:left}}
@media print{@page{size:A4;margin:11mm 13mm} .one{--fs:9pt;font-size:9pt} .one .top{border-top-width:4px;padding-top:5pt} .one .dateline{padding-bottom:4pt} .one .warn{padding:4pt 0;font-size:8pt} .one h1{font-size:19pt;margin:9pt 0 7pt;max-width:none} .one .answer{margin:7pt 0 9pt;gap:18pt} .one .answer .big{font-size:62pt} .one .answer .big.word{font-size:25pt} .one .words{font-size:13pt} .one .because{font-size:9.6pt;line-height:1.38;max-width:none}
 .rule{font-size:8.2pt;margin-bottom:7pt;max-width:none;line-height:1.35} .one .check{font-size:8.6pt;margin:0 0 8pt!important;max-width:none;line-height:1.35} .cols{grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:0 18pt;padding-top:8pt} .cols h2{font-size:12pt;margin-bottom:3pt} .cols section+section{margin-top:9pt} .cols p,.cols li{font-size:8.6pt;line-height:1.34}
 .go li{grid-template-columns:56pt minmax(0,1fr);gap:0 8pt;padding:3pt 0} .go .n{font-size:12.5pt} .facts li,.dots li{padding:2.6pt 0} .facts .s,.go .sub,.go .part,.cols p.src{font-size:7.4pt;line-height:1.35} .cols p.src{margin-top:3pt} .end{margin-top:9pt;padding-top:4pt;font-size:7.6pt} .more{display:none}}
"""


# ------------------------------------------------------------------ data
def _json(p: Path) -> Optional[dict]:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def check_facts(facts: dict, slugs: list) -> None:
    """Every question has facts, and every fact has a text, a source, a link and a real date."""
    for s in slugs:
        rows = (facts.get(s) or {}).get("facts") or []
        if not rows:
            raise ValueError(f"{s}: no facts")
        for f in rows:
            if not f.get("text") or not f.get("source") or not re.match(r"https?://\S+$", str(f.get("url"))):
                raise ValueError(f"{s}: a fact without text, source or link: {str(f)[:120]}")
            date.fromisoformat(str(f.get("date")))
            if f.get("read") not in ("page", "excerpt"):
                raise ValueError(f"{s}: a fact must say whether the page itself was opened")


def forecast_of(folder: Path) -> dict:
    """{"ok", "q", "view", "why"} from the harness output in ``folder``. ``q`` is result.json's number."""
    res = _json(folder / "result.json")
    if res is None:
        return {"ok": False, "q": None, "view": None, "why": "The run has not finished."}
    q = res.get("q")
    if res.get("valid") is not True or not isinstance(q, (int, float)) or not 0 < q < 1:
        bad = ", ".join(str(x) for x in res.get("failed") or []) or "no number"
        return {"ok": False, "q": None, "view": None, "why": f"The model's answer failed our automatic checks ({bad.replace('_', ' ')}), so we do not show a number."}
    rec = _json(folder / "record.json")
    if rec is None or abs(float(rec.get("q", -1)) - q) > 1e-9:
        return {"ok": False, "q": None, "view": None, "why": "The saved record and the result do not agree, so we do not show a number."}
    view = build_view(rec, res, _json(folder / "pack.json") or {}, judgement=_json(folder / "judgement.json"),
                      story=_json(folder / "story.json"))       # corrected words; a story cannot change a number
    if abs(view["q"] - q) > 1e-6:
        return {"ok": False, "q": None, "view": None, "why": "The steps do not add up to the saved number, so we do not show it."}
    return {"ok": True, "q": float(q), "view": view, "why": None}


def load(questions: Path, facts: Path, review: Optional[Path], runs: Path) -> dict:
    qs = _json(questions)["questions"]
    fx = _json(facts)
    check_facts(fx["questions"], [q["slug"] for q in qs])
    rv = (_json(review) if review else None) or {}
    items = []
    for q in qs:
        r = (rv.get("questions") or {}).get(q["slug"])
        if r and (r.get("grade") not in GRADES or not r.get("note")):
            raise ValueError(f"{q['slug']}: a review needs a grade ({', '.join(GRADES)}) and a note")
        items.append({**q, "facts": fx["questions"][q["slug"]], "review": r, "has_report": (runs / q["slug"] / "report.html").is_file(), **forecast_of(runs / q["slug"])})
    return {"items": items, "checked_on": fx["checked_on"], "weakest": rv.get("weakest") or [], "reviewer": rv.get("reviewer"), "verdict": rv.get("verdict")}


# ------------------------------------------------------------------ pieces
def _doc(title: str, body: str, css: str, cls: str) -> str:
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="color-scheme" content="light dark"><title>{_e(title)}</title><style>{BASE}{DESIGN_CSS["broadsheet"]}{css}</style></head>'
            f'<body class="broadsheet {cls}"><main>{body}</main></body></html>\n')


def _big(it: dict) -> str:
    return f'<p class="big" data-slug="{it["slug"]}">{pct_text(it["q"])}</p>' if it["ok"] else f'<p class="big word" data-slug="{it["slug"]}">{NONE}</p>'


def _first(text: Optional[str], n: int = 260) -> str:
    """The first sentence, never cut in the middle of a word."""
    s = re.split(r"(?<=[.!?])\s+(?=[A-Z])", str(text or "").strip())[0]
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


def _check(it: dict) -> str:
    r = it["review"]
    if not it["ok"]:
        return ""
    warn = "".join(f'<p class="check weak"><b>Warning.</b> {_e(x)}</p>' for x in it["view"]["alerts"])
    if not r:
        return warn + '<p class="check"><b>Not reviewed.</b> Nobody has read this answer critically yet.</p>'
    return warn + f'<p class="check {r["grade"]}"><b>Our check: {GRADES[r["grade"]].lower()}.</b> {_e(_stop(r["note"]))}</p>'


def _made(items: list) -> tuple:
    """(when the forecasts were made, up to when the model's news went), from the records."""
    v = [x["view"] for x in items if x["ok"]]
    return (sorted(str(x["made_at"])[:10] for x in v), sorted(str(x["as_of"])[:10] for x in v)) if v else ([], [])


def _dates(items: list) -> str:
    made, _ = _made(items)
    if not made:
        return "No forecast yet"
    return f"Made on {day(made[0])}" + (f" to {day(made[-1])}" if made[0] != made[-1] else "")


def _model(items: list) -> str:
    m = sorted({str(x["view"]["model"]).split(":", 1)[-1] for x in items if x["ok"] and x["view"].get("model")})
    return ", ".join(m) or "qwen3:30b-a3b"


def _web(items: list) -> bool:
    """Were these made with Claude, which searches the web itself? Otherwise with the small local model, which cannot."""
    m = [str(x["view"].get("model") or "") for x in items if x["ok"]]
    return bool(m) and all("claude" in x for x in m)


def _starts(soft: list, n: int) -> str:
    """How weak the starting points are, by kind: an average of unlike questions, that average mixed with a count, or a count of a few cases."""
    kind = Counter()
    for x in soft:
        s = next(p["start"] for p in x["view"]["parts"] if p["start"].get("weak"))
        kind["average" if s["kind"] == "category" else "mix" if "halfway between" in s["sentence"] else "few"] += 1
    says = {"average": "from a rough average of unlike past questions", "mix": "halfway between such an average and a count of similar cases", "few": "from only a handful of similar cases"}
    return f"{len(soft)} of {n} have a weak starting point: " + ", ".join(f"{kind[k]} started {w}" for k, w in says.items() if kind[k]) + "."


def _disclaimer(items: list) -> str:
    return DISCLAIMER_WEB if _web(items) else DISCLAIMER


def _spread(it: dict) -> str:
    qs = sorted(it["view"]["range"].get("votes") or [])
    n = it["view"]["range"].get("asked") or len(qs)
    if n < 2:
        return "The model was asked once."
    return f"Asked {n} times: {', '.join(pct_text(x) for x in qs)}{'; the rest failed our checks or is missing' if n > len(qs) else ''}."


def _market_line(ok: list) -> str:
    """What the runs themselves found on Kalshi, the only betting market that the harness reads."""
    if not ok:
        return ""
    n = sum(1 for x in ok if x["view"]["market_says"])
    return ("On Kalshi, the only betting market we looked at, none asks the same question. " if not n else
            f"On Kalshi, the only betting market we looked at, {n} of them {'has' if n == 1 else 'have'} a price; the model did not see it. ")


# ------------------------------------------------------------------ the page for the set
def set_page(d: dict) -> str:
    items = d["items"]
    ok = [x for x in items if x["ok"]]
    _, news = _made(items)
    web, said_first = _web(items), _e(_disclaimer(items))
    rows = ""
    for it in items:
        a = it["view"]["answer"] if it["ok"] else None
        said = f'<p>{_e(_stop(_first(a["because"])))}</p>' if a and a["because"] else f'<p>{_e(it["why"])}</p>' if not it["ok"] else ""
        odds = f'<p class="odds">{_cap(odds_words(it["q"]))}. {_spread(it)}</p>' if it["ok"] else ""
        rows += (f'<article class="q" id="{it["slug"]}"><div>{_big(it)}{odds}</div><div><p class="theme">{_e(it["theme"])}</p>'
                 f'<h2><a href="asia_brief/{it["slug"]}.html">{_e(it["spec"]["text"])}</a></h2>{said}{_check(it)}'
                 f'<p class="more"><a href="asia_brief/{it["slug"]}.html">One page, with facts and sources</a>'
                 + (f' <a href="asia_brief/{it["slug"]}/report.html">Full report, step by step</a>' if it["has_report"] else "") + '</p></div></article>')
    weak = [x for x in ok if (x["review"] or {}).get("grade") == "weak"]
    wide = [x for x in ok if x["view"]["range"].get("votes") and max(x["view"]["range"]["votes"]) - min(x["view"]["range"]["votes"]) > 0.15]
    soft = [x for x in ok if any(p["start"].get("weak") for p in x["view"]["parts"])]
    none = [x for x in items if not x["ok"]]
    names = lambda xs: "; ".join(f'<a href="#{x["slug"]}">{_e(x["theme"])}</a>' for x in xs)  # noqa: E731
    lis = [_e(_stop(x)) for x in d["weakest"]]
    if none:
        lis.append(f"{len(none)} of {len(items)} questions have no valid forecast: {names(none)}.")
    if weak:
        lis.append(f"We judged the reasoning weak in {len(weak)} of {len(ok)}: {names(weak)}.")
    if wide:
        lis.append(f"The same model gave answers more than 15 points apart when it was asked again: {names(wide)}. Read those as wide ranges.")
    if soft:
        lis.append(_starts(soft, len(ok)))
    lis += ["The model searched the web by itself and could open the articles. We did not give it the facts on these pages, which we looked up by hand for the reader, so it may have missed some of them." if web else
            "The model is small and cannot search the web. It saw only headlines from our own news index, not the articles. It did not see the facts on these pages, which we looked up by hand for the reader.",
            "None of these questions has an outcome yet. We do not know if this method is any good on questions like these. In our own small tests, it has not been shown to beat a market price or a specialist."]
    body = (f'<header class="top"><p class="dateline"><span>The Asia brief</span> <span>{_dates(items)}. No outcome is known.</span></p><p class="warn">{said_first}</p>'
            '<h1>Ten questions about China, Australia and their region</h1>'
            '<p class="lead">Specialists would argue about most of these. ' + _market_line(ok) + 'Each number is the chance of Yes that our method gives.' + ("" if d["verdict"] else " Treat it as a first guess to argue with.") + '</p>'
            + (f'<p class="check weak"><b>Read this first.</b> {_e(_stop(d["verdict"]))}</p>' if d["verdict"] else "")
            + f'<nav class="jump" aria-label="Themes">{"".join(chr(60) + "a href=" + chr(34) + "#" + x["slug"] + chr(34) + ">" + _e(x["theme"]) + "</a>" for x in items)}</nav></header>'
            f'<div class="set">{rows}</div>'
            f'<section class="sec" id="weakest"><h2>Where this brief is weakest</h2><div class="plain"><ul>{"".join(f"<li>{x}</li>" for x in lis)}</ul></div></section>'
            '<section class="sec"><h2>How it was made</h2><div class="plain">'
            f'<p>We wrote the ten questions and their rules first, and did not change them after seeing a number. The AI model {_e(_model(items))} {"searched the web and" if web else "runs on a home PC. It"} broke each question into parts, looked at related prices and past cases, and weighed the {"news" if web else "headlines"}'
            + (f' up to {day(news[-1])}' if news else "") + '. Ordinary code picked the starting points and did the sums. Each question was weighed three times, and we show the middle answer.</p>'
            f'<p>The facts on the single pages were checked on {day(d["checked_on"])}. Each has a source and a date.'
            + (f' {_e(_stop(d["reviewer"]))}' if d["reviewer"] else "") + '</p></div></section>'
            f'<footer class="end"><p>{said_first}</p><p>Model: {_e(_model(items))}. {_dates(items)}. No outcome is known.</p></footer>')
    return _doc("The Asia brief: ten questions about China, Australia and their region", body, CSS, "brief-set")


# ------------------------------------------------------------------ one printable page
def _steps(view: dict, most: int = 4) -> str:
    """The way from the start to the number: the start of each part, its strongest steps, the sum."""
    many = len(view["parts"]) > 1
    room = max(1, most // len(view["parts"]))
    out, left = "", 0
    for k, p in enumerate(view["parts"], 1):
        s = p["start"]
        out += f'<li><span class="n">{pct_text(s["p"])}</span><div>{"<span class=part>Part " + str(k) + ". " + _e(_stop(p["name"])) + "</span>" if many else ""}<b>Where we started.</b> {_e(_stop(s["sentence"]))}</div></li>'
        top = sorted(p["steps"], key=lambda x: -abs(x["log_lr"]))[:room]
        left += len(p["steps"]) - len(top)
        for x in (x for x in p["steps"] if x in top):
            a, b = x["link"]
            up = b > a
            word = "hardly moves it" if pct_text(a) == pct_text(b) else "up" if up else "down"
            out += (f'<li><span class="n"><span class="was">{pct_text(a)} →</span> {pct_text(b)}</span><div><b>{_e(_stop(x["name"]))}</b> {_e(_stop(x["learned"]))}'
                    f'<span class="sub">{_cap(word)}. Source: {_link(x["source_url"], x["source_label"])}{", " + day(x["published_at"]) if x.get("published_at") else ""}</span></div></li>')
        if many:
            out += f'<li><span class="n">{pct_text(p["p"])}</span><div><b>Part {k}, our estimate.</b></div></li>'
    how = {"chain": "All parts have to happen, so we multiply them.", "routes": "Any one of these routes is enough, so we add them up."}.get(view["structure"]["kind"], "")
    out += f'<li class="end-row"><span class="n">{pct_text(view["q"])}</span><div><b>Our forecast.</b> {how}</div></li>'
    return f'<ol class="go">{out}</ol>' + (f'<p class="src">{left} smaller step{"s are" if left > 1 else " is"} in the full report, so the numbers above can jump.</p>' if left else "")


def _facts(f: dict) -> str:
    return '<ul class="facts">' + "".join(
        f'<li>{_e(_stop(x["text"]))}<span class="s">{_link(x["url"], x["source"])}, {day(x["date"])}{"" if x["read"] == "page" else " (we read only an excerpt)"}</span></li>' for x in f["facts"]) + "</ul>"


def one_page(it: dict, d: dict) -> str:
    v, sp = it["view"], it["spec"]
    web = _web([it] if it["ok"] else d["items"])
    disclaimer = DISCLAIMER_WEB if web else DISCLAIMER
    if it["ok"]:
        a = v["answer"]
        answer = f'<div class="answer">{_big(it)}<div><p class="words">{_e(a["words"])}: {_e(a["odds"])}.</p>' + (f'<p class="because">{_e(_stop(a["because"]))}</p>' if a["because"] else "") + "</div></div>"
        rng = v["range"]
        steps = _steps(v) + f'<p class="src">{_spread(it)} With other sensible choices of ours: {pct_text(rng["lo"])} to {pct_text(rng["hi"])}.</p>'
        ch = [f'<li><b>{"Up" if w["direction"] == "up" else "Down"}.</b> {_e(_stop(w["event"]))}{" <span class=s>When: " + _e(_stop(w["when"])) + "</span>" if w.get("when") else ""}</li>' for w in v["would_change"][:3]]
        change = f'<ul class="facts">{"".join(ch)}</ul>' if ch else "<p>The model did not say.</p>"
        dont = it["facts"].get("unknown", []) + [(u["title"] + ". " if u.get("title") else "") + u["text"] for u in v["unknowns"] if u["from"] == "model"][:2]
        made = f'Made on {day(v["made_at"])}, with {"news" if web else "headlines"} and prices up to {day(v["as_of"])}'
    else:
        answer = f'<div class="answer">{_big(it)}<div><p class="because">{_e(it["why"])}</p></div></div>'
        steps, change, dont, made = "<p>There is no forecast to explain.</p>", "<p>There is no forecast to change.</p>", it["facts"].get("unknown", []), "No forecast"
    body = (f'<header class="top"><p class="dateline"><span>The Asia brief: {_e(it["theme"])}</span> <span>{made}</span></p><p class="warn">{_e(disclaimer)}</p>'
            f'<h1>{_e(sp["text"])}</h1>{answer}{_check(it)}<p class="rule"><b>What counts as Yes.</b> {_e(re.sub(r"^YES if", "Yes if", sp["resolution_criteria"]).replace(" NO ", " No "))}</p></header>'
            f'<div class="cols"><div><section><h2>How we got here</h2>{steps}</section></div>'
            f'<div><section><h2>What to know first</h2>{_facts(it["facts"])}<p class="src">Found by hand on {day(d["checked_on"])}, for the reader. {"We did not give these facts to the AI model; it did its own search" if web else "The AI model did not see these facts"}.</p></section>'
            f'<section><h2>What would change our mind</h2>{change}</section>'
            f'<section><h2>What we do not know</h2><ul class="dots">{"".join(f"<li>{_e(_stop(x))}</li>" for x in dont)}</ul></section></div></div>'
            f'<p class="more"><a href="../asia_brief.html">All ten questions</a>' + (f' <a href="{it["slug"]}/report.html">Full report, step by step</a>' if it["has_report"] else "") + '</p>'
            f'<footer class="end"><p>{_e(disclaimer)} Model: {_e(_model([it]))}, with ordinary code for the sums. {made}. Last day: {day(sp["deadline"])}. No outcome is known.</p></footer>')
    num = pct_text(it["q"]) if it["ok"] else NONE
    return _doc(f"{num}: {sp['text']}", body, CSS + ONE_CSS, "one")


def build(questions: Path, facts: Path, review: Optional[Path], runs: Path, out: Path) -> dict:
    d = load(Path(questions), Path(facts), Path(review) if review else None, Path(runs))
    out = Path(out)
    (out / "asia_brief").mkdir(parents=True, exist_ok=True)
    (out / "asia_brief.html").write_text(set_page(d), encoding="utf-8")
    for it in d["items"]:
        (out / "asia_brief" / f"{it['slug']}.html").write_text(one_page(it, d), encoding="utf-8")
    return {"pages": 1 + len(d["items"]), "numbers": {x["slug"]: pct_text(x["q"]) if x["ok"] else f"{NONE}: {x['why']}" for x in d["items"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the pages of the Asia brief from whatever results exist")
    for x in ("questions", "facts", "runs", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--review")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.questions, a.facts, a.review, a.runs, a.out), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
