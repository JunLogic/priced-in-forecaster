r"""The track record as a page that anybody can read: track_record.html, written by build.py.

It reads the forecast log, the stored answers and the frozen questions, asks nothing on the internet and writes nothing in skill_data.
Which forecast counts is decided by the scoreboard's own rules (implied.method.harness.scoreboard), not here."""
from __future__ import annotations

import datetime
import html
import math
import re
import statistics
from pathlib import Path

MIN_SETTLED = 10  # below this no average is shown at all
WHO = [("sonnet", "Sonnet, a large AI", "s"), ("qwen", "Qwen, a small AI on our own PC", "l")]


# Written by hand after a question was settled, from the stored forecast. Shown only once the answer is in.
WHY = {"KXAIMILLENNIUM-29-27JAN01": "Sonnet had read that OpenAI posted a proof around 19 December. The rules ask for more than a posted proof: a journal, a recognised body or two named news agencies must "
                                    "treat the problem as solved. Sonnet judged that this would not happen in the ten days left, and that was wrong. It also leaned on the low prices of two other questions: that a prize "
                                    "would be awarded (1%), and that one other company, Anthropic, would announce a solution (7.5%). Neither rules out a Yes here."}


# A fact about how a forecast was made that the reader has to know. Shown from the start, on the question itself.
NOTE = {"KXHOUSECONTEMPTANY-26NOV-27JAN01": "While it searched the web, Sonnet was shown a price for this very question: about 47%, when the price we had stored was 10%. It does not mention it, and nobody can check "
                                            "whether it played a part. We found this on 25 December, after the forecast. It stays in the count, because the rule of 21 December did not cover this. Our newer rule would leave it out."}


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def day(s: str) -> str:
    d = datetime.date.fromisoformat(s[:10])
    return f"{d.day} {d:%B}"


def load(data: Path, batch: str) -> list:
    """One entry a question: its text, the day it ends, the valid forecasts, the hidden price and the answer."""
    from implied.method.harness import scoreboard as S
    bank = S.batch_meta(data)[batch]
    if not bank["sha_ok"]:
        raise SystemExit("the frozen questions have changed: no page")
    rows = [r for r in S.build(data / "forecast_log.jsonl", data / "outcomes.json")["rows"] if r.get("batch") == batch]
    out = []
    for q in bank["questions"]:
        mine = [r for r in rows if r["ticker"] == q["ticker"]]
        e = {"why": WHY.get(q["ticker"]), "note": NOTE.get(q["ticker"]), "text": mine[0]["question"] if mine else q["title"], "ends": q["resolves_by"] or "9999-12-31", "p": {}, "bad": {}, "answer": None, "void": False,
             "market": next((r["market_price"] for r in mine if r.get("market_price") is not None and not r.get("market_price_seen")), None)}
        for key, _, _ in WHO:
            for r in mine:
                if key in r["model"]:
                    why = "came too late" if r["status"] == "made after the answer" else "failed our checks" if not r["valid"] else "had seen the price" if r.get("market_price_seen") else ""
                    if why:
                        e["bad"][key] = why
                    else:
                        e["p"][key] = r["q"]
        for r in mine:
            if r["status"] == "resolved":
                e["answer"] = r["outcome"]
            e["void"] |= r["status"] == "void"
        out.append(e)
    return sorted(out, key=lambda e: (e["answer"] is None, e["ends"], e["text"]))


def whole(p: float) -> int:
    """Per cent, halves up, as the reports do it."""
    return math.floor(100 * p + .5)


def pct(p: float) -> str:
    n = whole(p)
    return "under 1%" if n < 1 else "over 99%" if n > 99 else f"{n}%"


def text(q: str) -> str:
    """The question; the note that names a market's own Yes is put in plain words."""
    m = re.fullmatch(r"""(.*?)\s*\(this market's YES outcome: "(.*)"\)""", q)
    return f'{esc(m[1])} <span class="yesis">Yes means: {esc(m[2])}</span>' if m else esc(q)


def closest(e: dict) -> str:
    """Who was nearest to the answer, by the numbers shown on the page; a tie names both."""
    far = {name.split(",")[0]: abs(whole(e["p"][k]) - 100 * e["answer"]) for k, name, _ in WHO if k in e["p"]}
    if e["market"] is not None:
        far["the market"] = abs(whole(e["market"]) - 100 * e["answer"])
    if len(far) < 2:
        return ""
    best = [n for n, v in far.items() if v == min(far.values())]
    return f' <span class="dim">Closest: {" and ".join(best)}, {min(far.values())} point{"" if min(far.values()) == 1 else "s"} away.</span>'


def strip(e: dict) -> str:
    """The line from 0 to 100 with a mark for each forecaster. Shapes differ, so that colour is not the only sign."""
    marks = []
    if e["market"] is not None:
        x = 10 + 3 * 100 * e["market"]
        marks.append(f'<path class="m" d="M{x:.1f} 9l8 11-8 11-8-11z"/>')
    if "qwen" in e["p"]:
        marks.append(f'<rect class="l" x="{10 + 300 * e["p"]["qwen"] - 6:.1f}" y="14" width="12" height="12"/>')
    if "sonnet" in e["p"]:
        marks.append(f'<circle class="s" cx="{10 + 300 * e["p"]["sonnet"]:.1f}" cy="20" r="7"/>')
    end = "" if e["answer"] is None else f'<path class="hit" d="M{10 + 300 * e["answer"]} 2v36"/>'
    return f'<svg viewBox="0 0 320 40" aria-hidden="true"><path class="ax" d="M10 20H310M10 14v12M160 16v8M310 14v12"/>{end}{"".join(marks)}</svg>'


def item(e: dict) -> str:
    said = [f'<span><i class="k {c}"></i>{name.split(",")[0]} <b>{pct(e["p"][k])}</b></span>' if k in e["p"] else
            f'<span class="dim">{name.split(",")[0]}: {e["bad"].get(k, "no forecast")}</span>' for k, name, c in WHO]
    said.append(f'<span><i class="k m"></i>Market <b>{pct(e["market"])}</b></span>' if e["market"] is not None else '<span class="dim">Market: no price</span>')
    state = ('<b class="ans">Cancelled, not counted</b>' if e["void"] else f'<b class="ans">{"It happened" if e["answer"] else "It did not happen"}</b>{closest(e)}' if e["answer"] is not None
             else f'<span class="dim">Ends by {day(e["ends"])}</span>' if e["ends"][:4] != "9999" else '<span class="dim">Open</span>')
    why = f'<p class="why"><b>Why we missed it.</b> {esc(e["why"])}</p>' if e["why"] and e["answer"] is not None else ""
    why += f'<p class="why"><b>Good to know.</b> {esc(e["note"])}</p>' if e.get("note") else ""
    return f'<li><div><h3>{text(e["text"])}</h3>{state}{why}</div><div>{strip(e)}<p class="said">{"".join(said)}</p></div></li>'


def verdict(es: list) -> str:
    done = [e for e in es if e["answer"] is not None]
    if len(done) < MIN_SETTLED:
        few = "None has" if not done else "One has" if len(done) == 1 else f"{len(done)} have"
        return (f"<p class=lead>{few} been settled so far, out of {len(es)}. That says nothing yet about who is good at this. "
                f"We show averages once {MIN_SETTLED} are settled.</p>")
    rows = []
    for k, name, _ in WHO:
        both = [e for e in done if k in e["p"] and e["market"] is not None]
        if both:
            miss = lambda f: statistics.fmean((f(e) - e["answer"]) ** 2 for e in both)  # noqa: E731
            rows.append(f'<tr><td>{esc(name)}</td><td class="n">{len(both)}</td><td class="n">{miss(lambda e: e["p"][k]):.3f}</td><td class="n">{miss(lambda e: e["market"]):.3f}</td></tr>')
    return (f'<p class=lead>{len(done)} of {len(es)} have been settled. Each row compares a model with the market on the same questions. Lower is better.</p>'
            f'<table><tr><th>Who</th><th>Questions</th><th>Its error</th><th>The market’s error</th></tr>{"".join(rows)}</table>'
            '<p class=dim>Error: 0 is perfect, and always saying 50% gives 0.25. With this few questions a difference can be luck.</p>')


CSS = """.why{font-size:16px;line-height:1.45;margin:.4em 0 .2em}.yesis{display:block;font-weight:400}ul.q{list-style:none;margin:1.4em 0 0;padding:0;max-width:none}ul.q li{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:4px 32px;border-top:1px solid var(--rule);padding:14px 0;margin:0;break-inside:avoid}
ul.q h3{font:600 18px/1.35 Sitka Text,Charter,Georgia,serif;margin:0 0 .2em;text-wrap:pretty}ul.q svg{width:100%;display:block}.ax{stroke:var(--dim);stroke-width:1;fill:none}.s{fill:var(--accent);background:var(--accent)}.l{fill:var(--us);background:var(--us)}
.m{fill:var(--bg);stroke:var(--ink);stroke-width:2}.hit{stroke:var(--ink);stroke-width:5}.said{display:flex;flex-wrap:wrap;gap:2px 18px;margin:0;max-width:none;font:15px/1.5 Segoe UI,system-ui,sans-serif}.dim{font:15px/1.5 Segoe UI,system-ui,sans-serif}
.k{display:inline-block;width:11px;height:11px;margin-right:.4em}.k.s{border-radius:50%}.k.m{border:2px solid var(--ink);transform:rotate(45deg) scale(.85)}.ans{font:600 15px/1.5 Segoe UI,system-ui,sans-serif}
@media(max-width:760px){ul.q li{grid-template-columns:1fr}}"""


def page(data: Path, today: datetime.date, css: str, batch: str = "tr-20261221") -> str:
    es = load(data, batch)
    log = data / "track_record" / "check.log"  # the daily check writes one line a day, also when it failed
    good = re.findall(r"^(\S+)Z exit=0\b", log.read_text(encoding="utf-8-sig", errors="replace"), re.M) if log.is_file() else []
    looked = datetime.datetime.fromisoformat(good[-1] + "+00:00").astimezone() if good else None
    seen = f"{looked.day} {looked:%B}" if looked else "no day yet"
    bad = sum(len(e["bad"]) for e in es)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>The track record</title><style>{css}{CSS}</style><main>
<div class="top"><span>Priced In: the track record</span><span>{today.day} {today:%B %Y}</span></div>
<h1>Written down before the answer was known</h1>
{verdict(es)}
<p>On 21 December we locked {len(es)} open questions from the prediction market Kalshi. Then two AI models forecast each of them once. We did not show them the market’s price. But a web search showed Sonnet a price for one of these questions, on contempt of Congress; there is a note at that question. When a question is settled, its answer appears here, whether we were right or wrong. We last looked on {seen}.</p>
<p>The closer a mark is to the right answer, the better: the left end of the line means “certainly not”, the right end “certainly”. When the answer is known, a thick bar stands at that end.</p>
<p class="said"><span><i class="k s"></i>Sonnet, a large AI</span><span><i class="k l"></i>Qwen, a small AI on our own PC</span><span><i class="k m"></i>The market’s price at that moment</span></p>
<ul class="q">{"".join(item(e) for e in es)}</ul>
<p class="dim">{bad} forecasts do not count, because they failed our own checks, for example because a source was too new, or because the hidden market was named in what the model read. They stay on the technical list. The rules were fixed before any answer was known. These questions are mostly about the United States, so this will not show how good the tool is on Asia.</p>
<p><a class="go" href="technical_list.html">The technical list of every forecast</a></p></main></html>"""
