r"""Builds the front door of the demo: START.html, track_record.html, and PHONE.html (everything in one file, for a phone).
Also technical_list.html: the scoreboard with a way back to the track record. The daily job writes scoreboard.html itself, from an older copy of the code.

    python scripts/start_page/build.py --demo E:\priced-in-pc\DEMO

The forecasts on the page are read from the records next to the reports, never typed. The other numbers
(the training table, the Aumann Room, the time machine) are typed in from the pages they link to: check them
when such a page changes. tests/test_start_page.py checks the sums, the links and the phone file."""
from __future__ import annotations

import argparse
import base64
import datetime
import gzip
import html
import importlib.util
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAR = "darwin-port"
WORDS = [("strongly No", -.9), ("somewhat No", -.4), ("slightly No", -.15), ("no effect", 0.0), ("slightly Yes", .15), ("somewhat Yes", .4), ("strongly Yes", .9)]
STARTS = [("almost never, 3%", 3), ("rarely, 10%", 10), ("sometimes, 25%", 25), ("half of the time, 50%", 50), ("often, 75%", 75), ("usually, 90%", 90), ("almost always, 97%", 97)]
# A weak spot that the report itself names (story.json next to its record).
FACT = "In November the prime minister was also reported as saying that the government would let the company’s legal case finish before acting. No step in the river holds this."
FAULT = "The AI model came across that report, but did not make it a step of its own. It is a reason for No, so our number may be too high."
OTHERS = [("aukus-first-submarine-rotation", "The first American submarine starts its AUKUS rotation in Western Australia by the end of 2027"),
          ("li-qiang-standing-committee", "Li Qiang keeps a seat on China’s Politburo Standing Committee after the 2027 Party Congress. Not stable: our three answers were 30%, 39% and 46%, and a web search had shown the AI betting odds"),
          ("albanese-next-pm", "Anthony Albanese is still Prime Minister after the next election"),
          ("china-trade-measure-australia", "China announces a new trade measure against Australian goods by the end of 2027")]
# Brier scores on the 460 questions of the final test: docs/model/RUNG_RESULTS.md on branch outcome-night
# the one look at the locked test, 24 December 2026: docs/model/TEST_RESULT.json (tests/test_start_page.py compares them)
BARS = [("The market’s own price (on the 274 questions that have one)", .109, "ref"), ("A small formula, no AI", .195, ""), ("Always saying 28%", .218, ""), ("The same model untrained, with a simple correction (the opponent we had fixed)", .219, "us"),
        ("Our model after practising for a reward (average of three runs)", .229, "us"), ("The same model before any training", .231, "us"), ("Our counting rule, no AI", .236, "")]


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def whole(p: float) -> int:
    """Per cent, halves up, as the reports and start.js do it."""
    return math.floor(100 * p + .5)


def pct(p: float) -> str:
    n = whole(p)
    return "less than 1%" if n < 1 else "more than 99%" if n > 99 else f"{n}%"


def word(x: float) -> str:
    """The words of the report itself (harness/explain.py)."""
    a = abs(x)
    if a < .05:
        return "no effect"
    return ("slightly " if a < .25 else "somewhat " if a < .6 else "strongly ") + ("Yes" if x > 0 else "No")


def record(demo: Path, name: str) -> dict:
    return json.loads((demo / "forecasts_v04" / name / "record.json").read_text(encoding="utf-8"))


def steps(rec: dict) -> dict:
    """Start and steps of a forecast with one part, in log-odds. Refuses when they do not add up to its number."""
    if len(rec["decomposition"]["sub_questions"]) != 1:
        raise SystemExit("the live river needs a forecast with one part")
    start = rec["updates"]["logit_prior"]
    ev = [e for e in rec["evidence"] if e["enabled"] and abs(float(e["log_lr"])) > 0]
    tidy = lambda t: re.sub(r"(?<=\w)'(?=\w)", "’", t)  # noqa: E731
    s = [{"name": tidy(e["name"]), "learned": tidy(e["learned"]), "x": float(e["log_lr"])} for e in ev]
    if abs(sig(start + sum(i["x"] for i in s)) - rec["q"]) > 1e-6:
        raise SystemExit("the steps do not add up to the forecast")
    return {"start": start, "steps": s, "q": rec["q"]}


def change(a: float, b: float) -> str:
    """The move of a step in words, from the rounded numbers that the page shows."""
    d = whole(b) - whole(a)
    if d == 0:
        return "hardly any change"
    return f'{"▲ up" if d > 0 else "▼ down"} {abs(d)} point{"" if abs(d) == 1 else "s"}'


def seg(a: float, b: float, last: bool = False) -> str:
    """One stretch of the river, from a to b (0 to 100 futures), as SVG paths."""
    if last:
        return (f'<path class="no" d="M{a:.2f} 0C{a:.2f} 35 {a + 7:.2f} 30 {a + 7:.2f} 74L107 74C107 30 100 35 100 0Z"/>'
                f'<path class="yes" d="M0 0L{a:.2f} 0L{a:.2f} 74L{a / 2:.2f} 100L0 74Z"/>')
    return (f'<path class="no" d="M100 0L{a:.2f} 0C{a:.2f} 50 {b:.2f} 50 {b:.2f} 100L100 100Z"/>'
            f'<path class="yes" d="M0 0L{a:.2f} 0C{a:.2f} 50 {b:.2f} 50 {b:.2f} 100L0 100Z"/>')


def river(d: dict) -> str:
    """The river as we see it. That is what a browser without JavaScript shows. With JavaScript, start.js hides everything of ours at once and lets
    the reader go first, so nothing here may tell our answer in an option, a label or an order: only in text that start.js replaces."""
    at = [d["start"]]
    for s in d["steps"]:
        at.append(at[-1] + s["x"])
    k = [100 * sig(x) for x in at]
    none = '<option value="" selected>choose an answer</option>'
    opts = none + "".join(f'<option value="{v}">{w}</option>' for w, v in STARTS)
    svg = '<svg viewBox="0 0 108 100" preserveAspectRatio="none" aria-hidden="true" data-seg="{}">{}</svg>'
    rows = [f'<div class="row">{svg.format(0, seg(k[0], k[0]))}<div class="say"><b class="mid" data-at="0">{pct(k[0] / 100)}</b>'
            f'<h3>Where we start</h3><p>{esc(d["because"])}</p>'
            f'<label class="pick">How often do things like this happen? <select data-start autocomplete="off">{opts}</select></label><p class="said" data-said="0" hidden></p></div></div>']
    for i, s in enumerate(d["steps"], 1):
        opts = none + "".join(f'<option value="{v}">{w}</option>' for w, v in WORDS) + '<option value="dk">I don’t know (no effect)</option>'
        rows.append(f'<div class="row">{svg.format(i, seg(k[i - 1], k[i]))}<div class="say"><b class="mid" data-at="{i}">{pct(k[i] / 100)}</b> <span class="move" data-move="{i}">{change(k[i - 1] / 100, k[i] / 100)}</span>'
                    f'<h3>{esc(s["name"])}</h3><p>{esc(s["learned"])}</p>'
                    f'<label class="pick">You think this points to: <select data-step="{i}" autocomplete="off">{opts}</select></label><p class="said" data-said="{i}" hidden></p></div></div>')
    rows.append(f'<div class="row end">{svg.format(len(k), seg(k[-1], k[-1], True))}<div class="say"><div class="two"><div class="js"><b class="big you" data-you>?</b>your forecast</div>'
                f'<div data-ours><b class="big">{pct(d["q"])}</b>our forecast</div></div>'
                f'<p class="gap" data-gap aria-live="polite">{esc(d["sum"])}</p>'
                f'<p class="js go2"><button type="button" class="main" data-compare hidden>Compare with ours</button> <button type="button" data-again hidden>Start again</button> '
                f'<button type="button" class="quiet" data-show>Just show your forecast</button></p></div></div>')
    return '<div class="river">' + "".join(rows) + "</div>"


def part(n: int, title: str, words: str, link: str = "", label: str = "", img: str = "", alt: str = "") -> str:
    go = f'<a class="go" href="{link}">{label}</a>' if link else ""
    pic = f'<img src="start_img/{img}" alt="{esc(alt)}" loading="lazy">' if img else ""
    pic = f'<figure>{f"<a href={chr(34)}{link}{chr(34)}>{pic}</a>" if link else pic}</figure>' if img else ""
    return f'<section><div class="num" aria-hidden="true">{n}</div><div{"" if img else " class=wide"}><h2>{title}</h2>{words}{go}</div>{pic}</section>'


def page(demo: Path, today: datetime.date, phone: bool = False) -> str:
    rec = record(demo, STAR)
    star = steps(rec)
    start = (rec["decomposition"]["sub_questions"][0].get("start") or {})
    seen = re.search(r"Of (\d+) past questions about \w+, (\d+)% ended in Yes", start.get("sentence", ""))
    star["because"] = (f"Of {seen[1]} past events in world politics on prediction markets, {seen[2]}% ended in Yes. It is a rough comparison: they share the topic, not the situation."
                       if seen else "How often such questions ended in Yes before.")
    a, z = whole(sig(star["start"])), whole(star["q"])
    star["sum"] = f"We say {z}%. Most of that is the starting point: few past questions on world politics ended in Yes, and that alone gives {a}%. The news took it to {z}%."
    others = "".join(f'<li><a href="forecasts_v04/{n}/report.html"><b>{pct(record(demo, n)["q"])}</b><span>{esc(t)}</span></a></li>' for n, t in OTHERS)
    rows = "".join(f'<tr><td>{a}</td><td class="n">{v:.3f}</td><td class="b"><span class="bar {c}" style="width:{v / .25 * 100:.0f}%"></span></td></tr>' for a, v, c in BARS)
    argue = ("<p>Type “I think the company will agree to sell”. A small AI on the PC suggests which step that changes. You accept it or not, and your number appears beside ours.</p>"
             "<p class=dim>The small AI misreads about one sentence in three, so you always have the last word.</p>")
    argue += ("<p class=dim>This part is an app and runs only on the PC.</p>" if phone else
              "<details><summary>How to start it on this PC</summary><p class=dim>Paste this line into PowerShell:</p><pre>$env:PYTHONPATH=\"E:\\priced-in-pc\\priced-in-all\\src\"; &amp; "
              "E:\\priced-in-pc\\priced-in\\.venv\\Scripts\\python.exe -m implied.method serve</pre></details>")
    data = json.dumps({"start": star["start"], "sum": star["sum"], "steps": [s["x"] for s in star["steps"]], "names": [s["name"] for s in star["steps"]], "words": [word(s["x"]) for s in star["steps"]]}, ensure_ascii=False).replace("<", "\\u003c")
    css, js = (HERE / "start.css").read_text(encoding="utf-8"), (HERE / "start.js").read_text(encoding="utf-8")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Priced In: start here</title><style>{css}</style><main>
<div class="top"><span>Priced In</span><span>{today.day} {today:%B %Y}</span></div>
<h1>A forecast you can argue with</h1>
<p class="lead">Most forecasts give you a number. This one shows every step behind it, so you can find the step you disagree with, change it, and see your own number.</p>
<div class="try"><div class="ask"><p class="kick">Try it: 30 seconds</p><h2>Will Australia formally move to end Landbridge’s lease of Darwin Port by the end of 2027?</h2>
<p>Landbridge is a Chinese company with a 99-year lease. Yes means a bill in parliament, a formal notice, or a signed deal that puts the port in Australian hands.</p>
<p>Think of 100 possible futures as a river. The <span class="blue">blue water</span> is Yes, the pale water is No. Each piece of news moves the line between them.</p>
<p class="js"><b>You go first.</b> Pick an answer at each step and watch the water move. Our own answers stay hidden until you compare, because seeing them first can pull yours towards them.</p></div>{river(star)}</div>
<p class="note"><b>Also good to know.</b> {FACT}</p>
<p class="note" data-fault><b>A weak spot in our answer.</b> {FAULT}</p>
<p class="note">An experimental student project. It does not beat the prediction markets, and this page shows where it fails.</p>
{part(1, "Read a whole forecast", f"<p>Behind the river is a full report: sources, what we don’t know, what would change our mind, and how much the number depends on our own choices.</p><a class=go href='forecasts_v04/{STAR}/report.html'>Open the Darwin Port report</a><p class=dim>Four more. Nobody knows yet how any of them will end.</p><ul class=five>{others}</ul><p>And ten more, about China, Australia and their region, made in one go. A second AI, which had not seen the project, read them critically: it found that seven hold together and three have a fault. The page says which. No specialist has checked them.</p><a class=go href='asia_brief.html'>Open the Asia brief</a>")}
<section class="how"><div class="num" aria-hidden="true"></div><div class="wide"><h2>How it works</h2><ol><li><b>Count.</b> How often did similar things happen before?</li><li><b>Look at the markets.</b> What do prices of related questions say? If a market asks the very same question, we hide its price from the AI. A web search can still bring one up. That happened with Li Qiang, and his page says so. For Darwin Port we found no useful related price.</li><li><b>Read the news.</b> An AI model judges which way each dated report points, and how strongly.</li><li><b>Do the sums.</b> Ordinary code does the arithmetic, so you can check every step.</li></ol></div></section>
{part(2, "Change the world, watch the number", "<p>What if the tribunal rules against Landbridge? What if Labor loses? Switch it on and the sum runs again. A small map shows how one question pulls on another.</p><p class=dim>How strongly each event counts is an assumption, written by an AI. You can change it.</p>", "what_if.html", "Open What if?", "whatif3.png", "The Albanese question: a switch for an event that might happen, and the forecast before and after")}
{part(3, "Argue with it in your own words", argue, "", "", "argue3.png", "Your number beside our number, for the Albanese question")}
{part(4, "Put two AIs in a room", "<p>In 1976 Robert Aumann proved that two ideal people with the same starting beliefs cannot agree to disagree, once each knows the other’s number and knows that it is known. Do two AI models behave like that?</p><p>Ours did not. Each read half the evidence, and then, on average, they hardly moved towards each other. (The first conversation you will see there is one where Sonnet did move.) Talking was not clearly better than simply averaging their answers. That was a small test, on 15 questions.</p>", "aumann_room.html", "Enter the Aumann Room", "room2.png", "Two AIs start at 15 percent and end apart, at 11 and 6.5 percent")}
{part(5, "Travel back through 2026", "<p>A small AI model that was made in 2025, and so cannot remember 2026, forecasts it again, week by week, with only the headlines and the prices of other questions that were known on each date. It is a replay, not a track record.</p><p>The market was closer on all seven questions. On average it was 32 points away from how things ended, and we were 64. (0 is perfect, 100 is as wrong as possible.) In the picture, black is the market and blue is us.</p>", "time_machine.html", "Start the time machine", "time2.png", "Will Californians get to vote on a tax on billionaires? The market ends at 96 percent and we end at 25")}
<section><div class="num" aria-hidden="true">6</div><div class="wide"><h2>We trained our own model. It did not help.</h2>
<p>We gave small open models 875 events from the past year that had already been settled, and let them learn from the outcomes on a home graphics card. The final test was 460 later questions that stayed locked. We fixed the rules first and looked once, on 24 December. Shorter bars are better.</p>
<table><tr><th>Forecaster</th><th>Error</th><th></th></tr>{rows}</table>
<p class="dim">Error: 0 is perfect, and always saying 50% gives 0.25. (Experts call it the Brier score.) Even with 460 questions, gaps smaller than about 0.02 can be luck.</p>
<p>Our trained model did not beat the opponent we had fixed: in all three runs it was a little worse. This test could have missed a small gain. Even saying 28% to every question scored a little better. Our counting rule had led on earlier questions, but fell behind here. The formula did best, but we had not picked it before the test, so it has to prove itself on new questions.</p>
<a class="go" href="how_a_model_learns.html">See how a model learns, from nothing</a></div></section>
{part(7, "Keep score, before the answers are known", "<p>The only fair test is a forecast written down before the answer is known. We froze 30 questions on 21 December that end by 13 January, and two models answered them. We add the answers as they come in.</p>", "track_record.html", "Open the track record")}
{part(8, "Read the whole story, failures included", "<p>What we tried, what failed, and what is left standing, with the main numbers and their margins of error. It is a draft: the track record has only just begun. There is a <a href='writeup_one_page.html'>one-page version</a> too.</p>", "writeup.html", "Open the write-up")}
<footer><p>Made by a student with a lot of help from AI: Claude wrote the code and most of the words. The forecasts are experimental, and nobody named on these pages has endorsed them. Do not use them for financial or policy decisions.</p>
<p>Aumann’s theorem inspired the design. It is about ideal people, and it does not prove that any of these forecasts is right.</p></footer></main><script>const F={data};{js}</script></html>"""


OWN_PATH = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)priced-in-pc(?:\\\\|\\|/)")  # a folder of the author's PC means nothing on a phone
LINK = re.compile(r"""href=(["'])([^"'#]+?\.html)(#[^"']*)?\1""")


def pack(demo: Path, today: datetime.date) -> str:
    """Everything START.html leads to, in one file. A link inside the pack opens over the page; any other local link becomes plain text."""
    pages, todo = {}, ["START.html"]
    while todo:
        name = todo.pop(0)
        if name in pages:
            continue
        text = page(demo, today, phone=True) if name == "START.html" else (demo / name).read_text(encoding="utf-8")
        base = Path(name).parent

        def one(m):
            href = m.group(2)
            if re.match(r"https?:", href):
                return m.group(0)
            to = (base / href).as_posix()
            if ":" in href or ".." in href or not (demo / to).is_file():
                return 'class="gone"'
            todo.append(to)
            return f'href="#{to}" data-page="{to}"'

        text = LINK.sub(one, text)
        text = re.sub(r'src="(start_img/[^"]+)"', lambda m: f'src="data:image/{"webp" if m.group(1).endswith("webp") else "png"};base64,{base64.b64encode((demo / m.group(1)).read_bytes()).decode()}"', text)
        pages[name] = OWN_PATH.sub("", text)
    front = pages.pop("START.html")
    hook = "<style>.gone{text-decoration:none!important}</style><script>addEventListener('click',e=>{const a=e.target.closest&&e.target.closest('a[data-page]');if(a){e.preventDefault();parent.postMessage({open:a.dataset.page},'*')}})</script>"
    store = "".join(f'<script type="text/plain" data-name="{esc(n)}">{base64.b64encode(gzip.compress((t + hook).encode(), mtime=0)).decode()}</script>' for n, t in sorted(pages.items()))
    return front.replace("</html>", (HERE / "phone.html").read_text(encoding="utf-8").replace("<!--PAGES-->", store) + "</html>")


def track(data: Path, today: datetime.date) -> str:
    spec = importlib.util.spec_from_file_location("start_page_track", HERE / "track.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.page(data, today, (HERE / "start.css").read_text(encoding="utf-8"))


def technical(data: Path, out: Path) -> str:
    """The scoreboard's own page, asked offline."""
    from implied.method.harness import scoreboard as S
    return S.render(S.build(data / "forecast_log.jsonl", data / "outcomes.json"), out, S.batch_meta(data))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--demo", type=Path, required=True)
    a.add_argument("--skill-data", type=Path, help="the folder with forecast_log.jsonl (read only); default: skill_data beside the demo")
    a.add_argument("--out", type=Path, help="write here instead of into the demo folder (for a trial)")
    o = a.parse_args()
    out, today = o.out or o.demo, datetime.date.today()
    data = o.skill_data or o.demo.parent / "skill_data"
    for name, make in (("technical_list.html", lambda: technical(data, out)), ("track_record.html", lambda: track(data, today)), ("START.html", lambda: page(o.demo, today)),
                       ("PHONE.html", lambda: pack(o.demo, today))):
        text = make()
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        print("written", out / name, len(text.encode()))


if __name__ == "__main__":
    main()
