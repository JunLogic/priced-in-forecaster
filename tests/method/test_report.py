"""The explaining report page: page order, no internal codes outside the expert section, live arithmetic, escaping, CLI. Offline."""

import html
import json
import re

import pytest

from implied.method.harness import cli, explain as X, report as R
from browser_helper import drive, needs_browser
from test_explain import OLD, chain, old_record

CODES = re.compile(r"\bq\b|\bp0\b|\b[mnw]\d{1,2}\b|log.?lr|log.?odds|\bL1\b|\bprior\b|\boverride\b|liquidity w|\blogit\b|\bharness\b", re.I)


def views():
    c = chain()
    r = {**c["record"], "decomposition": json.loads(json.dumps(c["record"]["decomposition"]))}
    r["decomposition"]["formula"] = "sum_exclusive"
    for s, p in zip(r["decomposition"]["sub_questions"], (0.1, 0.2, 0.05)):
        s["start"].update(p=p, lo=p / 2, hi=p * 1.5)
    r["q"] = X.build_view(r, judgement=c["judgement"])["q"]
    return {"old": X.build_view(old_record(OLD), {"valid": True, "target": {"ticker": "KXX-1", "price": 0.42}}),
            "chain": X.build_view(c["record"], c["result"], c["pack"], judgement=c["judgement"]),
            "routes": X.build_view(r, c["result"], c["pack"], judgement=c["judgement"])}


def shown(page: str, experts: bool = False) -> str:
    """The text a reader sees or hears (aria labels too), without the expert section."""
    page = re.sub(r"<(script|style)\b.*?</\1>", " ", page, flags=re.S)
    if not experts:
        page, n = re.subn(r'<section class="sec xsec">.*?</section>', " ", page, flags=re.S)
        assert n == 1
    labels = " ".join(re.findall(r'(?:aria-label|title|alt|placeholder)="([^"]*)"', page))
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page) + " " + labels))


@pytest.mark.parametrize("design", R.DESIGNS)
@pytest.mark.parametrize("which", ["old", "chain", "routes"])
def test_the_page_speaks_plainly_and_keeps_its_order(design, which):
    v = views()[which]
    page = R.render_page(v, design)
    assert "<script src" not in page and "<link" not in page and "@import" not in page and "url(" not in page
    t = shown(page)
    assert not CODES.findall(t), CODES.findall(t)
    order = ["How we got here", "Where do you disagree?", "What would change our mind", "What we don’t know", "For experts", "What the market says"]
    at = [page.index(f">{w}") for w in order]
    assert at == sorted(at) and page.index(X.pct_text(v["q"])) < at[0]
    assert R.CHECKED in t and "Record valid" not in page
    assert "inspired by" in t and "prove" not in t.lower()
    before = shown(page.split('<section id="market"')[0], experts=True)
    assert X.pct_text(v["market_says"]["p"]) not in re.split(r"Before any news", before)[0]  # the market's price is not told early
    x = page[page.index('<details id="experts">'):]
    assert "log_lr" in x and v["expert"]["record_id"] in x and "xp0" in x


def test_the_running_totals_on_the_page_are_the_view_numbers():
    v = views()["old"]
    t = shown(R.render_page(v, "brief"))
    for s in v["parts"][0]["steps"]:
        assert f"{X.pct_text(s['whole'][0])} → to {X.pct_text(s['whole'][1])}" in t
        assert f"Without this step: {X.pct_text(s['without'])}" in t
    assert "Weak source: this site repackages" in t


def test_text_from_a_record_is_escaped():
    r = old_record([("w1", "<script>alert(1)</script>", "javascript:alert(1)", "2026-05-01", -0.3, "</script><img src=x>", True)])
    r["question"]["text"] = "Will <b>it</b> </script> happen?"
    for d in R.DESIGNS:
        p = R.render_page(X.build_view(r), d)
        assert "<script>alert" not in p and "<img" not in p and "<b>it</b>" not in p and 'href="javascript' not in p
        assert p.count("</script>") == 2


# ------------------------------------------------------------------ the sum
def _numbers(page: str) -> list:
    """The large numbers of the sum, as a screen reader says them."""
    eq = page[page.index('<div class="eq'):]
    cells = re.findall(r'<li class="term[^"]*"><span class="n">(.*?)</span><svg', eq[:eq.index("</ol>")], re.S)
    return [html.unescape(re.sub(r"<[^>]+>", "", re.sub(r'<span[^>]*aria-hidden="true">.*?</span>', "", c))) for c in cells]


@pytest.mark.parametrize("which", ["chain", "routes"])
def test_the_sum_prints_the_views_own_numbers(which):
    v = views()[which]
    page = R.render_page(v)
    assert _numbers(page) == [X.pct_text(p["p"]) for p in v["parts"]] + [X.pct_text(v["q"])]
    eq = page[page.index('<div class="eq'):page.index("All possible futures")]
    for i, p in enumerate(v["parts"], 1):
        assert f'<a href="#part-{i}">{R._e(p["name"])}</a>' in eq and f'id="part-{i}"' in page
        assert (f'<span class="if">if ' in eq.split(f'#part-{i}"')[1].split("</li>")[0]) == bool(p.get("given"))
    assert page.index('<div class="eq') < page.index("possible futures</") < page.index("The same steps in words")  # sum, river, words
    for n in re.findall(r'<a href="#([\w-]+)"', page):
        assert f'id="{n}"' in page


def test_one_part_is_a_start_its_changes_and_the_end():
    v = views()["old"]
    page, p = R.render_page(v), v["parts"][0]
    d = [round(R._r(b) - R._r(a)) for a, b in (s["link"] for s in p["steps"])]
    said = _numbers(page)
    assert said == [X.pct_text(p["start"]["p"])] + [f"{'plus' if x > 0 else 'minus'} {abs(x)} point{'s' if abs(x) != 1 else ''}" for x in d if x] + [X.pct_text(v["q"])]
    assert R._r(p["start"]["p"]) + sum(d) == R._r(v["q"])  # the printed numbers add up
    assert "They depend on that order" in page


def test_a_product_that_looks_a_point_off_is_explained():
    v = json.loads(json.dumps(views()["chain"]))
    v["parts"], v["structure"]["kind"] = v["parts"][:2], "chain"
    for ps, q, off in (((0.655, 0.655), 0.655 * 0.655, "give 44%; with the exact numbers it is 43%"), ((0.76, 0.51), 0.76 * 0.51, None)):
        for p, x in zip(v["parts"], ps):
            p["p"] = x
        v["q"] = q
        eq = R._equation(v)
        assert (off in eq) if off else ("rounded" not in eq)


# ------------------------------------------------------------------ the reader's own forecast
ANSWER = """(() => { const names = [...new Set([...document.querySelectorAll('#disagree input[type=radio]')].map(e => e.name))].slice(%d, %s);
  names.forEach(n => { const v = {b0: '3', s1: '0.9'}[n] ?? (n[0] === 'b' ? '25' : 'dk'); document.querySelector(`input[name="${n}"][value="${v}"]`).click(); }); return names.length; })()"""
TEXT = "document.getElementById('%s').innerText"


def _ours(v: dict) -> list:
    """Everything of ours that must not be told early: numbers, readings, names of steps, and the words that go with them."""
    out = ["our forecast is", "We said", "We started", "as in this report", v["answer"]["words"]]
    for p in v["parts"]:
        out += [x for s in p["steps"] for x in (s["why"], s["name"]) if x and x not in s["learned"]]
    return [R._e(x).replace("&#x27;", "’") for x in out if x]


def test_the_section_itself_never_holds_our_answers():
    """In the source, outside the script's data: no number, no mark, nothing chosen."""
    for v in views().values():
        page = R.render_page(v)
        sec = page[page.index('<section id="disagree"'):page.index('<section id="change"')]
        assert " checked" not in sec and not re.search(r"\bours\b", re.sub(r"[Cc]ompare (it )?with ours", "", sec))
        t = html.unescape(re.sub(r"<[^>]+>", " ", sec))
        for p in v["parts"]:
            assert not [s["why"] for s in p["steps"] if s["why"] and s["why"] in t] and not re.search(r"\bwe start(ed)?\b", t, re.I)
            if p["start"]["kind"] == "market":
                assert "%" not in R._start_fact(p["start"]) and p["start"]["sentence"] not in t


@needs_browser
@pytest.mark.parametrize("which", ["old", "chain", "routes"])
def test_a_reader_answers_first_and_then_compares(which, tmp_path):
    v = views()[which]
    n = sum(1 + len(p["steps"]) for p in v["parts"])
    ours = X.pct_text(v["q"])
    first, blind, none, some, my, my_seen, both, gap, detail, marks, said, title, again = drive(tmp_path, R.render_page(v), [
        "SEEN", "document.querySelector('[data-own]').click(), document.querySelectorAll('#disagree :checked').length", "SEEN",
        ANSWER % (0, n - 1) + "; " + TEXT % "disagree", ANSWER % (n - 1, n) + "; " + TEXT % "yq", "SEEN",
        "document.getElementById('compare').click(), " + TEXT % "yq" + " + ' ' + " + TEXT % "oq", TEXT % "gap", TEXT % "detail",
        "document.querySelectorAll('.scale .ours').length", "document.querySelector('[data-said=s1]').innerText", "document.title",
        "document.getElementById('again').click(), document.querySelectorAll('.scale .ours, #disagree :checked').length + ' ' + " + TEXT % "yq"])
    assert ours in first.split("\n")[0] and blind == 0  # the page opens with the answer; nothing is chosen for the reader
    for t in (none, my_seen):  # what is seen or heard before the comparison
        assert v["question"]["text"][:30] in t and not [x for x in _ours(v) if x in t], [x for x in _ours(v) if x in t]
        assert not re.search(r"^ours$", t, re.M) and "How we got here" not in t and "What would change our mind" not in t and "What the market says" not in t
    assert ours not in re.sub(r"\(\d+%\)", "", none).replace("50%", "") or ours in " ".join(R._start_fact(p["start"]) + " ".join(s["learned"] for s in p["steps"]) for p in v["parts"])
    assert f"{n - 1} of {n} answered" in some and "Compare with ours" in my_seen
    raw = [(X.logit(p["start"]["p"]), [s["log_lr"] for s in p["steps"]]) for p in v["parts"]]
    # "I don't know" is no effect
    mine = [(X.logit(0.03 if i == 0 else 0.25) if R._r(p["start"]["p"]) != (3 if i == 0 else 25) else raw[i][0], [0.0] * len(raw[i][1])) for i, p in enumerate(v["parts"])]
    mine[0][1][0] = raw[0][1][0] if X.strength_words(raw[0][1][0]) == "strongly Yes" else 0.9
    g = X.gap_shares(v["structure"]["kind"], raw, mine)
    assert my == X.pct_text(g["q1"]) and both == f"{my} {ours}"
    assert marks == n - len(v["parts"]) and f"We said {X.strength_words(raw[0][1][0])}, you say strongly Yes" in said and title.startswith(ours)
    assert "than we are" in gap and "starting point" in detail.lower()
    assert again == "0 ?"


@needs_browser
def test_the_same_answers_give_our_own_number(tmp_path):
    v = views()["old"]
    p = v["parts"][0]
    pick = "".join(f"[...document.querySelectorAll('input[name=s{i}]')].find(e => e.parentNode.innerText.trim() === '{X.strength_words(s['log_lr'])}').click();" for i, s in enumerate(p["steps"], 1))
    out = drive(tmp_path, R.render_page(v), [f"const o = document.querySelector('[data-start=\"0\"]'); o.value = '{R._r(p['start']['p'])}'; o.dispatchEvent(new Event('input')); {pick} " + TEXT % "yq",
                                             "document.getElementById('compare').click(), " + TEXT % "gap"], width=390)
    assert out[0] == X.pct_text(v["q"]) and "same answers" in out[1]


# ------------------------------------------------------------------ the command
def _folder(tmp_path):
    c = chain()
    for k in ("record", "result", "pack", "judgement"):
        (tmp_path / f"{k}.json").write_text(json.dumps(c[k]), encoding="utf-8")
    return tmp_path / "record.json"


def test_demo_page_writes_each_design_and_the_classic_page(tmp_path):
    rec, out = _folder(tmp_path), tmp_path / "p.html"
    for d in R.DESIGNS:
        assert cli.main_page([str(rec), "--out", str(out), "--design", d]) == 0
        assert f'<body class="{d}">' in out.read_text(encoding="utf-8")
    assert cli.main_page([str(rec), "--out", str(out), "--classic"]) == 0
    assert "Forecast q" in out.read_text(encoding="utf-8")
    (tmp_path / "story.json").write_text(json.dumps({"because": "A story line."}), encoding="utf-8")
    cli.main_page([str(rec), "--out", str(out)])
    assert "A story line." in out.read_text(encoding="utf-8")


def test_a_report_that_cannot_be_built_falls_back_to_the_classic_page(monkeypatch, capsys):
    monkeypatch.setattr(R, "build_view", lambda *a, **k: 1 / 0)
    assert "Forecast q" in R.report_html(old_record(OLD), {}, {})
    assert "classic" in capsys.readouterr().err


def test_the_demo_pages_are_written_again_without_changing_a_number(tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("rebuild_reports", Path(__file__).parents[2] / "scripts" / "method" / "rebuild_reports.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    d = tmp_path / "one"
    d.mkdir()
    rec = _folder(d)
    before = rec.read_bytes()
    (d / "report.html").write_text("the old page", encoding="utf-8")
    [(name, q, to)] = m.rebuild(tmp_path)
    r = json.loads(before)
    assert (name, q) == ("one", X.pct_text(r["q"])) and rec.read_bytes() == before and "How we got here" in to.read_text(encoding="utf-8")
    assert next((tmp_path / "_earlier_runs").rglob("one.html")).read_text(encoding="utf-8") == "the old page"
    r["q"] = 0.5  # a record whose steps do not give its number
    rec.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(SystemExit):
        m.rebuild(tmp_path)


def _start(kind, sentence, p, **k):
    return {"kind": kind, "sentence": sentence, "p": p, "k": None, "n": None, "source_label": None, "counts": [], **k}


STARTS = [
    (_start("category", "Of 103 past questions about geopolitics, 14% ended in Yes. That is for whole questions; shared equally over our 2 steps, each starts at 38%.", 0.384, k=63, n=444),
     "Of 103 past questions about geopolitics, 14% ended in Yes. Shared over all our steps, that gives 38% for this one."),
    (_start("same_kind", "Among 7 past questions of the same kind, 57% ended this way. With so few cases we start a little closer to the middle, at 56%.", 0.556, k=4, n=8),
     "Among 7 past questions of the same kind, 57% ended in Yes. We start at 56%."),
    (_start("history", "Of the 32 times, 5 ended with that person staying on. With only 32 cases we start a little closer to the middle, at 18%.", 0.176, k=5, n=32),
     "5 of 32 similar past cases ended in Yes. We start at 18%, a little closer to 50%, because there are only a few."),
]


@pytest.mark.parametrize("start, said", STARTS)
def test_the_reason_for_a_start_is_the_one_in_the_record_and_the_blind_text_does_not_tell_the_start(start, said):
    assert R._start_short(start) == said
    assert X.pct_text(start["p"]) in said and X.pct_text(start["p"]) not in R._start_fact(start) and R._start_fact(start)[:2] in ("Of", "Am")


def test_a_page_with_one_question_does_not_say_all():
    assert "Answer all 1" not in R.render_page(views()["old"]) and "total === 1 ? 'Answer the question'" in R.render_page(views()["old"])


def test_a_bare_fact_stays_visible_when_our_number_is_hidden_and_the_notice_does_not():
    """A reader who made a forecast first never saw a key fact, because it stood only in the notice that says which way it points."""
    v = {**views()["chain"], "fact": "He said <so> in May.", "notice": "That points to No."}
    top = R._notices(v)
    assert '<p class="notice"><strong>Also good to know.</strong> He said &lt;so&gt; in May.</p>' in top
    assert '<p class="notice seen"><strong>Please note.</strong> That points to No.</p>' in top
    assert "Also good to know" not in R._notices(views()["chain"])
    assert 'class="notice seen"><strong>Also good' in R._notices({**v, "fact": "We say 10%."})  # a number is hidden with the rest


def test_state_media_are_named_as_such():
    for url, name in (("https://peoplesdaily.pdnews.cn/china/x", "People’s Daily"), ("https://www.globaltimes.cn/x", "Global Times"), ("http://en.people.cn/n3/x", "People’s Daily")):
        assert X._source({"source_url": url}, None, "2026-12-24")[0] == f"{name} (Chinese state media)"
