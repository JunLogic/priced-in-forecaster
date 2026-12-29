"""The front door: its numbers come from the records, its links exist, and the phone file needs nothing outside itself."""
import base64
import datetime
import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "scripts" / "start_page" / "build.py"
spec = importlib.util.spec_from_file_location("start_page_build", SRC)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
sys.path.insert(0, str(SRC.parents[2] / "tests" / "method"))
from browser_helper import drive, needs_browser  # noqa: E402

DAY = datetime.date(2026, 12, 24)
PAGES = ["what_if.html", "aumann_room.html", "time_machine.html", "asia_brief.html", "how_a_model_learns.html", "writeup_one_page.html"]


def rec(start, xs, name="Step"):
    x = start + sum(xs)
    return {"q": b.sig(x), "updates": {"logit_prior": start}, "decomposition": {"sub_questions": [{}]},
            "evidence": [{"enabled": True, "log_lr": v, "name": f"{name} {i} <b>", "learned": "A & B."} for i, v in enumerate(xs)]
            + [{"enabled": False, "log_lr": 2.0, "name": "not used", "learned": ""}]}


@pytest.fixture
def demo(tmp_path):
    for i, n in enumerate([b.STAR] + [n for n, _ in b.OTHERS]):
        d = tmp_path / "forecasts_v04" / n
        d.mkdir(parents=True)
        (d / "record.json").write_text(json.dumps(rec(-1.75 + i, [.0375, -.3, -.15])), encoding="utf-8")
        (d / "report.html").write_text(f"<html><title>{n}</title></html>", encoding="utf-8")
    for p in PAGES:
        (tmp_path / p).write_text(f"<html>{p}<a href='forecasts_v04/{b.STAR}/report.html'>r</a></html>", encoding="utf-8")
    (tmp_path / "technical_list.html").write_text('<a href="file:///E:/private/report.html">x</a><a href="https://example.org/a.html">y</a><a href="missing.html">z</a>', encoding="utf-8")
    (tmp_path / "track_record.html").write_text('<a href="technical_list.html">list</a>', encoding="utf-8")
    (tmp_path / "writeup.html").write_text('<a href="writeup_one_page.html">one</a> E:\\priced-in-pc\\DEMO\\x.html {"p": "E:\\\\priced-in-pc\\\\DEMO"}', encoding="utf-8")
    (tmp_path / "start_img").mkdir()
    for n in ("whatif3", "argue3", "room2", "time2"):
        (tmp_path / "start_img" / f"{n}.png").write_bytes(b"\x89PNG")
    return tmp_path


def test_every_number_of_the_river_is_the_records(demo):
    page = b.page(demo, DAY)
    x, want = -1.75, []
    for s in (0, .0375, -.3, -.15):
        x += s
        want.append(b.pct(b.sig(x)))
    assert re.findall(r'data-at="\d">([^<]+)<', page) == want
    assert re.findall(r'<b class="big[^>]*>([^<]+)<', page) == ["?", want[-1]]
    assert re.findall(r"report\.html\"><b>([^<]+)<", page) == [b.pct(b.sig(-1.75 + i - .4125)) for i in range(1, 5)]
    assert "not used" not in page and "Step 0 &lt;b&gt;" in page


PICK = """[...document.querySelectorAll('.pick select')].slice(%s).forEach((e, i) => { e.value = 'start' in e.dataset ? '50' : 'dk'; e.dispatchEvent(new Event('change')); }), document.querySelector('.try').innerText"""


@needs_browser
@pytest.mark.parametrize("phone", [False, True])
def test_the_reader_goes_first_on_the_river(demo, tmp_path, phone):
    """Neither the screen nor a screen reader is told our answer before the reader has answered and compares."""
    text = b.pack(demo, DAY) if phone else b.page(demo, DAY)
    ours, start = b.pct(b.sig(-1.75 - .4125)), b.pct(b.sig(-1.75))
    first, river0, some, full, seen, both, dashed, again, shown, seen_ours = drive(tmp_path, text, [
        "SEEN", "document.querySelectorAll('.river .yes, .river .was').length", PICK % "0,3", PICK % "3", "document.querySelector('.try').innerText + [...document.querySelectorAll('.try [aria-label], .try [title]')].length",
        "document.querySelector('[data-compare]').click(), document.querySelector('.try').innerText", "document.querySelectorAll('.river .was').length",
        "document.querySelector('[data-again]').click(), document.querySelector('.try').innerText", "document.querySelector('[data-show]').click(), document.querySelector('.try').innerText",
        "document.querySelectorAll('.pick:not([hidden])').length"], width=390 if phone else 1280)
    try_it = first[:first.index("Read a whole forecast")]
    for t in (try_it, some, full, seen, again):
        assert not re.search(r"\bWe (say|said|start at)|\bour forecast|points to No|as we (do|say)|▲|▼", t.replace("show your forecast", "")) and not re.search(rf"(?<![\d.]){ours}", t.replace("rarely, 10%", "")), t
        assert not re.search(rf"(?<!\d){start}", t)
    assert river0 == 0 and "3 of 4 answered" in some and "?" in some
    assert "50%" in full and "Compare with ours" in full
    assert ours in both and f"We start at {start}" in both and "We said somewhat No." in both and "What separates us most is where you start" in both and dashed == 5
    assert "Four short questions" in again and ours in shown and "We say" in shown and seen_ours == 0


@needs_browser
def test_the_known_fault_is_visible_whenever_our_forecast_is(demo, tmp_path):
    see = "[!!document.querySelector('[data-ours]').offsetParent, !!document.querySelector('[data-fault]').offsetParent]"
    out = drive(tmp_path, b.page(demo, DAY), [see, PICK % "0,4" + "; " + see, "document.querySelector('[data-compare]').click(), " + see, "document.querySelector('[data-again]').click(), " + see,
                                              "document.querySelector('[data-show]').click(), " + see, "document.querySelector('[data-again]').click(), " + see])
    assert out == [[False, False], [False, False], [True, True], [False, False], [True, True], [False, False]]
    static = b.page(demo, DAY).split("<script>")[0]  # without JavaScript both are simply there
    assert "hidden" not in re.search(r"<p[^>]*data-fault[^>]*>", static).group(0) and "hidden" not in re.search(r"<div data-ours[^>]*>", static).group(0)


@needs_browser
def test_our_own_answers_give_our_own_number_on_the_river(demo, tmp_path):
    out = drive(tmp_path, b.page(demo, DAY), ["[...document.querySelectorAll('[data-step]')].forEach((e, i) => { e.value = [...e.options].find(o => o.text === F.words[i]).value; e.dispatchEvent(new Event('change')); });"
                                              " const s = document.querySelector('[data-start]'); s.add(new Option('x', Math.floor(100 / (1 + Math.exp(-F.start)) + .5))); s.selectedIndex = s.options.length - 1; s.dispatchEvent(new Event('change'));"
                                              " document.querySelector('[data-compare]').click(); document.querySelector('.river .end').innerText"])
    assert "same answers as we did" in out[0] and out[0].count(b.pct(b.sig(-1.75 - .4125))) == 2


def test_steps_that_do_not_add_up_are_refused(demo):
    r = rec(-1.75, [.2])
    r["q"] += .01
    with pytest.raises(SystemExit):
        b.steps(r)
    r = rec(-1.75, [.2])
    r["decomposition"]["sub_questions"] *= 2
    with pytest.raises(SystemExit):
        b.steps(r)


def test_words_are_those_of_the_report():
    from implied.method.harness import explain
    assert tuple(w for w, _ in b.WORDS) == explain.CHOICE_WORDS
    assert all(b.word(v) == w for w, v in b.WORDS)


def test_bars_are_the_one_look_at_the_test():
    r = json.loads((Path(__file__).resolve().parents[1] / "docs/model/TEST_RESULT.json").read_text(encoding="utf-8"))
    mean = lambda k: round(sum(x["brier"] for x in r["scores"][k]) / len(r["scores"][k]), 3)
    assert [v for _, v, _ in b.BARS] == [round(r["planned checks (descriptive)"]["yardstick"]["market"]["brier"], 3), *map(mean, ("B2", "constant", "C3", "G2", "U3", "B1"))]
    assert r["P1 training helps"]["holds"] is False


def test_links_exist(demo):
    page = b.page(demo, DAY)
    links = re.findall(r"""(?:href|src)=["']([^"'#]+)["']""", page)
    assert links and all((demo / u).is_file() for u in links)


def test_phone_file_stands_alone(demo):
    out = b.pack(demo, DAY)
    held = {n: gzip.decompress(base64.b64decode(t)).decode() for n, t in re.findall(r'data-name="([^"]+)">([^<]+)<', out)}
    assert set(held) == {*PAGES, "technical_list.html", "track_record.html", "writeup.html"} | {f"forecasts_v04/{n}/report.html" for n in [b.STAR] + [n for n, _ in b.OTHERS]}
    front = out.split('<div id="over"')[0]
    assert set(re.findall(r'data-page="([^"]+)"', front)) <= set(held)
    for text in [front, *held.values()]:
        assert "file:///" not in text and "powershell" not in text.lower() and "E:\\" not in text
        assert not re.search(r"""(?:href|src)=["'](?!#|data:|https?:)[^"']""", text)
    assert "https://example.org/a.html" in held["technical_list.html"] and 'class="gone"' in held["technical_list.html"]


@pytest.fixture
def data(tmp_path):
    import hashlib
    d = tmp_path / "skill_data"
    b_ = d / "track_record" / "batch-x"
    b_.mkdir(parents=True)
    tick = ["A", "B", "C"]
    bank = {"batch": "tr-20261221", "n": 3, "questions": [{"ticker": t, "title": f"{t}?", "resolves_by": f"2026-12-2{7 + i}"} for i, t in enumerate(tick)]}
    (b_ / "questions.json").write_text(json.dumps(bank), encoding="utf-8")
    (b_ / "frozen.json").write_text(json.dumps({"questions_sha256": hashlib.sha256((b_ / "questions.json").read_bytes()).hexdigest()}), encoding="utf-8")
    lines = []
    for i, t in enumerate(tick):
        for m, q in (("claude-sonnet-5-5", .9), ("ollama:qwen3:30b-a3b", .2)):
            lines.append({"id": t + m, "time": "2026-12-21T10:00:00Z", "prices_as_of": "2026-12-21T09:00:00Z", "question": f"Will {t} happen <now>?", "question_id": "kalshi:" + t, "ticker": t, "cluster": t,
                          "q": q, "p0": .5, "market_price": .7, "market_price_seen": False, "model": m, "valid": not (t == "B" and "qwen" in m), "batch": "tr-20261221", "report": "x"})
    (d / "forecast_log.jsonl").write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    (d / "outcomes.json").write_text(json.dumps({"kalshi:C": {"state": "settled", "value": 1, "resolved_at": "2026-12-23T00:00:00Z", "closed_at": "2026-12-23T00:00:00Z", "by": "test"}}), encoding="utf-8")
    return d


def test_track_record_shows_what_the_log_says(data):
    before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    text = b.track(data, DAY)
    items = re.findall(r"<li>.*?</li>", text)
    assert len(items) == 3 and "Will C happen &lt;now&gt;?" in items[0] and "It happened" in items[0] and "Closest: Sonnet, 10 points away." in items[0] and 'd="M310 2v36"' in items[0]
    assert "One has been settled so far, out of 3" in text and "<table>" not in text
    assert "90%" in items[1] and "70%" in items[1] and "failed our checks" in items[2] and "20%" not in items[2]
    assert before == {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}


def test_track_record_refuses_changed_questions(data):
    f = data / "track_record" / "batch-x" / "questions.json"
    f.write_text(f.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(SystemExit):
        b.track(data, DAY)


def test_a_forecast_that_saw_the_price_does_not_count(data):
    f = data / "forecast_log.jsonl"
    lines = [json.loads(x) for x in f.read_text(encoding="utf-8").split("\n")]
    lines[4]["market_price_seen"] = True  # C, Sonnet
    f.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    first = re.findall(r"<li>.*?</li>", b.track(data, DAY))[0]
    assert "had seen the price" in first and "90%" not in first and "Closest: the market" in first


def test_the_last_look_is_the_last_check_that_worked(data):
    assert "We last looked on no day yet" in b.track(data, DAY)
    (data / "track_record").mkdir(exist_ok=True)
    (data / "track_record" / "check.log").write_text("\ufeff2026-12-21T02:00:00Z exit=0 {}\n2026-12-23T02:00:00Z exit=1 {}\n", encoding="utf-8")
    assert "We last looked on 21 December" in b.track(data, DAY)


def test_an_answer_known_before_the_forecast_never_counts(data):
    (data / "outcomes.json").write_text(json.dumps({"kalshi:C": {"state": "settled", "value": 1, "resolved_at": "2026-12-21T09:30:00Z", "closed_at": "2026-12-21T09:30:00Z", "by": "test"}}), encoding="utf-8")
    assert "It happened" not in b.track(data, DAY)


def test_the_travel_kit_still_finds_what_it_replaces(demo, monkeypatch):
    """The kit puts the Mac's line in place of the PowerShell line. It must know the exact words of this page."""
    monkeypatch.syspath_prepend(str(SRC.parents[1] / "travel_kit"))
    import build_kit
    text = build_kit.mac_start(b.page(demo, DAY))
    assert "PowerShell" not in text and "E:\\" not in text and build_kit.APP_LINE in text


def test_no_picture_shows_our_answer_to_the_question_of_the_river():
    """argue2.png and whatif2.png held our 10% for Darwin Port: a picture's words are not seen by the other tests."""
    text = (Path(__file__).resolve().parents[1] / "scripts" / "start_page" / "build.py").read_text(encoding="utf-8")
    assert not [x for x in ("argue2.png", "whatif2.png", "darwin.png") if x in text] and "argue3.png" in text and "whatif3.png" in text


def test_a_question_whose_price_was_seen_carries_a_note_and_still_counts(data):
    f = data / "track_record" / "batch-x" / "questions.json"
    ticker = "KXHOUSECONTEMPTANY-26NOV-27JAN01"
    for p in (f, data / "forecast_log.jsonl"):
        p.write_text(p.read_text(encoding="utf-8").replace('"ticker": "A"', f'"ticker": "{ticker}"'), encoding="utf-8")
    import hashlib
    (f.parent / "frozen.json").write_text(json.dumps({"questions_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}), encoding="utf-8")
    items = re.findall(r"<li>.*?</li>", b.track(data, DAY))
    mine = [x for x in items if "Will A happen" in x]
    assert len(mine) == 1 and "about 47%" in mine[0] and "90%" in mine[0] and sum("Good to know" in x for x in items) == 1


def test_the_technical_list_leads_back_to_the_track_record(data, tmp_path):
    text = b.technical(data, tmp_path)
    assert 'href="track_record.html"' in text and "index.html" not in text and "did not see" not in text
