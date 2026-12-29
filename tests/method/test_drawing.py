"""The drawings that follow the shape of the question (drawing.py) and a model's idea for one (drawing_idea.py). Offline; the model's answers are made up."""

import copy
import html
import io
import json
import re
import sys
import tokenize
from datetime import date
from pathlib import Path

import pytest

from implied.method.harness import drawing as D, drawing_idea as I, explain as X, graphics as G, report as R, run4
from test_explain import OLD, old_record
from test_graphics import view, words

HOSTILE = '<script>alert(1)</script> "onload=x\' <a href="https://evil.example">x</a> & \\'


def step(i, a, b, name, kind="news", learned="Something was reported"):
    return {"id": i, "name": name, "learned": learned, "why": "It matters", "log_lr": X.logit(b) - X.logit(a), "on": True, "kind": kind, "source_label": "Site", "source_url": "https://site.example/a",
            "published_at": "2026-12-01", "note": None, "weak_source": False, "whole": [a, b], "without": a, "link": [a, b]}


def made(ps, text="Will the thing happen by 31 December 2027?", kinds=None, names=None, **kw) -> dict:
    """A finished single-question view with the given chain of chances."""
    v = copy.deepcopy(view(1))
    p = v["parts"][0]
    p["start"].update(p=ps[0], kind="history", weak=False, cases=[], counts=[], n=None, k=None, sentence="Of 9 cases, 3 ended in Yes.")
    p["steps"] = [step(f"w{i + 1}", a, b, (names or {}).get(i) or f"Fact {'abcdefgh'[i]}", (kinds or {}).get(i, "news")) for i, (a, b) in enumerate(zip(ps, ps[1:]))]
    p["p"] = v["q"] = ps[-1]
    v["question"].update(text=text, deadline="2027-12-31")
    v.update(as_of="2026-12-22T17:30:06Z", would_change=[], market_says=None, neighbours={"ladder": None, "rivals": [], "own": None})
    v["answer"]["pct"] = R._r(ps[-1])
    v.update(copy.deepcopy(kw))  # the tests write into the view
    return v


def ladder(dates=False):
    rungs = [("2027-01-01", .195), ("2027-07-01", .84)] if dates else [(140.0, .98), (150.0, .97), (170.0, .335), (180.0, .065), (190.0, .04)]
    t = "2027-02-01" if dates else 160.0
    q = {"text": "Will it happen before Feb 1, 2027?" if dates else "Will spending be above $160 billion?"}
    items = [{"id": "w1", "detail": {"kind": "ladder", "relation": "ladder_below" if dates else "ladder_above", "target_strike": t,
                                     "rungs": [{"ticker": f"K-{s}", "strike": s, "price": p, "monotone_fit": p} for s, p in rungs] + [{"ticker": "K-OWN", "strike": t, "price": .777}]}}]
    return X.neighbours(q, items, {"ticker": "K-OWN", "price": .777}, {"w1"})


def rivals(on=("m1",)):
    ask = "Will {} become Prime Minister after the next election?"
    items = [{"id": f"m{i}", "detail": {"ticker": f"PM-{n[:3]}", "event_ticker": "PM", "price": p, "title": ask.format(n)}} for i, (n, p) in enumerate((("Ann Taylor", .25), ("Bo Hanson", .195), ("Cy Low", .03)))]
    items.append({"id": "own", "detail": {"ticker": "PM-OWN", "event_ticker": "PM", "price": .777, "title": ask.format("Al Banks")}})
    return X.neighbours({"text": ask.format("Al Banks")}, items, {"ticker": "PM-OWN", "price": .777, "title": ask.format("Al Banks")}, set(on))


def cases(n, k):
    return [{"case": f"Leader {chr(97 + i // 26)}{chr(97 + i % 26)} {1950 + i}", "yes": i < k, "how": "left in summer"} for i in range(n)]


def record_view():
    v = made([.011, .008], names={0: "He says he stays"})
    v["parts"][0]["start"].update(n=30, k=0, cases=cases(30, 0), counts=[{"n": 15, "k": 0, "source_url": f"https://site.example/{i}", "source_label": f"Site {i}"} for i in "ab"])
    return v


AHEAD = [{"event": "A bill passes", "when": "first half of 2027", "direction": "up", "why": ""}, {"event": "A veto", "when": "any time", "direction": "down", "why": ""},
         {"event": "The budget", "when": "by 9 May 2027", "direction": "up", "why": ""}]
KINDS = {"clue": lambda: made([.46, .48, .91, .95]), "ladder": lambda: made([.33, .62, .95, .96], "Will spending be above $160 billion?", {0: "market"}, neighbours=ladder()),
         "dates": lambda: made([.06, .16, .28, .33], "Will it happen before Feb 1, 2027?", {0: "market"}, neighbours=ladder(True)),
         "delta": lambda: made([.30, .39], neighbours=rivals()), "record": record_view, "window": lambda: made([.30, .34, .37, .51, .58], would_change=AHEAD)}
FORM = {**{k: k for k in KINDS}, "dates": "ladder", "delta": "river"}
DRAWN = {**FORM, "delta": "delta"}
each = pytest.mark.parametrize("which", KINDS)


@each
def test_code_picks_the_form_from_the_shape(which):
    plan = D.choose(KINDS[which]())
    assert plan["form"] == FORM[which] and plan["why"].endswith(".") and plan["by"] == "code"


@each
def test_every_number_is_the_views_own(which):
    v = KINDS[which]()
    page = D.draw(v, {"form": DRAWN[which], "why": "x", "by": "code"})
    text = " " + words(page) + " "
    for s in D.view_strings(v):
        text = text.replace(s, " ")
    ps = [v["q"]] + [x for p in v["parts"] for x in [p["start"]["p"]] + [y for s in p["steps"] for y in s["link"]]] + [r["p"] for r in (v["neighbours"]["ladder"] or {}).get("rungs", [])] + [r["p"] for r in v["neighbours"]["rivals"]]
    for pc in re.findall(r"\d+%", text):
        assert pc in {X.pct_text(p) for p in ps}, pc
    assert X.pct_text(v["q"]) in text and X.pct_text(v["parts"][0]["start"]["p"]) in text
    for s in v["parts"][0]["steps"]:
        assert R._e(s["name"]) in page


def test_a_changed_number_is_caught_and_the_page_shows_the_river(monkeypatch, capsys):
    v = KINDS["clue"]()
    real = D.FORMS["clue"]["draw"]
    monkeypatch.setitem(D.FORMS["clue"], "draw", lambda v, plan: real(v, plan).replace("91%", "92%"))
    page, plan = D.figure(v)
    assert plan == {"form": "river", "why": D.RIVER_WHY, "by": "fallback"} and page == G.graphic(v, "river") and "not in the view: 92" in capsys.readouterr().err


@each
@pytest.mark.parametrize("fault", ["raise", "script", "link", "handler", "nan"])
def test_any_fault_ends_in_the_river(which, fault, monkeypatch):
    v = KINDS[which]()
    bad = {"script": "<script>1</script>", "link": '<a href="https://x.example">x</a>', "handler": '<i onclick="x()"></i>', "nan": '<i style="left:nan%"></i>'}

    def draw(v, plan):
        if fault == "raise":
            raise KeyError("x")
        return bad[fault]
    monkeypatch.setitem(D.FORMS[DRAWN[which]], "draw", draw)
    assert D.figure(v)[0] == G.graphic(v, "river") and '<figure class="g g-river">' in R.render_page(v)


@each
def test_hostile_names_stay_text(which):
    v = KINDS[which]()
    for s in v["parts"][0]["steps"]:
        s["name"] = s["learned"] = HOSTILE
    for w in v["would_change"]:
        w["event"] = HOSTILE
    for c in v["parts"][0]["start"]["cases"]:
        c["case"] += HOSTILE
    for r in v["neighbours"]["rivals"]:
        r["name"] = HOSTILE
    page = D.draw(v, {"form": DRAWN[which], "why": "x", "by": "code"})
    assert D.UNSAFE.search(D._tags_only(page)) is None and "&lt;script&gt;" in page and "<script" not in page and "<a " not in page


@each
def test_shapes_are_hidden_and_words_say_the_same(which):
    v = KINDS[which]()
    page, plan = D.figure(v)
    alt = html.unescape(re.search(r'<figcaption class="vh">(.*?)</figcaption>', page).group(1))
    assert X.pct_text(v["q"]) in alt and len(re.findall(r"[.] [A-Z]", alt)) <= 1 and alt.endswith(".")
    assert all('aria-hidden="true"' in x for x in re.findall(r"<svg[^>]*>", page)) and "<text" not in page
    lefts = [float(x) for x in re.findall(r"(?:left|bottom|width|height|right):(-?[\d.]+)%", page)]
    assert (lefts or which == "record") and all(0 <= x <= 100.01 for x in lefts)  # nothing outside the drawing, so nothing to scroll to on a phone


def test_the_hidden_price_is_only_at_the_very_end():
    for which in KINDS:
        v = KINDS[which]()
        v["market_says"] = {"p": .777, "title": "t", "url": None, "note": "Hidden.", "seen": False}
        assert "78%" not in D.figure(v)[0] and ".777" not in json.dumps(v["neighbours"])
        page = R.render_page(v)
        before, end = page.split('<section id="market"')
        assert "78%" not in words(before) and "78%" in words(end) and 'class="g d-apart"' in end and "d-apart" not in before.split("</style>")[1]
        assert "78" not in I.prompt(v)
    v["market_says"]["seen"] = True
    assert D.apart(v) == ""


def test_our_path_and_the_market():
    v = made([.24, .20, .13, .04], names={1: "He says wait"})
    v["market_says"] = {"p": .25, "title": "t", "url": None, "note": "", "seen": False}
    page = D.apart(v)
    assert "We started close to the market’s price and moved away from it" in page and "furthest away is “Fact c”" in page and "4%" in page and "25%" in page
    v["market_says"]["p"] = .04
    assert "same place" in D.apart(v)
    c = view(3)
    c["market_says"] = {"p": .5, "title": "t", "url": None, "note": "", "seen": False}
    whole = [r["whole"][1] for p in c["parts"] for r in p["steps"]]
    assert all(X.pct_text(x) in words(D.apart(c)) for x in whole) and "all links together" in D.apart(c)  # the whole forecast, not one link


def test_a_fault_at_the_end_costs_only_that_drawing(monkeypatch, capsys):
    v = made([.24, .20, .04])
    v["market_says"] = {"p": .25, "title": "t", "url": None, "note": "", "seen": False}
    v["parts"][0]["steps"][0]["name"] = HOSTILE
    assert "<script" not in D.apart(v)
    monkeypatch.setattr(D, "_from_to", lambda a, b: "<b>99%</b>")
    with pytest.raises(D.CannotDraw):
        D.apart(v)
    monkeypatch.setattr(D, "_from_to", R._from_to)
    monkeypatch.setattr(D, "apart", lambda v: 1 / 0)
    page = R.render_page(v)
    assert '<section id="market"' in page and "g d-apart" not in page.split("</style>")[1] and "was left out" in capsys.readouterr().err


def test_a_ladder_takes_numbers_and_dates_and_never_our_own_price():
    n, d = ladder()["ladder"], ladder(True)["ladder"]
    assert [r["text"] for r in n["rungs"]] == ["$140 billion", "$150 billion", "$170 billion", "$180 billion", "$190 billion"] and n["text"] == "$160 billion" and n["word"] == "above"
    assert d["dates"] and [r["text"] for r in d["rungs"]] == ["1 January 2027", "1 July 2027"] and d["text"] == "1 February 2027" and d["word"] == "before"
    q = {"text": "Will it be above $12.3 billion?"}
    mixed = [{"id": "m1", "detail": {"kind": "ladder", "relation": "ladder_above", "target_strike": "12300000000", "rungs": [
        {"ticker": "a", "strike": 12550000000, "price": .01, "monotone_fit": .94}, {"ticker": "b", "strike": 13e9, "price": .9, "monotone_fit": .9},
        {"ticker": "c", "strike": "2027-01-01", "price": .5}, {"ticker": "d", "strike": None, "price": .5}, {"ticker": "e", "strike": 14e9, "price": None}]}}]
    got = X.neighbours(q, mixed, {}, {"m1"})["ladder"]
    assert [r["text"] for r in got["rungs"]] == ["$13 billion"] and got["text"] == "$12.3 billion"  # an empty order book, a date, a gap and a missing price are left out
    assert X.neighbours(q, mixed, {}, set())["ladder"] is None  # a ladder that the forecast did not use


def test_ours_stands_in_its_place_and_six_neighbours_are_enough():
    v = KINDS["ladder"]()
    cells = D._basins(v)
    assert [c["text"] for c in cells if c.get("ours")] == ["$160 billion"] and [c["text"] for c in cells].index("$160 billion") == 2 and len(cells) == 6
    assert sum(1 for c in cells if not c.get("ours") and not c["far"]) == 4


def test_the_arms():
    n = rivals()
    assert n["own"] == "Al Banks" and [r["name"] for r in n["rivals"]] == ["Ann Taylor", "Bo Hanson", "Cy Low"]
    assert rivals(())["rivals"] == [] and rivals(())["own"] is None  # prices that the forecast did not use
    v = KINDS["delta"]()
    page = D.draw(v, {"form": "delta", "why": "x", "by": "code"})
    assert "Al Banks: our forecast" in page and "Cy Low" not in page and "Anybody else" in page and "it is simply what is left" in page
    assert "delta" not in D.possible(v) and D.figure(v)[0] == G.graphic(v, "river")
    w = made([.40, .5225], neighbours=rivals())
    w["neighbours"]["rivals"][0]["p"] = .28
    w["neighbours"]["rivals"].pop()
    page = D.draw(w, {"form": "delta", "why": "x", "by": "code"})
    assert "Anybody else" not in page and "what is left" not in page
    v["q"] = .7
    with pytest.raises(D.CannotDraw):
        D._arms(v)


@pytest.mark.parametrize("other", [{"case": "Winston Churchill 1950", "yes": False, "how": "left in 1955"}, {"case": "Churchill 1955", "yes": False, "how": "ended 21 April"}])
def test_a_list_that_names_somebody_twice_gets_no_wall(other, capsys):
    v = record_view()
    c = v["parts"][0]["start"]["cases"]
    assert D.doubles(c) is None
    c[3], c[20] = {"case": "Churchill 1950", "yes": False, "how": "left in 1955"}, other
    assert D.doubles(c) == ("Churchill 1950", other["case"])
    assert D.choose(v)["form"] == "river" and "record" not in D.possible(v) and D.figure(v)[0] == G.graphic(v, "river")
    with pytest.raises(D.CannotDraw, match="twice"):
        D.draw(v, {"form": "record", "why": "x", "by": "code"})


def test_theresa_may_is_not_a_month():
    c = lambda name, how: {"case": name, "yes": False, "how": how}  # noqa: E731
    row = [c("Conservative Cameron 2005", "left in 2016"), c("Conservative May 2016", "left in 2019"), c("Conservative Johnson 2019", "left in 2022")]
    assert D.doubles(row) is None and D.doubles(row + [c("May 2019", "ended in summer")]) == ("Conservative May 2016", "May 2019")


@pytest.mark.parametrize("ps, wall", [([.011, .008], True), ([.04, .09], False), ([.30, .33], True), ([.97, .99], False), ([.30, .31, .32, .33, .34], False)])
def test_hardly_means_hardly(ps, wall):
    v = record_view()
    w = made(ps)
    w["parts"][0]["start"].update({k: v["parts"][0]["start"][k] for k in ("n", "k", "cases", "counts")})
    assert (D.choose(w)["form"] == "record") == wall


@pytest.mark.parametrize("told, about", [
    ("We counted past cases twice, each time with a rule of its own. Of the 21 U.S. presidents since 1900, 4 left early. Of the 9 others, 2 did.", "Of the 21 U.S. presidents since 1900, 4 left early."),
    ("Of 12 years with growth above 4.5 percent, 3 ended in a fall. A second, separate count found the same.", "Of 12 years with growth above 4.5 percent, 3 ended in a fall."),
    ("At the five party congresses since 1997, 2 of 25 stayed. With so few cases we start a little closer to the middle, at 15%.", "At the five party congresses since 1997, 2 of 25 stayed."),
    ("We searched twice for past cases like this one. One search found some: In none of the 12 terms did it happen. The other found none.", "In none of the 12 terms did it happen."),
    ("Among 4 past questions of the same kind, 50% ended this way.", ""), ("", ""), (None, "")])
def test_the_sentence_about_the_cases_is_whole(told, about):
    assert D.about(told) == about
    v = record_view()
    v["parts"][0]["start"]["sentence"] = told or ""
    page, plan = D.figure(v)
    assert plan["form"] == "record" and R._e(about) in page


def test_the_wall_only_when_the_list_adds_up():
    v = record_view()
    page = D.figure(v)[0]
    assert page.count('<li class="no">') == 30 and '<li class="yes">' not in page
    v["parts"][0]["start"]["n"] = 31
    assert "record" not in D.possible(v)


@pytest.mark.parametrize("when, span", [("early 2027", ("2027-01-01", "2027-04-30")), ("by late 2027", ("2026-12-22", "2027-12-31")), ("first half of 2027", ("2027-01-01", "2027-06-30")),
                                        ("January to March 2027", ("2027-01-01", "2027-03-31")), ("March 2027", ("2027-03-01", "2027-03-31")), ("by May 9, 2027", ("2026-12-22", "2027-05-09")),
                                        ("9 May 2027", ("2027-05-09", "2027-05-09")), ("2027-01-04", ("2027-01-04", "2027-01-04")), ("during 2027", ("2027-01-01", "2027-12-31")),
                                        ("any time", None), ("any time before 31 December 2027", None), ("spring 2027", None), ("June 2027 European Council", ("2027-06-01", "2027-06-30")), ("March 2027 or later", None), ("March 2029", None), ("", None), (None, None), ("31 February 2027", None)])
def test_when(when, span):
    got = D.when_span(when, date(2026, 12, 22), date(2027, 12, 31))
    assert got == (tuple(date.fromisoformat(x) for x in span) if span else None)


def test_old_views_and_odd_kinds_get_the_river():
    v = X.build_view(old_record(OLD))
    v.pop("neighbours")
    assert D.choose(v)["form"] == "river"
    for w in (view(3), view(2), view(3, kind="sum_exclusive", starts=(.1, .2, .05)), view(1, False)):
        assert D.figure(w)[0] == G.graphic(w, "river")


@pytest.mark.parametrize("q, below, ok", [(.96, False, True), (.25, False, False), (.99, False, True), (.30, True, False)])
def test_a_ladder_that_contradicts_itself_becomes_the_river(q, below, ok):
    n = ladder()
    if below:  # the same prices cannot belong to a question that asks for less than each bar
        n["ladder"]["relation"] = "ladder_below"
    v = made([.45, q], "Will spending be above $160 billion?", {0: "market"}, neighbours=n)
    assert ("ladder" in D.possible(v)) == ok


def test_a_ladder_that_asks_for_less():
    n = X.neighbours({"text": "Will it stay below 4%?"}, [{"id": "m1", "detail": {"kind": "ladder", "relation": "ladder_below", "target_strike": 4.0, "rungs": [
        {"ticker": str(s), "strike": s, "price": p} for s, p in ((3.0, .07), (5.0, .97))]}}], {}, {"m1"})
    page, plan = D.figure(made([.33, .55], "Will it stay below 4%?", {0: "market"}, neighbours=n))
    assert plan["form"] == "ladder" and "stays below each of these bars" in page and "clears" not in page and "below 4%" in page


def test_a_short_bar_does_not_eat_a_longer_figure():
    n = X.neighbours({"text": "Will it be above 6%?"}, [{"id": "m1", "detail": {"kind": "ladder", "relation": "ladder_above", "target_strike": 6.0, "rungs": [
        {"ticker": str(s), "strike": s, "price": p} for s, p in ((5.0, .97), (7.0, .07))]}}], {}, {"m1"})
    assert D.figure(made([.33, .55], "Will it be above 6%?", {0: "market"}, neighbours=n))[1]["form"] == "ladder"


def places(v, form, page):
    D.check(page, v, [.5, .7] if form == "apart" else ())
    D.check_places(page, v, {"form": form})


@pytest.mark.parametrize("which", [*KINDS, "apart"])
def test_every_figure_and_level_is_checked_in_its_own_place(which):
    """Another number of the same forecast, or a level seven points off, is caught wherever it stands."""
    form = DRAWN.get(which, "apart")
    v = made([.30, .39, .12], market_says={"p": .7, "seen": False, "title": "x"}) if which == "apart" else KINDS[which]()
    page = D.apart(v) if which == "apart" else D.draw(v, {"form": form, "why": "x", "by": "code"})
    places(v, form, page)
    body = page.index("<ol")
    figures = [m for m in re.finditer(r"\d+(?=%?</(?:b|p|span)>)|(?<=up )\d+(?= point)|(?<=down )\d+(?= point)", page) if body < m.start() < (page + "What could still").index("What could still") and "class=\"cal" not in page[page.rfind("<div", 0, m.start()):m.start()]]
    assert len(figures) >= 3
    for m in figures:
        for other in sorted(D.view_figures(v) - {m.group(0)}):
            with pytest.raises(D.CannotDraw):
                places(v, form, page[:m.start()] + other + page[m.end():])
    for m in re.finditer(r"(?:height|bottom):(\d+\.\d\d)%", page):
        with pytest.raises(D.CannotDraw):
            places(v, form, page[:m.start(1)] + f"{(float(m.group(1)) + 7) % 100:.2f}" + page[m.end(1):])
    for m in re.finditer(r'<path class="(?:us|them|rim|edge|yes|no)" d="M(?:0 0H|0 0L|100 0L|0 )?(\d+\.\d\d)', page):
        with pytest.raises(D.CannotDraw):
            places(v, form, page[:m.start(1)] + "3.21" + page[m.end(1):])


def test_the_first_water_starts_where_we_started():
    begin = re.findall(r'<li class="begin"><div class="flow">.*?<path class="edge" d="M([\d.]+) 0C[^"]* ([\d.]+) 100"', G.graphic(view(3), "river"))
    assert len(begin) == 3 and begin[0][0] == begin[0][1] and begin[1][0] != begin[1][1]  # a later link takes over the water that is left


# ------------------------------------------------------------------ a model's idea
GOOD = {"form": "clue", "hero": "w2", "order": [], "reason": "One report from the bank settled most of the question", "caption": None}


def test_a_good_idea_is_drawn():
    v = KINDS["clue"]()
    page, plan = D.figure(v, json.dumps(GOOD))
    assert plan["by"] == "model" and "One report from the bank settled most of the question." in page and page != D.figure(v)[0]
    w = KINDS["window"]()
    page, plan = D.figure(w, {"form": "window", "order": ["a2", "a3", "a1"], "reason": "Time decides this one", "caption": "The vote has to come before the summer"})
    assert plan["by"] == "model" and page.index("A veto") < page.index("The budget") < page.index("A bill passes") and "before the summer." in page
    assert R.render_page(w, proposal={"form": "river", "reason": "A plain stream is enough"}) != R.render_page(w)


@pytest.mark.parametrize("change", [
    {"form": "pie"}, {"form": None}, {"form": "ladder"}, {"hero": "w9"}, {"hero": 2}, {"order": ["w2", "w1", "w3"]}, {"reason": ""}, {"reason": None}, {"reason": "It moved us by 43 points"},
    {"reason": "It moved us by forty points"}, {"reason": "It is ٤٣ of them"}, {"reason": "It covers ½ of the way"}, {"reason": "Half of the change came from it"}, {"reason": "This makes a Yes almost certain"},
    {"reason": "A Yes is very likely now"}, {"reason": "<b>One fact</b> did it"}, {"reason": "See https://x.example"}, {"reason": "See www.x"}, {"reason": "x" * 161}, {"reason": "One. Two of them."},
    {"caption": "Up by 3"}, {"caption": "&#51; more"}, {"caption": 5}, {"q": 0.9}, {"numbers": [1]}, {"reason": "It is ninety percent"}, {"reason": "One fact\u202e did it"}])
def test_a_bad_idea_is_refused_as_a_whole(change, capsys):
    v = KINDS["clue"]()
    with pytest.raises(I.BadIdea):
        I.read({**GOOD, **change}, v)
    page, plan = D.figure(v, {**GOOD, **change})
    assert plan["by"] == "code" and page == D.figure(v)[0] and "was not used" in capsys.readouterr().err


@pytest.mark.parametrize("raw", ["", "river", "[]", "null", '{"form":', 7, [], {}])
def test_junk_instead_of_an_idea(raw):
    v = KINDS["clue"]()
    assert D.figure(v, raw)[0] == D.figure(v)[0]


@each
def test_the_prompt_offers_only_what_can_be_drawn(which):
    v = KINDS[which]()
    p = I.prompt(v)
    for f in I.SCHEMA["properties"]["form"]["enum"]:
        assert (f"\n  {f}: " in p) == (f in D.possible(v))
    assert "digits" in p and "{" not in p


def test_a_run_does_not_ask_for_an_idea_by_default(tmp_path):
    from implied.method.harness import cli
    import inspect
    assert inspect.signature(cli.run_forecast).parameters["drawing_idea"].default is False
    assert inspect.signature(run4.run_parts).parameters["drawing_idea"].default is False
    assert inspect.signature(run4.save).parameters["asker"].default is None

    class Asker:
        def ask(self, step, prompt, schema):
            assert step == "drawing" and schema is I.SCHEMA
            return {"form": "river", "reason": "Simple"}

    class Broken:
        def ask(self, *a):
            raise RuntimeError("limit")
    r = old_record(OLD)
    assert run4._idea(Asker(), r, {}, {}, {}, tmp_path) == {"form": "river", "reason": "Simple"} and (tmp_path / "drawing.json").exists()
    assert run4._idea(Broken(), r, {}, {}, {}, tmp_path) is None


def test_the_drawing_changes_nothing_in_the_view():
    for which in KINDS:
        v = KINDS[which]()
        was = copy.deepcopy(v)
        R.render_page(v)
        I.prompt(v)
        assert v == was


@pytest.mark.skipif(sys.version_info < (3, 12), reason="on 3.11 the import itself is this test")
def test_no_f_string_needs_python_3_12():
    """Before 3.12 an f-string could not use its own quotes, or a backslash, inside its braces. The interpreter here would let that pass."""
    for m in (D, I, X, R, run4):
        src, stack = Path(m.__file__).read_text(encoding="utf-8"), []
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            kind = tokenize.tok_name[t.type]
            if stack and kind in ("STRING", "FSTRING_START", "COMMENT", "OP", "NAME", "FSTRING_MIDDLE"):
                for q in stack:
                    assert kind == "FSTRING_MIDDLE" and q is stack[-1] or (q not in t.string and not (kind == "STRING" and "\\" in t.string)), (Path(m.__file__).name, t.start, t.string[:60])
            if kind == "FSTRING_START":
                stack.append(t.string.lstrip("rRfFbB"))
            elif kind == "FSTRING_END":
                stack.pop()
