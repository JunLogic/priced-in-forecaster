"""The drawings of "How we got here" (graphics.py): every drawing says what the report says. Offline."""

import copy
import html
import math
import re

import pytest

from implied.method.harness import explain as X, graphics as G, report as R
from test_explain import OLD, chain, old_record
from test_report import CODES


def view(parts: int, steps: bool = True, kind: str = "product", starts=None) -> dict:
    """A view with one, two or three parts, made from the three-part example; ``steps=False`` leaves the last part without evidence."""
    c = chain()
    if parts == 1:
        return X.build_view(old_record(OLD if steps else [OLD[2]]))
    r = copy.deepcopy(c["record"])
    r["decomposition"]["formula"] = kind
    subs = r["decomposition"]["sub_questions"] = r["decomposition"]["sub_questions"][:parts]
    for s, p in zip(subs, starts or ()):
        s["start"].update(p=p, lo=p / 2, hi=min(.999, p * 1.2))
    keep = {s["id"] for s in subs}
    part = {i["id"]: i.get("part") for i in c["judgement"]["items"]}
    r["evidence"] = [e for e in r["evidence"] if (e.get("part") or part.get(e["id"])) in keep]
    if not steps:
        for e in r["evidence"]:
            if (e.get("part") or part.get(e["id"])) == subs[-1]["id"]:
                e["enabled"] = False
    r["q"] = X.build_view(r, judgement=c["judgement"])["q"]
    v = X.build_view(r, judgement=c["judgement"])
    assert len(v["parts"]) == parts and not v["alerts"]
    return v


VIEWS = {"one": lambda: view(1), "one, no evidence": lambda: view(1, False), "two": lambda: view(2), "two, no evidence in the last": lambda: view(2, False), "three": lambda: view(3),
         "routes": lambda: view(3, kind="sum_exclusive", starts=(.1, .2, .05)), "nearly never": lambda: view(3, starts=(.02, .05, .03)), "nearly certain": lambda: view(2, starts=(.995, .97))}
each_view = pytest.mark.parametrize("which", VIEWS)


def words(page: str) -> str:
    page = re.sub(r"<(script|style)\b.*?</\1>", " ", page, flags=re.S)
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page)))


def grids(page: str) -> list:
    """[(solid, striped, with a plus, empty)] of every drawing of 100 squares."""
    out = []
    for g in re.findall(r'<svg class="g-sq".*?</svg>', page, flags=re.S):
        n = {k: g.count(f'"#sq-{k}"') for k in "ylgn"}
        assert sum(n.values()) == 100
        assert len(set(re.findall(r'x="(\d+)" y="(\d+)"', g))) == 100  # no square on top of another
        out.append((n["y"] + n["g"], n["l"], n["g"], n["n"]))
    return out


def whole(p: float) -> int:
    return int(math.floor(100 * p + .5))


@each_view
def test_the_solid_squares_are_the_reported_whole_percentages(which):
    v = VIEWS[which]()
    page = G.graphic(v, "squares")
    solid = [g[0] for g in grids(page)]
    evidence = [whole(x) for p in v["parts"] for x in [p["start"]["p"]] + [s["link"][1] for s in p["steps"]]]
    if v["structure"]["kind"] == "single":
        hero = [whole(v["parts"][0]["start"]["p"]), whole(v["q"])] if v["parts"][0]["steps"] else [whole(v["q"])]
    else:
        hero = [whole(x) for x in G.left_after(v)]
    assert solid == hero + evidence and hero[-1] == whole(v["q"])
    if v["q"] >= .005:
        assert X.pct_text(v["q"]) == f"{hero[-1]}%" and hero[-1] == v["answer"]["pct"]


@each_view
def test_the_squares_that_a_step_moved_are_its_points(which):
    v = VIEWS[which]()
    rows = grids(G.graphic(v, "squares").split('<ol class="g-rows">', 1)[1])
    n = 0
    for p in v["parts"]:
        assert rows[n][1:3] == (0, 0)
        n += 1
        for s in p["steps"]:
            d = whole(s["link"][1]) - whole(s["link"][0])
            assert rows[n][1:3] == (max(0, -d), max(0, d))
            n += 1
    assert n == len(rows)


def test_two_likely_things_make_a_less_likely_one():
    v = view(2, starts=(.76, .51))
    for p in v["parts"]:
        p["steps"] = []
    v["parts"][0]["p"], v["parts"][1]["p"], v["q"] = .7573963, .3900556 / .7573963, .3900556  # the Albanese forecast of December 2026
    page = G.graphic(v, "squares")
    assert [g[:2] for g in grids(page)][:2] == [(76, 24), (39, 37)]
    assert "76% and 51% together leave just 39 of 100" in words(page)


@each_view
def test_every_marker_of_the_track_stands_at_its_number(which):
    v = VIEWS[which]()
    page = G.graphic(v, "track")
    spots = [float(x) for x in re.findall(r'<i class="spot[^"]*" style="left:([\d.]+)%', page)]
    want = [100 * x for p in v["parts"] for x in [p["start"]["p"]] + [s["link"][1] for s in p["steps"]]]
    assert spots == pytest.approx(([100 * v["q"]] if len(v["parts"]) > 1 else []) + want, abs=.006)
    pushes = re.findall(r'<i class="push (up|down)" style="left:([\d.]+)%;width:([\d.]+)%', page)
    steps = [s["link"] for p in v["parts"] for s in p["steps"]]
    assert len(pushes) == len(steps)
    for (way, left, width), (a, b) in zip(pushes, steps):
        assert way == ("up" if b > a else "down") and float(left) == pytest.approx(100 * min(a, b), abs=.006) and float(width) == pytest.approx(100 * abs(b - a), abs=.006)
    ends = [float(a) for a in re.findall(r'<i class="drop" style="left:([\d.]+)%', page)]
    assert ends == ([] if len(v["parts"]) < 2 else pytest.approx([100 * x for x in G.left_after(v)], abs=.006))


@each_view
def test_the_river_is_as_wide_as_the_forecast_and_loses_no_future(which):
    v = VIEWS[which]()
    page = G.graphic(v, "river")
    yes = re.findall(r'<path class="yes" d="M0 0H([\d.]+)V72L', page)  # the mouths
    kind = v["structure"]["kind"]
    assert float(yes[-1]) == pytest.approx(100 * v["q"], abs=.006)
    assert len(yes) == (len(v["parts"]) + 1 if kind == "routes" else 1)
    assert page.count('class="bend"') == sum(len(p["steps"]) for p in v["parts"]) and page.count('class="begin"') == len(v["parts"])
    if kind != "routes" and v["q"] >= .005:
        gone = [int(x) for x in re.findall(r'<b class="n">(\d+)</b> No', page)]
        assert sum(gone) + whole(v["q"]) == 100
    assert "100 of the 100" not in words(page)


@each_view
@pytest.mark.parametrize("name", G.GRAPHICS)
def test_no_number_is_typed_in_and_no_code_word_is_shown(which, name):
    v = VIEWS[which]()
    fig = G.graphic(v, name)
    t = words(fig)
    assert not CODES.findall(t), CODES.findall(t)
    cum = [1.0] + G.left_after(v)
    ps = [x for p in v["parts"] for s in p["steps"] for x in s["link"]] + [x for p in v["parts"] for x in (p["start"]["p"], p["p"])] + cum + [v["q"]]
    ok = {whole(x) for x in ps} | {1, 99, 100}  # "less than 1%", "more than 99%"
    ok |= {abs(whole(a) - whole(b)) for p in v["parts"] for s in p["steps"] for a, b in [s["link"]]}  # points moved
    ok |= {abs(whole(a) - whole(b)) for a, b in zip(cum, cum[1:])} | {100 - whole(p["p"]) for p in v["parts"]}  # futures that ended as a No
    ok |= {abs(whole(v["parts"][0]["start"]["p"]) - whole(v["q"]))}  # squares moved by all evidence
    ok |= set(range(1, 1 + max(len(v["parts"]), sum(len(p["steps"]) for p in v["parts"]))))  # step and link numbers
    if name == "track":
        ok |= {0, 25, 50, 75}  # the scale
    for own in [s["name"] for p in v["parts"] for s in p["steps"]] + [p["name"] for p in v["parts"]]:
        t = t.replace(R._cap(html.unescape(R._e(own))), " ")
    assert {int(x) for x in re.findall(r"\d+", t)} <= ok
    assert X.pct_text(v["q"]) in t


def test_the_text_for_people_who_cannot_see_it():
    assert G.summary(view(1, False)).startswith("We started at 14%. No evidence moved it")
    v = view(3)
    s = G.summary(v)
    assert all(p["name"] in s for p in v["parts"]) and s.endswith("Our forecast is 9%.")
    for name in G.GRAPHICS:
        page = G.graphic(v, name)
        assert f'<figcaption class="vh">{R._e(s)}</figcaption>' in page
        assert all('aria-hidden="true"' in x for x in re.findall(r"<svg[^>]*>", page))


def test_the_river_is_the_default_and_the_plain_page_is_still_there(monkeypatch, capsys):
    v = view(3)
    plain, page = R.render_page(v, graphic="none"), R.render_page(v)
    assert "g-" + "river" not in plain and G.GRAPHICS_CSS not in plain and '<div class="eq ' in plain
    assert page == R.render_page(v, graphic="river") and '<figure class="g g-river">' in page
    head = lambda p: p.split('id="how"')[0].split("</style>")[1]  # noqa: E731
    for name in G.GRAPHICS:
        p = R.render_page(v, graphic=name)
        assert f'<figure class="g g-{name}">' in p and '<div class="eq">' not in p and head(plain) == head(p)
    with pytest.raises(ValueError):
        R.render_page(v, graphic="pie")
    with pytest.raises(ValueError):
        R.render_page(v, "brief", graphic="river")
    assert "g-" + "river" not in R.render_page(v, "brief")

    def broken(_):
        raise KeyError("x")
    monkeypatch.setitem(G.GRAPHICS, "river", broken)  # a report never fails because of its drawing
    assert R.render_page(v) == plain and "without one" in capsys.readouterr().err


def test_under_the_drawing_the_figures_are_not_printed_twice():
    v = view(3)
    page = R.render_page(v)
    told = page.split('<h3 class="told">')[1].split("</section>")[0]
    lists = "".join(re.findall(r'(?s)<ol class="steps told">.*?</ol>', told))
    assert lists.count("<li") == sum(1 + len(p["steps"]) for p in v["parts"]) and 'class="n"' not in lists and 'class="last"' not in lists
    for p in v["parts"]:
        assert f"Where we started, {R.pct_text(p['start']['p'])}" in lists
        for s in p["steps"]:
            assert R._e(s["name"]) in lists  # every step is still explained in words
