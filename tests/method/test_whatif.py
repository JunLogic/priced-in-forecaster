"""What if? (docs/method/WHAT_IF.md): the scenario arithmetic, the map of linked questions, and the page's own JavaScript."""
from __future__ import annotations

import copy
import itertools
import json
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from implied.method.arithmetic import expit, logit
from implied.method.whatif import model as M

F, S, L = M.load("forecasts"), M.load("scenarios"), M.load("links")
BY = {q["id"]: q["scenarios"] for q in S["questions"]}
NET = M.build_net(F, S, L)
REPORTS = Path(os.environ.get("IMPLIED_REPORTS", "E:/priced-in-pc/DEMO/forecasts_v04"))


def subsets(ids):
    return [set(c) for r in range(len(ids) + 1) for c in itertools.combinations(ids, r)]


# ------------------------------------------------------------------ data
@pytest.mark.skipif(not REPORTS.exists(), reason="the finished reports are not on this machine")
def test_the_numbers_are_those_of_the_finished_reports():
    assert M.extract(REPORTS) == F


def test_every_report_number_follows_from_its_own_steps():
    assert [round(100 * F[q]["q"]) for q in BY] == [10, 39, 94, 39, 7]
    for q, f in F.items():
        assert M.apply(f, BY[q], set())["q"] == pytest.approx(f["q"], abs=1e-12)


def test_the_scenario_file_is_sound():
    M.check_scenarios(F, S)


@pytest.mark.parametrize("break_it, says", [
    (lambda s: s["changes"][0].update(step="w9"), "has no"),
    (lambda s: s["changes"][1].update(strength=0.77), "one the reader can pick"),
    (lambda s: s["changes"].append(dict(s["changes"][1])), "exactly one number"),
    (lambda s: s["changes"][0].pop("why"), "needs a reason"),
    (lambda s: s.update(kind="logic"), "only settle"),
    (lambda s: s.update(not_with=[{"id": "nobody", "why": "x"}]), "another scenario")])
def test_a_wrong_scenario_is_refused(break_it, says):
    d = copy.deepcopy(S)
    break_it(d["questions"][0]["scenarios"][1])
    with pytest.raises(M.DataError, match=says):
        M.check_scenarios(F, d)


def test_a_rule_must_be_in_the_question():
    d = copy.deepcopy(S)
    d["questions"][0]["scenarios"][0]["rule"] = "A press release counts"
    with pytest.raises(M.DataError, match="word for word"):
        M.check_scenarios(F, d)


# ------------------------------------------------------------------ part 1
def test_a_needed_step_that_fails_makes_the_answer_no():
    f, sc = F["albanese-next-pm"], BY["albanese-next-pm"]
    assert M.apply(f, sc, {"loses"})["q"] == 0.0
    assert M.apply(f, sc, {"replaced"})["q"] == 0.0
    assert M.apply(f, sc, {"loses", "stays", "polls"})["q"] == 0.0


def test_a_known_step_leaves_the_rest_of_the_chain():
    f = F["albanese-next-pm"]
    assert M.apply(f, BY["albanese-next-pm"], {"stays"})["q"] == pytest.approx(f["parts"][1]["p"], abs=1e-12)


def test_evidence_about_a_known_step_is_not_counted_again():
    """With the leader still there on election day, better polls may only move the second step."""
    f, sc = F["albanese-next-pm"], BY["albanese-next-pm"]
    both = M.apply(f, sc, {"stays", "polls"})
    assert both["q"] == pytest.approx(expit(logit(f["parts"][1]["p"]) + 0.9), abs=1e-12)
    assert [t["op"] for t in both["trail"]] == ["settle", "push"]


def test_a_fact_the_scenario_makes_true_replaces_its_step():
    f = F["darwin-port"]
    got = M.apply(f, BY["darwin-port"], {"talks"})
    assert got["q"] == pytest.approx(expit(logit(f["q"]) + 0.4 + 0.9), abs=1e-12)  # "refuses to sell" (-0.4) goes, +0.9 comes
    both = M.apply(f, BY["darwin-port"], {"talks", "tribunal"})
    assert both["state"]["keep"] == {"w1": 0.0, "w2": 0.0, "w4": 0.0}                         # each taken out once
    assert both["q"] == pytest.approx(expit(logit(f["q"]) + 0.4 + 0.3 + 0.075 + 0.9 + 0.4), abs=1e-12)


def test_the_same_news_counts_once_and_the_stronger_one_wins():
    f, sc = F["li-qiang-standing-committee"], BY["li-qiang-standing-committee"]
    one = M.apply(f, sc, {"nephew"})["q"]
    both = M.apply(f, sc, {"nephew", "insiders"})
    assert both["q"] == pytest.approx(one, abs=1e-12) and both["once"][0][0] == "insiders"
    weak = M.apply(f, sc, {"nephew", "insiders"}, {"nephew": -0.4})
    assert weak["once"][0][0] == "nephew" and weak["q"] == pytest.approx(expit(logit(f["q"]) + 0.15 - 1.5), abs=1e-12)


def test_scenarios_that_exclude_each_other_are_refused_with_a_reason():
    for q, on in (("darwin-port", {"tribunal", "wait"}), ("albanese-next-pm", {"stays", "replaced"}), ("aukus-first-submarine-rotation", {"arrives", "delay"})):
        assert len(M.apply(F[q], BY[q], on)["refused"]["why"]) > 30


def test_opposite_answers_and_two_new_starts_are_refused_without_being_listed():
    yes = {"id": "y", "changes": [{"op": "settle", "part": "A", "to": True}]}
    no = {"id": "n", "changes": [{"op": "settle", "part": "A", "to": False}]}
    r1, r2 = ({"id": i, "changes": [{"op": "restart", "part": "A", "p": 0.1, "why": "x"}]} for i in "ab")
    assert "the other that it does not" in M.apply(F["darwin-port"], [yes, no], {"y", "n"})["refused"]["why"]
    assert "only one" in M.apply(F["darwin-port"], [r1, r2], {"a", "b"})["refused"]["why"]


def test_the_trail_leads_from_the_report_to_the_answer_for_every_combination():
    for q, sc in BY.items():
        for on in subsets([s["id"] for s in sc]):
            r = M.apply(F[q], sc, on)
            if "refused" in r:
                continue
            steps = [F[q]["q"]] + [t["to"] for t in r["trail"]]
            assert [t["from"] for t in r["trail"]] == pytest.approx(steps[:-1], abs=1e-12)
            assert steps[-1] == pytest.approx(r["q"], abs=1e-12) and M.whole(F[q], r["state"]) == r["q"]


def test_no_scenario_contradicts_the_report_whatever_its_chance_below_the_limit():
    for q, sc in BY.items():
        for s in sc:
            x = M.apply(F[q], sc, {s["id"]})["q"]
            top = M.limit(F[q]["q"], x)
            for w in (0.01 * top, 0.5 * top, top):
                assert -1e-9 <= (F[q]["q"] - w * x) / (1 - w) <= 1 + 1e-9


# ------------------------------------------------------------------ part 2
def brute(net, known):
    """Written apart from the model: list every world as a dict and multiply plain conditional chances."""
    p = dict(zip(net["ids"], net["p"]))
    par = {}
    for k in net["links"]:
        par.setdefault(k["to"], []).append(k)
    both = {}
    for c, ks in par.items():
        if len(ks) == 2:
            u, v = ks
            pu, pv = p[u["from"]], p[v["from"]]
            yy = 1 / (1 + (1 - u["yes"]) / u["yes"] * (1 - v["yes"]) / v["yes"] * p[c] / (1 - p[c]) * 2.718281828459045 ** -net["shift"][c])
            yn, ny = (u["yes"] - pv * yy) / (1 - pv), (v["yes"] - pu * yy) / (1 - pu)
            nn = (p[c] - pu * pv * yy - pu * (1 - pv) * yn - (1 - pu) * pv * ny) / ((1 - pu) * (1 - pv))
            both[c] = {(True, True): yy, (True, False): yn, (False, True): ny, (False, False): nn}
    worlds = []
    for vals in itertools.product((False, True), repeat=len(net["ids"])):
        w = dict(zip(net["ids"], vals))
        if any(w[k] != v for k, v in known.items()):
            continue
        weight = 1.0
        for n in net["ids"]:
            ks = par.get(n, [])
            c = p[n] if not ks else (ks[0]["yes"] if w[ks[0]["from"]] else ks[0]["no"]) if len(ks) == 1 else both[n][tuple(w[k["from"]] for k in ks)]
            weight *= c if w[n] else 1 - c
        worlds.append((w, weight))
    total = sum(x for _, x in worlds)
    return None if total < 1e-12 else [sum(x for w, x in worlds if w[n]) / total for n in net["ids"]]


def every_answer():
    return [{n: v for n, v in zip(NET["ids"], vals) if v is not None} for vals in itertools.product((None, True, False), repeat=len(NET["ids"]))]


def test_nothing_known_gives_back_every_headline_number():
    assert M.posterior(NET, {}) == pytest.approx(NET["p"], abs=1e-12)


def test_the_update_equals_brute_force():
    rnd, seen = random.Random(5), 0
    for known in rnd.sample(every_answer(), 250) + [{n: v} for n in NET["ids"] for v in (True, False)]:
        a, b = M.posterior(NET, known), brute(NET, known)
        assert (a is None) == (b is None)
        if a:
            seen += 1
            assert a == pytest.approx(b, abs=1e-9)
    assert seen > 100


def test_links_keep_both_headline_numbers_and_match_part_one():
    p = dict(zip(NET["ids"], NET["p"]))
    for k, raw in zip(NET["links"], L["links"]):
        assert p[k["from"]] * k["yes"] + (1 - p[k["from"]]) * k["no"] == pytest.approx(p[k["to"]], abs=1e-12)
        assert M.posterior(NET, {k["from"]: True})[NET["ids"].index(k["to"])] == pytest.approx(k["yes"], abs=1e-12)
        if "scenario" in raw:
            q, sid = raw["scenario"]
            assert k["yes"] == M.apply(F[q], BY[q], {sid})["q"]
    q = "china-trade-measure-australia"
    assert M.posterior(NET, {"taiwan": True, "darwin": True})[NET["ids"].index("china")] == pytest.approx(M.apply(F[q], BY[q], {"taiwan", "darwin"})["q"], abs=1e-12)


@pytest.mark.parametrize("change, says", [
    ({"if_no": 0.2}, "but the forecast says"), ({"if_yes": 0.9}, "but the forecast says"), ({"reason": ""}, "no reason"),
    ({"if_yes": 0.5, "if_no": 0.9675}, "the arithmetic gives")])
def test_a_link_that_contradicts_a_headline_is_refused(change, says):
    d = copy.deepcopy(L)
    d["links"][0].update(change)
    with pytest.raises(M.LinkError, match=says):
        M.build_net(F, S, d)


def test_a_reader_cannot_choose_an_impossible_link():
    with pytest.raises(M.LinkError):
        M.solve_link(0.5, 0.1, 0.5)          # 50% x 50% is already more than 10%
    assert M.solve_link(0.5, 0.1, 0.2) == 0.0


def test_impossible_answers_are_refused_and_unlinked_questions_do_not_move():
    assert M.posterior(NET, {"labor": False, "albanese": True}) is None
    assert M.posterior(NET, {"congress": False, "li": True}) is None
    got = dict(zip(NET["ids"], M.posterior(NET, {"taiwan": True})))
    for n in ("darwin", "labor", "albanese", "congress", "li"):
        assert got[n] == pytest.approx(dict(zip(NET["ids"], NET["p"]))[n], abs=1e-12)


# ------------------------------------------------------------------ the page's JavaScript
def node(js):
    return json.loads(subprocess.run(["node", "-"], input=js, capture_output=True, text=True, encoding="utf-8", timeout=100, check=True).stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def same(a, b, at=""):
    if isinstance(b, dict):
        assert set(a) == set(b), at
        for k in b:
            same(a[k], b[k], f"{at}.{k}")
    elif isinstance(b, (list, tuple)):
        assert len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{at}[{i}]")
    elif isinstance(b, float) and not isinstance(b, bool):
        assert a == pytest.approx(b, abs=1e-9), at
    else:
        assert a == b, at


@needs_node
def test_the_page_combines_scenarios_like_python():
    rnd, cases = random.Random(7), []
    for q, sc in BY.items():
        for on in subsets([s["id"] for s in sc]):
            for k in range(3):
                dials = {} if k == 0 else {s["id"]: rnd.choice(M.STOPS if M.dial(s)["op"] == "push" else M.CHANCES) for s in sc if M.dial(s)}
                cases.append([q, sorted(on), dials])
    js = M.WHATIF_JS + f"\nconst F = {json.dumps(F)}, S = {json.dumps(BY)}, C = {json.dumps(cases)};\n" \
        "console.log(JSON.stringify(C.map(([q, on, d]) => { const r = applyOn(F[q], S[q], on, d); return r.refused ? r : {...r, limit: limitOf(F[q].q, r.q)}; })));"
    for (q, on, d), got in zip(cases, node(js)):
        want = M.apply(F[q], BY[q], set(on), d)
        if "refused" not in want:
            want["limit"] = M.limit(F[q]["q"], want["q"])
        same(got, json.loads(json.dumps(want)), f"{q} {on} {d}")


@needs_node
def test_the_page_updates_the_map_like_python():
    rnd = random.Random(11)
    cases = [[NET, k] for k in rnd.sample(every_answer(), 60)]
    p = dict(zip(NET["ids"], NET["p"]))
    for _ in range(60):                       # the reader's own links, possible and impossible
        net = copy.deepcopy(NET)
        for k in net["links"]:
            if not k["fixed"]:
                k["yes"] = rnd.randint(0, 100) / 100
                try:
                    k["no"] = M.solve_link(p[k["from"]], p[k["to"]], k["yes"])
                except M.LinkError:
                    k["no"] = None
        cases.append([net, {rnd.choice(net["ids"]): rnd.random() < 0.5}])
    js = M.WHATIF_JS + f"\nconst C = {json.dumps(cases)};\nconsole.log(JSON.stringify(C.map(([n, k]) => [n.links.map(l => l.fixed ? null : " \
        "solveLink(n.p[n.ids.indexOf(l.from)], n.p[n.ids.indexOf(l.to)], l.yes)), n.links.some(l => l.no === null) ? 'skip' : posterior(n, k)])));"
    solved = ok = 0
    for (net, known), (nos, post) in zip(cases, node(js)):
        for k, no in zip(net["links"], nos):
            if not k["fixed"]:
                same(no, k["no"])
                solved += k["no"] is not None
        if post != "skip":
            try:
                same(post, M.posterior(net, known))
                ok += 1
            except M.LinkError:
                assert post == "contradiction"
    assert solved > 60 and ok > 60


# ------------------------------------------------------------------ the page itself
def test_the_page_is_self_contained_and_says_what_it_is():
    from implied.method.whatif.page import render
    page = render(F, S, L)
    assert not re.search(r'(?:src|href)="(?:https?:)?//|@import|url\(|fetch\(', page)
    seen = re.sub(r"<(style|script)\b.*?</\1>", " ", page, flags=re.S)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", seen))
    assert text.index("experimental forecasts by a student project") < 500 and "No outcome is known yet" in text[:600]
    assert "not estimates from data" in text and "does not mean that one thing causes the other" in text
    assert not re.search(r"\b[mnw]\d\b|\bL1\b|harness|log.?odds|logit|\bprior\b|kxaus|v0\.\d|claude", text, re.I)
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids)) and set(re.findall(r'\bfor="([^"]+)"', seen)) <= set(ids)
    assert not re.search(r"__\w+__|None|undefined", text)


def test_the_page_says_which_forecast_knew_more_than_the_others():
    from implied.method.whatif.page import _known
    s = {"questions": [{"id": i, "short": i.upper()} for i in "abc"]}
    f = {"a": {"as_of": "2026-12-22T17:30:00Z"}, "b": {"as_of": "2026-12-24T17:30:00Z"}, "c": {"as_of": "2026-12-22T17:30:00Z"}}
    assert _known(f, s) == "News and prices up to 22 December 2026 (B: 24 December 2026)"
