"""The ``explain-v1`` view (docs/method/EXPLAIN_SPEC.md): arithmetic, its JavaScript copy, words and old records. Offline."""

import copy
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from implied.method.arithmetic import forecast_arithmetic, logit
from implied.method.harness import explain as X

FIX = Path(__file__).parent / "fixtures" / "explain" / "chain_example.json"
KEYS = {"version", "question", "as_of", "made_at", "model", "structure", "parts", "q", "range", "answer", "would_change", "unknowns",
        "not_used", "market_says", "expert"}


def chain():
    return json.loads(FIX.read_text(encoding="utf-8"))


def old_record(items, p0=0.143498, q=None, mode="no_market"):
    """A v0.3 record: no breakdown, no names or sentences from the model."""
    ev = [{"id": i, "claim": c, "source_url": u, "published_at": d, "log_lr": x, "reason": r, "enabled": on, "direction": "up"}
          for i, c, u, d, x, r, on in items]
    q = forecast_arithmetic(p0, [e["log_lr"] for e in ev if e["enabled"]])["q"] if q is None else q
    return {"record_id": "harness:text:t", "mode": mode, "as_of": "2026-12-21T17:30:05Z", "q": q, "decomposition": None, "evidence": ev,
            "question": {"text": "Will it happen?", "resolution_criteria": "YES if it happens.", "deadline": "2027-12-31", "edge_cases": []},
            "base_rate": {"p0": p0, "n": 444, "reference_class": "Resolved markets: category geopolitics, settled", "source": "table",
                          "computation": "63 YES of 444 markets in 103 events", "source_published_at": "2026-11-03",
                          "tool": {"k": 63, "n": 444, "ci95": [0.1125, 0.1774], "ci95_event_weighted": [0.0864, 0.2207]}},
            "updates": {"prior_source": "base_rate", "prior": p0}, "log": {"model": "m", "finished_at": "2026-12-22T15:01:59Z"}, "notes": "n"}


OLD = [("w1", "Landbridge sues.", "https://www.abc.net.au/a", "2026-05-01", -0.3, "The 0.14 prior looks too high given m1.", True),
       ("w2", "The PM may wait.", "https://au.headtopics.com/b", "2026-05-19", -0.35, "Signals a wait.", True),
       ("m1", 'Related market (keyword): "Will X visit?" trades at 0.060 (24h volume 0, open interest 16, spread 0.10).',
        "https://api.elections.kalshi.com/trade-api/v2/markets/KXX-1", "2026-12-21T17:30:05Z", 0.0, "default: Irrelevant.", False)]


# ------------------------------------------------------------------ arithmetic
def test_an_old_record_gives_its_own_forecast():
    r = old_record(OLD)
    v = X.build_view(r)
    assert KEYS <= set(v) and v["version"] == "explain-v1" and v["structure"]["kind"] == "single" and v["alerts"] == []
    assert abs(v["q"] - r["q"]) < 1e-12
    p = v["parts"][0]
    assert [s["id"] for s in p["steps"]] == ["w1", "w2"] and p["steps"][-1]["whole"][1] == v["q"]
    assert p["steps"][0]["whole"][0] == pytest.approx(0.143498)
    assert p["steps"][0]["without"] == pytest.approx(forecast_arithmetic(0.143498, [-0.35])["q"])
    assert v["market_says"] is None and v["would_change"] == []


def test_a_chain_multiplies_and_without_a_step_does_not_depend_on_the_order():
    c = chain()
    v = X.build_view(c["record"], c["result"], c["pack"], judgement=c["judgement"])
    assert v["structure"]["kind"] == "chain" and v["alerts"] == [] and len(v["parts"]) == 3
    assert v["q"] == pytest.approx(math.prod(p["p"] for p in v["parts"]))
    assert v["parts"][1]["given"] == "The Green Alliance wins" and v["parts"][0]["given"] is None
    steps = [s for p in v["parts"] for s in p["steps"]]
    assert steps[0]["whole"][0] == pytest.approx(0.55 * 0.625 * 0.45) and steps[-1]["whole"][1] == pytest.approx(v["q"])
    c["record"]["evidence"].reverse()
    v2 = X.build_view(c["record"], c["result"], c["pack"], judgement=c["judgement"])
    assert {s["id"]: round(s["without"], 12) for p in v2["parts"] for s in p["steps"]} == {s["id"]: round(s["without"], 12) for s in steps}


def test_routes_add_and_never_pass_one():
    assert X.combine("routes", [0.2, 0.3]) == pytest.approx(0.5)
    assert X.combine("routes", [0.7, 0.6]) <= 1.0
    with pytest.raises(ValueError):
        X.combine("single", [0.2, 0.3])


def test_the_range_covers_the_forecast_and_a_weak_start_is_wider():
    r = old_record(OLD)
    v = X.build_view(r)
    s = v["parts"][0]["start"]
    assert v["range"]["lo"] < v["q"] < v["range"]["hi"] and s["weak"] and s["lo"] < s["own_lo"] < s["p"] < s["own_hi"] < s["hi"]
    assert logit(s["own_lo"]) - logit(s["lo"]) == pytest.approx(0.7)
    c = chain()
    assert X.build_view(c["record"], judgement=c["judgement"])["parts"][0]["start"]["lo"] == pytest.approx(0.52)  # not weak: the bid


def test_the_shares_of_the_gap_add_up():
    rnd = random.Random(7)
    for kind, n in (("single", 1), ("chain", 2), ("chain", 4), ("routes", 2), ("routes", 3)):
        for _ in range(40):
            top = -1.2 if kind == "routes" else 2.0
            ours = [(rnd.uniform(-4, top), [rnd.uniform(-1, 1) for _ in range(rnd.randint(0, 4))]) for _ in range(n)]
            yours = [(rnd.uniform(-4, top), [rnd.choice(X.CHOICES) for _ in xs]) for _, xs in ours]
            if kind == "routes" and max(X.whole_q(kind, ours), X.whole_q(kind, yours)) > 0.99:
                continue
            g = X.gap_shares(kind, ours, yours)
            assert abs(sum(v for r in g["shares"] for v in r) - g["gap"]) < 1e-6, (kind, ours, yours)
            assert abs(sum(v for r in g["points"] for v in r) - (g["q1"] - g["q0"])) < 1e-6


def test_for_one_part_a_share_is_the_plain_difference():
    g = X.gap_shares("single", [(-1.8, [-0.3, 0.25])], [(-1.0, [0.0, 0.25])])
    assert g["shares"][0] == pytest.approx([0.8, 0.3, 0.0])


def test_agreement_leaves_no_gap():
    g = X.gap_shares("chain", [(0.2, [0.1]), (-1.0, [])], [(0.2, [0.1]), (-1.0, [])])
    assert g["gap"] == 0 and all(v == 0 for r in g["points"] for v in r)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_arithmetic_equals_python():
    rnd = random.Random(3)
    cases = []
    for kind, n in (("single", 1), ("chain", 2), ("chain", 3), ("routes", 2), ("routes", 3)):
        for _ in range(12):
            ours = [[rnd.uniform(-6, 1), [rnd.uniform(-2, 2) for _ in range(rnd.randint(0, 4))]] for _ in range(n)]
            yours = [[rnd.uniform(-6, 1), [rnd.choice(X.CHOICES) for _ in xs]] for _, xs in ours]
            los, his = [rnd.uniform(0.01, 0.2) for _ in range(n)], [rnd.uniform(0.3, 0.9) for _ in range(n)]
            cases.append([kind, ours, yours, los, his])
    cases.append(["single", [[40.0, [5.0]]], [[-40.0, [0.0]]], [0.0], [1.0]])
    js = X.ARITH_JS + f"\nconst C = {json.dumps(cases)};\nconsole.log(JSON.stringify(C.map(([k, a, b, lo, hi]) => " \
        "({q: wholeQ(k, a), run: running(k, a), wo: without(k, a), s: sensitivity(k, a, lo, hi), g: gapShares(k, a, b)}))));"
    got = json.loads(subprocess.run(["node", "-"], input=js, capture_output=True, text=True, timeout=60, check=True).stdout)

    def flat(o):
        if isinstance(o, dict):
            return [x for k in sorted(o) for x in flat(o[k])]
        return [x for v in o for x in flat(v)] if isinstance(o, (list, tuple)) else [float(o)]
    for (k, a, b, lo, hi), g in zip(cases, got):
        want = {"q": X.whole_q(k, a), "run": X.running(k, a), "wo": X.without(k, a), "s": X.sensitivity(k, a, lo, hi), "g": X.gap_shares(k, a, b)}
        assert set(g["g"]) == set(want["g"])
        assert flat(g) == pytest.approx(flat(want), abs=1e-9)


# ------------------------------------------------------------------ words
def test_words_for_the_answer():
    assert X.odds_words(0.10097) == "about 1 in 10" and X.answer_words(0.10097) == "Unlikely, but quite possible"
    assert X.odds_words(0.369) == "a little more than 1 in 3" and X.odds_words(0.4) == "about 2 in 5" and X.odds_words(0.9) == "about 9 in 10"
    assert X.pct_text(0.001) == "less than 1%" and X.pct_text(0.999) == "more than 99%" and X.pct_text(0.146) == "15%"
    assert [X.strength_words(x) for x in X.CHOICES] == list(X.CHOICE_WORDS)
    assert X.strength_words(0.04) == "no effect" and X.strength_words(2.5) == "strongly Yes"
    for i in range(1, 1000):
        X.odds_words(i / 1000), X.answer_words(i / 1000)


def test_plain_takes_the_codes_out():
    assert X.plain("override: Thune at 0.945 beats the 0.30 prior", prices=True) == "Thune at 94.5% beats the starting point of 30%"
    assert X.plain("default: redundant with m1.", {"m1": "The ladder"}) == "Redundant with “The ladder”."
    assert X.plain("Fell 0.25 percentage points, $0.24 per task", prices=True) == "Fell 0.25 percentage points, $0.24 per task"
    assert X.plain("vote for an override of the veto") == "Vote for an override of the veto"


def test_number_rule():
    ok = [0.10096, 0.8]
    assert X.stray_numbers("It fell to 25% of votes", "Labor at a record-low 25% primary vote", ok) == []
    assert X.stray_numbers("So the chance is 10%, about 1 in 10", "", ok) == []
    assert X.stray_numbers("So the chance is 30%, or 0.3, or 3 in 10", "", ok) == ["30%", "0.3", "3 in 10"]


# ------------------------------------------------------------------ what code can see
def test_code_names_the_plain_unknowns():
    t = {u["title"]: u["text"] for u in X.build_view(old_record(OLD), {}, {})["unknowns"]}
    assert set(t) == {"The starting point is weak", "No prediction market helped", "The news is not fresh", "Weak news sources"}
    assert "headtopics.com" in t["Weak news sources"] and "103" in t["The starting point is weak"]
    c = chain()
    v = X.build_view(c["record"], c["result"], c["pack"], judgement=c["judgement"])
    t = {u["title"]: u for u in v["unknowns"]}
    assert "Thin market prices" in t and any("Parliament passes it in time" in (k or "") for k in t)
    assert v["unknowns"][-1]["from"] == "model" and "The news is not fresh" not in t


def test_a_failed_or_inconsistent_record_says_so():
    r = old_record(OLD, q=0.5)
    assert any("add up to" in a for a in X.build_view(r)["alerts"])
    assert any("failed" in a for a in X.build_view(old_record(OLD), {"valid": False})["alerts"])


def test_the_market_price_of_a_failed_session_record_stays_hidden():
    r, pack = old_record(OLD), {"_target": {"ticker": "KXX-1", "price": 0.4}}
    assert X.build_view(r, {"valid": False, "target": None}, pack)["market_says"] is None
    v = X.build_view(r, {"valid": True, "target": {"ticker": "KXX-1", "price": 0.4}}, pack)
    assert v["market_says"]["p"] == 0.4 and v["market_says"]["seen"] is False


def test_a_story_changes_words_and_order_but_no_number():
    r = old_record(OLD)
    a, st = X.build_view(r), {"items": {"w1": {"name": "The company is suing", "learned": "It sued.", "why": "That takes time.", "log_lr": 3}},
                              "order": ["w2", "w1"], "because": "It is hard.", "notice": "Old run."}
    b = X.build_view(copy.deepcopy(r), story=st)
    assert b["q"] == pytest.approx(a["q"], abs=1e-15) and [s["id"] for s in b["parts"][0]["steps"]] == ["w2", "w1"]
    assert b["parts"][0]["steps"][1]["log_lr"] == -0.3 and b["parts"][0]["steps"][1]["name"] == "The company is suing"
    # a corrected step may not keep its old words in the expert's table
    c = X.build_view(copy.deepcopy(r), story={"items": {"w1": {"claim": "Only one side said so.", "why": "Corrected."}}})
    said = {x["id"]: x for x in c["expert"]["items"]}
    assert (said["w1"]["claim"], said["w1"]["reason"]) == ("Only one side said so.", "Corrected.") and said["w2"]["claim"] != "Only one side said so."
    assert {s["id"]: s["without"] for s in b["parts"][0]["steps"]} == pytest.approx({s["id"]: s["without"] for s in a["parts"][0]["steps"]})
