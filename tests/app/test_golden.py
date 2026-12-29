"""Golden questions (T1-T7) on recorded pm.db markets: retrieval, labels, plan, answer."""

from pathlib import Path

import pytest

from implied.app.data import MarketData
from implied.app.parse import parse_rules
from implied.app.pipeline import Pipeline
from implied.app.retrieve import retrieve
from implied.data.models import to_ts

from .helpers import fixture_store, golden, replay_llm

G = golden()
AS_OF = to_ts(G["as_of"])
PM = Path(__file__).resolve().parents[2] / "pm.db"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return MarketData(fixture_store(tmp_path_factory.mktemp("fx") / "fx.db"))


def _check(a, g):
    assert a.case == g["expected_case"], (g["id"], a.case, a.how)
    if g["expected_family"]:
        sel = next(c for c in a.candidates if c.id == a.selected)
        assert sel.family == g["expected_family"], (g["id"], sel.family)
        lo, hi = g["p_bounds"]
        assert lo - 1e-6 <= a.p <= hi + 1e-6, (g["id"], a.p)
        assert a.range[0] <= a.p <= a.range[1]
        used = {r.market_id for r in a.inputs if r.role == "used"}
        assert set(g["expected_siblings"]) <= used, (g["id"], used)
    else:
        assert a.p is None and a.nearest


@pytest.mark.parametrize("g", G["questions"], ids=[g["id"] for g in G["questions"]])
def test_golden_no_llm(data, g):
    a = Pipeline(data).ask(g["question"], as_of=AS_OF)
    _check(a, g)


@pytest.mark.parametrize("g", G["questions"], ids=[g["id"] for g in G["questions"]])
def test_golden_with_recorded_llm(data, g):
    llm = replay_llm()
    a = Pipeline(data, llm=llm).ask(g["question"], as_of=AS_OF)
    assert a.timings["label_source"] in ("llm", "rules")
    assert {c[0] for c in llm.calls} >= {"parse", "label"}
    _check(a, g)


def test_answers_are_deterministic(data):
    q = G["questions"][0]["question"]
    a, b = Pipeline(data, seed=3).ask(q, as_of=AS_OF), Pipeline(data, seed=3).ask(q, as_of=AS_OF)
    da, db = a.model_dump(exclude={"id", "timings"}), b.model_dump(exclude={"id", "timings"})
    assert da == db


@pytest.mark.skipif(not PM.exists(), reason="pm.db not present (CI)")
def test_golden_recall_on_pm_db():
    """M3 acceptance: expected siblings in the top-30 (+ sibling expansion) for >= 10/12 golden questions."""
    d = MarketData(PM)
    v = d.view(AS_OF)
    hits_ok, misses = 0, []
    for g in G["questions"]:
        q = parse_rules(g["question"], v.as_of_dt().date())
        query = f"{g['question']} {q.event_text} " + " ".join(q.entities) + " " + " ".join(p.event_text for p in q.parts)
        got = {h.market_id for h in retrieve(v, query, k=30)}
        if set(g["expected_siblings"]) <= got:
            hits_ok += 1
        else:
            misses.append(g["id"])
    assert hits_ok >= 10, misses


def test_touch_vs_terminal_is_a_rule_mismatch(tmp_path):
    from implied.data.models import Market, PricePoint

    from .helpers import make_store

    t = AS_OF
    ms = [Market("pm:h", "polymarket", "Will Bitcoin hit $150k by December 31, 2026?", series="btc150",
                 open_time=t - 90 * 86400, close_time=t + 90 * 86400)]
    d = MarketData(make_store(tmp_path / "s.db", ms, [PricePoint("pm:h", t - 86400, 0.03)]))
    a = Pipeline(d).ask("Will Bitcoin be above $150k on December 31?", as_of=t)
    row = next(r for r in a.inputs if r.market_id == "pm:h")
    assert row.relation == "exact" and row.rule_match == "mismatch" and "upper bound" in row.note
    assert any("Rule mismatch" in w for w in a.warnings) and "upper bound" in a.how
