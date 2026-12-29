from fastapi.testclient import TestClient

from implied.app.api import create_app
from implied.app.config import load_config
from implied.app.data import MarketData
from implied.app.pipeline import Pipeline
from implied.data.models import Market, PricePoint, to_ts

from .helpers import DAY, fixture_store, golden, make_store


def test_month_only_deadline_displays_interpreted_day_and_year(tmp_path):
    day = "2026-10-15"
    data = MarketData(fixture_store(tmp_path / "pm.db"))
    question = "Will there be a Russia x Ukraine ceasefire agreement by March?"
    a = Pipeline(data).ask(question, to_ts(day))
    assert a.p is not None and a.question.deadline.isoformat() == "2027-03-31"
    assert any("'by March'" in w and "2027-03-31" in w and "day and year" in w for w in a.warnings)


def test_touch_ladder_warns_that_its_estimate_is_for_a_different_resolution_rule(tmp_path):
    t = to_ts("2026-10-15")
    ms = [Market(str(level), "polymarket", f"Will Bitcoin dip to ${level:,} by December 31, 2026?",
                 series="bitcoin", open_time=t - DAY, close_time=t + 90 * DAY)
          for level in (25_000, 30_000)]
    data = MarketData(make_store(tmp_path / "pm.db", ms, [PricePoint(ms[0].id, t, .10), PricePoint(ms[1].id, t, .20)]))
    answer = Pipeline(data).ask("Will Bitcoin be below $27,500 on December 31, 2026?", t)
    assert answer.case == "structural" and .10 <= answer.p <= .20
    assert "Related estimate only." in answer.how and "on that date." in answer.how
    assert any("Rule mismatch" in warning for warning in answer.warnings)
    assert all(row.rule_match == "mismatch" for row in answer.inputs if row.role == "used")


def test_api_prompts_for_one_question_and_accepts_combined_event_questions(tmp_path):
    cfg = load_config()
    cfg.pm_db = fixture_store(tmp_path / "pm.db")
    cfg.no_llm = True
    client = TestClient(create_app(cfg))
    g = golden()
    by_id = {q["id"]: q["question"] for q in g["questions"]}
    response = client.post("/api/ask", json={"question": f"{by_id['g07']} {by_id['g01']}", "as_of": g["as_of"]})
    assert response.status_code == 422
    assert response.json()["detail"].startswith("Ask one question at a time")
    joint = client.post("/api/ask", json={"question": by_id["g11"], "as_of": g["as_of"]})
    assert joint.status_code == 200 and joint.json()["selected"] == "logic"
