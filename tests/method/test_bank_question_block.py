"""M2-S3: ``tasks.question_block(task)`` is the exact ForecastRecord.question of a task, in every mode and relation."""

import json
from pathlib import Path

import pytest

from implied.live.collect import kalshi_scope
from implied.method.bank import families, kalshi_live, tasks
from implied.method.bank.tasks import FORECAST, HIDDEN_PRICE, STALE_ANCHOR
from implied.method.schema import Question

FX = json.loads((Path(__file__).parent / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF, BANK = FX["as_of"], "20261212T060000Z"


def _rows():
    scope, rows, events = kalshi_scope(FX["series"]), {}, {}
    for p in FX["pages"]:
        r, e, _ = kalshi_live.rows_from_page(p, scope, AS_OF, "p.json", "SHA")
        rows.update({x["ticker"]: x for x in r})
        events.update(e)
    return rows, families.families_of(events)


ROWS, FAMS = _rows()


def build(ticker, mode):
    r = ROWS[ticker]
    anchor = {"k_days": 3, "price": 0.37, "ts": AS_OF - 3 * 86400, "source": "mid"} if mode == STALE_ANCHOR else None
    return tasks.build_task(r, mode, AS_OF, BANK, family=FAMS.get(r["event_ticker"]), anchor=anchor)[0]


@pytest.mark.parametrize("mode", tasks.MODES)
@pytest.mark.parametrize("ticker", sorted(ROWS))
def test_question_block_parses_as_the_record_question(ticker, mode):
    task = build(ticker, mode)
    block = tasks.question_block(task)
    q = Question.model_validate(block)  # extra fields are forbidden, so this is the exact field set
    assert block == q.model_dump(mode="json")  # nothing missing: the schema adds no default
    assert block == tasks.question_block(task.agent_view()) == tasks.question_block(json.loads(json.dumps(task.agent_view())))
    assert q.question_id == task.market_id and q.market_ticker == ticker and q.text == task.question.text
    assert q.deadline == task.question.deadline and q.edge_cases == task.question.edge_cases


def test_numeric_ladder_keys_are_the_strikes_not_positions():
    b = {t: tasks.question_block(build(t, FORECAST)) for t in ("KXECONY-27-T2", "KXECONY-27-T25", "KXECONY-27-T3")}
    assert [x["family_relation"]["ladder"]["order_key"] for x in b.values()] == [2.0, 2.5, 3.0]
    assert {x["family_relation"]["ladder"]["monotone"] for x in b.values()} == {"nonincreasing"}
    assert {x["family_id"] for x in b.values()} == {"kalshi-family:KXECONY-27"}
    # a rung that closes does not move the others' keys (positions would move)
    ev = {"event_ticker": "KXECONY-27", "markets": [
        {"ticker": t, "strike_type": "greater", "floor_strike": s, "yes_sub_title": t}
        for t, s in (("KXECONY-27-T25", 2.5), ("KXECONY-27-T3", 3.0))]}
    row = ROWS["KXECONY-27-T3"]
    later = tasks.build_task(row, FORECAST, AS_OF, BANK, family=families.family_of(ev))[0]
    assert later.family.position == 1 and build("KXECONY-27-T3", FORECAST).family.position == 2
    assert tasks.question_block(later)["family_relation"]["ladder"]["order_key"] == 3.0


def test_date_ladder_keys_are_ordinal_days_and_exclusive_sets_claim_no_size():
    a, b = (tasks.question_block(build(t, HIDDEN_PRICE)) for t in ("KXSCIZ-30-28", "KXSCIZ-30-30"))
    la, lb = a["family_relation"]["ladder"], b["family_relation"]["ladder"]
    assert la["monotone"] == lb["monotone"] == "nondecreasing"
    assert lb["order_key"] - la["order_key"] == 731  # 2028-01-01 to 2030-01-01
    x = tasks.question_block(build("KXPOLX-27-AL", STALE_ANCHOR))["family_relation"]
    assert x["ladder"] is None and x["exclusive"] == {"group": "default", "exhaustive": False, "n_outcomes": None}


def test_no_relation_when_it_cannot_be_derived():
    other = tasks.question_block(build("KXPOLV-27-SEC", FORECAST))  # relation "other"
    assert other["family_id"] == "kalshi-family:KXPOLV-27" and other["family_relation"] is None
    single = tasks.question_block(build("KXPOLW-28", FORECAST))
    assert single["family_id"] is None and single["family_relation"] is None
    view = build("KXECONY-27-T3", FORECAST).agent_view()
    del view["family"]["strikes"]  # a bank-v0.2 task: no strikes, so no invented order key
    tasks.Task(**{"visible_price": None, "anchor": None, "family": None, "horizon_days": None, **view})
    assert tasks.question_block(view)["family_relation"] is None


def test_question_block_needs_a_deadline():
    view = build("KXPOLW-28", FORECAST).agent_view()
    view["question"] = {**view["question"], "deadline": None}
    assert tasks.question_block(view)["deadline"] == view["question"]["close_time"]
    view["question"].update(close_time=None, expiration_time=None)
    with pytest.raises(ValueError):
        tasks.question_block(view)
