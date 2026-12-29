"""No-model tests for the v4 contract fields and deterministic estimators."""

from dataclasses import asdict
from math import log, sqrt

import numpy as np
import pytest

from implied.context.v4 import (
    OTHER, OTHER_LEVEL_OTHER_DEADLINE, SAME_DEADLINE_OTHER_LEVEL, SAME_Q_OTHER_DEADLINE, SIBLING,
    ClueContext, Contract, Deadline, MarketContext, MarketShape, PriceHistory, build_context, deadline_for,
    market_shape, partition_roster, relation_type, render, summarize_rules,
)
from implied.data.models import to_ts
from implied.data.store import MarketStore
from implied.forecaster.world import DAY, LeakError, PriceCache, View
from implied.frameworks import combined, deadline_by, deadline_on, forecast, ladder, partition
from scripts.signal_test.framework_oracle import best_framework, load_contracts, route_frameworks

AS_OF = to_ts("2026-06-15")


@pytest.mark.parametrize(("title", "rules", "opened", "close", "expected", "source", "mismatch"), [
    ("Will X happen by December 31?", "", "2026-06-01", "2027-01-01", "2026-12-31", "title", False),
    ("Gold hit $5,300 by end of June?", "", "2026-01-15", "2026-06-30", "2026-06-30", "title", False),
    ("NVIDIA largest on July 31?", "", "2026-06-24", None, "2026-07-31", "title", False),
    ("New product before 2027?", "", "2026-01-01", "2027-01-01", "2026-12-31", "title", False),
    ("Will X happen by November 1st, 2026?", "", "2026-01-01", None, "2026-11-01", "title", False),
    ("Will X happen before 2026-07-31?", "", "2026-01-01", None, "2026-07-30", "title", False),
    ("Will X end by 07/04/2026?", "", "2026-01-01", None, "2026-07-04", "title", False),
    ("Will Trump and Putin meet next in China?",
     "This market will resolve according to the location of the next meeting between Donald Trump and Vladimir "
     "Putin between September 30 and June 30, 2026, 11:59 PM ET.",
     "2025-09-30", "2026-06-30", "2026-06-30", "rules", False),
    ("Will Trump and Putin meet next in China?",
     "This market will resolve according to the location of the next meeting between market creation "
     "and December 31, 2026, 11:59 PM ET.",
     "2026-05-26", "2027-01-01", "2026-12-31", "rules", False),
    ("Will X happen by January 31?", "This market resolves to Yes if X happens by January 31, 2027.",
     "2026-01-02", "2027-01-01", "2027-01-31", "title", True),
    ("Will candidate A win the 2026 election?",
     "Elections are scheduled for May 31, 2026, and a runoff on June 21, 2026. "
     'If the results are not known by December 31, 2026, this market will resolve to "Other".',
     "2025-12-01", "2026-06-21", "2026-06-21", "rules", False),
    ("Token FDV after launch?", "The relative time is 24 hours after launch.",
     "2026-01-01", "2026-12-31", "2026-12-31", "close_time", False),
])
def test_twelve_fixed_deadlines(title, rules, opened, close, expected, source, mismatch):
    contract = Contract("id", title, rules, open_time=to_ts(opened), close_time=to_ts(close) if close else None)
    actual = deadline_for(contract, AS_OF)
    assert actual == Deadline(expected, source, (to_ts(expected) - AS_OF) // DAY, mismatch)


def test_rules_summary_keeps_opening_date_threshold_and_no_if():
    rules = ('The U.S. agency reports the estimate. This sentence adds context. It is checked on July 31. '
             'The estimate must be above $1.25B. It resolves to "No" if reporting stops.')
    summary, truncated = summarize_rules(rules)
    assert summary == ('The U.S. agency reports the estimate. It is checked on July 31. '
                       'The estimate must be above $1.25B. It resolves to "No" if reporting stops.')
    assert not truncated
    summary, truncated = summarize_rules(rules + " A " + "long " * 100 + "threshold applies.")
    assert truncated and len(summary) <= 300 and summary.endswith("…")


def _target(days, kind):
    return MarketContext("target", "Target", Deadline("2026-07-31", "title", days, False), "", False, kind)


def _clue(mid, p, relation, *, days=23, kind="HIT", level=None, direction="hit-high"):
    return ClueContext(mid, mid, Deadline("2026-12-31", "title", days, False), "", False, kind,
                       1.0, relation, "gold <level>", level, direction, "$", PriceHistory(p, None, None))


def _gold(level):
    return MarketShape("gold <level>", level, "hit-high", "$", "gold question", None, None, "gold")


def test_deadline_on_nvidia_and_cap():
    clue = _clue("nvidia-dec", 0.595, SAME_Q_OTHER_DEADLINE, days=176, kind="ON_DATE")
    actual = deadline_on(_target(23, "ON_DATE"), [clue])
    assert actual.probability == pytest.approx(0.7434747706)
    assert actual.explanation["factor"] == pytest.approx(sqrt(176 / 23))
    assert deadline_on(_target(1, "ON_DATE"), [clue]).explanation["factor"] == 4
    assert deadline_on(_target(0, "ON_DATE"), [clue]).probability is None


def test_by_duration_and_one_nearest_clue_on_each_side():
    short = _clue("short", 0.2, SAME_Q_OTHER_DEADLINE, days=10, kind="BY_DATE")
    long = _clue("long", 0.36, SAME_Q_OTHER_DEADLINE, days=40, kind="BY_DATE")
    farther = _clue("farther", 0.99, SAME_Q_OTHER_DEADLINE, days=5, kind="BY_DATE")
    target = _target(20, "BY_DATE")
    assert deadline_by(target, [short]).probability == pytest.approx(0.36)
    actual = deadline_by(target, [short, long, farther])
    expected_odds = sqrt((0.36 / 0.64) * (0.20 / 0.80))
    assert actual.probability == pytest.approx(expected_odds / (1 + expected_odds))
    assert actual.explanation["clues"] == ["short", "long"]


def test_ladder_removes_flat_floor_and_caps_extrapolation():
    inputs = [_clue(str(x), p, SAME_DEADLINE_OTHER_LEVEL, level=x)
              for x, p in [(100, 0.8), (200, 0.5), (400, 0.06), (800, 0.05)]]
    inside = ladder(_gold(sqrt(100 * 200)), inputs)
    assert inside.probability == pytest.approx(2 / 3)
    outside = ladder(_gold(1600), inputs)
    assert outside.probability == pytest.approx(0.20)
    assert outside.explanation["floor_removed"] == 2
    assert outside.explanation["logit_step_cap"] == pytest.approx(log(4))


def test_ladder_pools_a_monotonicity_violation():
    inputs = [_clue("first", 0.2, SAME_DEADLINE_OTHER_LEVEL, level=100),
              _clue("second", 0.8, SAME_DEADLINE_OTHER_LEVEL, level=200)]
    assert ladder(_gold(150), inputs).probability == pytest.approx(0.5)


def test_partition_requires_the_full_roster_and_renormalizes_over_one():
    roster = frozenset({"a", "b"})
    a, b = _clue("a", 0.7, SIBLING), _clue("b", 0.5, SIBLING)
    actual = partition(roster, [a, b])
    assert actual.probability == 0.01
    assert actual.explanation["renormalized"] and actual.explanation["sibling_sum"] == pytest.approx(1.2)
    assert partition(roster, [a]).explanation["missing"] == ["b"]
    assert partition(roster, [a]).probability is None
    assert partition(frozenset({"b"}), [b]).probability == pytest.approx(0.5)


def test_combined_transfers_each_rung_before_fitting():
    inputs = [_clue("low", 0.75, OTHER_LEVEL_OTHER_DEADLINE, days=40, level=100),
              _clue("high", 0.36, OTHER_LEVEL_OTHER_DEADLINE, days=40, level=200)]
    actual = combined(_target(20, "HIT"), _gold(sqrt(100 * 200)), inputs)
    assert actual.probability == pytest.approx(1 / 3)
    assert actual.explanation["transferred"] == pytest.approx({"low": 0.50, "high": 0.20})
    assert actual.explanation["experimental"]
    direct = _clue("direct", 0.3, SAME_DEADLINE_OTHER_LEVEL, level=250)
    assert combined(_target(20, "HIT"), _gold(150), [*inputs, direct]).probability is None


def test_shared_event_is_insufficient_for_siblings():
    first = Contract("one", "Will A attend by December 31, 2026?", 'This market resolves to "Yes" if A attends.', "talks")
    second = Contract("two", "Will B attend by December 31, 2026?", 'This market resolves to "Yes" if B attends.', "talks")
    assert not partition_roster(first, deadline_for(first, AS_OF), [first, second], AS_OF)
    rules = 'This market will resolve according to the winner of the election. If a different candidate wins, it resolves to "Other".'
    first = Contract("one", "Will A win on December 31, 2026?", rules, "election")
    second = Contract("two", "Will B win on December 31, 2026?", rules, "election")
    other = Contract("other", "Will another candidate win on December 31, 2026?", rules, "election")
    assert partition_roster(first, deadline_for(first, AS_OF), [first, second, other], AS_OF) == {"two", "other"}
    assert not partition_roster(first, deadline_for(first, AS_OF), [first, second], AS_OF)


def test_same_deadline_and_underlying_keep_distinct_levels():
    target = Contract("target", "Will Gold hit $250 by December 31, 2026?")
    rung = Contract("rung", "Will Gold hit $500 by December 31, 2026?")
    assert market_shape(rung).threshold == 500
    relation = relation_type(target, deadline_for(target, AS_OF), rung, deadline_for(rung, AS_OF))
    assert relation == SAME_DEADLINE_OTHER_LEVEL


def test_router_uses_other_event_folds_while_oracle_uses_the_task_truth():
    raw = {"F-DEADLINE-BY": np.array([0.12, 0.12, np.nan]),
           "F-DEADLINE-ON": np.array([0.8, 0.8, np.nan]),
           "F-LADDER": np.full(3, np.nan), "F-PARTITION": np.full(3, np.nan), "F-COMBINED": np.full(3, np.nan)}
    b = np.full(3, 0.5)
    truth = np.array([0.1, 0.9, 0.2])
    folds = np.array([0, 1, 0])
    routed, choice, _ = route_frameworks(raw, truth, b, folds)
    np.testing.assert_array_equal(choice, ["F-DEADLINE-ON", "F-DEADLINE-BY", "V"])
    np.testing.assert_allclose(routed, [0.8, 0.12, 0.5])
    oracle, _ = best_framework(raw, truth)
    np.testing.assert_allclose(oracle, [0.12, 0.8, np.nan], equal_nan=True)


def test_no_look_ahead_from_future_prices_or_market_snapshot_columns():
    store = MarketStore()
    store.conn.executemany(
        "INSERT INTO markets (id, venue, title, rules, open_time, last_price) VALUES (?, 'polymarket', ?, '', ?, ?)",
        [("target", "Will Gold hit (HIGH) $250 by December 31?", AS_OF - DAY, 0.9),
         ("clue", "Will Gold hit (HIGH) $250 by July 31?", AS_OF - 40 * DAY, 0.8),
         ("silver", "Will Silver hit (HIGH) $250 by July 31?", AS_OF - DAY, 0.7)],
    )
    store.conn.executemany("INSERT INTO prices (market_id, ts, price) VALUES (?, ?, ?)", [
        ("target", AS_OF, 0.99), ("clue", AS_OF, 0.3), ("clue", AS_OF - 7 * DAY, 0.2),
        ("clue", AS_OF - 30 * DAY, 0.1), ("silver", AS_OF, 0.4),
    ])

    def compute():
        contracts, _, _ = load_contracts(store)
        view = View(PriceCache(store), AS_OF, target_id="target")
        context = build_context(view, contracts["target"], [(contracts["clue"], 0.4), (contracts["silver"], 0.1)])
        return context, forecast(context.target, market_shape(contracts["target"]), context.clues, frozenset())

    before = compute()
    store.conn.execute("INSERT INTO prices (market_id, ts, price) VALUES (?, ?, ?)", ("clue", AS_OF + DAY, 0.99))
    store.conn.execute("UPDATE markets SET last_price=0.01, bid=0.02, ask=0.03, volume=888, outcome=1, resolve_time=?, raw='{}'",
                       (AS_OF + DAY,))
    assert compute() == before
    context, results = before
    assert results["F-DEADLINE-BY"].probability is not None
    assert list(asdict(context)["target"]) == ["market_id", "title", "deadline", "rules_summary", "rules_truncated", "market_type"]
    assert [clue.relation for clue in context.clues] == [SAME_Q_OTHER_DEADLINE, OTHER]
    assert context.clues[0].history == PriceHistory(0.3, 0.2, 0.1)
    assert context.clues[1].history == PriceHistory(0.4, None, None)
    assert context.clues[0].liquidity is None and "0.99" not in render(context)
    with pytest.raises(LeakError):
        View(PriceCache(store), AS_OF, target_id="target").price("target")
    with pytest.raises(LeakError):
        View(PriceCache(store), AS_OF).price("clue", AS_OF + DAY)
    store.close()
