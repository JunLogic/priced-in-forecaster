"""As-of-safe Kalshi metadata: deadlines, closure, eligibility and volume (planted database, no network)."""

import json
import pickle
import sqlite3
from datetime import date

import numpy as np
import pytest

from implied.data.kalshi_closure import ClosureOracle
from implied.data.kalshi_deadlines import kalshi_deadline, stated_deadline, ticker_date
from implied.data.kalshi_world import CLOSURE_COLUMNS, SEAL_TS, KalshiView, _open_source, load_kalshi_world
from implied.data.models import to_ts
from implied.data.store import MarketStore
from implied.forecaster.synthetic import make_event_universe
from implied.forecaster.tasks import ForecastTask, TaskBuilder, build_context
from implied.forecaster.world import DAY, LeakError, World

OPENED = to_ts("2026-09-01")
WINDOW = ("2026-09-15", "2026-11-30")
HORIZON = 7
KNOWN_UNTIL = to_ts("2026-11-05")  # the variants below agree on everything up to here
PAST_CLOSE = to_ts("2026-10-10") + 12 * 3600  # GONE closed here, in every variant

EARLY, LATER, GONE, OTHER, UNDATED = ("kalshi:KXW-26-JAN", "kalshi:KXW-26-MAR", "kalshi:KXW-26-OLD",
                                      "kalshi:KXR-26DEC31-T5", "kalshi:KXN-OPEN-X")

# Each variant rewrites only what is learned after KNOWN_UNTIL about EARLY: its close_time, how long its price
# rows go on, and its lifetime volume.
VARIANTS = {
    "closed_nov_6": dict(close=to_ts("2026-11-06"), last=to_ts("2026-11-06"), volume=6_000.0),
    "closed_nov_20": dict(close=to_ts("2026-11-20"), last=to_ts("2026-11-20"), volume=7e8),
    "closed_in_december": dict(close=SEAL_TS + 40 * DAY, last=SEAL_TS - DAY, volume=None),
    "scheduled_2027": dict(close=to_ts("2027-01-01"), last=SEAL_TS - DAY, volume=3.0),
}


def rows(first, last, price, volume=100.0):
    return [(t, price + 0.001 * ((t // DAY) % 40), volume) for t in range(first + 5 * 3600, last + 5 * 3600 + 1, DAY)]


def build_db(path, close, last, volume):
    MarketStore(path).close()
    c = sqlite3.connect(path)
    for col in ("series_ticker TEXT", "event_ticker TEXT"):
        c.execute(f"ALTER TABLE markets ADD COLUMN {col}")
    c.execute("CREATE TABLE kalshi_series (series_ticker TEXT PRIMARY KEY, scope TEXT)")
    c.executemany("INSERT INTO kalshi_series VALUES (?, 'core')", [("KXW",), ("KXR",), ("KXN",)])
    markets = [
        (EARLY, "KXW-26", "KXW", "Will the widget bill pass before Jan 1, 2027?", close, volume),
        (LATER, "KXW-26", "KXW", "Will the widget bill pass before Mar 1, 2027?", to_ts("2027-03-01"), 5.0),
        (GONE, "KXW-26", "KXW", "Will the widget bill pass before Dec 1, 2026?", PAST_CLOSE, 5e6),
        (OTHER, "KXR-26DEC31", "KXR", "Widget rate above 5 percent?", to_ts("2027-01-01"), 5.0),
        (UNDATED, "KXN-OPEN", "KXN", "Will a widget ever fly?", to_ts("2027-01-01"), 5.0),
    ]
    for mid, event, series, title, closes, lifetime in markets:
        raw = {"event_title": "Widget questions", "expected_expiration_time": "2026-09-30T00:00:00Z"}
        c.execute("INSERT INTO markets (id, venue, title, rules, category, open_time, close_time, volume, series, raw, "
                  "series_ticker, event_ticker) VALUES (?, 'kalshi', ?, 'Resolves Yes if it happens.', 'politics', ?, "
                  "?, ?, ?, ?, ?, ?)", (mid, title, OPENED, closes, lifetime, event, json.dumps(raw), series, event))
    prices = [(EARLY, *r) for r in rows(OPENED, last, 0.30)]
    prices += [(LATER, *r) for r in rows(OPENED, SEAL_TS - DAY, 0.50)]
    prices += [(GONE, *r) for r in rows(OPENED, to_ts("2026-10-10"), 0.40)]
    prices += [(OTHER, *r) for r in rows(OPENED, SEAL_TS - DAY, 0.60, volume=10.0)]
    prices += [(UNDATED, *r) for r in rows(OPENED, SEAL_TS - DAY, 0.20)]
    c.executemany("INSERT INTO prices (market_id, ts, price, volume) VALUES (?, ?, ?, ?)", prices)
    c.commit()
    c.close()
    return path


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    d = tmp_path_factory.mktemp("asof")
    return {name: load_kalshi_world(build_db(d / f"{name}.db", **v), window=WINDOW) for name, v in VARIANTS.items()}


@pytest.fixture(scope="module")
def world(worlds):
    return worlds["closed_nov_20"]


def decisions(w, min_cum_volume=None):
    """Every as-of eligibility decision the builder can take up to KNOWN_UNTIL (the truth at t + h aside)."""
    out = {}
    for m in w.index.markets:
        bounds = w.task_bounds(m, HORIZON, 3.0, 14)
        for t in range(OPENED, KNOWN_UNTIL + 1, DAY):
            p = w.cache.at(m.id, t)
            out[m.id, t] = bool(bounds and bounds[0] <= t <= bounds[1] and w.task_open(m.id, t)
                                and p is not None and 0.03 <= p <= 0.97
                                and (min_cum_volume is None or w.cumulative_volume(m.id, t) >= min_cum_volume))
    return out


def all_tasks(w, **kw):
    """Enough draws to take every eligible (market, day) whose truth day is not after KNOWN_UNTIL."""
    return TaskBuilder(w, seed=11).build(10_000, end=KNOWN_UNTIL, whole_days=True, max_attempts_factor=1, **kw)


def contexts(w):
    out = []
    for t in range(to_ts("2026-09-20"), KNOWN_UNTIL + 1, 3 * DAY):
        for mid in sorted(w.markets):
            if w.cache.at(mid, t) is None or not w.task_open(mid, t):
                continue
            for mode in ("masked", "forecast"):
                ctx = build_context(w, ForecastTask("t", mid, t, HORIZON, mode, "siblings"))
                out.append((ctx.render(), [c.market_id for c in ctx.candidates]))
    return out


# --------------------------------------------------------------------- a. nothing learned later changes anything
@pytest.mark.parametrize("min_volume", [None, 5_000.0])
def test_later_close_time_last_price_and_lifetime_volume_change_nothing(worlds, min_volume):
    first, *rest = worlds.values()
    tasks = [t.to_json() for t in all_tasks(first, min_cum_volume=min_volume)]
    base = decisions(first, min_volume)
    assert any(mid == EARLY for mid, t in (k for k, v in base.items() if v))
    assert any(EARLY in t for t in tasks)
    for w in rest:
        assert decisions(w, min_volume) == base
        assert [t.to_json() for t in all_tasks(w, min_cum_volume=min_volume)] == tasks


def test_later_close_time_last_price_and_lifetime_volume_change_no_context(worlds):
    first, *rest = worlds.values()
    base = contexts(first)
    assert any(EARLY in ids for _, ids in base)
    for w in rest:
        assert contexts(w) == base


def test_the_old_last_price_rule_would_have_differed(worlds):
    """Positive control for (a): the base class bounds, applied to these worlds, do move with the future."""
    ends = {World.task_bounds(w, w.markets[EARLY], HORIZON, 3.0, 14)[1] for w in worlds.values()}
    assert len(ends) > 1
    assert {w.task_bounds(w.markets[EARLY], HORIZON, 3.0, 14)[1] for w in worlds.values()} == {
        to_ts("2026-12-31") - 10 * DAY}


def test_builder_takes_exactly_the_eligible_days_with_a_truth(world):
    taken = {(t.target_id, t.as_of) for t in all_tasks(world)}
    expected = {(mid, t) for (mid, t), ok in decisions(world).items()
                if ok and t <= KNOWN_UNTIL - HORIZON * DAY
                and world.cache.at(mid, t + HORIZON * DAY, max_age=2 * DAY) is not None}
    assert taken == expected and taken
    assert not any(mid == UNDATED for mid, _ in taken)  # no stated deadline, no tasks
    assert not any(mid == GONE and t >= PAST_CLOSE for mid, t in taken)


def test_deadline_sets_the_last_as_of(world):
    latest = max(t.as_of for t in TaskBuilder(world, seed=0).build(10_000, whole_days=True, max_attempts_factor=1,
                                                                     market_filter=lambda m: m.id == GONE))
    assert latest < PAST_CLOSE  # closed long before its stated deadline of 30 November
    bounds = world.task_bounds(world.markets[GONE], HORIZON, 3.0, 14)
    assert bounds[1] == to_ts("2026-11-30") - 10 * DAY
    assert world.task_bounds(world.markets[UNDATED], HORIZON, 3.0, 14) is None


def test_volume_filter_uses_volume_up_to_the_task_date(world):
    # OTHER trades 10 a day from 1 September: 500 contracts are reached with the 50th candle
    reached = OPENED + 49 * DAY + 5 * 3600
    assert world.cumulative_volume(OTHER, reached - 1) == 490.0 and world.cumulative_volume(OTHER, reached) == 500.0
    days = {t.as_of for t in all_tasks(world, min_cum_volume=500.0, market_filter=lambda m: m.id == OTHER)}
    assert days and min(days) == OPENED + 50 * DAY
    assert all_tasks(world, min_cum_volume=1e9) == []  # EARLY's lifetime 7e8 and GONE's 5e6 count for nothing


def test_worlds_without_as_of_volume_refuse_the_filter():
    w = World(make_event_universe(seed=1))
    assert TaskBuilder(w, seed=0).build(3)
    with pytest.raises(NotImplementedError):
        TaskBuilder(w, seed=0).build(3, min_cum_volume=1.0)


# ----------------------------------------------------------------------------------------------- b. closed_by
def test_a_close_after_the_as_of_is_never_revealed(tmp_path):
    as_of = to_ts("2026-10-20")
    planted = [as_of + 1, as_of + DAY, as_of + 20 * DAY, SEAL_TS - 1, SEAL_TS, SEAL_TS + 90 * DAY, None]
    rng = np.random.default_rng(0)
    asks = sorted({as_of, as_of - 1, OPENED, 0, *range(OPENED, as_of, DAY), *rng.integers(0, as_of, 500).tolist()})
    seen = []
    for i, close in enumerate(planted):
        w = load_kalshi_world(build_db(tmp_path / f"{i}.db", close=close, last=SEAL_TS - DAY, volume=1.0), window=WINDOW)
        view = ForecastTask("t", LATER, as_of, HORIZON, "masked", "siblings").view(w)
        assert isinstance(view, KalshiView)
        answers = [view.closed_by(EARLY, t) for t in asks] + [view.closed_by(EARLY)]
        answers += [view.earlier(t).closed_by(EARLY) for t in asks[-50:]]
        assert all(a is False for a in answers)
        state = (answers, [m.id for m in w.store.markets_open_at(as_of)], w.index.siblings(LATER, as_of),
                 w.index.open_mask(as_of).tolist(), w.index.search("widget bill", as_of))
        seen.append(state)
        for later in (as_of + 1, as_of + DAY, SEAL_TS + 99 * DAY):
            with pytest.raises(LeakError):
                view.closed_by(EARLY, later)
            assert view.earlier(later).as_of == as_of  # earlier() cannot move forward
            with pytest.raises(LeakError):
                view.earlier(as_of - DAY).closed_by(EARLY, as_of)
    assert all(s == seen[0] for s in seen)


def test_a_close_before_the_as_of_is_true_from_that_instant(world):
    as_of = to_ts("2026-10-13")
    view = ForecastTask("t", LATER, as_of, HORIZON, "masked", "siblings").view(world)
    assert view.closed_by(GONE) is True and view.closed_by(GONE, PAST_CLOSE) is True
    assert view.closed_by(GONE, PAST_CLOSE - 1) is False and view.closed_by("kalshi:NOPE") is False
    assert all(view.closed_by(GONE, t) is (t >= PAST_CLOSE) for t in range(OPENED, as_of, 3600))
    assert world.cache.at(GONE, as_of) is not None  # it still has a fresh price, and is nevertheless not open
    for t, listed in ((PAST_CLOSE - 1, True), (PAST_CLOSE, False), (as_of, False)):
        assert (GONE in [m.id for m in world.store.markets_open_at(t)]) is listed
        assert (GONE in world.index.siblings(LATER, t)) is listed
        assert (GONE in [m for m, _ in world.index.search("widget bill pass", t)]) is listed
    ctx = build_context(world, ForecastTask("t", LATER, as_of, HORIZON, "masked", "siblings"))
    assert GONE not in ctx.allowed_ids and EARLY in ctx.allowed_ids


def test_closed_by_refuses_hidden_markets(world):
    task = ForecastTask("t", LATER, to_ts("2026-10-20"), HORIZON, "masked", "hidden-event", hidden=[GONE])
    for mid in (LATER, GONE):
        with pytest.raises(LeakError):
            task.view(world).closed_by(mid)


def test_the_oracle_hands_out_no_close_time(world):
    oracle = world.store.closures
    assert [n for n in dir(oracle) if not n.startswith("_")] == ["closed_by", "masker"]
    mask = oracle.masker([GONE, EARLY, LATER])(to_ts("2026-10-20"))
    assert mask.dtype == bool and mask.tolist() == [True, False, False]
    assert str(PAST_CLOSE) not in repr(oracle) + str(oracle)
    assert not hasattr(oracle, "__dict__")
    for holder in (oracle, oracle.masker([GONE])):
        with pytest.raises(TypeError):
            pickle.dumps(holder)
    held = oracle._ClosureOracle__times  # reached only by naming the private attribute
    assert held[GONE] == PAST_CLOSE and all(t < SEAL_TS for t in held.values()) and LATER not in held
    assert all(m.close_time is None for m in world.markets.values())
    assert ClosureOracle({"a": SEAL_TS}, SEAL_TS).closed_by("a", 2**40) is False


def test_the_closure_connection_reads_only_id_and_close_time(tmp_path):
    src = _open_source(build_db(tmp_path / "c.db", **VARIANTS["closed_nov_6"]), CLOSURE_COLUMNS)
    assert src.execute("SELECT id, close_time FROM markets").fetchall()
    for q in ("SELECT outcome FROM markets", "SELECT volume FROM markets", "SELECT title FROM markets",
              "SELECT ts FROM prices"):
        with pytest.raises(sqlite3.DatabaseError, match="prohibited|not authorized"):
            src.execute(q).fetchall()
    src.close()


# ----------------------------------------------------------------------------------------------- deadlines
@pytest.mark.parametrize("title, rules, event, expected, source", [
    ("Will it open before Nov 22, 2026?", "", "KXB-27", "2026-11-21", "title"),
    ("Will it happen before 2027?", "", "KXB-30", "2026-12-31", "title"),
    ("Rain in Chicago in Nov 2026?", "", "KXR-26NOV", "2026-11-30", "title"),
    ("Above 3 by Nov 30, 2026?", "If it is above 3 on any day between Nov 1, 2026 and Nov 30, 2026, then Yes.",
     "KXY-26NOV30L", "2026-11-30", "title"),
    ("Will the widget share top 5%? this week", "If it is above 5% for the week of Oct 5, 2026, then Yes.",
     "KXS-26OCT12", "2026-10-11", "rules"),
    ("Will Ann be minister?", "If Ann takes office after Issuance and before Oct 27, 2027 (ET), then Yes.",
     "KXM-26OCT27", "2027-10-26", "rules"),
    ("Will Spend for October 2026 be above 100?", "For example, values for August are recorded on September 7th.",
     "KXC-26NOV07", "2026-11-07", "ticker_release"),  # a figure for a period, released after it
    ("Will Co report above 815 customers in Q1 2027?", "", "KXZ-26NOVCUST", "2026-11-30", "ticker"),  # fiscal quarter
    ("Will Co report above 300000 deliveries in Q1 2027?", "", "KXT-27APRDEL", "2027-04-30", "ticker_release"),
    ("Will Co deliver above 300000 cars in Q1 2027?", "", "KXT-27APRDEL", "2027-03-31", "title"),
    ("Will output in 2026 be above 5?", "", "KXO-27MAR31", "2026-12-31", "title"),
    ("Will the bank hike at the December 2026 meeting?", "", "KXD-26DEC17", "2026-12-17", "ticker"),
    ("Will the bank hike at the September meeting?", "", "KXD-26SEP24", "2026-09-24", "ticker"),
    ("Will CPI rise more than 0.5% in December?", "", "KXI-26DEC", "2026-12-31", "title"),
    ("Who is top on Sep 11 at 10:00 AM ET?", "", "KXA-26SEP11", "2026-09-11", "title"),
    ("Will the party win the Lt. Gov race?", "Sworn in for the term beginning in 2027.", "KXL-26", "2026-12-31",
     "ticker"),
    ("Who will win the 2026 Brazilian presidential election?", "", "KXV-BRPRES26", "2026-12-31", "election_year"),
    ("Will a widget ever fly?", "Resolves Yes if it flies.", "KXN-OPEN", None, None),
])
def test_deadline_wording(title, rules, event, expected, source):
    got, got_source = stated_deadline(title, rules, event, to_ts("2026-08-15"))
    assert (got and got.isoformat(), got_source) == (expected, source)


def test_ticker_codes_and_days_from_as_of():
    assert ticker_date("KXS-26DEC31") == (date(2026, 12, 31), "day")
    assert ticker_date("KXS-27APRSEATS") == (date(2027, 4, 30), "month")
    assert ticker_date("KXS-26OCT3017") == (date(2026, 10, 30), "day")
    assert ticker_date("SENATETX-26") == (date(2026, 12, 31), "year")
    assert ticker_date("KXS-BRPRES26") == (None, None) and ticker_date("KXS") == (None, None)
    d = kalshi_deadline("Will it pass before Jan 1, 2027?", "", "KXP-26", OPENED, to_ts("2026-12-01") - 10 * DAY)
    assert (d.date, d.source, d.days) == ("2026-12-31", "title", 40)
    assert kalshi_deadline("?", "", "KXP", OPENED, OPENED).date is None


def test_world_deadline_ignores_close_and_expected_expiration(world):
    d = world.deadline(GONE, to_ts("2026-10-01"))
    assert (d.date, d.source, d.days) == ("2026-11-30", "title", 60)
    assert world.deadline(OTHER, OPENED).source == "ticker"
    assert world.deadline(UNDATED, OPENED).date is None  # not the planted close_time or expected_expiration_time


# ------------------------------------------------------------------------- PR 3b: "report ... in <period>" releases
# Real October-window titles; the first sentence of the rules where it matters.
@pytest.mark.parametrize("title, rules, event, expected, period", [
    ("Will CoreWeave, Inc. report Above 54 data centers in Q3 2026?",
     "If CoreWeave, Inc. reports Above 54 data centers in Q3 2026, then the market resolves to Yes.",
     "KXCRWV-26NOVCENTERS", "2026-11-30", "2026-09-30"),
    ("Will Tesla Inc. report Above 440000 total deliveries in Q3 2026?",
     "If Tesla Inc. reports Above 440000 total deliveries in Q3 2026, then the market resolves to Yes.",
     "KXTSLA-26OCTDELIV", "2026-10-31", "2026-09-30"),
    ("Will Saudi Arabia’s crude oil production in September 2026 be above 4.0 million bpd? — Above 4.0 million bpd",
     "If OPEC reports that Saudi Arabia’s crude oil production in September 2026 was above 4.0 million bpd, then the "
     "market resolves to Yes.", "KXSAUDICRUDE-26OCT13", "2026-10-13", "2026-09-30"),
    ("Will Video Games Ad Spend for October 2026 be above 100? — Above 100",
     "If the Carbon Arc Video Games Ad Spend (October 2026) for October 2026 is above 100, then the market resolves "
     "to Yes.", "KXVIDEOGAMESADS-26NOV06", "2026-11-06", "2026-10-31"),
    ("Will Peacock App Downloads for October 2026 be above 100 ? — Above 100",
     "If the Carbon Arc Peacock App Downloads (October 2026) for October 2026 is above 100 , then the market resolves "
     "to Yes.", "KXPEACOCKAPP-26NOV08", "2026-11-08", "2026-10-31"),
    ("Will Amazon Credit Card Spend for October 2026 be above 103 ? — Above 103",
     "If the Carbon Arc Amazon Credit Card Spend (October 2026) for October 2026 is above 103, then the market "
     "resolves to Yes.", "KXAMZNCC-26NOV07", "2026-11-07", "2026-10-31"),
])
def test_report_in_and_figure_for_a_period_take_the_release_date(title, rules, event, expected, period):
    d = kalshi_deadline(title, rules, event, OPENED, OPENED)
    assert (d.date, d.source, d.period) == (expected, "ticker_release", period)


@pytest.mark.parametrize("title, rules, event", [
    # no "report" at all: a bare "in <period>" is not read as a release
    ("Will **real GDP** increase by more than 0.0% in Q3 2026? — Above 0.0%",
     "If real GDP (as measured by the BEA’s seasonally adjusted and annualized Advance Estimate) increases by more "
     "than 0.0, then the market resolves to Yes.", "KXGDP-26OCT30"),
    # "reported" is not the verb "report(s)"
    ("Will the reported number of vehicles produced in Alabama in 2026 be above 1.10 million vehicles? — Above 1.10 "
     "million vehicles", "If the reported number of vehicles produced in Alabama in 2026 is above 1.10 million "
     "vehicles, then the market resolves to Yes.", "KXALVEHICLEPROD-27JUL30"),
])
def test_in_a_period_without_a_report_verb_keeps_the_period_end(title, rules, event):
    d = kalshi_deadline(title, rules, event, OPENED, OPENED)
    assert d.source == "title" and d.date == d.period


@pytest.mark.parametrize("title, rules, event, expected", [
    ("Will Co report above 5 stores In Q3 2026?", "", "KXC-26NOV", "2026-11-30"),
    ("Will Co REPORT above 5 stores in the month of September 2026?", "", "KXC-26OCT", "2026-10-31"),
    ("Will Co report above 5 stores in Q3 2026?", "", "KXC-26", "2026-09-30"),  # no later ticker date to take
    ("Will it pass in Q3 2026? Analysts will report.", "", "KXC-26NOV", "2026-09-30"),  # "report" comes after
])
def test_report_in_is_case_insensitive_and_needs_the_verb_first(title, rules, event, expected):
    assert stated_deadline(title, rules, event, OPENED)[0].isoformat() == expected


# ------------------------------------------------------------------------------- PR 3b: connectors in any case
@pytest.mark.parametrize("title, rules, event, expected", [
    # "Before <day>" was read as the day itself: one day late
    ("When will Waymo officially announce an IPO? — Before Nov 1, 2026",
     "If Waymo confirms an IPO before Nov 1, 2026, then the market resolves to Yes.", "KXWAYMO-DATE", "2026-10-31"),
    # "Before <month year>" was read as the whole month: about a month late
    ("When will Rocket Lab Corporation launch Neutron? — Before December 2026",
     "If Rocket Lab Corporation launches Neutron After issuance and before Dec 1, 2026, then the market resolves to "
     "Yes.", "KXRKLBLAUNCH-NEUT", "2026-11-30"),
    # "Week of <day>" was read as the first day of the week: six days early
    ("Las Vegas · Consecutive days with avg temperature above 90°F (Week of Oct 5) — 2+ consecutive days",
     "If there is at least 2 or more consecutive days within October 5, 2026 through October 11, 2026 on which the "
     "daily average temperature at KLAS in Las Vegas is above 90°F, then the market resolves to Yes.",
     "KXAVGTKLAS-26OCT11", "2026-10-11"),
    # "before the 2026 midterms" was read as before 2026
    ("Will the Republican Party loses majority control of the U.S. House of Representatives before the 2026 midterms?",
     "If the Republican Party loses majority control of the U.S. House of Representatives after Issuance and before "
     "Nov 3, 2026, then the market resolves to Yes.", "KXLOSEMAJORITY-27JAN01", "2026-11-02"),
    ("BEFORE THE 2026 U.S. MIDTERM ELECTIONS, will it pass?", "", "KXP", "2026-11-02"),
    ("Will it pass Prior To the 2026 mid-terms?", "", "KXP", "2026-11-02"),
    ("Will it pass Before 2027?", "", "KXP", "2026-12-31"),
    ("Will it pass BY Nov 1, 2026?", "", "KXP", "2026-11-01"),
    ("Will it pass Before March?", "If it passes before March 1, 2027, then Yes.", "KXP-27MAR01", "2027-02-28"),
])
def test_connectors_match_in_any_case(title, rules, event, expected):
    assert stated_deadline(title, rules, event, OPENED) == (date.fromisoformat(expected), "title")


def test_the_midterm_primaries_are_not_election_day():
    assert stated_deadline("Will it pass before the 2026 midterm primaries?", "", "KXP", OPENED)[0] != date(2026, 11, 2)


def test_a_capital_after_still_does_not_set_a_deadline():
    got = stated_deadline("Will it pass After Jan 1, 2027?", "", "KXP-27JUN30", OPENED)
    assert got == (date(2027, 6, 30), "ticker")
