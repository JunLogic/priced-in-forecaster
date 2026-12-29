"""Kalshi market structure: classes, answer keys, relations and release deadlines (planted data, no network)."""

import json
import os
import sqlite3
import sys
from datetime import date

import pytest

from implied.context import kalshi_v4, v4
from implied.data.kalshi_deadlines import kalshi_deadline, stated_deadline, stated_period
from implied.data.kalshi_world import load_kalshi_world
from implied.data.models import Market, to_ts
from implied.data.store import MarketStore
from implied.forecaster import kalshi_structure as ks
from implied.forecaster.tasks import ForecastTask, TaskBuilder
from implied.forecaster.world import DAY

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "label_bakeoff"))
import rules  # noqa: E402

OPENED = to_ts("2026-09-01")


def mk(ticker, event, series, title, text, strike=None, floor=None, cap=None, sub="", exclusive=False, opened=OPENED):
    raw = {"event_ticker": event, "series_ticker": series, "mutually_exclusive": exclusive, "yes_sub_title": sub}
    raw.update({k: v for k, v in (("strike_type", strike), ("floor_strike", floor), ("cap_strike", cap))
                if v is not None})
    return Market(id=f"kalshi:{ticker}", venue="kalshi", title=f"{title} — {sub}" if sub else title, rules=text,
                  open_time=opened, series=event, raw=raw)


def yes(condition):
    return f"If {condition}, then the market resolves to Yes."


def rate(level, event="KXRATE-26NOV30", month="Nov 30, 2026", series="KXRATE", strike="greater"):
    return mk(f"{event}-T{level}", event, series, f"Will the widget rate be above {level}% on {month}?",
              yes(f"the widget rate is above {level}% on {month}"), strike, floor=float(level), sub=f"Above {level}%")


def bucket(tag, strike, floor=None, cap=None, event="KXCPI-26NOV", sub="x"):
    return mk(f"{event}-{tag}", event, "KXCPI", "Widget index in November 2026?",
              yes(f"the widget index in November 2026 is in bucket {tag}"), strike, floor, cap, sub, exclusive=True)


def person(name, event="KXWIN-26", exclusive=True):
    return mk(f"{event}-{name[:3].upper()}", event, "KXWIN", "Who will win the widget prize in 2026?",
              yes(f"{name} wins the widget prize in 2026"), "custom", sub=name, exclusive=exclusive)


def by(day, event="KXIPO-26", series="KXIPO", who="Widgetco", opened=OPENED):
    return mk(f"{event}-{day.replace(' ', '').replace(',', '')}", event, series, f"Will {who} IPO before {day}?",
              yes(f"{who} confirms an IPO before {day}"), "custom", sub=f"Before {day}", opened=opened)


def pair(a, b, **kw):
    return ks.pair_label(ks.rung(a), ks.rung(b), **kw)


# ------------------------------------------------------------------------------------------------- event classes
def test_threshold_ladder_rungs_are_bound():
    markets = [rate(3), rate(4), rate(5)]
    s = ks.classify_event(markets)
    assert s.kind == ks.THRESHOLD_LADDER and set(s.ladder_pairs.values()) == {"threshold"} and len(s.ladder_pairs) == 3
    assert [(s.rungs[m.id].direction, s.rungs[m.id].value) for m in markets] == [("above", 3.0), ("above", 4.0),
                                                                                ("above", 5.0)]
    assert pair(markets[0], markets[2]) == ("BOUND", "threshold-ladder")


def test_different_subjects_in_one_event_are_not_one_ladder():
    def rain(city, n):
        return mk(f"KXRAIN-26NOV-{city[:3]}{n}", "KXRAIN-26NOV", "KXRAIN", f"Rain in {city} above {n} in Nov 2026?",
                  yes(f"rain in {city} is above {n} inches in Nov 2026"), "greater", floor=float(n), sub=city)

    s = ks.classify_event([rain("Boston", 1), rain("Denver", 2)])
    assert s.kind == ks.NONE and pair(rain("Boston", 1), rain("Denver", 2)) == (None, "no-structure")
    assert pair(rain("Boston", 1), rain("Boston", 2)) == ("BOUND", "threshold-ladder")


def test_a_rung_may_name_another_week_in_the_rules_alone():
    def share(n, week, event_day):
        return mk(f"KXSHARE-26OCT30-T{n}", "KXSHARE-26OCT30", "KXSHARE", f"Widget share above {n}% this week?",
                  yes(f"the widget share is above {n}% for the week of {week}, 2026 as listed {event_day}"), "greater",
                  floor=float(n), sub=f"Above {n}%")

    assert pair(share(5, "Oct 5", ""), share(9, "Oct 12", "")) == ("BOUND", "threshold-ladder")


def test_bucket_partition_cover_and_complement():
    low, mid, high = bucket("L", "less", cap=1.0), bucket("M", "between", 1.0, 2.0), bucket("H", "greater", floor=2.0)
    s = ks.classify_event([low, mid, high])
    assert s.kind == ks.BUCKET_PARTITION and s.covered
    assert pair(low, mid) == ("BOUND", "bucket-partition")
    far = bucket("F", "greater", floor=9.0)
    assert not ks.classify_event([low, bucket("G", "between", 7.0, 8.0), far]).covered  # a hole below 7
    assert not ks.classify_event([low, mid]).covered  # no upper tail
    two = [bucket("L", "less", cap=1.0), bucket("U", "greater_or_equal", floor=1.0)]
    assert ks.classify_event(two).covered
    assert pair(*two, covering_pair=True) == ("EQUIVALENT", "complement")


def test_candidate_partition_siblings_are_bound():
    markets = [person("Ada"), person("Grace"), person("Alan")]
    s = ks.classify_event(markets)
    assert s.kind == ks.CANDIDATE_PARTITION and not s.covered and not s.ladder_pairs
    assert pair(markets[0], markets[1]) == ("BOUND", "candidate-partition")
    open_field = [person("Ada", exclusive=False), person("Grace", exclusive=False)]
    assert ks.classify_event(open_field).kind == ks.NONE and pair(*open_field) == (None, "no-structure")


def test_date_ladder():
    markets = [by("Nov 1, 2026"), by("Dec 1, 2026")]
    s = ks.classify_event(markets)
    assert s.kind == ks.DATE_LADDER and set(s.ladder_pairs.values()) == {"date"}
    assert [s.rungs[m.id].value for m in markets] == [date(2026, 10, 31), date(2026, 11, 30)]
    assert pair(*markets) == ("BOUND", "date-ladder")
    later = by("Jan 1, 2028", event="KXIPO-27")
    assert pair(markets[0], later) == ("BOUND", "date-ladder:cross-event")


def test_monthly_snapshots_and_disjoint_windows_are_not_date_ladders():
    def gas(day, event):
        return mk(f"{event}-T3", event, "KXGAS", f"Gas above $3 on {day}?", yes(f"gas is above $3 on {day}"),
                  "greater", floor=3.0, sub="Above $3")

    assert pair(gas("Oct 31, 2026", "KXGAS-26OCT31"), gas("Nov 30, 2026", "KXGAS-26NOV30")) == (None, "no-structure")

    def peak(level, first, last, event):
        return mk(f"{event}-T{level}", event, "KXPEAK", f"Gas go above ${level} by {last}, 2026?",
                  yes(f"gas is above ${level} at any time from {first}, 2026 through {last}, 2026"), "greater",
                  floor=float(level), sub=f"Above ${level}")

    sep, octo = peak(4, "September 1", "September 30", "KXPEAK-26SEP30"), peak(5, "October 1", "October 31",
                                                                               "KXPEAK-26OCT31")
    assert pair(sep, octo) == (None, "no-structure")

    def quarter(level, q, event):
        return mk(f"{event}-T{level}", event, "KXSOFR", f"Will SOFR be above {level}% by end of {q} 2026?",
                  yes(f"the SOFR rate on the last business day of {q} 2026 is above {level}%"), "greater",
                  floor=float(level), sub=f"Above {level}%")

    assert pair(quarter(3, "Q3", "KXSOFR-26SEP30"), quarter(4, "Q4", "KXSOFR-26DEC31")) == (None, "no-structure")


def test_grid_rungs_are_bound_only_where_one_implies_the_other():
    def index(level, end, event):
        return mk(f"{event}-T{level}", event, "KXSPX", f"Will the index be above {level} before {end}?",
                  yes(f"the index is above {level} at any point after Issuance and before {end}"), "greater",
                  floor=float(level), sub=f"Before {end}")

    hard_early = index(8000, "Nov 1, 2026", "KXSPX-26NOV01")
    easy_late = index(7000, "Dec 1, 2026", "KXSPX-26DEC01")
    assert pair(hard_early, easy_late) == ("BOUND", "grid-ladder:cross-event")
    assert pair(index(7000, "Nov 1, 2026", "KXSPX-26NOV01"), index(8000, "Dec 1, 2026", "KXSPX-26DEC01")) == (
        None, "no-structure")


def test_a_name_with_an_exclamation_mark_does_not_end_the_condition():
    def sales(brand, level, event):
        return mk(f"{event}-T{level}", event, "KXYUM", f"{brand} same-store sales growth above {level}%?",
                  yes(f"Yum! Brands Inc reports above {level}% {brand} same-store sales growth in Q3 2026"), "greater",
                  floor=float(level), sub=f"Above {level}%")

    assert pair(sales("KFC", 1, "KXYUM-26NOVKFC"), sales("Taco Bell", 2, "KXYUM-26NOVTB")) == (None, "no-structure")


def test_two_outcomes_under_different_rules_are_not_a_date_ladder():
    def meet(place, after, event):
        return mk(f"{event}-{place[:3]}", event, "KXMEET", "Where will they next meet?",
                  yes(f"their first meeting after {after} is in {place} before Jan 1, 2029"), "custom", sub=place,
                  exclusive=True)

    a, b = meet("Austria", "August 15, 2025", "KXMEET-29"), meet("China", "Nov 19, 2026", "KXMEET-29B")
    assert pair(a, b) == (None, "no-structure")


def test_equivalence_needs_the_same_condition():
    def ban(event, number):
        return mk(f"{event}-NOV", event, "KXSHIP", "Will Widgetco launch again before Nov 1, 2026?",
                  yes(f"Widgetco launches test flight {number} before Nov 1, 2026"), "custom", sub="Before Nov 1, 2026")

    assert pair(ban("KXSHIP-15", 15), ban("KXSHIP-15B", 15)) == ("EQUIVALENT", "same-question")
    assert pair(ban("KXSHIP-14", 14), ban("KXSHIP-15", 15)) == ("BOUND", "same-title-other-condition")

    def mood(word):
        return mk(f"KXFEAR-26DEC04-{word}", "KXFEAR-26DEC04", "KXFEAR", "Widget mood on Dec 4, 2026?",
                  yes(f"the value on Dec 4, 2026 is {word}"))

    assert pair(mood("Fear"), mood("Greed")) == ("BOUND", "same-title-other-condition")


def test_structure_reads_no_settlement_or_close_fact():
    a, b = rate(3), rate(4)
    before = (ks.rung(a), ks.rung(b))
    a.close_time, a.resolve_time, a.outcome, a.last_price, a.volume = 1, 2, 1, 0.9, 5.0
    a.raw.update(expiration_value="3.5", result="yes")
    assert (ks.rung(a), ks.rung(b)) == before


# ------------------------------------------------------------------------------------------------- in a world
def build_db(path, markets, listed_late=()):
    MarketStore(path).close()
    c = sqlite3.connect(path)
    for col in ("series_ticker TEXT", "event_ticker TEXT"):
        c.execute(f"ALTER TABLE markets ADD COLUMN {col}")
    c.execute("CREATE TABLE kalshi_series (series_ticker TEXT PRIMARY KEY, scope TEXT)")
    c.executemany("INSERT OR IGNORE INTO kalshi_series VALUES (?, 'core')", [(m.raw["series_ticker"],) for m in markets])
    for m in markets:
        c.execute("INSERT INTO markets (id, venue, title, rules, category, open_time, close_time, volume, series, raw, "
                  "series_ticker, event_ticker) VALUES (?, 'kalshi', ?, ?, 'politics', ?, ?, 1.0, ?, ?, ?, ?)",
                  (m.id, m.title, m.rules, m.open_time, to_ts("2027-01-01"), m.series, json.dumps(m.raw),
                   m.raw["series_ticker"], m.series))
        first = to_ts("2026-10-25") if m.id in listed_late else OPENED
        c.executemany("INSERT INTO prices (market_id, ts, price, volume) VALUES (?, ?, ?, 10.0)",
                      [(m.id, t, 0.4) for t in range(first + 5 * 3600, to_ts("2026-11-25"), DAY)])
    c.commit()
    c.close()
    return path


LADDER = [rate(3), rate(4), rate(5)]
OTHER_MONTH = [rate(3, event="KXRATE-26OCT31", month="Oct 31, 2026"), rate(4, event="KXRATE-26OCT31", month="Oct 31, 2026")]
BUCKETS = [bucket("L", "less", cap=1.0), bucket("M", "between", 1.0, 2.0), bucket("H", "greater", floor=2.0)]
NAMES = [person("Ada"), person("Grace")]
DATES = [by("Nov 30, 2026"), by("Jan 1, 2027")]
ALL = LADDER + OTHER_MONTH + BUCKETS + NAMES + DATES


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    path = build_db(tmp_path_factory.mktemp("structure") / "s.db", ALL, listed_late={BUCKETS[2].id})
    return load_kalshi_world(path, window=("2026-09-15", "2026-11-20"))


AS_OF = to_ts("2026-11-02")


def test_task_strata_come_from_the_structure(world):
    classify = TaskBuilder(world)._classify
    stratum, sibs, meta = classify(LADDER[0].id, AS_OF)
    assert stratum == "ladder" and meta["ladder_dim"] == "threshold" and set(meta["ladder_siblings"]) == set(sibs)
    stratum, _, meta = classify(DATES[0].id, AS_OF)
    assert stratum == "ladder" and meta["ladder_dim"] == "date"
    assert classify(NAMES[0].id, AS_OF)[0] == "siblings" and classify(BUCKETS[0].id, AS_OF)[0] == "siblings"


def test_the_bake_off_rules_take_the_kalshi_path(world):
    assert rules.label(world, LADDER[0].id, LADDER[1].id, AS_OF) == ("BOUND", "threshold-ladder")
    assert rules.label(world, NAMES[0].id, NAMES[1].id, AS_OF) == ("BOUND", "candidate-partition")
    assert rules.label(world, BUCKETS[0].id, BUCKETS[1].id, AS_OF) == ("BOUND", "bucket-partition")
    assert rules.label(world, LADDER[0].id, NAMES[0].id, AS_OF) == (None, "no-structure")
    assert rules.label(world, LADDER[0].id, OTHER_MONTH[0].id, AS_OF) == (None, "no-structure")


def test_a_partition_is_complete_only_once_its_buckets_are_listed(world):
    low, mid, high = (m.id for m in BUCKETS)
    assert ks.complement_set(world, low, AS_OF) == {mid, high}
    assert ks.complement_set(world, low, to_ts("2026-10-10")) == frozenset()  # the upper tail is not listed yet
    assert ks.label(world, low, mid, to_ts("2026-10-10")) == ("BOUND", "bucket-partition")
    assert kalshi_v4.partition_roster(world, low, AS_OF) == {mid, high}
    assert kalshi_v4.partition_roster(world, NAMES[0].id, AS_OF) == frozenset()


def test_context_v4_relations(world):
    rel = lambda a, b: kalshi_v4.relation_type(world, a.id, b.id)  # noqa: E731
    assert rel(LADDER[0], LADDER[1]) == v4.SAME_DEADLINE_OTHER_LEVEL
    assert rel(LADDER[0], OTHER_MONTH[0]) == v4.SAME_Q_OTHER_DEADLINE
    assert rel(LADDER[0], OTHER_MONTH[1]) == v4.OTHER_LEVEL_OTHER_DEADLINE
    assert rel(DATES[0], DATES[1]) == v4.SAME_Q_OTHER_DEADLINE
    assert rel(NAMES[0], NAMES[1]) == v4.SIBLING and rel(BUCKETS[0], BUCKETS[1]) == v4.SIBLING
    assert rel(LADDER[0], NAMES[0]) == v4.OTHER


def test_context_v4_builds_through_the_view(world):
    target = LADDER[0].id
    view = ForecastTask("t", target, AS_OF, 7, "masked", "ladder").view(world)
    ctx = kalshi_v4.build_context(world, view, target, [(LADDER[1].id, 1.0), (DATES[0].id, 0.5)])
    first, second = ctx.clues
    assert first.relation == v4.SAME_DEADLINE_OTHER_LEVEL and second.relation == v4.OTHER
    assert ctx.target.deadline.date == "2026-11-30" and second.deadline.date == "2026-11-29"
    text = kalshi_v4.render(ctx)
    assert "2027-01-01" not in text and LADDER[1].id in text  # the planted close_time never appears


# ------------------------------------------------------------------------------------------------- release dates
@pytest.mark.parametrize("title, rule, event, expected, source, period", [
    ("Will widget CPI rise more than 0.3% for September 2026?", "", "KXCPI-26OCT15", "2026-10-15", "ticker_release",
     "2026-09-30"),
    ("Widget payrolls above 100000?", "If widget payrolls for September 2026 are above 100000, then Yes.",
     "KXPAY-26OCT02", "2026-10-02", "ticker_release", "2026-09-30"),
    ("Widget GDP growth for Q3 2026 above 2%?", "", "KXGDP-26OCT29", "2026-10-29", "ticker_release", "2026-09-30"),
    ("Widget output for the month of September 2026?", "", "KXOUT-26NOV", "2026-11-30", "ticker_release",
     "2026-09-30"),
    ("Will widget sales fall in September 2026?", "", "KXSALES-26OCT15", "2026-09-30", "title", "2026-09-30"),
    ("Will widget CPI rise for September 2026?", "", "KXCPI-26", "2026-09-30", "title", "2026-09-30"),
    ("Will widget CPI rise before Oct 1, 2026 for September 2026?", "", "KXCPI-26OCT15", "2026-09-30", "title", None),
])
def test_a_figure_for_a_period_is_dated_by_its_release(title, rule, event, expected, source, period):
    got, how = stated_deadline(title, rule, event, OPENED)
    assert (got.isoformat(), how) == (expected, source)
    named = stated_period(title, rule, event, OPENED)
    assert (named and named.isoformat()) == period
    full = kalshi_deadline(title, rule, event, OPENED, OPENED)
    assert (full.date, full.source, full.period) == (expected, source, period)
