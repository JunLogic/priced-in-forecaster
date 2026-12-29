"""The base-rate builder: one synthetic market per filter, the cohort rule, and the committed table's guards."""

import csv
import hashlib
import json
import sqlite3

import pytest

from implied.data.models import to_ts
from implied.forecaster.exclusions import ExcludedEventError, load_exclusions
from implied.method.signals import base_rate as br
from implied.method.signals import build_base_rates as b

DAY = 86400
TUNE = frozenset({"KXTUNE-26SEP"})


def kalshi_db(path, markets):
    c = sqlite3.connect(path)
    c.executescript(
        "CREATE TABLE markets (id TEXT PRIMARY KEY, venue TEXT, title TEXT, rules TEXT, category TEXT, open_time INTEGER,"
        "close_time INTEGER, outcome INTEGER, volume REAL, raw TEXT, series_ticker TEXT, event_ticker TEXT, sealed INTEGER);"
        "CREATE TABLE prices (market_id TEXT, ts INTEGER, price REAL, bid REAL, ask REAL, volume REAL, "
        "PRIMARY KEY (market_id, ts));"
        "CREATE TABLE kalshi_settlements (market_id TEXT PRIMARY KEY, result TEXT, outcome INTEGER, settlement_ts INTEGER,"
        "settlement_value REAL, expiration_value TEXT);"
        "CREATE TABLE ingest_candle_status (market_id TEXT PRIMARY KEY, status TEXT);")
    for m in markets:
        m = {"title": "Will the bill pass before Jul 1, 2026?", "rules": "", "category": "politics",
             "open": "2026-05-01", "close": "2026-06-30", "settled": "2026-06-30", "outcome": 0, "raw": {},
             "prices": [("2026-05-01", .9), ("2026-05-02", .31), ("2026-05-03", .5)], "sealed": 0, "candles": "ok", **m}
        ev = m.get("event") or m["id"].rsplit("-", 1)[0]
        mid = "kalshi:" + m["id"]
        opened = None if m["open"] is None else to_ts(m["open"])
        c.execute("INSERT INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (mid, "kalshi", m["title"], m["rules"], m["category"], opened, to_ts(m["close"]), m["outcome"], 10.0,
                   json.dumps(m["raw"]), m["id"].split("-")[0], ev, m["sealed"]))
        c.executemany("INSERT INTO prices VALUES (?,?,?,?,?,0)",
                      [(mid, to_ts(d), p, *q) for d, p, *q in ((*x, None, None)[:4] for x in m["prices"])])
        if m["settled"]:
            c.execute("INSERT INTO kalshi_settlements VALUES (?,?,?,?,?,?)",
                      (mid, None, m["outcome"], to_ts(m["settled"]), None, None))
        c.execute("INSERT INTO ingest_candle_status VALUES (?,?)", (mid, m["candles"]))
    c.commit()
    c.close()
    return path


def pm_db(path, markets):
    c = sqlite3.connect(path)
    c.executescript(
        "CREATE TABLE markets (id TEXT PRIMARY KEY, venue TEXT, title TEXT, rules TEXT, category TEXT, open_time INTEGER,"
        "close_time INTEGER, resolve_time INTEGER, outcome INTEGER, series TEXT, raw TEXT);"
        "CREATE TABLE prices (market_id TEXT, ts INTEGER, price REAL, bid REAL, ask REAL, volume REAL);")
    for m in markets:
        m = {"title": "Will the bill pass by June 30?", "end": "2026-06-30", "settled": "2026-06-10", "outcome": 1,
             "tags": ["Politics"], **m}
        c.execute("INSERT INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  ("polymarket:" + m["id"], "polymarket", m["title"], "", m["tags"][0].lower(), to_ts("2026-05-01"),
                   m["end"] and to_ts(m["end"]), m["settled"] and to_ts(m["settled"]), m["outcome"], m["event"],
                   json.dumps({"tags": m["tags"]})))
        c.execute("INSERT INTO prices VALUES (?,?,?,NULL,NULL,NULL)", ("polymarket:" + m["id"], to_ts("2026-05-03"), .4))
    c.commit()
    c.close()
    return path


def one(tmp_path, **m):
    """(observations, reasons dropped) of a Kalshi db with one market."""
    obs, rep = b.collect_kalshi(kalshi_db(tmp_path / "k.db", [{"id": "KXBILL-26-A", **m}]), TUNE)
    return obs, list(rep["dropped"])


# ------------------------------------------------------------------ the observation
def test_reference_time_price_horizon(tmp_path):
    (o,), dropped = one(tmp_path, prices=[("2026-05-01", .9), ("2026-05-02", .31, .30, .32), ("2026-05-03", .5)])
    assert dropped == []
    # first price >= 24 h after the open (05-02 00:00), not the opening-day price; deadline = June 30 from the wording
    assert (o.ref_ts, o.price, o.price_source, o.ref_lag_days) == (to_ts("2026-05-02"), .31, "mid", 1.0)
    assert o.deadline.isoformat() == "2026-06-30" and o.horizon_days == 59
    assert (o.venue, o.event, o.series, o.category, o.qtype, o.outcome) == (
        "kalshi", "KXBILL-26", "KXBILL", "politics", "legislation", 0)


def test_price_source_last_trade_when_the_spread_is_wide(tmp_path):
    (o,), _ = one(tmp_path, prices=[("2026-05-03", .98, .05, .75)])
    assert o.price_source == "last"


def test_horizon_uses_the_stated_deadline_not_the_early_settlement(tmp_path):
    (o,), _ = one(tmp_path, close="2026-05-10", settled="2026-05-11", outcome=1)
    assert o.horizon_days == 59
    assert b.available_day(o) == br.day_number(o.deadline)  # usable only once the NO half is known too


# ------------------------------------------------------------------ every filter
D54_EVENT = next(e for e in sorted(load_exclusions().kalshi_events) if "-" in e)


@pytest.mark.parametrize("why,m", [
    ("closed_or_settled_on_or_after_cutoff_D49", {"close": "2026-12-01"}),
    ("not_resolved_before_cutoff_D49", {"settled": "2026-12-01"}),  # the scorer returns nothing from the seal on
    ("not_resolved_before_cutoff_D49", {"settled": None, "sealed": 1}),
    ("void_or_scalar", {"outcome": None}),
    ("sports", {"raw": {"tags": ["Basketball"]}}),
    ("sports", {"title": "Will Trump attend the Super Bowl before Jul 1, 2026?"}),
    ("test_only_D54", {"id": D54_EVENT + "-X", "event": D54_EVENT}),
    ("kalshi_TUNE_split", {"id": "KXTUNE-26SEP-A"}),
    ("no_open_time", {"open": None}),
    ("no_usable_price_24h_after_open_and_before_close", {"prices": [("2026-05-01", .5)]}),
    ("no_usable_price_24h_after_open_and_before_close", {"close": "2026-05-02", "settled": "2026-05-02"}),
    ("no_stated_deadline", {"title": "Will the bill pass?", "id": "KXBILL-X-A"}),
    ("deadline_before_reference_time", {"title": "Will the bill pass on May 1, 2026?"})])
def test_each_filter_drops_its_market(tmp_path, why, m):
    obs, dropped = one(tmp_path, **m)
    assert obs == [] and dropped == [why]


def test_markets_without_candles_are_counted_not_used(tmp_path):
    obs, rep = b.collect_kalshi(kalshi_db(tmp_path / "k.db", [{"id": "KXA-26-A"}, {"id": "KXA-26-B", "candles": "empty"}]),
                                TUNE)
    assert len(obs) == 1 and rep["markets_without_price_history"] == 1 and rep["kept"] == {"markets": 1, "events": 1}


def test_no_settlement_is_read_for_test_only_or_tune_events(tmp_path, monkeypatch):
    asked = []
    real = b.KalshiScorer.record
    monkeypatch.setattr(b.KalshiScorer, "record", lambda self, i: asked.append(i) or real(self, i))
    b.collect_kalshi(kalshi_db(tmp_path / "k.db", [{"id": D54_EVENT + "-X", "event": D54_EVENT}, {"id": "KXTUNE-26SEP-A"},
                                                   {"id": "KXBILL-26-A"}]), TUNE)
    assert asked == ["kalshi:KXBILL-26-A"]


def test_polymarket_filters(tmp_path):
    slug = sorted(load_exclusions().polymarket_events)[0]
    db = pm_db(tmp_path / "p.db", [
        {"id": "1", "event": "good"}, {"id": "2", "event": "void", "outcome": None}, {"id": "3", "event": slug},
        {"id": "4", "event": "late", "settled": "2026-12-02"}, {"id": "5", "event": "open", "settled": None},
        {"id": "6", "event": "s", "tags": ["Soccer"]}, {"id": "7", "event": "nodl", "end": None}])
    obs, rep = b.collect_polymarket(db)
    assert [(o.event, o.category, o.price, o.price_source, o.horizon_days) for o in obs] == [
        ("good", "politics", .4, "history", 58)]
    assert set(rep["dropped"]) == {"void_or_scalar", "test_only_D54", "closed_or_settled_on_or_after_cutoff_D49",
                                   "not_resolved_before_cutoff_D49", "sports", "no_stated_deadline"}


def test_pm_categories():
    assert b.pm_category(["Politics", "Iran"]) == "geopolitics"
    assert b.pm_category(["Finance", "Bitcoin"]) == "crypto"
    assert b.pm_category(["Politics", "Texas Midterm"]) == "elections"
    assert b.pm_category(["Fed Rates", "Politics"]) == "economics" and b.pm_category(["xyz"]) == "other"


def test_collect_runs_the_d54_guard(tmp_path, monkeypatch):
    class Nothing:
        has_event = has_id = staticmethod(lambda x: False)
    monkeypatch.setattr(b, "load_exclusions", lambda: Nothing())  # a filter that lets a listed event through
    db = kalshi_db(tmp_path / "k.db", [{"id": D54_EVENT + "-X", "event": D54_EVENT}])
    with pytest.raises(ExcludedEventError):
        b.collect(db, None, TUNE)


# ------------------------------------------------------------------ the table
def test_table_round_trip_and_write(tmp_path):
    ladder = [{"id": f"KXBILL-26-{i}", "outcome": int(i < 2)} for i in range(4)]
    early = {"id": "KXEARLY-26-A", "title": "Will the bill pass before Jan 1, 2028?", "outcome": 1}
    obs, rep = b.collect(kalshi_db(tmp_path / "k.db", [*ladder, early]),
                         pm_db(tmp_path / "p.db", [{"id": "1", "event": "good"}]), TUNE)
    m = b.write(obs, rep, TUNE, tmp_path / "out", {}, "2026-12-12", "abc")
    table = br.load_table(tmp_path / "out" / "table.json")
    assert m["table"]["events"] == 2 and m["table"]["markets"] == 5 and table.data_through == "2026-06-30"
    assert m["then_left_out_deadline_on_or_after_cutoff"] == {"kalshi": 1, "polymarket": 0}
    c = table.count(10 ** 6, category="politics", horizon=2)
    assert (c["n"], c["k"], c["n_events"], c["event_votes"]) == (5, 3, 2, 1.5)
    assert table.count(10 ** 6, price=br.price_bucket(.4))["n"] == 0  # Polymarket has no quoted opening price
    assert table.count(br.day_number(br.date(2026, 6, 30)))["n"] == 0  # usable from the day after the deadline
    with open(tmp_path / "out" / "cells.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["category"] == rows[0]["horizon"] == rows[0]["opening_price"] == "all" and rows[0]["n"] == "5"
    text = (tmp_path / "out" / "table.json").read_text(encoding="utf-8")
    assert "KXBILL-26" not in text and "good" not in text  # event ids are hashed


def test_write_refuses_a_leaking_table(tmp_path):
    obs, rep = b.collect(kalshi_db(tmp_path / "k.db", [{"id": "KXBILL-26-A"}]), None, TUNE)
    with pytest.raises(PermissionError):
        b.write(obs, rep, frozenset({"KXBILL-26"}), tmp_path / "out", {}, "2026-12-12", "abc")
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------ the committed table
@pytest.fixture(scope="module")
def committed():
    folder = br.TABLE_FILE.parent
    return json.loads((folder / "table.json").read_text(encoding="utf-8")), json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8"))


def test_committed_manifest(committed):
    data, m = committed
    assert m["leak_check"]["D54_events_in_table"] == 0 and m["leak_check"]["D54_events_checked"] >= 3851
    assert m["leak_check"]["TUNE_events_in_table"] == 0 and m["leak_check"]["TUNE_events_checked"] == 203
    assert m["sources"]["kalshi.db"]["sha256"] == "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"
    assert m["sources"]["pm.db"]["sha256"] == "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5"
    assert m["table"]["data_through"] == data["data_through"] < b.CUTOFF
    body = br.TABLE_FILE.read_bytes().replace(b"\r\n", b"\n")  # a Windows checkout may change the line ends
    assert m["table"]["sha256"] == hashlib.sha256(body).hexdigest().upper()


def test_committed_table_holds_no_test_only_or_tune_event(committed):
    """Checked again from the lists themselves, not from the manifest's word."""
    data, _ = committed
    assert b.leak_check(data, b.tune_events()) == {"D54_events_checked": 3851, "D54_events_in_table": 0,
                                                   "TUNE_events_checked": 203, "TUNE_events_in_table": 0}
    limit = br.day_number(br.date.fromisoformat(b.CUTOFF))
    assert all(cell[3] < limit and 0 <= cell[5] <= cell[4] for e in data["events"] for cell in e[3])


def test_committed_table_answers():
    r = br.query("Will the bill become law before March?", "politics", 60, as_of="2026-12-12")
    assert r["n"] >= 20 and r["n_events"] >= 10 and 0 < r["p0"] < 1
    cheap = br.query("Will it happen?", "politics", 60, open_price=0.02, as_of="2026-12-12")
    dear = br.query("Will it happen?", "politics", 60, open_price=0.97, as_of="2026-12-12")
    assert cheap["frequency"] < 0.2 < 0.7 < dear["frequency"]  # sanity: opening prices carry information
