"""Kalshi ingest (scripts/kalshi_ingest/, D-49): December seal, db checks, rate control, write path. No network."""

import gzip
import importlib.util
import json
import os
import sqlite3
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts", "kalshi_ingest")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, SCRIPTS)
    try:
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(SCRIPTS)
    return mod


seal = _load("seal")
rawclient = _load("rawclient")
ingest = _load("ingest")

SEAL = seal.SEAL_TS
DAY = 86400


def test_seal_constants():
    assert SEAL == 1796083200  # 2026-12-01T00:00:00Z
    assert seal.LAST_OK_TS == 1796083199


def test_market_is_sealed_cases():
    ok = {"status": "finalized", "open_time": "2026-09-01T00:00:00Z", "close_time": "2026-10-01T00:00:00Z",
          "settlement_ts": "2026-10-02T00:00:00Z"}
    assert not seal.market_is_sealed(ok)
    assert seal.market_is_sealed({**ok, "status": "active"})
    assert seal.market_is_sealed({**ok, "settlement_ts": "2026-12-01T00:00:00Z"})
    assert seal.market_is_sealed({**ok, "close_time": "2026-12-05T00:00:00Z"})
    assert seal.market_is_sealed({**ok, "settlement_ts": None})
    assert not seal.market_is_sealed({**ok, "settlement_ts": "2026-11-30T23:59:59Z"})


def test_redact_payload_strips_sealed_values_and_december_candles(fixture_json):
    live = fixture_json("kalshi_markets_v2.json")["markets"][2]
    active = {**live, "status": "active", "ticker": "X-1", "settlement_ts": None}
    body = seal.redact_payload({"markets": [dict(live), active], "cursor": ""})
    kept, red = body["markets"]
    assert kept["result"] == "no" and "updated_time" not in kept
    assert red["_sealed"] and red["rules_primary"] and red["open_time"]
    assert not any(k.startswith(f) for k in red for f in seal.FORBIDDEN_SEALED)
    cs = {"candlesticks": [{"end_period_ts": SEAL - 1}, {"end_period_ts": SEAL}, {"end_period_ts": SEAL + DAY}]}
    assert [c["end_period_ts"] for c in seal.redact_payload(cs)["candlesticks"]] == [SEAL - 1]
    batch = {"markets": [{"market_ticker": "A", "candlesticks": [{"end_period_ts": SEAL - 5}, {"end_period_ts": SEAL + 5}]}]}
    assert len(seal.redact_payload(batch)["markets"][0]["candlesticks"]) == 1


def test_candle_requests_after_november_are_refused(tmp_path):
    seal.check_candle_request({"end_ts": seal.LAST_OK_TS})
    with pytest.raises(ValueError):
        seal.check_candle_request({"end_ts": SEAL})
    with pytest.raises(ValueError):
        seal.check_candle_request({})
    c = rawclient.RawClient(str(tmp_path), offline=True)
    with pytest.raises(ValueError):  # refused before any cache or network access
        c.get("historical/markets/T/candlesticks", {"start_ts": 0, "end_ts": SEAL, "period_interval": 1440})


def test_rate_halves_on_429_share_then_stops(tmp_path):
    logs = []
    c = rawclient.RawClient(str(tmp_path), rps=2.5, log=logs.append, offline=True)
    for i in range(100):
        c._note(i % 40 == 0)  # 3/100 = 3% > 2%
    assert c.rps == pytest.approx(1.25) and c.halvings == 1 and not c.stopped and logs
    c2 = rawclient.RawClient(str(tmp_path), rps=2.5, offline=True, log=lambda *a: None)
    for i in range(100):
        c2._note(i % 50 == 0)  # 2/100 = 2%: not more than 2%
    assert c2.rps == 2.5
    for _ in range(3):
        for i in range(100):
            c._note(i % 40 == 0)
    assert c.halvings == 3 and c.stopped
    with pytest.raises(rawclient.StopIngest):
        c.stopped = c.stopped or "x"
        c.offline = False
        c.get("series", {})
    c3 = rawclient.RawClient(str(tmp_path), offline=True, log=lambda *a: None)
    for _ in range(rawclient.STREAK_STOP):
        c3._note(True)
    assert c3.stopped


def test_raw_client_cache_roundtrip(tmp_path):
    c = rawclient.RawClient(str(tmp_path), offline=True)
    fpath, label = c.key("events", {"series_ticker": "S", "limit": 200})
    os.makedirs(os.path.dirname(fpath))
    with gzip.open(fpath, "wt", encoding="utf-8") as f:
        json.dump({"label": label, "body": {"events": [{"event_ticker": "E"}]}}, f)
    assert c.get("events", {"limit": 200, "series_ticker": "S", "cursor": None})["events"][0]["event_ticker"] == "E"
    assert c.stats["cache_hits"] == 1 and c.stats["requests"] == 0
    with pytest.raises(rawclient.NotFound):
        c.get("events", {"series_ticker": "OTHER"})


def test_classify_and_d32_split():
    assert ingest.classify({"category": "Economics"}) == "core"
    assert ingest.classify({"category": "Economics", "tags": ["Soccer"]}) == "sports"
    assert ingest.classify({"category": "Financials", "tags": ["Crypto"]}) == "crypto"
    assert ingest.classify({"category": "Entertainment"}) == "soft"
    to = ingest.to_ts
    assert ingest.d32_split(to("2025-07-01")) == "train" and ingest.d32_split(to("2026-08-31T23:00:00Z")) == "train"
    assert ingest.d32_split(to("2026-09-03")) == "gap" and ingest.d32_split(to("2026-09-30T12:00:00Z")) == "val"
    assert ingest.d32_split(to("2026-10-20")) == "dev" and ingest.d32_split(to("2026-11-15")) == "nov"
    assert ingest.d32_split(SEAL) == "sealed" and ingest.d32_split(to("2025-01-01")) == "pre_train"


def test_plan_units_batches_live_and_splits_historical():
    t0 = ingest.to_ts("2026-10-10")
    live = [(f"kalshi:L{i}", f"L{i}", "S", t0, t0 + DAY, "live", None, 1) for i in range(150)]
    hist = [("kalshi:H", "H", "S", t0 - 90 * DAY, t0 - 80 * DAY, "historical", t0 - 79 * DAY, 0)]
    units = ingest.plan_units(live + hist, cutoff=ingest.to_ts("2026-10-03"))
    kinds = [u[0] for u in units]
    assert kinds.count("historical") == 1 and kinds.count("batch") == 2
    assert sorted(len(u[1]) for u in units if u[0] == "batch") == [50, 100]
    long = [(f"kalshi:W{i}", f"W{i}", "S", t0 - 3000 * DAY, t0, "live", None, 1) for i in range(5)]
    for u in ingest.plan_units(long, cutoff=0):
        assert len(u[1]) * ingest.periods(u[2], u[3]) <= 10_000
        assert u[3] <= seal.LAST_OK_TS


def _events(*tickers):
    return [{"event_ticker": t, "series_ticker": "KXHOLBORNBYPARTY", "title": f"Event {t}", "category": "Elections",
             "mutually_exclusive": True} for t in tickers]


def _mini_db(tmp_path, fixture_json):
    db = str(tmp_path / "k.db")
    conn = ingest.open_db(db, create=True)
    conn.execute("INSERT INTO kalshi_series VALUES ('KXHOLBORNBYPARTY','t','Elections','custom','[]','core',NULL,NULL)")
    live = dict(fixture_json("kalshi_markets_v2.json")["markets"][2])
    live["_listing"] = "live"
    sealed = seal.redact_market({**live, "ticker": "KXHOLBORNBYPARTY-26DEC31-ZZ", "status": "active",
                                 "close_time": "2027-01-05T00:00:00Z", "settlement_ts": None})
    sealed["_listing"] = "live"
    december = {**sealed, "ticker": "KXHOLBORNBYPARTY-26DEC31-DEC", "open_time": "2026-12-02T00:00:00Z"}
    old = {**live, "ticker": "KXHOLBORNBYPARTY-24-OLD", "event_ticker": "KXHOLBORNBYPARTY-24",
           "open_time": "2024-01-01T00:00:00Z"}
    res = {"series": "KXHOLBORNBYPARTY", "events": _events("KXHOLBORNBYPARTY-26DEC31", "KXHOLBORNBYPARTY-24"),
           "markets": [live, sealed, december, old]}
    n_ev, n_m = ingest.write_series(conn, res, {"category": "Elections", "frequency": "custom", "tags": []},
                                    cutoff=ingest.to_ts("2026-10-03"))
    return conn, n_ev, n_m


def test_write_series_and_candles_pass_checks(tmp_path, fixture_json):
    conn, n_ev, n_m = _mini_db(tmp_path, fixture_json)
    assert (n_ev, n_m) == (1, 2)  # old event opened before train start; December-listed market dropped
    rows = {r[0]: r for r in conn.execute("SELECT id, series, series_ticker, sealed, outcome, volume, route, "
                                          "needs_candles, category, d32_split FROM markets")}
    live = rows["kalshi:KXHOLBORNBYPARTY-26DEC31-RUK"]
    sealed = rows["kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ"]
    assert live[1:] == ("KXHOLBORNBYPARTY-26DEC31", "KXHOLBORNBYPARTY", 0, 0, 1600.0, "live", 1, "elections", "dev")
    assert sealed[3:6] == (1, None, None) and sealed[7] == 1 and sealed[9] == "sealed"
    ev = conn.execute("SELECT mutually_exclusive, n_markets, priority FROM kalshi_events").fetchall()
    assert ev == [(1, 2, 0)]
    assert conn.execute("SELECT market_id, result, outcome FROM kalshi_settlements").fetchall() == [
        ("kalshi:KXHOLBORNBYPARTY-26DEC31-RUK", "no", 0)]
    cs = fixture_json("kalshi_live_candles.json")["candlesticks"]
    dec = [{**cs[1], "end_period_ts": SEAL + 4 * 3600}]  # a December candle must never be written
    n = ingest.write_candles(conn, [("kalshi:KXHOLBORNBYPARTY-26DEC31-RUK", "batch", cs, None),
                                    ("kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ", "batch", cs[:3] + dec, None)])
    assert n == 7 + 2
    assert conn.execute("SELECT MAX(ts) FROM kalshi_candles").fetchone()[0] < SEAL
    assert seal.sealed_violations(conn) == {}
    assert seal.price_violations(conn) == {}


@pytest.mark.parametrize("plant,key", [
    ("INSERT INTO prices VALUES ('kalshi:KXHOLBORNBYPARTY-26DEC31-RUK', 1796083200, 0.5, NULL, NULL, NULL)", "prices_ts"),
    ("INSERT INTO kalshi_candles VALUES ('kalshi:X', 1796100000, NULL, NULL, NULL, 0, 0, NULL, NULL, 'none', NULL)",
     "candles_ts"),
    ("INSERT INTO kalshi_settlements VALUES ('kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ', 'yes', 1, 1790000000, 1, '')",
     "settlement_of_sealed"),
    ("INSERT INTO kalshi_settlements VALUES ('kalshi:Q', 'yes', 1, 1796083200, 1, '')", "settlements"),
    ("UPDATE markets SET outcome = 1 WHERE id = 'kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ'", "outcome_late"),
    ("UPDATE markets SET volume = 10 WHERE id = 'kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ'", "sealed_with_values"),
    ("UPDATE markets SET raw = '{\"volume_fp\": \"10\"}' WHERE id = 'kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ'",
     "sealed_raw_fields"),
    ("UPDATE markets SET open_time = 1796083200 WHERE id = 'kalshi:KXHOLBORNBYPARTY-26DEC31-ZZ'", "opened_in_december"),
])
def test_sealed_check_catches_planted_violations(tmp_path, fixture_json, plant, key):
    conn, _, _ = _mini_db(tmp_path, fixture_json)
    assert seal.sealed_violations(conn) == {}
    conn.execute(plant)
    assert key in seal.sealed_violations(conn)


@pytest.mark.parametrize("plant,key", [
    ("INSERT INTO prices VALUES ('kalshi:A', 1, 0.995, NULL, NULL, NULL)", "price_out_of_range"),
    ("INSERT INTO prices VALUES ('kalshi:A', 2, 0.005, NULL, NULL, NULL)", "price_out_of_range"),
    ("INSERT INTO prices VALUES ('kalshi:A', 3, 0.5, 0.4, 0.6, NULL)", "book_inconsistent"),
    ("INSERT INTO prices VALUES ('kalshi:A', 4, 0.5, 0.45, NULL, NULL)", "book_inconsistent"),
    ("INSERT INTO kalshi_candles VALUES ('kalshi:B', 5, 0.0, 0.5, NULL, 0, 0, NULL, NULL, 'none', NULL)", "candle_sides"),
    ("INSERT INTO kalshi_candles VALUES ('kalshi:B', 6, 0.4, 0.45, NULL, 0, 0, 0.425, 0.425, 'mid', NULL)",
     "rule_mismatch"),
])
def test_price_check_catches_planted_violations(tmp_path, fixture_json, plant, key):
    conn, _, _ = _mini_db(tmp_path, fixture_json)
    conn.execute(plant)
    assert key in seal.price_violations(conn)


def test_raw_cache_scan_finds_leaks(tmp_path):
    good = tmp_path / "a" / "x.json.gz"
    good.parent.mkdir()
    with gzip.open(good, "wt") as f:
        json.dump({"body": {"candlesticks": [{"end_period_ts": SEAL - 10}]}}, f)
    assert seal.scan_raw_cache(str(tmp_path))["files_with_violations"] == 0
    with gzip.open(tmp_path / "a" / "y.json.gz", "wt") as f:
        json.dump({"body": {"markets": [{"ticker": "T", "status": "active", "yes_bid_dollars": "0.5"}]}}, f)
    with gzip.open(tmp_path / "a" / "z.json.gz", "wt") as f:
        json.dump({"body": {"candlesticks": [{"end_period_ts": SEAL}]}}, f)
    r = seal.scan_raw_cache(str(tmp_path))
    assert r["files"] == 3 and r["files_with_violations"] == 2
