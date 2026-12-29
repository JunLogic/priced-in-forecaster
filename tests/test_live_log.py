"""Live forecast log (G4): hash chain, snapshot immutability, selection, collector, resolver, scorer, isolation, end to end.

Synthetic data only; no network, no model, no real database."""

import importlib.util
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import implied  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.live import arms, collect, db, resolve, score, select  # noqa: E402

AS_OF = int(datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc).timestamp())
DAY = 86400


def test_package_is_this_worktree():
    assert Path(implied.__file__).resolve().is_relative_to(ROOT)


# ------------------------------------------------------------------ synthetic markets
def kalshi_row(i, event, title, price=0.4, volume=9000.0, rules="", series="KXFOO", **raw):
    r = {"event_ticker": event, "series_ticker": series, "event_title": f"Event {event}", "mutually_exclusive": False,
         "strike_type": "", "yes_sub_title": ""}
    r.update(raw)
    return {"market_id": f"kalshi:{event}-{i}", "venue": "kalshi", "event_id": event, "series_id": series, "title": title,
            "rules": rules, "category": "politics", "open_time": AS_OF - 40 * DAY, "close_time": None, "expiry_time": None,
            "price": price, "bid": price - 0.01, "ask": price + 0.01, "last_price": price, "volume": volume,
            "token_id": f"{event}-{i}", "raw": json.dumps(r)}


def pm_row(i, event, title, price=0.3, volume=9000.0, end="2027-06-30"):
    ts = int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp())
    return {"market_id": f"polymarket:{event}{i}", "venue": "polymarket", "event_id": event, "series_id": event,
            "title": title, "rules": "", "category": "politics", "open_time": AS_OF - 40 * DAY, "close_time": ts,
            "expiry_time": ts, "price": price, "bid": None, "ask": None, "last_price": price, "volume": volume,
            "token_id": f"tok{event}{i}", "raw": json.dumps({"event_title": event, "tags": []})}


def pool():
    rows = []
    for e in range(30):
        for i in range(6):
            rows.append(kalshi_row(i, f"KXEV{e:02}-27JUN30", f"Will thing {e} reach level {i}?"))
    for e in range(10):
        for i in range(2):
            rows.append(pm_row(i, f"pm-event-{e}", f"Will policy {e} pass option {i} by June 30, 2027?"))
    return rows


# ------------------------------------------------------------------ the hash chain
def forecast(i, **kw):
    return {"snapshot_id": "S1", "snapshot_sha256": "AB" * 32, "venue": "kalshi", "market_id": f"kalshi:M{i}",
            "as_of": AS_OF, "as_of_utc": "2026-12-06T12:00:00Z", "horizon_days": 7.0, "arm": "B", "arm_version": "B:1",
            "p": 0.25, **kw}


@pytest.fixture
def con(tmp_path):
    return db.connect(tmp_path / "live.db")


def test_chain_verifies_and_links(con):
    stored = db.append_forecasts(con, [forecast(i) for i in range(5)])
    assert [r["seq"] for r in stored] == [1, 2, 3, 4, 5]
    assert stored[0]["prev_hash"] == db.GENESIS and stored[1]["prev_hash"] == stored[0]["row_hash"]
    assert db.verify_chain(con) == {"ok": True, "rows": 5, "head": stored[-1]["row_hash"], "seq": 5}
    more = db.append_forecasts(con, [forecast(9)])  # a second batch continues the same chain
    assert more[0]["prev_hash"] == stored[-1]["row_hash"] and db.verify_chain(con)["ok"]


def test_chain_tamper_is_detected(tmp_path):
    path = tmp_path / "live.db"
    con = db.connect(path)
    db.append_forecasts(con, [forecast(i) for i in range(5)])
    # the triggers stop an accident ...
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("UPDATE forecast_log SET p = 0.9 WHERE seq = 3")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("DELETE FROM forecast_log WHERE seq = 3")
    con.close()
    # ... a deliberate edit (drop the trigger, change a forecast) is shown by the chain
    raw = sqlite3.connect(path)
    raw.execute("DROP TRIGGER forecast_log_no_update")
    raw.execute("UPDATE forecast_log SET p = 0.9 WHERE seq = 3")
    raw.commit()
    raw.close()
    r = db.verify_chain(db.connect_readonly(path))
    assert r["ok"] is False and r["broken_at"] == 3 and "hash" in r["why"]


def test_chain_deletion_and_reorder_are_detected(tmp_path):
    for case in ("delete", "rehash_one_row"):
        path = tmp_path / f"{case}.db"
        con = db.connect(path)
        db.append_forecasts(con, [forecast(i) for i in range(5)])
        con.close()
        raw = sqlite3.connect(path)
        raw.execute("DROP TRIGGER forecast_log_no_update")
        raw.execute("DROP TRIGGER forecast_log_no_delete")
        if case == "delete":
            raw.execute("DELETE FROM forecast_log WHERE seq = 2")
        else:  # edit the row AND recompute its own hash: the NEXT row's prev_hash no longer matches
            p = 0.9
            row = dict(zip([c[1] for c in raw.execute("PRAGMA table_info(forecast_log)")],
                           raw.execute("SELECT * FROM forecast_log WHERE seq = 2").fetchone()))
            row["p"] = p
            new = db.row_hash(row["prev_hash"], row)
            raw.execute("UPDATE forecast_log SET p = ?, row_hash = ? WHERE seq = 2", (p, new))
        raw.commit()
        raw.close()
        r = db.verify_chain(db.connect_readonly(path))
        assert r["ok"] is False, case
        assert r["broken_at"] in (2, 3), (case, r)


def test_a_forecast_is_logged_once_and_p_is_a_probability(con):
    db.append_forecasts(con, [forecast(1)])
    with pytest.raises(sqlite3.IntegrityError):
        db.append_forecasts(con, [forecast(1)])
    assert db.verify_chain(con)["rows"] == 1  # the refused append left no partial row
    for bad in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError):
            db.append_forecasts(con, [forecast(2, p=bad)])
    assert db.verify_chain(con)["rows"] == 1


def test_chain_head_is_recorded(con):
    db.append_forecasts(con, [forecast(1), forecast(2)])
    h = db.record_head(con, "2026-12-06")
    assert h["seq"] == 2 and h["head"] == db.chain_head(con)[1]


# ------------------------------------------------------------------ snapshots are immutable
def snap(sid="20261206T120000Z"):
    return {"snapshot_id": sid, "created_utc": "2026-12-06T12:00:00+00:00", "as_of": AS_OF, "venues": "{}",
            "raw_manifest": "{}", "manifest_sha256": "CD" * 32, "code_version": None}


def test_snapshot_is_immutable(con):
    rows = pool()[:5]
    db.write_snapshot(con, snap(), rows)
    with pytest.raises(ValueError, match="immutable"):
        db.write_snapshot(con, snap(), rows)
    sid = "20261206T120000Z"
    con.execute("INSERT INTO targets VALUES (?,?,?,?,?,?,?,?,?,?,?)", (sid, "m", "kalshi", "e", 1, "2027-01-01", "t", .4, 9e3, "isolated", 0))
    con.execute("INSERT INTO clues VALUES (?,?,?,?,?,?,?,?,?)", (sid, "m", "c", 1, .5, .4, "CLUE", "0.5", "haiku:CLUE"))
    con.execute("INSERT INTO resolutions (snapshot_id, market_id, kind, value, observed_utc) VALUES (?,?,?,?,?)", (sid, "m", "t7", .4, "x"))
    db.record_head(con, "2026-12-06")
    con.commit()
    for stmt in ("UPDATE snapshots SET n_markets = 0", "DELETE FROM snapshots",
                 "UPDATE snapshot_markets SET price = 0.5", "DELETE FROM snapshot_markets",
                 "UPDATE targets SET rank = 1", "DELETE FROM targets", "UPDATE clues SET status = 'x'",
                 "DELETE FROM clues", "UPDATE resolutions SET value = 1", "DELETE FROM resolutions",
                 "UPDATE chain_heads SET head = 'x'", "DELETE FROM chain_heads"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute(stmt)
    assert len(db.snapshot_markets(con, "20261206T120000Z")) == 5
    db.write_snapshot(con, snap("20261213T120000Z"), rows)  # a new id is a new snapshot
    assert con.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2


def test_failed_snapshot_write_leaves_nothing(con):
    bad = pool()[:3] + [{**pool()[0]}]  # the same market twice violates the primary key
    with pytest.raises(sqlite3.IntegrityError):
        db.write_snapshot(con, snap(), bad)
    assert con.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 0


# ------------------------------------------------------------------ selection
def test_selection_is_deterministic_and_order_free():
    rows = pool()
    a, fa = select.select_targets(rows, AS_OF)
    b, fb = select.select_targets(list(reversed(rows)), AS_OF)
    assert [t["market_id"] for t in a] == [t["market_id"] for t in b] and fa == fb
    c, _ = select.select_targets(rows, AS_OF + 7 * DAY)  # another snapshot date draws another set
    assert [t["market_id"] for t in a] != [t["market_id"] for t in c]
    assert select.seed_for(AS_OF) == 20261206


def test_selection_rules():
    rows = pool()
    rows[0] = {**rows[0], "price": 0.02}  # outside the band
    rows[1] = {**rows[1], "volume": 100.0}  # below the floor
    rows[2] = {**rows[2], "title": "Will x happen?", "event_id": "KXNODATE", "raw": json.dumps(
        {"event_ticker": "KXNODATE", "series_ticker": "KXFOO"})}  # no deadline anywhere
    near = kalshi_row(0, "KXNEAR-26DEC12", "Will near thing happen?")  # deadline 6 days away
    rows.append(near)
    t, f = select.select_targets(rows, AS_OF, cap=300)
    ids = {x["market_id"] for x in t}
    assert rows[0]["market_id"] not in ids and rows[1]["market_id"] not in ids and rows[2]["market_id"] not in ids
    assert near["market_id"] not in ids
    per_event = {}
    for x in t:
        per_event[x["event_id"]] = per_event.get(x["event_id"], 0) + 1
    assert max(per_event.values()) <= select.PER_EVENT
    assert all(select.BAND[0] <= x["price"] <= select.BAND[1] and x["volume"] >= select.MIN_VOLUME for x in t)
    assert [x["rank"] for x in t] == list(range(1, len(t) + 1))
    assert f["kalshi"]["in_scope"] == 181 and f["kalshi"]["deadline_10d"] < f["kalshi"]["deadline_parsed"]


def test_selection_cap_and_venues_take_turns():
    t, f = select.select_targets(pool(), AS_OF, cap=20)
    assert len(t) == 20
    venues = [x["venue"] for x in t[:8]]
    assert set(venues) == {"kalshi", "polymarket"}  # both venues are in the first picks
    assert f["kalshi"]["selected"] + f["polymarket"]["selected"] == 20
    full, _ = select.select_targets(pool(), AS_OF)
    assert len(full) <= select.PER_SNAPSHOT


def test_selection_d54_filter_is_a_parameter_default_off():
    """D-70: D-54-listed events ARE allowed in the live log by default; ``exclude_d54=True`` turns the filter on."""
    ex = exclusions.load_exclusions()
    banned = sorted(ex.kalshi_events)[0]
    rows = pool() + [kalshi_row(0, banned, "Will banned thing happen?", rules="Resolves by June 30, 2027.")]
    t, _ = select.select_targets(rows, AS_OF, cap=300)
    assert any(x["event_id"] == banned for x in t)  # default OFF: the listed event is selected
    for kw in ({"exclude_d54": True}, {"exclude_d54": True, "exclusions": ex}):
        t, f = select.select_targets(rows, AS_OF, cap=300, **kw)
        assert not any(ex.has_event(x["event_id"]) or ex.has_id(x["market_id"]) for x in t)
        assert all(banned != x["event_id"] for x in t)
        exclusions.check_ids([x["market_id"] for x in t], "live selection")  # the D-54 guard itself accepts them
    # passing a list without the switch does not filter either
    t, _ = select.select_targets(rows, AS_OF, ex, cap=300)
    assert any(x["event_id"] == banned for x in t)


# ------------------------------------------------------------------ prices and collector
def test_rule_price_is_the_d49_rule():
    assert collect.rule_price(0.40, 0.46, 0.9, 1) == pytest.approx(0.43)
    assert collect.rule_price(0.40, 0.60, 0.9, 1) == pytest.approx(0.9)  # spread over 10c: last trade
    assert collect.rule_price(0.40, 0.60, 0.9, 8) is None  # last trade too old
    assert collect.rule_price(None, None, 0.0, 1) == 0.01 and collect.rule_price(0.99, 1.0, None, None) == 0.99
    assert collect.rule_price(0.5, 0.4, None, None) is None  # crossed book


def k_event(ticker, series, category, markets, title="T"):
    return {"event_ticker": ticker, "series_ticker": series, "category": category, "title": title, "sub_title": "",
            "mutually_exclusive": False, "markets": markets}


def k_market(ticker, event, title="Will it?", **kw):
    d = {"ticker": ticker, "event_ticker": event, "title": title, "yes_sub_title": "", "status": "active",
         "market_type": "binary", "rules_primary": "Resolves yes if it happens by Dec 31, 2027.", "rules_secondary": "",
         "open_time": "2026-10-01T00:00:00Z", "close_time": "2027-12-31T00:00:00Z", "updated_time": "2026-12-06T11:00:00Z",
         "yes_bid_dollars": "0.40", "yes_ask_dollars": "0.44", "last_price_dollars": "0.41", "volume_fp": "12000.00"}
    d.update(kw)
    return d


class FakeKalshi:
    def __init__(self):
        self.calls = []
        self.pages = [
            {"cursor": "c2", "events": [
                k_event("KXPOL-27", "KXPOL", "Politics", [k_market("KXPOL-27-A", "KXPOL-27"), k_market("KXPOL-27-B", "KXPOL-27", status="closed")]),
                k_event("KXNBA-26DEC", "KXNBA", "Sports", [k_market("KXNBA-26DEC-X", "KXNBA-26DEC")])]},
            {"cursor": "", "events": [
                k_event("KXECON-27", "KXECON", "Economics", [k_market("KXECON-27-A", "KXECON-27", yes_bid_dollars=None, yes_ask_dollars=None, last_price_dollars="0.2", updated_time="2026-11-01T00:00:00Z")]),
                k_event("KXCRYPTO-27", "KXCRYPTO", "Crypto", [k_market("KXCRYPTO-27-A", "KXCRYPTO-27")]),
                k_event("KXMVE-27", "KXMVE", "Politics", [k_market("KXMVE-27-A", "KXMVE-27", market_type="scalar")])]}]
        self.series = {"series": [{"ticker": "KXPOL", "category": "Politics", "tags": []},
                                  {"ticker": "KXNBA", "category": "Sports", "tags": ["Basketball"]},
                                  {"ticker": "KXECON", "category": "Economics", "tags": []},
                                  {"ticker": "KXCRYPTO", "category": "Crypto", "tags": []},
                                  {"ticker": "KXMVE", "category": "Politics", "tags": []}]}

    def get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if path == "series":
            return json.dumps(self.series).encode()
        assert path == "events" and params["status"] == "open" and params["with_nested_markets"] == "true"
        return json.dumps(self.pages[1 if params.get("cursor") else 0]).encode()


class DeadPolymarket:
    def get(self, path, params=None):
        raise RuntimeError("GET https://gamma.invalid/events failed: certificate verify failed")


def test_collector_scope_prices_raw_hashes_and_a_dead_venue(tmp_path):
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    snap_row, rows = collect.take_snapshot(tmp_path / "raw", now, {"kalshi": FakeKalshi(), "polymarket": DeadPolymarket()},
                                           say=lambda *a: None)
    status = json.loads(snap_row["venues"])
    assert status["kalshi"]["status"] == "ok" and status["polymarket"]["status"] == "unreachable"
    assert "certificate" in status["polymarket"]["error"]
    ids = {r["market_id"] for r in rows}
    # in scope: politics (open), economics (price from a last trade <= 7 d old? this one is stale -> dropped)
    assert ids == {"kalshi:KXPOL-27-A"}, ids
    c = status["kalshi"]
    assert c["out_of_scope"] == 2 and c["not_binary_or_not_open"] == 2 and c["no_price"] == 1  # sports+crypto; closed+scalar; stale last trade
    r = rows[0]
    assert r["price"] == pytest.approx(0.42) and r["event_id"] == "KXPOL-27" and r["category"] == "politics"
    assert json.loads(r["raw"])["event_ticker"] == "KXPOL-27"
    # every raw body is on disk and hashed
    manifest = json.loads(snap_row["raw_manifest"])
    d = tmp_path / "raw" / snap_row["snapshot_id"]
    assert set(manifest) == {p.name for p in d.iterdir()} and "kalshi_series.json" in manifest
    import hashlib
    for name, sha in manifest.items():
        assert hashlib.sha256((d / name).read_bytes()).hexdigest().upper() == sha
    with pytest.raises(FileExistsError):  # a snapshot id is never reused
        collect.RawStore(tmp_path / "raw", snap_row["snapshot_id"])


def test_collector_polymarket_parse_and_scope():
    ev = [{"slug": "will-x", "title": "Will X?", "negRisk": False, "tags": [{"label": "Politics"}], "markets": [
              {"id": "1", "question": "Will X happen?", "description": "By June 30, 2027.", "endDate": "2027-06-30T00:00:00Z",
               "outcomes": '["Yes","No"]', "outcomePrices": '["0.3","0.7"]', "clobTokenIds": '["t1","t2"]',
               "bestBid": 0.29, "bestAsk": 0.31, "lastTradePrice": 0.3, "volumeNum": 20000, "closed": False},
              {"id": "2", "question": "Closed one", "outcomes": '["Yes","No"]', "outcomePrices": '["1","0"]',
               "clobTokenIds": '["t3","t4"]', "closed": True},
              {"id": "3", "question": "Three-way", "outcomes": '["A","B","C"]'}]},
          {"slug": "nba-game", "title": "Lakers v Celtics", "tags": [{"label": "NBA"}], "markets": [
              {"id": "4", "question": "Lakers win?", "outcomes": '["Yes","No"]', "outcomePrices": '["0.5","0.5"]',
               "clobTokenIds": '["t5","t6"]', "bestBid": 0.49, "bestAsk": 0.51, "volumeNum": 9e5}]}]
    rows, c = collect.polymarket_rows(ev, AS_OF)
    assert [r["market_id"] for r in rows] == ["polymarket:1"]
    assert rows[0]["price"] == pytest.approx(0.30) and rows[0]["token_id"] == "t1" and rows[0]["event_id"] == "will-x"
    assert c["out_of_scope"] == 1 and c["closed"] == 1 and c["not_binary"] == 1


# ------------------------------------------------------------------ resolver and scorer (synthetic rows)
class FakeFetch:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, path, params=None):
        self.calls.append(path)
        for key, body in self.routes.items():
            if path.startswith(key):
                if isinstance(body, Exception):
                    raise body
                return json.dumps(body).encode()
        raise RuntimeError(f"404 {path}")


def seeded_log(con, as_of, n=6):
    rows = []
    for i in range(n):
        m = kalshi_row(i, f"KXEV{i // 2}-27JUN30", f"Will it {i}?", price=0.3)
        rows.append(m)
    db.write_snapshot(con, {**snap(), "as_of": as_of}, rows)
    log = []
    for i, m in enumerate(rows):
        for arm, p in (("B", 0.25), ("V12", 0.3 + 0.02 * i), ("P0", 0.3)):
            log.append({**forecast(i), "snapshot_id": "20261206T120000Z", "market_id": m["market_id"], "as_of": as_of, "arm": arm, "arm_version": f"{arm}:1", "p": p})
    db.append_forecasts(con, log)
    return rows


def candle(ts, bid, ask, close):
    return {"end_period_ts": ts, "yes_bid": {"close_dollars": bid}, "yes_ask": {"close_dollars": ask},
            "price": {"close_dollars": close}, "volume_fp": "10"}


def test_resolver_t7_and_final_written_once(tmp_path, con):
    as_of = AS_OF
    rows = seeded_log(con, as_of)
    t7 = as_of + 7 * DAY
    candles = {"candlesticks": [candle(t7 - 5 * DAY, "0.10", "0.12", "0.11"), candle(t7 - 3600, "0.50", "0.54", "0.52"),
                                candle(t7 + 3600, "0.9", "0.9", "0.9")]}
    market = {"market": {"status": "finalized", "result": "yes"}}
    fetch = FakeFetch({"series/": candles, "markets/": market})
    early = resolve.resolve_once(con, {"kalshi": fetch}, as_of + 3 * DAY, tmp_path)
    assert early == {"t7": 0, "t7_missing": 0, "final": 0, "errors": 0} and not fetch.calls  # nothing due before t+7
    got = resolve.resolve_once(con, {"kalshi": fetch}, t7 + DAY, tmp_path)
    assert got["t7"] == len(rows) and got["final"] == len(rows)
    vals = {(r["kind"]): r["value"] for r in con.execute("SELECT kind, value FROM resolutions")}
    assert vals["t7"] == pytest.approx(0.52) and vals["final"] == 1.0  # the candle after t+7 is not used
    again = resolve.resolve_once(con, {"kalshi": fetch}, t7 + 2 * DAY, tmp_path)
    assert again["t7"] == 0 and again["final"] == 0  # written once
    assert len(list((tmp_path / "resolve").iterdir())) > 0


def test_resolver_leaves_unresolved_and_failed_markets_for_later(tmp_path, con):
    seeded_log(con, AS_OF, n=2)
    t7 = AS_OF + 7 * DAY
    stale = {"candlesticks": [candle(t7 - 5 * DAY, "0.10", "0.12", "0.11")]}  # nothing within 2 days of t+7
    got = resolve.resolve_once(con, {"kalshi": FakeFetch({"series/": stale, "markets/": {"market": {"status": "active", "result": ""}}})},
                               t7 + DAY, tmp_path, say=lambda *a: None)
    assert got["t7"] == 0 and got["t7_missing"] == 2 and got["final"] == 0
    got = resolve.resolve_once(con, {"kalshi": FakeFetch({"series/": RuntimeError("boom"), "historical/": RuntimeError("gone")})},
                               t7 + DAY, tmp_path, say=lambda *a: None)
    assert got["errors"] >= 2 and con.execute("SELECT COUNT(*) FROM resolutions").fetchone()[0] == 0


def test_resolver_void_market_is_stored_without_a_value(tmp_path, con):
    seeded_log(con, AS_OF, n=2)
    t7 = AS_OF + 7 * DAY
    fetch = FakeFetch({"series/": {"candlesticks": [candle(t7 - 60, "0.4", "0.44", "0.42")]},
                       "markets/": {"market": {"status": "finalized", "result": ""}}})
    resolve.resolve_once(con, {"kalshi": fetch}, t7 + DAY, tmp_path)
    finals = list(con.execute("SELECT value, source FROM resolutions WHERE kind = 'final'"))
    assert finals and all(r[0] is None and r[1].endswith("void") for r in finals)


def test_score_only_matured_forecasts_and_the_math(tmp_path, con):
    rows = seeded_log(con, AS_OF, n=6)
    t7 = AS_OF + 7 * DAY
    for i, m in enumerate(rows):  # t+7 price 0.5 for all; final outcome alternates
        con.execute("INSERT INTO resolutions (snapshot_id, market_id, kind, value, observed_utc, source) VALUES (?,?,?,?,?,?)",
                    ("20261206T120000Z", m["market_id"], "t7", 0.5, "x", "kalshi"))
        if i < 4:
            con.execute("INSERT INTO resolutions (snapshot_id, market_id, kind, value, observed_utc, source) VALUES (?,?,?,?,?,?)",
                        ("20261206T120000Z", m["market_id"], "final", float(i % 2), "x", "kalshi"))
    con.commit()
    assert score.load(con, AS_OF + 3 * DAY) == []  # horizon not passed: nothing is reported
    loaded = score.load(con, t7 + 1)
    assert len(loaded) == 18
    rep = score.report(loaded, boots=200)
    assert score.kl(0.5, 0.25) == pytest.approx(0.5 * (2 ** 0.5 and __import__("math").log(0.5 / 0.25)) + 0.5 * __import__("math").log(0.5 / 0.75))
    b = rep["vs_t7_price"]["B"]["kl"]
    assert b["n"] == 6 and b["mean"] == pytest.approx(score.kl(0.5, 0.25))
    assert rep["vs_t7_price"]["P0"]["kl"]["mean"] < b["mean"]  # p = 0.3 is closer to 0.5 than 0.25
    diff = rep["paired_vs"]["P0 - B (KL, negative = P0 better)"]
    assert diff["mean"] < 0 and diff["ci95"][1] < 0
    o = rep["vs_outcome"]["B"]
    assert o["n"] == 4 and o["brier"] == pytest.approx(0.25 ** 2 * 2 / 4 + 0.75 ** 2 * 2 / 4)
    assert sum(c["n"] for c in o["calibration"]) == 4


SMOKE = "20261206T124117Z"  # the 6 Dec smoke snapshot; score.EXCLUDED_SNAPSHOT_IDS must name exactly this


def two_snapshot_log(con, n=4):
    """Synthetic live.db: a real weekly snapshot and the smoke snapshot, same as-of, both matured and resolved."""
    for sid, ev in (("20261206T120000Z", "KXREAL"), (SMOKE, "KXSMOKE")):
        rows = [kalshi_row(i, f"{ev}{i // 2}-27JUN30", f"Will it {i}?", price=0.3) for i in range(n)]
        db.write_snapshot(con, {**snap(sid), "as_of": AS_OF}, rows)
        db.append_forecasts(con, [{**forecast(i), "snapshot_id": sid, "market_id": m["market_id"], "as_of": AS_OF,
                                   "arm": arm, "arm_version": f"{arm}:1", "p": 0.25 if arm == "B" else 0.3}
                                  for i, m in enumerate(rows) for arm in ("B", "P0")])
        for m in rows:
            con.execute("INSERT INTO resolutions (snapshot_id, market_id, kind, value, observed_utc, source) VALUES (?,?,?,?,?,?)",
                        (sid, m["market_id"], "t7", 0.5, "x", "kalshi"))
    con.commit()


def test_smoke_snapshot_is_excluded_by_id(con):
    assert score.EXCLUDED_SNAPSHOT_IDS == (SMOKE,)
    two_snapshot_log(con)
    now = AS_OF + 8 * DAY
    rows = score.load(con, now)
    assert len(rows) == 8 and {r["snapshot_id"] for r in rows} == {"20261206T120000Z"}  # 4 markets x 2 arms, smoke gone
    assert not any("KXSMOKE" in r["event_id"] for r in rows)
    assert len(score.load(con, now, exclude=())) == 16  # the exclusion is the only thing removing them
    assert len(score.load(con, now, exclude=("20261206T120000Z",))) == 8  # exclusion is by snapshot id, nothing else
    summ = score.excluded_summary(con, now)
    assert summ == {"snapshot_ids": [SMOKE], "n_forecast_rows_in_log": 8, "n_matured_rows_excluded": 8}
    assert score.excluded_summary(con, AS_OF + 3 * DAY)["n_matured_rows_excluded"] == 0  # not matured yet
    assert score.excluded_summary(con, now, exclude=()) == {"snapshot_ids": [], "n_forecast_rows_in_log": 0,
                                                            "n_matured_rows_excluded": 0}
    rep = score.report(rows, boots=50, excluded=summ)
    assert rep["n_forecast_rows"] == 8 and rep["excluded"] == summ
    assert rep["vs_t7_price"]["B"]["kl"]["n"] == 4 and rep["vs_t7_price"]["B"]["kl"]["events"] == 2
    assert "excluded" not in score.report(rows, boots=50)


def test_score_script_excludes_smoke_and_reports_it(tmp_path, capsys, monkeypatch):
    path = tmp_path / "live.db"  # a synthetic db in a temp dir; the real live.db is never opened
    c = db.connect(path)
    two_snapshot_log(c)
    c.close()
    spec = importlib.util.spec_from_file_location("live_score_script", ROOT / "scripts" / "live" / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.time, "time", lambda: AS_OF + 8 * DAY)  # the 7-day horizon has passed
    out = tmp_path / "score.json"
    assert mod.main(["--db", str(path), "--out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["n_forecast_rows"] == 8
    assert rep["excluded"] == {"snapshot_ids": [SMOKE], "n_forecast_rows_in_log": 8, "n_matured_rows_excluded": 8}
    assert f"excluded from scoring: ['{SMOKE}'] -> 8 matured rows" in capsys.readouterr().out


# ------------------------------------------------------------------ isolation: G3 and confirmation code never read live.db
def test_no_live_db_read_from_g3_or_confirmation_code():
    """G3 code, the confirmation code, the forecaster and every other package must not name the live log's files.
    (``implied.app`` has its own, unrelated ``~/.implied/live.db`` for the desktop app; it is a different file.)"""
    bad = re.compile(r"priced-in-pc.{0,4}live|live_raw|implied\.live|from \.live|from \.\.live|\bLIVE_DB\b|import live\b")
    # ``implied.method`` (method v0, 12 Dec) reuses the live package's public HTTP client and chain hash formula
    # (``implied.live.collect.Fetcher``, ``implied.live.db.row_hash``); it may import them, but it never names the live
    # log's files (checked below).
    method = ROOT / "src" / "implied" / "method"
    skip = {ROOT / "src" / "implied" / "live", ROOT / "src" / "implied" / "app", method}
    watch = [p for p in (ROOT / "src" / "implied").rglob("*.py") if not skip & set(p.parents)]
    files = re.compile(r"priced-in-pc.{0,4}live|live_raw|(?<![\w.])live\.db|\bLIVE_DB\b|connect_readonly|db\.connect\(")
    assert [str(p) for p in method.rglob("*.py") if files.search(p.read_text(encoding="utf-8"))] == []
    watch += [p for sub in ("scripts/kalshi_confirm", "scripts/signal_test", "scripts/train_v1", "scripts/shrinkage",
                            "scripts/labels_v1", "scripts/label_bakeoff", "scripts/posthoc", "scripts/feasibility")
              for p in (ROOT / sub).rglob("*.py")]
    assert any("confirm" in p.parts for p in watch)  # the confirm code is among the files checked
    g3 = ROOT / "src" / "implied" / "g3"
    assert not g3.exists() or any(g3.rglob("*.py"))  # if G3 code exists on this base it is checked too
    hits = [str(p.relative_to(ROOT)) for p in watch if bad.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert hits == []
    # and the live package itself never names the research databases
    for p in (ROOT / "src" / "implied" / "live").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"priced-in-pc.{0,4}(pm|kalshi|feeds)\.db|sqlite3\.connect", text) or p.name == "db.py", p


# ------------------------------------------------------------------ frozen pieces
def test_v12_files_are_the_frozen_blobs():
    got = arms.check_v12_frozen(ROOT)
    assert got == arms.FROZEN_BLOBS


def test_arm_versions_change_with_the_frozen_inputs():
    b = arms.load_b()
    v = arms.versions(b)
    assert set(v) == {"B", "V12", "P0", "HP", "HP0"} and all(re.fullmatch(r"[A-Z0-9]+:[0-9A-F]{16}", x[0]) for x in v.values())
    b2 = json.loads(json.dumps(b))
    b2["kalshi"]["ladder"] += 0.01
    assert arms.versions(b2)["B"][0] != v["B"][0] and arms.versions(b2)["V12"][0] == v["V12"][0]


# ------------------------------------------------------------------ end to end with scripted model calls
def load_script(name):
    spec = importlib.util.spec_from_file_location(f"live_{name}", ROOT / "scripts" / "live" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scripted_labeller(prompt, cwd):
    ids = sorted(set(re.findall(r"T\d{5}-C\d", prompt)))
    labels = [{"pair_id": i, "label": "CLUE" if n % 3 else "UNRELATED", **({"strength": 0.6} if n % 3 else {})}
              for n, i in enumerate(ids)]
    labels[0] = {"pair_id": ids[0], "label": "BOUND"}
    return {"status": "reply", "reply": json.dumps({"labels": labels}), "wall_s": 0.0, "exit": 0,
            "tokens": {"input": 1, "cache_write": 0, "cache_read": 0, "output": 1}}


def scripted_haiku(prompt):
    parts = re.split(r"\n\n(?=k\d\d\n)", prompt)
    out = {p[:3]: float(re.search(r"is about (\d\.\d\d) \(", p)[1]) for p in parts[1:]}
    return {"status": "reply", "raw_reply": json.dumps(out), "wall_seconds": 0.0, "tokens": {}}


def test_end_to_end_scripted(tmp_path, monkeypatch):
    fc = load_script("forecast")
    monkeypatch.setattr(fc, "RUNS", tmp_path / "runs")
    path = tmp_path / "live.db"
    con = db.connect(path)
    db.write_snapshot(con, {**snap(), "venues": json.dumps({"kalshi": {"status": "ok"}, "polymarket": {"status": "unreachable"}})},
                      pool())
    con.close()
    rc = fc.run(["--db", str(path), "--limit", "12"], call=scripted_haiku, label_call=scripted_labeller, sleep=lambda s: None)
    assert rc == 0
    con = db.connect_readonly(path)
    assert db.verify_chain(con)["ok"]
    rows = [dict(r) for r in con.execute("SELECT * FROM forecast_log ORDER BY seq")]
    assert {r["arm"] for r in rows} == {"B", "P0", "V12", "HP", "HP0"}
    targets = [dict(r) for r in con.execute("SELECT * FROM targets")]
    assert len(targets) == 12
    by = {a: sum(r["arm"] == a for r in rows) for a in ("B", "P0", "V12", "HP", "HP0")}
    assert by["B"] == by["P0"] == 12 and by["HP"] == by["HP0"] == by["V12"] > 0
    assert all(0 < r["p"] < 1 and r["as_of"] == AS_OF and r["horizon_days"] == 7.0 for r in rows)
    assert {r["status"] for r in con.execute("SELECT status FROM clues")} >= {"CLUE", "KEY_HAIKU"}
    # the scripted model answers with the base rate, so HP == B up to the 2-decimal reference it is shown
    b = {r["market_id"]: r["p"] for r in rows if r["arm"] == "B"}
    for r in rows:
        if r["arm"] == "HP":
            assert abs(r["p"] - b[r["market_id"]]) < 0.006
    # a second run adds nothing (idempotent) and the chain still verifies
    n = len(rows)
    assert fc.run(["--db", str(path), "--limit", "12"], call=scripted_haiku, label_call=scripted_labeller, sleep=lambda s: None) == 0
    con = db.connect_readonly(path)
    assert con.execute("SELECT COUNT(*) FROM forecast_log").fetchone()[0] == n and db.verify_chain(con)["ok"]
    assert (tmp_path / "runs" / "CHAIN_HEAD.txt").read_text().startswith("20")


def test_no_llm_mode_logs_only_label_free_arms(tmp_path, monkeypatch):
    fc = load_script("forecast")
    monkeypatch.setattr(fc, "RUNS", tmp_path / "runs")
    path = tmp_path / "live.db"
    con = db.connect(path)
    db.write_snapshot(con, snap(), pool())
    con.close()
    assert fc.run(["--db", str(path), "--limit", "6", "--no-llm"]) == 0
    con = db.connect_readonly(path)
    assert {r[0] for r in con.execute("SELECT DISTINCT arm FROM forecast_log")} == {"B", "P0"}
