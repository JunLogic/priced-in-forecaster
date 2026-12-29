"""Kalshi world loader on a small planted database (no network, no kalshi.db)."""

import gc
import json
import sqlite3
import types

import numpy as np
import pytest

from implied.data.kalshi_closure import ClosureMask, ClosureOracle
from implied.data.kalshi_scorer import KalshiScorer, SettlementRecord
from implied.data.kalshi_world import SEAL_TS, load_kalshi_world
from implied.data.models import PricePoint, to_ts
from implied.data.store import MarketStore
from implied.forecaster.tasks import ForecastTask, TaskBuilder, build_context
from implied.forecaster.world import DAY, LeakError

# Values that exist only in forbidden places. None of them may be found anywhere under a World.
CLOSE_REVISED = 1795111111  # 2026-11-19, rewritten close_time of the early-closed market
SETTLE_TS = 1795222222
VOLUME = 987654321.0
LAST_PRICE, SNAP_BID, SNAP_ASK = 0.313131, 0.212121, 0.232323
DEC_PRICE, SEAL_PRICE = 0.424242, 0.434343
DEC_TS = SEAL_TS + 5 * 3600
FORBIDDEN_NUMBERS = {CLOSE_REVISED, SETTLE_TS, VOLUME, LAST_PRICE, SNAP_BID, SNAP_ASK, DEC_PRICE, SEAL_PRICE, DEC_TS}

OPENED = to_ts("2026-09-01")
END = to_ts("2026-11-25")
BID, ASK = next((b / 100, (b + 3) / 100) for b in range(2, 90)
                if round(0.5 * (b / 100 + (b + 3) / 100), 6) != 0.5 * (b / 100 + (b + 3) / 100))


def days(first, last, hour=5):
    return range(first + hour * 3600, last + hour * 3600 + 1, DAY)


def market_row(mid, event, series, title, category="financials", opened=OPENED, sealed=0, outcome=1):
    raw = {"event_title": f"{event} event", "event_sub_title": "2026", "mutually_exclusive": False,
           "tags": ["Interest Rates"], "frequency": "one_off", "kalshi_category": category.title(),
           "market_type": "binary", "yes_sub_title": "Above 5", "no_sub_title": "Above 5", "strike_type": "greater",
           "floor_strike": 5, "listing": "PLANTED_LISTING", "can_close_early": True,
           "expected_expiration_time": "2027-03-03T03:03:03Z", "result": "PLANTED_RAW_RESULT",
           "expiration_value": "PLANTED_RAW_EXPIRATION", "settlement_value_dollars": "PLANTED_RAW_VALUE",
           "close_time": "PLANTED_RAW_CLOSE", "volume_fp": "PLANTED_RAW_VOLUME", "_sealed": "PLANTED_SEALED"}
    return {"id": mid, "venue": "kalshi", "title": title, "rules": f"Resolves Yes if {title} before Jan 1, 2027.",
            "category": category, "open_time": opened, "close_time": CLOSE_REVISED, "resolve_time": SETTLE_TS,
            "outcome": outcome, "url": "https://kalshi.com/markets/x", "token_id": mid.split(":")[1],
            "series": event, "last_price": LAST_PRICE, "bid": SNAP_BID, "ask": SNAP_ASK, "volume": VOLUME,
            "raw": json.dumps(raw), "series_ticker": series, "event_ticker": event, "sealed": sealed,
            "route": "PLANTED_ROUTE", "priority": 0, "d32_split": "PLANTED_SPLIT", "needs_candles": 1}


A, B, C = "kalshi:KXA-1-T5", "kalshi:KXA-1-T6", "kalshi:KXC-1-T1"
GAP, SPORT, LATE, EMPTY, DECONLY = ("kalshi:KXA-1-T7", "kalshi:KXS-1-T1", "kalshi:KXC-2-T1", "kalshi:KXC-3-T1",
                                    "kalshi:KXC-4-T1")
GAP_T = to_ts("2026-10-15")
CLOSURE_TYPES = (ClosureOracle, ClosureMask)  # the two holders of close times


def build_db(path):
    MarketStore(path).close()
    c = sqlite3.connect(path)
    for col in ("series_ticker TEXT", "event_ticker TEXT", "sealed INTEGER", "route TEXT", "priority INTEGER",
                "d32_split TEXT", "needs_candles INTEGER"):
        c.execute(f"ALTER TABLE markets ADD COLUMN {col}")
    c.execute("CREATE TABLE kalshi_series (series_ticker TEXT PRIMARY KEY, title TEXT, category TEXT, frequency TEXT, "
              "tags TEXT, scope TEXT, recurring INTEGER, n_events INTEGER)")
    c.execute("CREATE TABLE kalshi_settlements (market_id TEXT PRIMARY KEY, result TEXT, outcome INTEGER, "
              "settlement_ts INTEGER, settlement_value REAL, expiration_value TEXT)")
    for st, scope in (("KXA", "core"), ("KXC", "core"), ("KXS", "sports")):
        c.execute("INSERT INTO kalshi_series (series_ticker, scope) VALUES (?, ?)", (st, scope))
    rows = [
        market_row(A, "KXA-1", "KXA", "Ten year yield above 5 percent"),
        market_row(B, "KXA-1", "KXA", "Ten year yield above 6 percent", sealed=1),
        market_row(GAP, "KXA-1", "KXA", "Ten year yield above 7 percent"),
        market_row(C, "KXC-1", "KXC", "Inflation yield report above 3 percent", category="economics"),
        market_row(SPORT, "KXS-1", "KXS", "Team wins the yield cup", category="sports"),
        market_row(LATE, "KXC-2", "KXC", "Opened in December yield", opened=SEAL_TS + 60),
        market_row(EMPTY, "KXC-3", "KXC", "Yield market without prices"),
        market_row(DECONLY, "KXC-4", "KXC", "Yield market with December prices only"),
    ]
    cols = list(rows[0])
    c.executemany(f"INSERT INTO markets ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                  [[r[k] for k in cols] for r in rows])
    prices = []
    for i, mid in enumerate((A, B, C, SPORT, LATE)):
        for k, t in enumerate(days(OPENED, END)):
            if k % 2:
                prices.append((mid, t, round(0.5 * (BID + ASK), 6), BID, ASK, 10.0))
            else:
                prices.append((mid, t, round(0.2 + 0.1 * i + 0.001 * (k % 50), 6), None, None, 0.0))
    prices += [(GAP, t, 0.5, None, None, 1.0) for t in days(OPENED, GAP_T - 10 * DAY)]
    prices += [(GAP, t, 0.6, None, None, 1.0) for t in days(GAP_T + 5 * DAY, END)]
    for mid in (A, B, C, DECONLY):
        prices += [(mid, SEAL_TS, SEAL_PRICE, None, None, VOLUME), (mid, DEC_TS, DEC_PRICE, None, None, VOLUME)]
    c.executemany("INSERT INTO prices VALUES (?,?,?,?,?,?)", prices)
    c.executemany("INSERT INTO kalshi_settlements VALUES (?,?,?,?,?,?)", [
        (A, "PLANTED_RESULT", 1, SETTLE_TS, 1.0, "PLANTED_EXPIRATION"),
        (B, "PLANTED_SEALED_RESULT", 1, SETTLE_TS, 1.0, "PLANTED_EXPIRATION"),  # a settlement on a sealed market
        (C, "PLANTED_DEC_RESULT", 0, DEC_TS, 0.0, "PLANTED_EXPIRATION"),  # a December settlement
    ])
    c.commit()
    c.close()
    return path


@pytest.fixture
def db(tmp_path):
    return build_db(tmp_path / "kalshi_fixture.db")


@pytest.fixture
def world(db):
    return load_kalshi_world(db, window=("2026-10-01", "2026-11-30"))


def reachable(root, skip=()):
    """Every object under ``root`` (not through modules, classes or function globals), plus SQLite contents.
    Objects of the ``skip`` types are not entered."""
    seen, stack, atoms, objects = set(), [root], [], []
    while stack:
        o = stack.pop()
        if id(o) in seen or isinstance(o, (type, types.ModuleType, *skip)):
            continue
        seen.add(id(o))
        objects.append(o)
        if isinstance(o, (str, bytes, int, float)):
            atoms.append(o)
        elif isinstance(o, np.ndarray):
            stack.extend(o.tolist())
        elif isinstance(o, np.generic):
            atoms.append(o.item())
        elif isinstance(o, sqlite3.Connection):
            atoms.extend(o.iterdump())
            for table, in o.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
                for row in o.execute(f"SELECT * FROM {table}").fetchall():
                    atoms.extend(tuple(row))
        elif isinstance(o, types.FunctionType):
            stack.extend([o.__closure__, o.__defaults__])
        else:
            stack.extend(gc.get_referents(o))
            if hasattr(o, "__dict__"):
                stack.append(vars(o))
    return atoms, objects


def forbidden_in(atoms):
    bad = [a for a in atoms if isinstance(a, str) and ("PLANTED" in a or any(str(int(n)) in a for n in
           (CLOSE_REVISED, SETTLE_TS, VOLUME, DEC_TS)) or "0.424242" in a or "0.434343" in a or "2027-03-03" in a)]
    return bad + [a for a in atoms if isinstance(a, (int, float)) and a in FORBIDDEN_NUMBERS]


def test_nothing_forbidden_is_reachable_from_the_world(world, db):
    # The one forbidden value a world holds is a close before the seal, inside the ClosureOracle and its mask,
    # which only ever compare it with a time (tests/test_kalshi_asof.py). Everywhere else there is nothing.
    assert set(forbidden_in(reachable(world)[0])) == {CLOSE_REVISED}
    atoms, objects = reachable(world, skip=CLOSURE_TYPES)
    assert A in atoms and "Above 5" in atoms  # the walk does reach market data
    assert forbidden_in(atoms) == []
    assert not any(isinstance(o, (KalshiScorer, SettlementRecord)) for o in objects)
    assert [r[2] for r in world.store.conn.execute("PRAGMA database_list")] == [""]  # source file not attached
    for m in list(world.markets.values()) + list(world.index.markets):
        assert (m.outcome, m.close_time, m.resolve_time, m.volume, m.last_price, m.bid, m.ask) == (None,) * 7
        assert not {"result", "expiration_value", "settlement_value_dollars", "expected_expiration_time", "listing",
                    "_sealed", "can_close_early", "close_time", "volume_fp"} & set(m.raw)
    # positive control: the walk finds a planted value and a scorer when they are there
    world.leak = {"x": [CLOSE_REVISED], "s": KalshiScorer(db)}
    atoms, objects = reachable(world, skip=CLOSURE_TYPES)
    assert CLOSE_REVISED in forbidden_in(atoms) and any(isinstance(o, KalshiScorer) for o in objects)


def test_no_view_or_store_read_shows_sealed_data(world):
    assert set(world.markets) == {A, B, GAP, C}
    for ts, vs in world.cache.series.values():
        assert ts.max() < SEAL_TS and DEC_PRICE not in vs and SEAL_PRICE not in vs
    for as_of in (to_ts("2026-10-20"), SEAL_TS, SEAL_TS + 3 * DAY, SEAL_TS + 30 * DAY):
        view = ForecastTask("t", A, as_of, 7.0, "forecast", "siblings").view(world)
        for mid in world.markets:
            assert view.price(mid) not in (DEC_PRICE, SEAL_PRICE)
            assert view.earlier(as_of - DAY).price(mid) not in (DEC_PRICE, SEAL_PRICE)
            with pytest.raises(LeakError):
                view.price(mid, as_of + 1)
            p = world.store.price_at(mid, as_of)
            assert p.ts <= as_of and p.ts < SEAL_TS
            assert all(q.ts < SEAL_TS for q in world.store.price_series(mid))
        for m in world.store.markets_open_at(as_of) + [world.store.get_market(A, as_of=as_of)]:
            assert m.outcome is None and m.close_time is None and m.resolve_time is None
    for call in (lambda: world.store.outcome(A), world.store.resolved_markets):
        with pytest.raises(LeakError):
            call()
    as_of = to_ts("2026-10-20")
    ctx = build_context(world, ForecastTask("t", A, as_of, 7.0, "masked", "siblings"))
    assert ctx.target_close == "" and B in ctx.allowed_ids and A not in ctx.allowed_ids
    assert all(c.close == "" for c in ctx.candidates)
    atoms, _ = reachable(ctx)
    assert forbidden_in(atoms) == []
    with pytest.raises(LeakError):
        ForecastTask("t", A, as_of, 7.0, "masked", "siblings").view(world).price(A)


def test_revising_forbidden_fields_changes_nothing(db):
    # as-ofs stop before both close times: that a market has already closed is allowed to show (D-52)
    def snapshot():
        w = load_kalshi_world(db, window=("2026-10-01", "2026-11-30"))
        tasks = TaskBuilder(w, seed=3).build(20, start=to_ts("2026-10-01"), end=to_ts("2026-11-10"))
        assert tasks
        return (list(w.store.conn.iterdump()), [t.to_json() for t in tasks],
                [build_context(w, t).render() for t in tasks])

    before = snapshot()
    c = sqlite3.connect(db)
    c.execute("UPDATE markets SET close_time = ?, outcome = 0, resolve_time = 5, volume = 1, sealed = 1 - sealed",
              (to_ts("2026-11-28"),))
    c.execute("UPDATE kalshi_settlements SET outcome = 1 - outcome, result = 'changed'")
    c.execute("UPDATE prices SET price = 0.99 WHERE ts >= ?", (SEAL_TS,))
    c.commit()
    c.close()
    assert snapshot() == before


def test_loader_connection_cannot_read_forbidden_columns(db):
    from implied.data.kalshi_world import _open_source

    src = _open_source(db)
    for q in ("SELECT close_time FROM markets", "SELECT outcome FROM markets", "SELECT * FROM markets",
              "SELECT volume FROM markets", "SELECT sealed FROM markets", "SELECT * FROM kalshi_settlements",
              "SELECT id FROM markets WHERE close_time > 0", "DELETE FROM prices"):
        with pytest.raises(sqlite3.DatabaseError, match="prohibited|not authorized"):
            src.execute(q).fetchall()
    src.close()


def test_price_cache_equals_stored_price_and_price_at_is_as_of(world, db):
    src = sqlite3.connect(db)
    for mid in world.markets:
        rows = src.execute("SELECT ts, price, bid, ask, volume FROM prices WHERE market_id = ? AND ts < ? ORDER BY ts",
                           (mid, SEAL_TS)).fetchall()
        ts, vs = world.cache.series[mid]
        assert ts.tolist() == [r[0] for r in rows] and vs.tolist() == [r[1] for r in rows]
        for t, price, bid, ask, volume in rows:
            assert world.cache.at(mid, t, max_age=0) == price
            assert world.store.price_at(mid, t) == PricePoint(mid, t, price, bid, ask, volume)
            before = world.store.price_at(mid, t - 1)
            assert before is None or before.ts < t
    assert 0.5 * (BID + ASK) != round(0.5 * (BID + ASK), 6)  # the fixture exercises the rounding case
    src.close()


def test_open_markets_use_only_prices_at_or_before_t(world):
    assert world.cache.last_ts(GAP) > GAP_T  # it trades again later
    pos = world.index.pos
    assert not world.index.open_mask(GAP_T)[pos[GAP]] and world.index.open_mask(GAP_T)[pos[A]]
    assert GAP not in world.index.siblings(A, GAP_T)
    assert GAP not in [m for m, _ in world.index.search("Ten year yield", GAP_T)]
    assert GAP not in [m.id for m in world.store.markets_open_at(GAP_T)]
    for t in range(OPENED - 2 * DAY, SEAL_TS + 8 * DAY, DAY):
        expected = [world.cache.at(m.id, t) is not None and t < CLOSE_REVISED for m in world.index.markets]
        assert world.index.open_mask(t).tolist() == expected
        assert [m.id for m in world.store.markets_open_at(t)] == sorted(
            m.id for m, e in zip(world.index.markets, expected) if e)


def test_selectors_and_filters(db):
    w = load_kalshi_world(db, event_tickers=["KXA-1", "KXS-1", "KXC-2", "KXC-3", "KXC-4"])
    assert set(w.markets) == {A, B, GAP}
    d = w.load_report["dropped"]
    assert (d["not_core_series"], d["opened_after_seal"], d["no_price_before_seal"]) == (1, 1, 1)
    assert w.load_report["events"] == 1 and w.load_report["events_requested"] == 5

    w = load_kalshi_world(db, market_ids=[A, C, SPORT, LATE, EMPTY, DECONLY, "kalshi:NOPE"])
    assert set(w.markets) == {A, C}
    assert w.load_report["dropped"] == {"not_found": 1, "not_core_series": 1, "other_category": 0, "sports": 0,
                                        "opened_after_seal": 1, "no_price_before_seal": 2}
    assert set(load_kalshi_world(db, market_ids=[A, C], categories=["Economics"]).markets) == {C}

    # GAP has no price from 4 days before the window to its end
    assert set(load_kalshi_world(db, window=(GAP_T, GAP_T)).markets) == {A, B, C}
    assert set(load_kalshi_world(db, window=("2026-09-01", "2026-09-02")).markets) == {A, B, GAP, C}


@pytest.mark.parametrize("kwargs", [
    {}, {"market_ids": [A], "event_tickers": ["KXA-1"]}, {"window": ("2026-11-01", "2026-12-01")},
    {"window": ("2026-11-02", "2026-11-01")}, {"market_ids": [A], "categories": ["sports"]},
    {"market_ids": [A], "categories": []}, {"event_tickers": ["KXS-1"]},
])
def test_bad_requests_are_refused(db, kwargs):
    with pytest.raises(ValueError):
        load_kalshi_world(db, **kwargs)


def test_one_string_is_not_a_list(db):
    with pytest.raises(TypeError):
        load_kalshi_world(db, event_tickers="KXA-1")


def test_scorer_returns_only_settlements_final_before_the_seal(db):
    s = KalshiScorer(db)
    a = s.record(A)
    assert (a.sealed, a.outcome, a.settlement_ts, a.close_time, a.lifetime_volume) == (
        False, 1, SETTLE_TS, CLOSE_REVISED, VOLUME)
    for mid in (B, C):  # marked sealed; settled in December
        r = s.record(mid)
        assert r.sealed and (r.outcome, r.result, r.settlement_ts, r.settlement_value, r.expiration_value,
                             r.lifetime_volume) == (None,) * 6
    assert s.record(LATE) is None and s.record("kalshi:NOPE") is None and s.outcome(B) is None
    assert set(s.records([A, B, LATE])) == {A, B}
    s.close()
