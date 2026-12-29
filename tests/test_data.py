from implied.data import MarketStore, demo_store, to_ts
from implied.data.models import Market, PricePoint
from implied.data.sources import kalshi, polymarket


def test_to_ts_variants():
    assert to_ts("2026-01-01") == to_ts("2026-01-01T00:00:00Z") == 1767225600
    assert to_ts(1767225600000) == 1767225600
    assert to_ts("1767225600") == 1767225600
    assert to_ts("2025-12-11 19:05:00+00") is not None
    assert to_ts(None) is None and to_ts("not a date") is None


def test_store_as_of_hides_future_and_outcomes():
    s = MarketStore()
    s.upsert_markets([
        Market("m:1", "x", "old market", open_time=100, close_time=1000, outcome=1),
        Market("m:2", "x", "future market", open_time=500, close_time=2000, outcome=0),
    ])
    s.insert_prices([PricePoint("m:1", 150, 0.4), PricePoint("m:1", 300, 0.6), PricePoint("m:1", 900, 0.99)])
    open_at = {m.id: m for m in s.markets_open_at(200)}
    assert set(open_at) == {"m:1"}
    assert open_at["m:1"].outcome is None  # outcome hidden from as-of reads
    assert s.price_at("m:1", 299).price == 0.4  # no look-ahead
    assert s.price_at("m:1", 100) is None
    assert s.get_market("m:2", as_of=200) is None
    assert s.get_market("m:1", as_of=200).outcome is None
    assert {m.id for m in s.resolved_markets()} == {"m:1", "m:2"}
    assert s.outcome("m:1") == 1


def test_polymarket_parser(fixture_json):
    items = fixture_json("polymarket_markets.json")
    ms = [polymarket.parse_market(d) for d in items]
    assert ms[2] is None  # three-outcome market skipped
    m = ms[0]
    assert m.id == "polymarket:700001" and m.token_id == "111" and m.series == "victoria-2026"
    assert (m.bid, m.ask, m.last_price) == (0.38, 0.40, 0.39)
    assert m.open_time == to_ts("2026-01-15") and m.outcome is None
    r = ms[1]
    assert r.outcome == 1 and r.resolve_time is not None and r.close_time == to_ts("2025-12-11")
    hist = polymarket.parse_price_history(m.id, fixture_json("polymarket_prices_history.json"))
    assert [p.price for p in hist] == [0.31, 0.33, 0.35]


def test_kalshi_parser_dollars_and_cents(fixture_json):
    payload = fixture_json("kalshi_markets.json")
    a, b = [kalshi.parse_market(d) for d in payload["markets"]]
    # series = event ticker (pm.db's series is the event, D-49); the series ticker stays in raw
    assert a.id == "kalshi:KXFEDDECISION-26DEC-H25" and a.series == "KXFEDDECISION-26DEC"
    assert a.raw["series_ticker"] == "KXFEDDECISION"
    assert (a.bid, a.ask, a.last_price) == (0.06, 0.08, 0.07) and a.volume == 123456.0
    assert "Hike 25bps" in a.title and a.outcome is None
    assert (b.bid, b.ask) == (0.12, 0.15) and b.outcome == 0
    cs = kalshi.parse_candlesticks(a.id, fixture_json("kalshi_candlesticks.json"))
    assert len(cs) == 3
    # D-49 rule: mid of a two-sided book with spread <= 10c
    assert cs[0].price == 0.06 and cs[1].price == 0.07 and cs[1].mid() == 0.07
    assert cs[2].bid == 0.06 and cs[2].ask == 0.09


def test_demo_store_is_deterministic_and_illustrative():
    a, b = demo_store(), demo_store()
    assert a.count() == b.count() and a.count()["markets"] >= 20
    m = a.get_market("demo:vic-coalition-govt")
    assert "ILLUSTRATIVE" in m.rules
    from implied.data import DEMO_AS_OF
    assert a.price_at(m.id, DEMO_AS_OF).mid() == b.price_at(m.id, DEMO_AS_OF).mid() == 0.39
