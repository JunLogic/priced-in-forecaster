"""Kalshi adapter (D-49): price parsing, the D-49 price rule, routing, client calls. No network."""

import pytest

from implied.data.models import to_ts
from implied.data.sources import kalshi as k
from implied.data.store import MarketStore
from implied.forecaster.world import PriceCache


class FakeHttp:
    """Records GETs and serves canned payloads keyed by path."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, path, params=None):
        params = {kk: v for kk, v in (params or {}).items() if v is not None}
        self.calls.append((path, params))
        v = self.pages[path]
        return v.pop(0) if isinstance(v, list) else v


def client_with(pages):
    c = k.KalshiClient()
    c.http = FakeHttp(pages)
    return c


def test_dollars_int_is_cents_string_is_dollars():
    assert k.dollars(7) == 0.07
    assert k.dollars("0.0700") == 0.07 and k.dollars("0.99") == 0.99 and k.dollars(0.5) == 0.5
    assert k.dollars(None) is None and k.dollars("") is None and k.dollars(True) is None


def test_historical_candles_are_dollars_not_cents(fixture_json):
    """The /100 bug: historical candles carry dollar strings in `close`; $0.02 must not become 0.0002."""
    cs = k.parse_candles(fixture_json("kalshi_hist_candles_traded.json"))
    assert len(cs) == 12
    c0 = cs[0]
    assert (c0.bid, c0.ask, c0.last) == (0.02, 0.03, 0.02)
    assert c0.volume == pytest.approx(196.15) and c0.open_interest == pytest.approx(196.15)
    assert all(c.bid is None or c.bid >= 0.01 for c in cs)
    pts = k.parse_candlesticks("kalshi:X", fixture_json("kalshi_hist_candles_traded.json"))
    assert pts[0].price == pytest.approx(0.025) and pts[0].bid == 0.02 and pts[0].ask == 0.03


def test_live_candles_dollars_fields_and_empty_price(fixture_json):
    cs = k.parse_candles(fixture_json("kalshi_live_candles.json"))
    assert len(cs) == 29
    assert cs[0].last is None and cs[0].bid == 0.02 and cs[0].ask == 0.8  # price {} = no trade
    assert (cs[1].bid, cs[1].ask, cs[1].last, cs[1].volume) == (0.01, 0.02, 0.03, 1470.0)
    assert cs[2].bid is None  # yes_bid 0.00 = empty side
    assert [c.ts for c in cs] == sorted(c.ts for c in cs)


def test_legacy_integer_cent_candles(fixture_json):
    pts = k.parse_candlesticks("kalshi:A", fixture_json("kalshi_candlesticks.json"))
    assert [p.price for p in pts] == pytest.approx([0.06, 0.07, 0.075])
    assert pts[2].bid == 0.06 and pts[2].ask == 0.09


def test_rule_mid_when_two_sided_and_tight():
    r = k.rule_price(k.Candle(100, 0.40, 0.50, 0.30, 1.0, None), (100, 0.30))
    assert r.source == "mid" and r.price == pytest.approx(0.45)


def test_rule_spread_boundary_10c_inclusive():
    assert k.rule_price(k.Candle(1, 0.30, 0.40, None, 0, None), None).source == "mid"
    assert k.rule_price(k.Candle(1, 0.30, 0.41, None, 0, None), None).source == "none"


def test_rule_wide_spread_falls_back_to_recent_trade():
    r = k.rule_price(k.Candle(10 * 86400, 0.20, 0.60, None, 0, None), (5 * 86400, 0.33))
    assert r.source == "last_carried" and r.price == 0.33


def test_rule_stale_trade_beyond_7_days_is_missing(fixture_json):
    cs = k.parse_candles(fixture_json("kalshi_live_candles.json"))
    rs = k.rule_prices(cs)
    assert rs[2].source == "last" and rs[2].price == 0.01
    assert cs[7].ts - cs[2].ts == 7 * 86400 and rs[7].source == "last_carried"  # exactly 7 days: kept
    assert rs[8].source == "none" and rs[8].price is None  # 8 days: missing
    assert rs[0].source == "none"  # 78c spread, never traded


def test_rule_empty_sides_are_not_quotes():
    bid, ask = k._empty_side(0.0, 1.0)
    assert bid is None and ask is None
    c = k.parse_candles({"candlesticks": [{"end_period_ts": 5, "yes_bid": {"close": "0.0000"},
                                           "yes_ask": {"close": "1.0000"}, "price": {"close": None}}]})[0]
    assert c.bid is None and c.ask is None
    assert k.rule_price(c, None).price is None


def test_rule_tick_floor_clip_on_deci_cent():
    r = k.rule_price(k.Candle(1, 0.001, 0.003, None, 0, None), None)
    assert r.source == "mid" and r.raw_price == pytest.approx(0.002) and r.price == 0.01
    r = k.rule_price(k.Candle(1, 0.997, 0.999, None, 0, None), None)
    assert r.price == 0.99
    pts = k.parse_candlesticks("kalshi:D", {"candlesticks": [
        {"end_period_ts": 1, "yes_bid": {"close": "0.0010"}, "yes_ask": {"close": "0.0030"}, "price": {}}]})
    assert pts[0].price == 0.01 and pts[0].bid is None and pts[0].ask is None  # clipped: no book in prices


def test_prices_rows_read_back_as_rule_price_everywhere(fixture_json):
    """PriceCache and PricePoint.mid prefer the book; rows must still equal the D-49 price."""
    s = MarketStore()
    pts = k.parse_candlesticks("kalshi:L", fixture_json("kalshi_live_candles.json"))
    pts += k.parse_candlesticks("kalshi:H", fixture_json("kalshi_hist_candles_traded.json"))
    s.insert_prices(pts)
    pc = PriceCache(s)
    for p in pts:
        assert 0.01 <= p.price <= 0.99
        assert p.mid() == pytest.approx(p.price)
        assert pc.at(p.market_id, p.ts) == pytest.approx(p.price)
    assert all(p.price is not None for p in pts) and len(pts) == 7 + 12


def test_parse_market_series_is_event_ticker_and_deci_cent(fixture_json):
    deci, hurc, live = [k.parse_market(d, category="Economics") for d in fixture_json("kalshi_markets_v2.json")["markets"]]
    assert hurc.series == "HURCTOTMAJ-23DEC01" and hurc.raw["series_ticker"] == "HURCTOTMAJ"
    assert hurc.category == "economics" and hurc.outcome == 0 and hurc.bid is None  # yes_bid 0.00 = empty
    assert hurc.ask == 0.02 and hurc.last_price == 0.03 and hurc.volume == 3883.0
    assert hurc.resolve_time == to_ts("2023-12-04T17:38:00.323452Z")
    assert live.series == "KXHOLBORNBYPARTY-26DEC31" and live.ask is None  # yes_ask 1.00 = empty
    assert deci.raw["price_level_structure"] == "deci_cent" and deci.raw["price_ranges"][0]["step"] == "0.0010"
    m = k.parse_market({"ticker": "A-1", "event_ticker": "A-1"}, series_ticker="ASER")
    assert m.series == "A-1" and m.raw["series_ticker"] == "ASER" and m.url.endswith("/aser")


def test_old_fixture_still_parses(fixture_json):
    a, b = [k.parse_market(d) for d in fixture_json("kalshi_markets.json")["markets"]]
    assert a.series == "KXFEDDECISION-26DEC" and a.raw["series_ticker"] == "KXFEDDECISION"
    assert (b.bid, b.ask, b.last_price, b.outcome) == (0.12, 0.15, 0.13, 0)


def test_parse_event_mutually_exclusive(fixture_json):
    e = k.parse_event(fixture_json("kalshi_events.json")["events"][0])
    assert e["event_ticker"] == "KXAAAGASCDAZ-26DEC03" and e["series_ticker"] == "KXAAAGASCDAZ"
    assert e["mutually_exclusive"] is True


def test_route_of_uses_cutoff(fixture_json):
    cutoff = to_ts(fixture_json("kalshi_cutoff.json")["market_settled_ts"])
    assert cutoff == to_ts("2026-10-03T00:00:00Z")
    _, hurc, live = fixture_json("kalshi_markets_v2.json")["markets"]
    assert k.route_of(hurc, cutoff) == "historical"
    assert k.route_of(live, cutoff) == "live"  # settled 2026-10-09, after the cutoff
    assert k.route_of({"status": "active"}, cutoff) == "live"
    assert k.route_of(hurc, None) == "live"


def test_client_cutoff_events_and_market_listing(fixture_json):
    c = client_with({"historical/cutoff": fixture_json("kalshi_cutoff.json"),
                     "events": fixture_json("kalshi_events.json"),
                     "markets": [{"markets": [{"ticker": "A"}], "cursor": "c1"}, {"markets": [{"ticker": "B"}], "cursor": ""}],
                     "historical/markets": {"markets": [{"ticker": "H"}, {"ticker": "MVE", "mve_collection_ticker": "C"}],
                                            "cursor": ""}})
    assert c.cutoff() == to_ts("2026-10-03T00:00:00Z")
    c.cutoff()
    assert sum(1 for p, _ in c.http.calls if p == "historical/cutoff") == 1  # cached
    evs = list(c.iter_events(series_ticker="KXAAAGASCDAZ", min_close_ts=5))
    assert len(evs) == 2 and c.http.calls[-1] == ("events", {"limit": 200, "series_ticker": "KXAAAGASCDAZ", "min_close_ts": 5})
    ms = list(c.iter_market_dicts(series_ticker="S", min_close_ts=7, limit=None))
    assert [m["ticker"] for m in ms] == ["A", "B"]
    assert c.http.calls[-2][1] == {"limit": 1000, "series_ticker": "S", "min_close_ts": 7, "mve_filter": "exclude"}
    assert c.http.calls[-1][1]["cursor"] == "c1"
    hs = list(c.iter_market_dicts(series_ticker="S", min_close_ts=7, historical=True, limit=None))
    assert [m["ticker"] for m in hs] == ["H"]
    # series_ticker + mve_filter is a 400 on /historical/markets: filter MVE locally instead
    assert c.http.calls[-1] == ("historical/markets", {"limit": 1000, "series_ticker": "S"})


def test_client_candle_paths_and_batch(fixture_json):
    c = client_with({"historical/markets/T-1/candlesticks": fixture_json("kalshi_hist_candles_traded.json"),
                     "series/SER/markets/T-2/candlesticks": fixture_json("kalshi_live_candles.json"),
                     "markets/candlesticks": fixture_json("kalshi_batch_candles.json"),
                     "historical/cutoff": fixture_json("kalshi_cutoff.json")})
    hist = k.parse_market({"ticker": "T-1", "event_ticker": "T-1", "series_ticker": "SER", "status": "finalized",
                           "settlement_ts": "2026-09-20T00:00:00Z"})
    live = k.parse_market({"ticker": "T-2", "event_ticker": "T-2", "series_ticker": "SER", "status": "active"})
    assert len(c.candlesticks(hist, 0, 100)) == 12  # routed historical by the cutoff
    assert len(c.candlesticks(live, 0, 100)) == 7
    paths = [p for p, _ in c.http.calls]
    assert "historical/markets/T-1/candlesticks" in paths and "series/SER/markets/T-2/candlesticks" in paths
    b = c.batch_candle_payload(["KXBRPRESIDENT4-BRPRES26-4-RPIM", "KXEMPTY-26-X"], 0, 86400 * 10)
    assert c.http.calls[-1][1]["market_tickers"] == "KXBRPRESIDENT4-BRPRES26-4-RPIM,KXEMPTY-26-X"
    assert len(k.parse_candles(b["markets"][0])) == 5 and k.parse_candles(b["markets"][1]) == []
    with pytest.raises(ValueError):
        c.batch_candle_payload([f"T{i}" for i in range(101)], 0, 86400)
    with pytest.raises(ValueError):
        c.batch_candle_payload([f"T{i}" for i in range(100)], 0, 86400 * 200)


def test_client_rate_is_configurable():
    assert k.KalshiClient().http.min_interval == pytest.approx(1 / 2.5)
    assert k.KalshiClient(rps=1.0).http.min_interval == pytest.approx(1.0)
