"""kalshi-tool: the denied family, no price of any open market in the denied modes, nothing after as_of (offline)."""

import json

import pytest

from implied.forecaster.exclusions import Exclusions
from implied.method.runners import kalshi_tool
from implied.method.runners.kalshi_tool import KalshiTool, Policy, run_tool

AS_OF = 1797014638  # 2026-12-11T18:43:58Z
NO_EXCL = Exclusions(frozenset({"KXTEST-ONLY"}), frozenset(), frozenset())


def mkt(ticker, event, status="active", **kw):
    """A live API market with every field that could carry a price."""
    return {"ticker": ticker, "event_ticker": event, "title": f"Will {ticker} happen?", "status": status, "result": "",
            "open_time": "2026-01-01T00:00:00Z", "close_time": "2027-01-01T00:00:00Z", "rules_primary": "If it happens.",
            "yes_bid": 62, "yes_ask": 64, "no_bid": 36, "no_ask": 38, "last_price": 63, "previous_price": 61,
            "yes_bid_dollars": "0.6200", "yes_ask_dollars": "0.6400", "last_price_dollars": "0.6300", "volume": 98765,
            "volume_fp": "98765.00", "volume_24h": 4321, "open_interest": 55555, "liquidity_dollars": "777.0", **kw}


def settled(ticker, event, result, at):
    return mkt(ticker, event, "finalized", result=result, close_time=at, settlement_ts=at)


MARKETS = [mkt("KXNOM-28-AA", "KXNOM-28"), mkt("KXNOM-28-BB", "KXNOM-28"),
           mkt("KXNOMTWIN-28-AA", "KXNOMTWIN-28"),  # the same question in another event
           settled("KXNOM-24-AA", "KXNOM-24", "yes", "2024-08-20T00:00:00Z"),
           settled("KXNOM-24-BB", "KXNOM-24", "no", "2024-08-20T00:00:00Z"),
           settled("KXNOM-26-CC", "KXNOM-26", "yes", "2026-12-12T00:00:00Z"),  # settled after as_of
           settled("KXTEST-ONLY-Z", "KXTEST-ONLY", "yes", "2024-08-20T00:00:00Z")]
CANDLES = {"candlesticks": [{"end_period_ts": ts, "yes_bid": {"close_dollars": "0.6200"}, "yes_ask": {"close_dollars": "0.6400"},
                             "price": {"close_dollars": "0.6300"}, "volume_fp": "5"}
                            for ts in (AS_OF - 86400, AS_OF - 60, AS_OF + 3600)]}


class Api:
    def __init__(self):
        self.calls = []

    def get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        p = path.split("/")
        if path == "series":
            d = {"series": [{"ticker": "KXNOM", "title": "Party nominee", "category": "Politics", "tags": ["Primaries"]},
                            {"ticker": "KXRAIN", "title": "Rain in NYC", "category": "Climate", "tags": None}]}
        elif p[-1] == "candlesticks":
            d = CANDLES
        elif p[0] == "events":
            d = {"event": {"event_ticker": p[1], "title": "E", "markets": [m for m in MARKETS if m["event_ticker"] == p[1]]}}
        elif p[0] == "markets" and len(p) == 2:
            got = [m for m in MARKETS if m["ticker"] == p[1]]
            if not got:
                raise RuntimeError(f"GET {path} -> 404")
            d = {"market": got[0]}
        elif path == "markets":
            want = {"settled": ("finalized",), "open": ("active",)}[params["status"]]
            d = {"markets": [m for m in MARKETS if m["status"] in want and (
                m["ticker"].startswith(params["series_ticker"] + "-") or m["event_ticker"] == "KXTEST-ONLY")]}
        else:
            raise RuntimeError(f"GET {path} -> 404")
        return json.dumps(d).encode()


def policy(mode, tmp_path=None, **kw):
    deny = mode != "forecast"
    return Policy({"mode": mode, "as_of_ts": AS_OF, "denied_tickers": ["KXNOM-28-AA", "KXNOM-28-BB"] if deny else [],
                   "denied_events": ["KXNOM-28"] if deny else [],
                   "log_path": str(tmp_path / "calls.jsonl") if tmp_path else None, **kw}, exclusions=NO_EXCL)


def call(mode, *argv, tmp_path=None, api=None, **kw):
    return run_tool(argv, policy(mode, tmp_path, **kw), api or Api())


@pytest.mark.parametrize("mode", ["hidden_price", "stale_anchor"])
def test_target_and_family_are_refused_everywhere(mode, tmp_path):
    for argv in (("market", "KXNOM-28-AA"), ("market", "kxnom-28-bb"), ("event", "KXNOM-28"), ("market", "KXNOM-28-NEW"),
                 ("candlesticks", "KXNOM-28-AA"), ("candlesticks", "KXNOM-28-BB", "--period", "60")):
        api = Api()
        code, out = call(mode, *argv, tmp_path=tmp_path, api=api)
        assert code == 3 and "off limits" in out["refused"] and api.calls == [], argv
    code, out = call(mode, "markets", "--series", "KXNOM", "--status", "open")
    assert code == 0 and out["n"] == 0 and out["refused_markets"] == 2
    log = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log) == 6 and {r["status"] for r in log} == {"refused"}


PRICE_TOKENS = ("0.62", "0.63", "0.64", "62", "63", "64", "36", "38", "61", "98765", "4321", "55555", "777")


@pytest.mark.parametrize("mode", ["hidden_price", "stale_anchor"])
def test_a_twin_market_in_another_event_gives_no_price(mode):
    """Review M2-S1: the same question trades in other events, so no OPEN market shows any price, book or volume."""
    for period in ("60", "1440"):
        api = Api()
        code, out = call(mode, "candlesticks", "KXNOMTWIN-28-AA", "--period", period, api=api)
        assert code == 3 and "not settled" in out["refused"] and "prices" not in out
        assert not [p for p, _ in api.calls if p.endswith("candlesticks")]  # not even requested
    for argv in (("market", "KXNOMTWIN-28-AA"), ("event", "KXNOMTWIN-28"), ("markets", "--series", "KXNOMTWIN", "--status", "open")):
        code, out = call(mode, *argv)
        text = json.dumps(out)
        assert code == 0 and "KXNOMTWIN-28-AA" in text
        assert not [t for t in PRICE_TOKENS if t in text.replace(out["as_of"], "")], (argv, text)
        for key in ("bid", "ask", "price", "volume", "open_interest", "liquidity"):
            assert key not in text, (argv, key)


def test_forecast_mode_gives_prices_up_to_as_of_only():
    code, out = call("forecast", "candlesticks", "KXNOM-28-AA", "--days", "5")
    assert code == 0 and [p["price"] for p in out["prices"]] == [0.63, 0.63]
    assert max(p["at"] for p in out["prices"]) <= "2026-12-11T18:43:58Z"
    text = json.dumps(call("forecast", "market", "KXNOM-28-AA")[1])  # live quotes are newer than as_of: never shown
    assert "bid" not in text and "0.63" not in text


def test_outcomes_only_if_settled_by_as_of():
    for mode in ("hidden_price", "forecast"):
        code, out = call(mode, "markets", "--series", "KXNOM")
        assert code == 0 and out["outcome_counts"] == {"yes": 1, "no": 1} and "not_settled_by_as_of" not in out
        assert out["events"] == 1 and "KXNOM-26-CC" not in json.dumps(out)
        assert "count events" in out["note"]
        none = call(mode, "markets", "--series", "KXTYPO")[1]  # an empty answer must not read like a count
        assert none["n"] == 0 and "NO counts" in none["note"]
        late = call(mode, "market", "KXNOM-26-CC")[1]
        assert late["outcome"] is None and "close_time" not in late  # an early close after as_of would give it away
        assert call(mode, "market", "KXNOM-24-AA")[1]["outcome"] == "yes"
    assert call("hidden_price", "candlesticks", "KXNOM-24-AA")[0] == 0  # settled before as_of: prices are history


def test_test_only_events_are_refused_and_dropped():
    assert call("forecast", "market", "KXTEST-ONLY-Z")[0] == 3 and call("forecast", "event", "KXTEST-ONLY")[0] == 3
    code, out = call("forecast", "markets", "--series", "KXNOM")
    assert out["refused_markets"] == 1 and "KXTEST-ONLY" not in json.dumps(out)


def test_the_real_exclusion_list_is_the_default():
    p = Policy({"mode": "forecast", "as_of_ts": AS_OF})
    event = sorted(p.exclusions.kalshi_events)[0]
    assert "D-54" in p.why_denied(event)


def test_search_series_errors_usage_and_call_limit(tmp_path):
    code, out = call("hidden_price", "search", "nominee", "primaries", cache_dir=str(tmp_path / "cache"))
    assert code == 0 and [s["ticker"] for s in out["series"]] == ["KXNOM"]
    assert (tmp_path / "cache" / "kalshi_series.json").exists()
    assert call("forecast", "market", "KXNOPE-1")[0] == 1 and call("forecast", "frobnicate")[0] == 2
    codes = [call("forecast", "market", "KXNOM-24-AA", tmp_path=tmp_path, max_calls=3)[0] for _ in range(5)]
    assert codes == [0, 0, 0, 3, 3]


def test_main_reads_the_run_file(tmp_path, monkeypatch, capsysbinary):
    f = tmp_path / "kalshi_run.json"
    f.write_text(json.dumps({"mode": "stale_anchor", "as_of_ts": AS_OF, "denied_tickers": ["KXNOM-28-AA"],
                             "denied_events": ["KXNOM-28"], "log_path": str(tmp_path / "c.jsonl")}), encoding="utf-8")
    monkeypatch.setenv(kalshi_tool.RUN_FILE_ENV, str(f))
    assert kalshi_tool.main(["market", "KXNOM-28-AA"]) == 3
    assert json.loads(capsysbinary.readouterr().out)["as_of"] == "2026-12-11T18:43:58Z"
    assert isinstance(KalshiTool(Policy.from_env()).p.as_of, int)


def test_an_event_listed_after_as_of_does_not_exist_yet(monkeypatch):
    late = mkt("KXLATE-27-AA", "KXLATE-27", open_time="2026-12-12T00:00:00Z")
    monkeypatch.setitem(globals(), "MARKETS", [*MARKETS, late])
    for mode in ("forecast", "hidden_price"):
        code, out = call(mode, "event", "KXLATE-27")
        assert code and "no event KXLATE-27 at as_of" in json.dumps(out) and "title" not in out
    assert call("forecast", "event", "KXNOM-28")[1]["markets"]
