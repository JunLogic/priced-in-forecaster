"""implied.method.bank.kalshi_live: the reader on a recorded-style fixture (no network)."""

import hashlib
import json
from pathlib import Path

import pytest

from implied.live.collect import RawStore, kalshi_scope
from implied.method.bank import kalshi_live

FX = json.loads((Path(__file__).parent / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF = FX["as_of"]


def write_raw(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "kalshi_series.json").write_text(json.dumps(FX["series"]), encoding="utf-8")
    for i, p in enumerate(FX["pages"], 1):
        (d / f"kalshi_events_{i:05d}.json").write_text(json.dumps(p), encoding="utf-8")
    for t, c in FX["candles"].items():
        (d / f"candles_{t}.json").write_text(json.dumps(c), encoding="utf-8")
    return d


class CountingFetch:
    """Serves the fixture like the API: series, then events pages by cursor; records every call."""

    def __init__(self):
        self.calls = []

    def get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if path == "series":
            return json.dumps(FX["series"]).encode()
        if path == "events":
            assert params["status"] == "open" and params["with_nested_markets"] == "true"
            return json.dumps(FX["pages"][1 if params.get("cursor") else 0]).encode()
        if path.endswith("/candlesticks"):
            return json.dumps(FX["candles"][path.split("/")[3]]).encode()
        raise RuntimeError(f"404 {path}")


def test_rows_from_page_enriches_the_live_rows():
    scope = kalshi_scope(FX["series"])
    rows, events, counts = kalshi_live.rows_from_page(FX["pages"][0], scope, AS_OF, "p1.json", "ABC")
    by = {r["ticker"]: r for r in rows}
    assert "KXNBA-26DEC-LAL" not in by and counts["out_of_scope"] == 1  # Sports category: out of the live scope
    a = by["KXPOLX-27-AL"]
    assert a["price"] == pytest.approx(0.63) and a["price_source"] == "mid" and a["spread"] == pytest.approx(0.02)
    assert a["open_interest"] == 10000 and a["volume"] == 80000 and a["volume_24h"] == 800
    assert a["rules_secondary"].startswith("If no leader") and a["rules_primary"].endswith("resolves to Yes.")
    assert a["can_close_early"] and "closes early" in a["early_close_condition"]
    assert a["category"] == "politics" and a["event_title"] == "Who will lead the party in 2027?" and a["mutually_exclusive"]
    assert a["raw_file"] == "p1.json" and a["raw_sha256"] == "ABC"
    assert [s["url"] for s in a["settlement_sources"]] == ["https://apnews.com/", "https://kalshi.com/"]  # raw; question drops kalshi
    # the untraded market keeps its MM quote as a D-49 price
    assert by["KXPOLX-27-CA"]["volume"] == 0 and by["KXPOLX-27-CA"]["price"] == pytest.approx(0.07)
    # every event of the page lists all its members (for families), priced or not
    assert [m["ticker"] for m in events["KXPOLX-27"]["markets"]] == ["KXPOLX-27-AL", "KXPOLX-27-BO", "KXPOLX-27-CA"]
    assert events["KXECONY-27"]["markets"][0]["strike_type"] == "greater"


def test_pull_paginates_keeps_raw_bodies_and_counts(tmp_path):
    f = CountingFetch()
    store = RawStore(tmp_path, "raw")
    rows, events, funnel = kalshi_live.pull(f, store, now=AS_OF, say=lambda *a: None)
    assert [c[0] for c in f.calls] == ["series", "events", "events"] and f.calls[2][1]["cursor"] == "p2"
    assert funnel["pages"] == 2 and funnel["priced_in_scope_markets"] == len(rows)
    tickers = {r["ticker"] for r in rows}
    assert "KXPOLW-28" in tickers and "KXNBA-26DEC-LAL" not in tickers
    assert set(store.manifest) == {"kalshi_series.json", "kalshi_events_00001.json", "kalshi_events_00002.json"}
    for name, sha in store.manifest.items():
        assert hashlib.sha256((tmp_path / "raw" / name).read_bytes()).hexdigest().upper() == sha
    r = next(r for r in rows if r["ticker"] == "KXPOLW-28")
    assert r["raw_file"] == "kalshi_events_00002.json" and r["raw_sha256"] == store.manifest["kalshi_events_00002.json"]


def test_anchor_prices_from_hourly_candles():
    f = CountingFetch()
    row = {"ticker": "KXPOLW-28", "series_ticker": "KXPOLW"}
    got = kalshi_live.anchor_prices(f, row, AS_OF)
    path, params = f.calls[0]
    assert path == "series/KXPOLW/markets/KXPOLW-28/candlesticks"
    assert params == {"start_ts": AS_OF - 8 * 86400, "end_ts": AS_OF, "period_interval": 60}
    # t-5d falls in a 30-hour gap of the fixture: the last candle before it is 30 h old, beyond the 24 h limit
    assert set(got) == {3, 7}
    assert got[3]["ts"] == AS_OF - 3 * 86400 and got[7]["ts"] == AS_OF - 7 * 86400
    assert got[3]["price"] > got[7]["price"]  # the fixture's mid drifts up
    assert all(0.01 <= a["price"] <= 0.99 and a["source"] == "mid" for a in got.values())


def test_anchor_gap_rule(monkeypatch):
    f = CountingFetch()
    monkeypatch.setattr(kalshi_live, "ANCHOR_MAX_GAP_S", 31 * 3600)
    got = kalshi_live.anchor_prices(f, {"ticker": "KXPOLW-28", "series_ticker": "KXPOLW"}, AS_OF, ks=(5,))
    assert set(got) == {5} and got[5]["ts"] == AS_OF - 5 * 86400 - 30 * 3600  # the stale candle, with its own time


def test_replay_fetcher_serves_a_raw_folder(tmp_path):
    d = write_raw(tmp_path / "raw")
    r = kalshi_live.ReplayFetcher(d)
    assert json.loads(r.get("series")) == FX["series"]
    assert json.loads(r.get("events", {"cursor": None}))["cursor"] == "p2"
    assert json.loads(r.get("events", {"cursor": "p2"}))["cursor"] == ""
    assert json.loads(r.get("events", {"cursor": "zz"})) == {"events": [], "cursor": ""}
    assert json.loads(r.get("series/KXPOLW/markets/KXPOLW-28/candlesticks"))["ticker"] == "KXPOLW-28"
    with pytest.raises(RuntimeError):
        r.get("series/X/markets/NOPE/candlesticks")
    assert isinstance(kalshi_live.make_fetcher(d), kalshi_live.ReplayFetcher)
    assert kalshi_live.make_fetcher(None).base == kalshi_live.KALSHI_PUBLIC_URL
