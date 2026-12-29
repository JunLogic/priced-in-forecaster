"""WS-7d: the Polymarket reader on synthetic pages. No network: a live read before the G3 pull must be refused (D-85.2)."""

import json
from datetime import datetime, timezone

import pytest

from implied.live import collect
from implied.method.bank import families, kalshi_live, polymarket_live as PM, sample
from runner_helpers import FX

NOW = int(datetime(2026, 11, 20, tzinfo=timezone.utc).timestamp())


def market(i, label, bid, ask, **kw):
    shown = (bid + ask) / 2 if ask - bid <= 0.10 + 1e-9 else bid   # the site shows the mid, or the last trade on a wide spread
    return {"id": str(i), "question": f"Will the treaty be signed {label}?", "slug": f"m{i}", "groupItemTitle": label,
            "description": "Resolves YES if the treaty is signed in time.", "outcomes": '["Yes", "No"]',
            "outcomePrices": json.dumps([str(shown), str(1 - shown)]), "clobTokenIds": f'["{i}1", "{i}2"]',
            "bestBid": bid, "bestAsk": ask, "lastTradePrice": bid, "volumeNum": 50000, "volume24hr": 1200.5,
            "startDateIso": "2026-06-01T00:00:00Z", "endDateIso": "2027-06-30T00:00:00Z", "closed": False, "active": True, **kw}


def event(i, title, markets, tag="Politics", **kw):
    return {"id": str(i), "slug": f"e{i}", "title": title, "tags": [{"label": tag, "slug": tag.lower()}], "markets": markets,
            "resolutionSource": "https://example.org/treaty", **kw}


PAGE1 = [event(1, "Treaty signed by?", [market(11, "by March 31, 2027", 0.20, 0.22), market(12, "by June 30, 2027", 0.40, 0.44),
                                        market(13, "by May 1, 2027", 0.3, 0.3, closed=True)]),
         event(2, "Who wins the vote?", [market(21, "A", 0.5, 0.52), market(22, "B", 0.3, 0.9)], negRisk=True)]
PAGE2 = [PAGE1[1], event(3, "Lakers vs Celtics", [market(31, "Lakers", 0.5, 0.52)], tag="Sports")]


def Recorded(*pages):
    return PM.RecordedPages([json.dumps(p).encode() for p in pages])


def test_a_live_read_before_the_g3_pull_is_refused(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("a request was sent")
    monkeypatch.setattr(collect.urllib.request, "urlopen", no_network)
    t = [PM.LIVE_FROM.timestamp() - 60]
    monkeypatch.setattr(collect.time, "time", lambda: t[0])      # the one clock both guards read
    marked = collect.Fetcher("https://gamma-api.polymarket.com")
    marked.recorded = True

    class Sub(PM.RecordedPages):                                 # a subclass could read anything
        recorded = "no"
    for fetch in (None, collect.Fetcher("https://gamma-api.polymarket.com"), marked, Sub([])):
        with pytest.raises(PM.LiveReadRefused, match="D-85.2"):
            PM.pull(fetch)
    with pytest.raises(TypeError):
        PM.pull(clock=lambda: 2e9)
    for url in ("https://gamma-api.polymarket.com", "https://clob.polymarket.com/x", "https://POLYMARKET.com."):
        with pytest.raises(PM.LiveReadRefused):                  # every other route goes through this class
            collect.Fetcher(url).get("events")
    with pytest.raises(AssertionError, match="a request was sent"):
        collect.Fetcher("https://api.elections.kalshi.com", min_interval=0).get("events")
    t[0] += 61
    with pytest.raises(AssertionError, match="a request was sent"):
        PM.pull()


def test_rows_have_the_kalshi_fields_and_the_d49_price():
    src = Recorded(PAGE1, PAGE2)
    rows, events, funnel = PM.pull(src, now=NOW, page_size=2, say=lambda s: None)
    from implied.live.collect import kalshi_scope
    k, _, _ = kalshi_live.rows_from_page(FX["pages"][0], kalshi_scope(FX["series"]), FX["as_of"], "p", "S")
    assert set(k[0]) <= set(rows[0]) and set(rows[0]) - set(k[0]) == {"venue"}
    by = {r["ticker"]: r for r in rows}
    assert set(by) == {"11", "12", "21", "22"}                   # closed, sports and the repeated event are out
    assert by["11"]["price"] == pytest.approx(0.21) and by["11"]["price_source"] == "mid"
    assert by["22"]["price_source"] == "last" and by["22"]["price"] == pytest.approx(0.3)   # spread over 10 cents
    assert by["11"]["volume_24h"] == 1200.5 and by["11"]["settlement_sources"] == [{"name": "", "url": "https://example.org/treaty"}]
    assert funnel["priced_in_scope_markets"] == 4 and funnel["pages"] == 2 and funnel["out_of_scope"] == 1
    assert len(by["11"]["raw_sha256"]) == 64 and funnel["complete"]


def test_a_broken_or_cut_list_says_so_and_an_old_last_trade_is_no_price(tmp_path):
    with pytest.raises(RuntimeError, match="expected a list"):
        PM.pull(Recorded(PAGE1, {"error": "x"}), now=NOW, page_size=2, say=lambda s: None)
    said = []
    assert not PM.pull(Recorded(PAGE1, PAGE2), now=NOW, page_size=2, max_pages=1, say=said.append)[2]["complete"] and "not complete" in said[0]
    old = "2026-01-01T00:00:00Z"
    page = [event(2, "Who wins the vote?", [market(21, "A", 0.5, 0.52, updatedAt=old), market(22, "B", 0.3, 0.9, updatedAt=old)], negRisk=True)]
    (tmp_path / "polymarket_events_00001.json").write_text(json.dumps(page), encoding="utf-8")
    rows, _, funnel = PM.pull(PM.RecordedPages(tmp_path), now=NOW, page_size=2, say=lambda s: None)
    assert [r["ticker"] for r in rows] == ["21"] and funnel["stale_last_trade"] == 1      # the two-sided quote still counts


def test_families_and_the_bank_filter_take_the_rows():
    rows, events, _ = PM.pull(Recorded(PAGE1, PAGE2), now=NOW, page_size=2, say=lambda s: None)
    fams = families.families_of(events)
    e2 = next(r["event_ticker"] for r in rows if r["ticker"] == "21")
    assert fams[e2]["relation"] == "mutually_exclusive" and set(fams[e2]["members"]) == {"21", "22"}
    e1 = next(r["event_ticker"] for r in rows if r["ticker"] == "11")
    assert fams[e1]["relation"] == "ladder_below" and fams[e1]["members"][0] == "11"

    class None_:
        seen = []

        def has_market(self, m):
            self.seen.append(m.venue)
            return False
    x = None_()
    kept, funnel = sample.filter_rows(rows, x)
    assert kept and set(x.seen) == {"polymarket"} and all(r["stratum"] for r in kept)
