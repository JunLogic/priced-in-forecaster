import sqlite3

import pytest

from implied.app.data import LeakError, MarketData
from implied.app.offline import OfflineError
from implied.app.sync import sync_live

from .helpers import DAY, T0, basic_store


@pytest.fixture
def data(tmp_path):
    return MarketData(basic_store(tmp_path / "pm.db"), mode="as_of")


def test_prices_after_as_of_raise(data):
    v = data.view(T0)
    assert v.price("pm:a") == pytest.approx(0.22, abs=1e-6)
    with pytest.raises(LeakError):
        v.prices.price("pm:a", T0 + DAY)


def test_hidden_market_raises_everywhere(data):
    v = data.view(T0, hidden={"pm:a"})
    assert "pm:a" not in v.open_ids()
    for read in (v.price, v.market, v.quote, v.key):
        with pytest.raises(LeakError):
            read("pm:a")
    assert v.siblings("pm:b") == []  # hidden sibling is not listed


def test_market_listed_after_as_of_is_invisible(data):
    v = data.view(T0)
    assert "pm:late" not in v.open_ids()
    with pytest.raises(LeakError):
        v.market("pm:late")  # metadata read
    with pytest.raises(LeakError):
        v.price("pm:late")
    assert "pm:late" in data.view(T0 + 12 * DAY).open_ids()


def test_outcomes_are_stripped(data):
    assert data.markets["pm:a"].outcome is None
    assert data.view(T0).market("pm:a").outcome is None


def test_as_of_staleness_and_no_snapshot_book(data):
    v = data.view(T0)
    q = v.quote("pm:a")
    assert not q.stale and q.bid is None and q.ask is None and q.volume is None  # snapshot-time values never shown
    qs = v.quote("pm:stale")  # last price T0-3d: older than the 3-day stale threshold? exactly 3 days -> not stale
    assert qs.last_trade_at == T0 - 3 * DAY
    v2 = data.view(T0 + DAY)
    assert "pm:stale" in v2.open_ids()  # within 4-day max age
    assert v2.quote("pm:stale").stale


class _FakePoly:
    def __init__(self, events):
        self.events = events

    def iter_events(self, closed=None, limit=500, **kw):
        return iter(self.events[:limit])


def _event(price=0.4):
    mk = lambda i, q: {"id": str(i), "question": q, "slug": f"m{i}", "outcomes": '["Yes","No"]',
                       "outcomePrices": f'["{price}","{1-price}"]', "clobTokenIds": f'["t{i}","n{i}"]',
                       "bestBid": price - 0.01, "bestAsk": price + 0.01, "volumeNum": 50000, "volume24hr": 10,
                       "liquidityNum": 1000, "createdAt": "2026-10-01T00:00:00Z", "updatedAt": "2026-11-27T00:00:00Z",
                       "startDate": "2026-10-01T00:00:00Z", "endDate": "2026-12-31T00:00:00Z", "active": True,
                       "closed": False}
    return {"id": 9, "slug": "ev", "title": "Event", "tags": [{"label": "Politics"}],
            "markets": [mk(1, "Will Z happen by December 31, 2026?"), mk(2, "Will Z happen by March 31, 2027?"),
                        {**mk(3, "Closed one"), "closed": True}, {**mk(4, "Tiny"), "volumeNum": 5}]}


def test_sync_is_idempotent_and_live_view_works(tmp_path):
    db = tmp_path / "live.db"
    now = 1_795_000_000
    a = sync_live(db, client=_FakePoly([_event()]), now=now, log=lambda s: None)
    b = sync_live(db, client=_FakePoly([_event()]), now=now + 5, log=lambda s: None)  # same minute
    assert (a["markets"], a["new"]) == (2, 2)
    assert (b["markets"], b["new"], b["updated"]) == (2, 0, 2)
    c = sqlite3.connect(db)
    assert c.execute("select count(*) from markets").fetchone()[0] == 2
    assert c.execute("select count(*) from prices").fetchone()[0] == 2
    live = MarketData(db, mode="live")
    v = live.view(now + 3600)
    q = v.quote("polymarket:1")
    assert q.bid == pytest.approx(0.39) and q.ask == pytest.approx(0.41) and q.volume == 50000
    assert q.price == pytest.approx(0.40) and not q.stale
    assert v.market("polymarket:1").raw["event_id"] == "9"
    assert live.view(now + 2 * 86400).quote("polymarket:1").stale  # > 24 h since last sync
    with pytest.raises(LeakError):
        live.view(now - 120).market("polymarket:1")  # synced (listed) after as_of


def test_sync_refuses_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("IMPLIED_OFFLINE", "1")
    with pytest.raises(OfflineError):
        sync_live(tmp_path / "live.db", client=_FakePoly([_event()]), log=lambda s: None)


def test_http_body_gzip_decoding():
    import gzip

    from implied.data.sources.base import decode_body

    assert decode_body(gzip.compress(b'{"a": 1}'), "gzip") == '{"a": 1}'
    assert decode_body(gzip.compress(b"[]")) == "[]"  # magic bytes, no header
    assert decode_body(b"[1]", "") == "[1]"
