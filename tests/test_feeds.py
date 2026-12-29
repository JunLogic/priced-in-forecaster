"""F1 dated reference feeds: leak, seal and vintage tests, offline on planted data.

The last group reads the built ``feeds.db`` and ``feeds_raw`` (``IMPLIED_FEEDS_DB`` / ``IMPLIED_FEEDS_RAW``, by
default the files next to the repo on the Windows PC) and is skipped where they do not exist.
"""

import csv
import io
import json
import math
import os
import random
import re
import sqlite3
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from implied.data.models import to_ts
from implied.feeds import sources
from implied.feeds.classify import classify, load_mapping
from implied.feeds.store import SEAL, FeedRow, FeedStore, FeedView, SealError, epoch, iso_utc
from implied.feeds.thresholds import ladder_distances, realised_vol, threshold_distances
from implied.forecaster.world import DAY, LeakError

NY = "America/New_York"


def row(day, value, available=None, series="s", vintage=None):
    return FeedRow(series, "test", "http://example.invalid", day, value, "u", available or sources.end_of_day(day, "UTC"),
                   vintage, "2026-12-05T00:00:00Z", "0" * 64)


def days(first, n):
    d = date.fromisoformat(first)
    return [(d + timedelta(days=i)).isoformat() for i in range(n)]


@pytest.fixture
def store():
    return FeedStore.create(":memory:")


# -- availability ---------------------------------------------------------------------------------------------

def test_end_of_day_follows_the_venue_zone_and_daylight_saving():
    assert sources.end_of_day("2026-01-15", NY) == "2026-01-16T05:00:00Z"
    assert sources.end_of_day("2026-07-15", NY) == "2026-07-16T04:00:00Z"
    assert sources.end_of_day("2026-07-15", "UTC") == "2026-07-16T00:00:00Z"
    assert sources.end_of_day("2026-07-15", "Asia/Tokyo") == "2026-07-15T15:00:00Z"


def test_new_york_value_of_the_previous_day_is_not_readable_at_midnight_utc(store):
    store.add([row(d, v, sources.end_of_day(d, NY)) for d, v in (("2026-07-14", 1.0), ("2026-07-15", 2.0))])
    assert store.as_of("s", to_ts("2026-07-16")).value == 1.0
    assert store.as_of("s", to_ts("2026-07-16T04:00:00Z")).value == 2.0


# -- planted future -------------------------------------------------------------------------------------------

def test_planted_future_value_is_never_returned(store):
    t = to_ts("2026-06-10")
    store.add([row("2026-06-08", 100.0)])
    before = (store.as_of("s", t), store.history_as_of("s", t))
    store.add([
        row("2026-06-09", 666.0, iso_utc(t + 1)),            # published one second after t
        row("2026-06-15", 777.0),                            # a later day
        row("2026-06-08", 888.0, iso_utc(t + 3 * DAY)),      # a later correction of the day already visible
        row("2026-06-10", 999.0, iso_utc(t)),                # published by t, but dated the as-of date
    ])
    assert (store.as_of("s", t), store.history_as_of("s", t)) == before
    view = FeedView(store, t)
    assert view.latest("s").value == 100.0
    assert [r.value for r in view.history("s", 30)] == [100.0]
    assert view.latest("s", t - 100 * DAY) is None


def test_view_refuses_any_time_after_its_as_of(store):
    view = FeedView(store, to_ts("2026-06-10"))
    for ask in (lambda: view.latest("s", view.as_of + 1), lambda: view.history("s", 5, view.as_of + DAY)):
        with pytest.raises(LeakError):
            ask()
    assert view.earlier(view.as_of + 5 * DAY).as_of == view.as_of
    assert view.earlier(view.as_of - DAY).as_of == view.as_of - DAY


# -- sealed window --------------------------------------------------------------------------------------------

def test_sealed_rows_cannot_be_stored(store):
    assert SEAL == "2026-12-01T00:00:00Z"
    for available in (SEAL, "2026-12-01T05:00:00Z", "2027-01-01T00:00:00Z"):
        with pytest.raises(SealError):
            store.add([row("2026-11-29", 1.0), row("2026-11-30", 2.0, available)])
    assert store.series() == []  # the whole batch is refused
    with pytest.raises(sqlite3.IntegrityError):  # and the database itself refuses a row that bypasses add()
        store.conn.execute("INSERT INTO feed_values VALUES ('s','x','x','2026-11-30',1.0,'u',?,NULL,'x','x')", (SEAL,))
    store.add([row("2026-11-30", 2.0, "2026-11-30T23:00:00Z")])


def test_downloads_are_cut_before_they_are_kept():
    def get(url):
        assert "coed=2026-11-30" in url
        return b"observation_date,SP500\n2026-11-27,1\n2026-11-30,2\n2026-12-01,3\n"

    (f,) = sources.fetch_adapter("fred", "SP500", NY, get)
    assert f.data == b"observation_date,SP500\n2026-11-27,1\n" and f.rows_cut == 2


def test_yahoo_response_loses_its_live_quote_and_its_sealed_bars():
    stamps = [to_ts("2026-11-27T05:00:00Z"), to_ts("2026-11-30T05:00:00Z"), to_ts("2026-12-04T21:00:00Z")]
    body = {"chart": {"result": [{
        "meta": {"symbol": "GC=F", "currency": "USD", "exchangeTimezoneName": NY, "regularMarketPrice": 987654.0},
        "timestamp": stamps,
        "indicators": {"quote": [{k: [1.5, 987654.0, 987654.0] for k in ("open", "high", "low", "close", "volume")}]}}]}}
    data, cut = sources.reduce_yahoo(json.dumps(body).encode(), NY)
    assert cut == 2 and b"987654" not in data
    points = sources.rows_from_raw("yahoo", "GC=F", NY, [sources.RawFile("y.json", "yahoo", "GC=F", "u", data)])
    assert [(p.obs_date, p.value) for p in points] == [("2026-11-27", 1.5)]


def test_binance_candle_available_at_the_seal_is_cut():
    lines = [f"{to_ts(d) * 1_000_000},1,1,1,{v},1,0,0,0,0,0,0" for d, v in (("2026-11-29", 5), ("2026-11-30", 6))]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("x.csv", "\n".join(lines))
    f = sources._binance_file("ETHUSDT", "UTC", "2026-11", "u", lambda url: archive.getvalue())
    assert f.rows_cut == 1
    points = sources.rows_from_raw("binance", "ETHUSDT", "UTC", [f])
    assert [(p.obs_date, p.value, p.available_at_utc) for p in points] == [("2026-11-29", 5.0, "2026-11-30T00:00:00Z")]


def test_vintages_published_in_december_are_not_requested():
    assert sources.select_vintages(["2024-11-01", "2024-12-06", "2025-01-10", "2026-11-06", "2026-11-30",
                                    "2026-12-04"]) == ["2024-12-06", "2025-01-10", "2026-11-06"]


def test_next_day_publication():
    body = {"refRates": [{"effectiveDate": d, "percentRate": v} for d, v in
                         (("2026-11-24", 3.1), ("2026-11-25", 3.2), ("2026-11-27", 3.3), ("2026-11-30", 3.4))]}
    (f,) = sources.fetch_adapter("nyfed", "unsecured/effr", NY, lambda url: json.dumps(body).encode())
    points = sources.rows_from_raw("nyfed", "unsecured/effr", NY, [f])
    # Thanksgiving: the 25th is published on the 27th. The 27th is published on the 30th, which ends after the seal.
    assert [(p.obs_date, p.available_at_utc) for p in points] == [
        ("2026-11-24", "2026-11-26T05:00:00Z"), ("2026-11-25", "2026-11-28T05:00:00Z")]
    assert b"3.3" not in f.data and b"3.4" not in f.data


# -- vintages -------------------------------------------------------------------------------------------------

def alfred(*vintages):
    """vintages: (date, {observation: value})."""
    observations = sorted({d for _, values in vintages for d in values})
    lines = ["observation_date," + ",".join(f"X_{v.replace('-', '')}" for v, _ in vintages)]
    lines += [f"{d}," + ",".join(str(values.get(d, "")) for _, values in vintages) for d in observations]
    return [sources.RawFile("alfred__X__00.csv", "alfred", "X", "u", "\n".join(lines).encode())]


def load(store, points, series):
    store.add([FeedRow(series, "alfred", "u", p.obs_date, p.value, "u", p.available_at_utc, p.vintage, "x", "x")
               for p in points])


def test_a_revision_published_after_t_is_not_returned_for_t(store):
    files = alfred(("2026-02-11", {"2026-01-01": 100.0}),
                   ("2026-03-11", {"2026-01-01": 100.0, "2026-02-01": 101.0}),
                   ("2026-04-10", {"2026-01-01": 100.0, "2026-02-01": 150.0, "2026-03-01": 151.0}))
    load(store, sources.rows_from_raw("alfred", "X", NY, files), "x")
    load(store, sources.rows_from_raw("alfred", "X", NY, files, "mom"), "x:mom")
    march, april = to_ts("2026-04-01"), to_ts("2026-04-12")
    assert (store.as_of("x", march).obs_date, store.as_of("x", march).value) == ("2026-02-01", 101.0)
    assert store.as_of("x", march).vintage == "2026-03-11"
    assert store.as_of("x:mom", march).value == pytest.approx(1.0)
    assert [r.value for r in store.history_as_of("x", march)] == [100.0, 101.0]
    assert [r.value for r in store.history_as_of("x", april)] == [100.0, 150.0, 151.0]
    assert store.as_of("x:mom", april).value == pytest.approx(100 * (151 / 150 - 1))
    assert store.history_as_of("x:mom", april)[0].value == pytest.approx(50.0)
    # unchanged observations are not repeated
    assert store.conn.execute("SELECT COUNT(*) FROM feed_values WHERE series_id='x'").fetchone()[0] == 4


def test_a_release_is_dated_by_publication_not_by_period(store):
    load(store, sources.rows_from_raw("alfred", "X", NY, alfred(("2026-03-11", {"2026-02-01": 101.0}))), "x")
    assert store.as_of("x", to_ts("2026-03-01")) is None  # the month had ended; nothing had been published
    assert store.as_of("x", to_ts("2026-03-11")) is None  # release day
    assert store.as_of("x", to_ts("2026-03-12")) is None  # New York's 11th ends at 04:00 UTC on the 12th
    assert store.as_of("x", to_ts("2026-03-13")).value == 101.0


def test_derived_series_are_computed_inside_one_vintage():
    values = {"2025-01-01": 200.0, "2025-02-01": 202.0, "2026-01-01": 210.0}
    assert sources.derive(values, "yoy12") == {"2026-01-01": pytest.approx(5.0)}
    assert sources.derive(values, "mom") == {"2025-02-01": pytest.approx(1.0)}
    assert sources.derive(values, "diff") == {"2025-02-01": pytest.approx(2.0)}


# -- publication lag ------------------------------------------------------------------------------------------

EVIDENCE = Path(__file__).resolve().parents[1] / "eval/feeds/publication_lag.csv"
EIA_SPOT = ("fred:DCOILWTICO", "fred:DCOILBRENTEU", "fred:DHHNGSP")
BY_VINTAGE = EIA_SPOT + ("fred:NASDAQ100", "fred:NIKKEI225")
SP500_LAG_DAYS = 7


def evidence():
    with open(EVIDENCE, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ahead_of_publication(store):
    """Rows that claim to be available by a time at which FRED, as archived, did not yet show them."""
    bad = []
    for e in evidence():
        if e["evidence"] == "alfred":  # the vintage holds everything published by the end of that New York day
            seen = sources.end_of_day(e["vintage"], NY)
        else:  # an Internet Archive capture: what the page showed at that instant
            seen = iso_utc(datetime.strptime(e["vintage"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc))
        bad += [(e["series_id"], day, available, e["vintage"]) for day, available in store.conn.execute(
            "SELECT obs_date, available_at_utc FROM feed_values WHERE series_id = ? AND obs_date > ? "
            "AND available_at_utc <= ?", (e["series_id"], e["vintage_last_obs"], seen))]
    return bad


def test_evidence_covers_every_daily_fred_series():
    daily_fred = {s for s in load_mapping()["series"] if s.startswith("fred:")}
    seen = {}
    for e in evidence():
        seen.setdefault(e["series_id"], set()).add(e["vintage"])
    assert set(seen) == daily_fred
    assert all(len(v) >= 2 for v in seen.values())
    assert set(EIA_SPOT) <= {e["series_id"] for e in evidence() if int(e["obs_not_yet_published"]) > 0}


def test_series_that_lag_are_dated_by_publication():
    series = load_mapping()["series"]
    for s in BY_VINTAGE:
        assert (series[s]["adapter"], series[s]["kind"], series[s]["tz"]) == ("alfred", "release", NY), s
    assert series["fred:SP500"]["publication_lag_days"] >= SP500_LAG_DAYS


def test_a_market_close_stamp_on_an_eia_series_is_caught(store):
    # at the 23 Nov vintage FRED showed Henry Hub through 17 Nov
    store.add([row("2026-11-20", 3.0, sources.end_of_day("2026-11-20", NY), series="fred:DHHNGSP")])
    assert ahead_of_publication(store)
    later = FeedStore.create(":memory:")
    later.add([row("2026-11-20", 3.0, sources.end_of_day("2026-11-25", NY), series="fred:DHHNGSP")])
    assert ahead_of_publication(later) == []


def test_a_fixed_publication_delay_moves_rows_and_respects_the_seal():
    raw = sources.RawFile("fred__SP500.csv", "fred", "SP500", "u",
                          b"observation_date,SP500\n2026-11-20,1\n2026-11-23,2\n2026-11-24,3\n")
    points = sources.rows_from_raw("fred", "SP500", NY, [raw], lag_days=7)
    assert [(p.obs_date, p.available_at_utc) for p in points] == [
        ("2026-11-20", "2026-11-27T00:00:00Z"), ("2026-11-23", "2026-11-30T00:00:00Z")]


def test_alfred_vintages_cannot_be_stamped_in_another_zone():
    with pytest.raises(ValueError):
        sources.rows_from_raw("alfred", "X", "Asia/Tokyo", alfred(("2026-03-11", {"2026-02-01": 1.0})))


# -- ladder helper --------------------------------------------------------------------------------------------

def alternating(first="2026-05-01", n=40, step=0.01, series="yahoo:GC=F:close"):
    return [row(d, 100.0 * math.exp(step * (i % 2)), series=series) for i, d in enumerate(days(first, n))]


def test_threshold_distances_use_only_the_trailing_window_readable_at_t(store):
    store.add(alternating())
    t = to_ts("2026-06-01")  # latest readable: 31 May
    view = FeedView(store, t)
    (d,) = threshold_distances(view, "yahoo:GC=F:close", [120.0], "2026-06-26")
    assert (d.level_obs_date, d.level_age_days, d.days_to_deadline, d.n_returns) == ("2026-05-31", 1, 25, 29)
    assert d.sigma_daily == pytest.approx(0.01)
    assert d.log_ratio == pytest.approx(math.log(120.0 / d.level))
    assert d.sigma_units == pytest.approx(d.log_ratio / (0.01 * 5.0))
    assert d.difference == pytest.approx(120.0 - d.level)
    store.add([row("2026-05-31", 5000.0, iso_utc(t + 1), series="yahoo:GC=F:close"),  # correction published after t
               row("2026-06-01", 1.0, iso_utc(t), series="yahoo:GC=F:close")])        # dated the as-of date
    assert threshold_distances(view, "yahoo:GC=F:close", [120.0], "2026-06-26") == [d]


def test_volatility_counts_calendar_gaps_and_needs_enough_returns():
    rows = [row("2026-05-01", 100.0), row("2026-05-04", 100.0 * math.exp(0.03))]
    assert realised_vol(rows, min_returns=1) == (pytest.approx(math.sqrt(0.03**2 / 3)), 1)
    assert realised_vol(rows) == (None, 1)


def test_threshold_distances_need_a_fresh_level_and_a_live_deadline(store):
    store.add(alternating())
    assert threshold_distances(FeedView(store, to_ts("2026-06-20")), "yahoo:GC=F:close", [1.0], "2026-07-01") is None
    view = FeedView(store, to_ts("2026-06-01"))
    assert threshold_distances(view, "yahoo:GC=F:close", [1.0], "2026-05-31") is None
    assert threshold_distances(view, "yahoo:GC=F:close", [-1.0], "2026-06-01")[0].log_ratio is None


def test_ladder_distances_scale_to_threshold_units(store):
    store.add([row("2026-04-01", 178.0, "2026-05-09T04:00:00Z", series="alfred:PAYEMS:diff")])
    u = classify("kalshi", "Will above 100000 jobs be added in April 2026?", "", "KXPAYROLLS")
    (d,) = ladder_distances(FeedView(store, to_ts("2026-06-01")), u, [100000.0], "2026-06-05")
    assert d.level == pytest.approx(178000.0) and d.sigma_units is None
    assert d.log_ratio == pytest.approx(math.log(100000 / 178000))


# -- mapping --------------------------------------------------------------------------------------------------

def test_mapping_is_consistent():
    m = load_mapping()
    known = set(m["series"]) | {f"{s}:{k}" for s, e in m["series"].items() for k in e.get("derive", ())}
    ids = [r["id"] for r in m["rules"]]
    assert len(ids) == len(set(ids))
    for r in m["rules"]:
        assert r["class"] in m["classes"], r["id"]
        assert set(r["series"]) <= known, r["id"]
        assert r.get("ladder") is None or r["ladder"] in r["series"], r["id"]
        assert r["series"] or r["reason"], r["id"]
        for key in ("series_ticker", "title", "rules"):
            re.compile(r.get(key, ""))
    for s, e in m["series"].items():
        assert e["adapter"] in sources._FETCH, s


@pytest.mark.parametrize("venue, title, ticker, rules, cls, series", [
    ("polymarket", "Will Gold (GC) hit (HIGH) $5,300 by end of June?", None, "", "commodity", "yahoo:GC=F:close"),
    ("polymarket", "Will Ethereum dip to $1,500 in August?", None, "", "crypto_price", "binance:ETHUSDT:close"),
    ("polymarket", "Base FDV above $8B one day after launch?", None, "", "crypto_fdv", None),
    ("polymarket", "Will Tempo launch a token by June 30, 2026?", None, "", "none_other", None),
    ("kalshi", "Will average gas prices be above $3.50?", "KXAAAGASM", "If prices for United\xa0States are above",
     "commodity", "alfred:GASREGW"),
    ("kalshi", "Will average gas prices be above $3.50?", "KXAAAGASM", "If prices for New Jersey are above",
     "commodity", None),
    ("kalshi", "Will CBDC be banned?", "KXCBDCBAN", "", "none_other", None),
    ("kalshi", "CPI above 3%?", "KXCPIYOY", "", "macro_release", "alfred:CPIAUCNS:yoy12"),
    ("kalshi", "Will the Bank of Canada raise its target?", "KXCBRATEHIKE", "", "rates", "bis:CBPOL:CA"),
    ("kalshi", "Who will win?", "KXSOMETHING", "", "none_other", None),
])
def test_classify(venue, title, ticker, rules, cls, series):
    u = classify(venue, title, rules, ticker)
    assert u.cls == cls and (u.series[0] if u.series else None) == series


# -- the built database and raw files -------------------------------------------------------------------------

FEEDS_DB = Path(os.environ.get("IMPLIED_FEEDS_DB", r"E:\priced-in-pc\feeds.db"))
FEEDS_RAW = Path(os.environ.get("IMPLIED_FEEDS_RAW", r"E:\priced-in-pc\feeds_raw"))
needs_db = pytest.mark.skipif(not FEEDS_DB.exists(), reason="feeds.db not built on this machine")
needs_raw = pytest.mark.skipif(not (FEEDS_RAW / "manifest.json").exists(), reason="feeds_raw not on this machine")


@needs_db
def test_no_stored_row_is_in_the_sealed_window():
    store = FeedStore.open(FEEDS_DB)
    total, sealed = store.conn.execute(
        "SELECT COUNT(*), SUM(available_at_utc >= ? OR obs_date >= ? OR IFNULL(vintage, '') >= ? "
        "OR available_at_utc NOT GLOB '????-??-??T??:??:??Z') FROM feed_values",
        (SEAL, SEAL[:10], SEAL[:10])).fetchone()
    assert total > 0 and sealed == 0
    for series, latest in store.conn.execute("SELECT series_id, MAX(available_at_utc) FROM feed_values GROUP BY 1"):
        assert epoch(latest) < epoch(SEAL), series


@needs_db
def test_stored_rows_obey_the_timestamp_rules():
    store = FeedStore.open(FEEDS_DB)
    registry = load_mapping()["series"]
    # nothing is available before its observation date has ended in the venue's zone
    for series, day, available, vintage in store.conn.execute(
            "SELECT series_id, obs_date, available_at_utc, vintage FROM feed_values"):
        entry = registry.get(series) or registry[series.rpartition(":")[0]]
        assert available >= sources.end_of_day(day, entry["tz"]), (series, day)
        if entry["kind"] == "release":
            assert available == sources.end_of_day(vintage, NY), (series, day, vintage)
    rng = random.Random(202)
    for series in store.series():
        for _ in range(20):
            t = to_ts("2026-01-01") + rng.randrange(330) * DAY
            found = store.as_of(series, t)
            assert found is None or (epoch(found.available_at_utc) <= t and found.obs_date < iso_utc(t)[:10])


@needs_db
def test_no_stored_row_runs_ahead_of_the_observed_publication_lag():
    store = FeedStore.open(FEEDS_DB)
    assert ahead_of_publication(store) == []
    for series in EIA_SPOT:  # over the whole history: never in a vintage of the observation date itself
        total, early = store.conn.execute(
            "SELECT COUNT(*), SUM(vintage IS NULL OR vintage <= obs_date) FROM feed_values WHERE series_id = ?",
            (series,)).fetchone()
        assert total > 0 and early == 0, series
    for day, available in store.conn.execute(
            "SELECT obs_date, available_at_utc FROM feed_values WHERE series_id = 'fred:SP500'"):
        assert available >= iso_utc(to_ts(day) + SP500_LAG_DAYS * DAY), day


@needs_raw
def test_raw_files_match_their_hashes_and_hold_nothing_sealed():
    import hashlib

    manifest = json.loads((FEEDS_RAW / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]
    cutoff = date(2026, 12, 1)
    for name, entry in manifest["files"].items():
        data = (FEEDS_RAW / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
        text = data.decode("utf-8-sig")
        found = [date.fromisoformat(d) for d in re.findall(r"(?<!\d)(20\d\d-\d\d-\d\d)(?!\d)", text)]
        found += [date(int(y), int(m), int(d)) for m, d, y in re.findall(r"(?<!\d)(\d\d)/(\d\d)/(20\d\d)", text)]
        found += [date(int(s[:4]), int(s[4:6]), int(s[6:])) for s in re.findall(r"_(20\d{6})\b", text)]  # vintages
        if entry["adapter"] == "yahoo":
            found += [datetime.fromtimestamp(s, timezone.utc).date() for s in json.loads(text)["timestamp"]]
            assert "regularMarket" not in text, name
        if entry["adapter"] == "binance":
            found += [date.fromisoformat(sources._candle_day(line.split(",")[0])) for line in text.splitlines()[1:]]
        assert found and max(found) < cutoff, name
