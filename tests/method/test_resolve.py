"""implied.method.resolve: outcomes and t+7 prices into the hash chain. Recorded fixtures only, no network."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from implied.live.resolve import final_kalshi
from implied.method import chain as chainmod
from implied.method import resolve as rs
from implied.method import scoring
from implied.method.scoring import TargetIndex, load_resolutions, score

from m4_helpers import rec

FIX = Path(__file__).parent / "fixtures" / "resolve"
DUE_T7 = 1794000000                      # candles_a.json is built around this time
AS_OF_TS = DUE_T7 - 7 * 86400
OUTCOME_DUE = "2026-11-20T00:00:00Z"
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def body(name):
    return (FIX / name).read_bytes()


class Fake:
    """Recorded bodies by path; counts requests; a missing path raises like a 404."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, path, params=None):
        self.calls.append(path)
        v = self.routes.get(path)
        if v is None:
            raise RuntimeError(f"GET {path} -> 404")
        if isinstance(v, Exception):
            raise v
        return v


def target(ticker, series="KXFIX", outcome_due=OUTCOME_DUE, as_of_ts=AS_OF_TS):
    iso = lambda ts: datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"task_id": f"t_{ticker}", "bank_id": "B1", "mode": "forecast", "market_id": f"kalshi:{ticker}", "ticker": ticker,
            "series_ticker": series, "event_ticker": f"E_{ticker}", "stratum": "thin", "as_of": iso(as_of_ts), "as_of_ts": as_of_ts,
            "snapshot": {"price": 0.5}, "family_snapshot": {},
            "targets": [{"kind": "price_t_plus_7", "value": None, "due_utc": iso(as_of_ts + 7 * 86400)},
                        {"kind": "outcome", "value": None, "due_utc": outcome_due}]}


def routes(**by_ticker):
    r = {}
    for t, (market, candles) in by_ticker.items():
        if market:
            r[f"markets/{t}"] = body(market)
        if candles:
            r[f"series/KXFIX/markets/{t}/candlesticks"] = body(candles)
    return r


def payloads(c):
    return [e["payload"] for e in c.entries("resolution")]


@pytest.mark.parametrize("name,state,value", [("market_settled_yes.json", "settled", 1.0), ("market_settled_no.json", "settled", 0.0),
                                              ("market_scalar_void.json", "void", None), ("market_open.json", "open", None),
                                              ("market_closed_unsettled.json", "unsettled", None)])
def test_classify_market(name, state, value):
    c = rs.classify_market(body(name))
    assert c["state"] == state and c["value"] == value


def test_classify_disputed_is_unsettled_even_with_a_result():
    d = json.loads(body("market_settled_yes.json"))
    d["market"]["status"] = "disputed"
    assert rs.classify_market(json.dumps(d).encode())["state"] == "unsettled"


def test_classification_agrees_with_the_live_logs_resolver(tmp_path):
    for name in ("market_settled_yes.json", "market_settled_no.json", "market_scalar_void.json", "market_open.json"):
        status, value, _ = final_kalshi(Fake({"markets/X": body(name)}), {"market_id": "kalshi:X"}, tmp_path)
        mine = rs.classify_market(body(name))
        assert (status, value) == ({"settled": "settled", "void": "void", "open": "open"}[mine["state"]], mine["value"])


def test_resolves_outcomes_and_t7_into_the_chain_and_a_second_run_adds_nothing(tmp_path):
    tg = [target("YES"), target("NO"), target("VOID")]
    fetch = Fake(routes(YES=("market_settled_yes.json", "candles_a.json"), NO=("market_settled_no.json", "candles_a.json"),
                        VOID=("market_scalar_void.json", "candles_a.json")))
    c = chainmod.Chain(tmp_path / "res.jsonl")
    got = rs.resolve_once(tg, c, fetch, NOW, tmp_path / "raw")
    assert (got["price_t_plus_7"], got["outcome"], got["void"], got["errors"]) == (3, 2, 1, 0)
    by = {(p["task_id"], p["kind"]): p for p in payloads(c)}
    assert by[("t_YES", "outcome")]["value"] == 1.0 and by[("t_NO", "outcome")]["value"] == 0.0
    v = by[("t_VOID", "outcome")]
    assert v["value"] is None and v["status"] == "void" and v["market_result"] == "scalar"
    p7 = by[("t_YES", "price_t_plus_7")]
    assert p7["value"] == pytest.approx(0.71) and p7["status"] == "ok"        # the candle before the due time, not the one after
    assert p7["resolved_at"] == datetime.fromtimestamp(DUE_T7, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert by[("t_YES", "outcome")]["resolved_at"].startswith("2026-11-18")       # the market's settlement_ts
    assert (tmp_path / "raw" / "final_YES.json").exists() and len(by[("t_YES", "outcome")]["raw_sha256"]) == 64
    assert c.verify()["ok"] and c.verify()["kinds"] == {"resolution": 6}
    head, n = c.head(), len(fetch.calls)
    again = rs.resolve_once(tg, c, fetch, NOW, tmp_path / "raw")
    assert again["already"] == 6 and again["asked"] == 0 and c.head() == head and len(fetch.calls) == n


def test_not_yet_due_open_unsettled_and_no_candle_are_retried_not_written(tmp_path):
    c = chainmod.Chain(tmp_path / "res.jsonl")
    early = datetime.fromtimestamp(DUE_T7 - 3600, timezone.utc)
    got = rs.resolve_once([target("YES")], c, Fake({}), early)
    assert got["not_due"] == 2 and got["asked"] == 0 and c.head()[0] == 0
    tg = [target("OPEN"), target("CLOSED"), target("STALE")]
    fetch = Fake(routes(OPEN=("market_open.json", "candles_a.json"), CLOSED=("market_closed_unsettled.json", None),
                        STALE=("market_open.json", "candles_stale.json")))
    got = rs.resolve_once(tg, c, fetch, NOW, tmp_path / "raw")
    assert got["open"] == 2 and got["unsettled"] == 1 and got["no_candle"] == 1 and got["errors"] == 1  # CLOSED has no candle route
    assert [(p["task_id"], p["kind"]) for p in payloads(c)] == [("t_OPEN", "price_t_plus_7")]
    # the market settles later: only the missing outcome is added
    fetch.routes["markets/OPEN"] = body("market_settled_yes.json")
    got = rs.resolve_once(tg[:1], c, fetch, NOW, tmp_path / "raw")
    assert got["outcome"] == 1 and got["already"] == 1
    assert sorted(p["kind"] for p in payloads(c)) == ["outcome", "price_t_plus_7"]


def test_outcome_waits_for_the_markets_due_time_and_dry_run_asks_nothing(tmp_path):
    c = chainmod.Chain(tmp_path / "res.jsonl")
    t = target("YES", outcome_due="2027-01-01T00:00:00Z")
    fetch = Fake(routes(YES=("market_settled_yes.json", "candles_a.json")))
    dry = rs.resolve_once([t], c, fetch, NOW, dry_run=True)
    assert dry["would_ask"] == 1 and dry["not_due"] == 1 and not fetch.calls and not c.path.exists()
    got = rs.resolve_once([t], c, fetch, NOW)
    assert got["price_t_plus_7"] == 1 and got["outcome"] == 0 and got["not_due"] == 1


def test_a_failing_request_is_counted_and_retried(tmp_path):
    c = chainmod.Chain(tmp_path / "res.jsonl")
    fetch = Fake({"markets/YES": RuntimeError("boom"), "series/KXFIX/markets/YES/candlesticks": body("candles_a.json")})
    got = rs.resolve_once([target("YES")], c, fetch, NOW, say=lambda s: None)
    assert got["errors"] == 1 and got["price_t_plus_7"] == 1 and [p["kind"] for p in payloads(c)] == ["price_t_plus_7"]


def test_historical_endpoint_is_the_fallback_for_t7(tmp_path):
    c = chainmod.Chain(tmp_path / "res.jsonl")
    hist = json.dumps({"candlesticks": [{"end_period_ts": DUE_T7 - 7200, "yes_bid": {"close": "0.40"},
                                         "yes_ask": {"close": "0.44"}, "price": {"close": "0.42"}}]}).encode()
    fetch = Fake({"historical/markets/YES/candlesticks": hist, "markets/YES": body("market_settled_yes.json")})
    got = rs.resolve_once([target("YES")], c, fetch, NOW, tmp_path / "raw")
    assert got["price_t_plus_7"] == 1 and got["outcome"] == 1
    assert [p for p in payloads(c) if p["kind"] == "price_t_plus_7"][0]["endpoint"] == "historical candlesticks"


def test_load_targets_keeps_forecast_tasks_and_filters_by_records(tmp_path):
    f = tmp_path / "targets.jsonl"
    hid = {**target("H"), "mode": "hidden_price"}
    f.write_text("".join(json.dumps(x) + "\n" for x in (target("A"), target("B"), hid)))
    assert [t["task_id"] for t in rs.load_targets([f])] == ["t_A", "t_B"]
    r = tmp_path / "records.jsonl"
    r.write_text(json.dumps({"record_id": "t_B|run1"}) + "\n")
    assert [t["task_id"] for t in rs.load_targets([f], [r])] == ["t_B"]


def test_resolutions_feed_l3_and_voided_is_labelled(tmp_path):
    ids = ["YES", "NO", "VOID", "YES2"]
    tg = [target(i) for i in ids]
    for t in tg:
        t["snapshot"]["price"] = 0.6
    fetch = Fake(routes(YES=("market_settled_yes.json", None), NO=("market_settled_no.json", None),
                        VOID=("market_scalar_void.json", None), YES2=("market_open.json", None)))
    c = chainmod.Chain(tmp_path / "res.jsonl")
    rs.resolve_once(tg, c, fetch, NOW, say=lambda s: None)
    res = load_resolutions([c.path])
    assert res[("t_YES", "outcome")]["value"] == 1.0 and res[("t_VOID", "outcome")]["status"] == "void"
    records = [rec(t["task_id"], q, "forecast") for t, q in zip(tg, (0.7, 0.2, 0.5, 0.5))]
    ix = TargetIndex(tg)
    rep = score(records, ix, "forecast", resolutions=res, now=NOW)
    l3 = rep["arms"]["frontier-sonnet"]["L3"]
    assert l3["primary"]["n_records"] == 2                                      # the voided and the open question are not scored
    assert l3["primary"]["losses"]["brier"]["agent_mean"] == pytest.approx((0.09 + 0.04) / 2)
    assert l3["primary"]["losses"]["brier"]["vs"]["market"]["baseline_mean"] == pytest.approx((0.16 + 0.36) / 2)
    whys = {p["task_id"]: p["why"] for p in l3["left_out"]["pending"]}
    assert whys["t_VOID"].startswith("voided") and whys["t_YES2"].startswith("not resolved")
    assert "1 voided" in l3["label"] and "1 not resolved yet" in l3["label"] and "resolver chain" in l3["label"]
    assert l3["label"] in scoring.to_markdown(rep)


def test_command_is_registered_and_dry_run_cli(tmp_path, capsys):
    from implied.method.commands import COMMANDS
    assert COMMANDS["resolve"] == "implied.method.resolve:main"
    f = tmp_path / "targets.jsonl"
    f.write_text(json.dumps(target("A")) + "\n")
    assert rs.main(["--targets", str(f), "--chain", str(tmp_path / "c.jsonl"), "--dry-run", "--now", "2026-12-01T00:00:00Z"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["would_ask"] == 2 and out["n_targets"] == 1 and not (tmp_path / "c.jsonl").exists()
