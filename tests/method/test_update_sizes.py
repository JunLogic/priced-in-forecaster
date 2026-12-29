"""WS-4b / 4f: the update-size table, its as-of rule, its builder's exclusions, and the tool both arms get."""

import json
import math
import sqlite3
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from implied.method import provenance
from implied.method.bank.tasks import Task  # noqa: F401  (the package imports without a circle)
from implied.method.runners import local_tools
from implied.method.runners.tool_server import ToolServer
from implied.method.signals import base_rate as br
from implied.method.signals import build_update_sizes as b
from implied.method.signals import update_sizes as us

CAL = us.load_calendar()
CPI = [date.fromisoformat(r["date"]) for r in CAL if r["release"] == "cpi"]
logit = lambda p: math.log(p / (1 - p))  # noqa: E731


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Two markets that jump from 0.40 to 0.50 on every CPI day, flat otherwise, plus ones that must be left out."""
    p = tmp_path / "k.db"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE markets (id TEXT, series_ticker TEXT, event_ticker TEXT, close_time INTEGER, category TEXT, outcome INTEGER);"
                      "CREATE TABLE ingest_candle_status (market_id TEXT, status TEXT);"
                      "CREATE TABLE prices (market_id TEXT, ts INTEGER, price REAL, bid REAL, ask REAL);")
    end = b.midnight_ts(date(2027, 1, 1))
    for mid, series, event, closes, cat in (
            ("a", "KXA", "KXA-1", end, "economics"), ("b", "KXA", "KXA-1", end, "economics"), ("w", "KXA", "KXA-2", end, "economics"),
            ("banned", "KXA", "KXBAN-1", end, "economics"), ("tune", "KXA", "KXTUNE-1", end, "economics"),
            ("poll", "KXP", "KXP-1", end, "politics"), ("settled", "KXS", "KXS-1", b.midnight_ts(CPI[3]) + 3600 * 12, "economics")):
        con.execute("INSERT INTO markets VALUES (?,?,?,?,?,1)", (mid, series, event, closes, cat))
        con.execute("INSERT INTO ingest_candle_status VALUES (?, 'ok')", (mid,))
        d = date(2025, 7, 1)
        while d < date(2026, 12, 20):
            px = 0.5 if d - timedelta(days=1) in CPI else 0.4
            if mid == "w":                                        # quotes 20 cents apart: no mid
                q = (px, px - .1, px + .1)
            else:
                q = (px, px - .01, px + .01)
            con.execute("INSERT INTO prices VALUES (?,?,?,?,?)", (mid, b.midnight_ts(d), *q))
            d += timedelta(days=1)
    con.commit()
    con.close()
    monkeypatch.setattr(b, "load_exclusions", lambda: SimpleNamespace(has_event=lambda e: e == "KXBAN-1", has_id=lambda i: False,
                                                                     kalshi_events=["KXBAN-1"]))
    return p


@pytest.fixture
def table(db):
    moves, other, funnel = b.collect(db, CAL, frozenset({"KXTUNE-1"}))
    assert funnel == {"markets": 6, "test_only_D54": 1, "kalshi_TUNE_split": 1, "kept": 4}
    return b.build_table(moves, other)


def test_the_builder_measures_the_move_and_leaves_out_what_it_must(table):
    ev = {m[3] for m in table["moves"]}
    assert ev == {br.event_hash("kalshi", "KXA-1"), br.event_hash("kalshi", "KXS-1")}     # not: banned, TUNE, politics, wide quotes
    q = us.query("kxa", "cpi", "2026-12-18T00:00:00Z", table=table)["releases"]["cpi"]
    assert q["matched"] == "series" and q["n_releases"] == len([d for d in CPI if d < date(2026, 11, 30)]) and q["n_markets"] == 2 * q["n_releases"]
    assert q["mean_abs_move"] == pytest.approx(logit(.5) - logit(.4), abs=1e-3)
    days = {m[1] for m in table["moves"] if m[3] == br.event_hash("kalshi", "KXS-1") and m[0] == 0}
    assert max(days) < br.day_number(CPI[3])                                              # its own settling release is not a move
    assert max(m[1] for m in table["moves"]) + 1 < br.day_number(date(2026, 12, 1))       # D-49
    # the day after a jump the price falls back: that day is an "other" day, a move of the same size, and the only one
    n = q["other_days"]["n_event_days"]
    assert 0 < q["other_days"]["mean_abs_move"] * n <= (q["n_releases"] + .01) * q["mean_abs_move"] * 1.01


def test_a_release_counts_only_after_its_second_price(table):
    d = CPI[5]
    n = lambda as_of: us.query("KXA", "cpi", as_of, table=table)["releases"]["cpi"]["n_releases"]  # noqa: E731
    assert n(f"{d}T23:59:00Z") == n(f"{d + timedelta(days=1)}T23:59:00Z") == n(f"{d + timedelta(days=2)}T00:00:00Z") - 1
    with pytest.raises(us.UpdateSizeError) as e:
        us.query("KXA", as_of="2025-06-01T00:00:00Z", table=table)
    assert e.value.code == "no_data"


def test_own_event_is_left_out_and_a_thin_series_says_so(table):
    out = us.query("KXA", "cpi", "2026-12-18T00:00:00Z", ["KXA-1"], table)
    assert out["releases"]["cpi"]["matched"] == "all series" and "KXA has 0 usable" in out["warnings"][0]
    assert us.query("KXA", "cpi", "2026-12-18T00:00:00Z", table=table) == us.query("KXA", "cpi", "2026-12-18T00:00:00Z", table=table)


def test_both_sides_count_every_event_day_once_and_both_obey_as_of(table):
    d = br.day_number(CPI[3])
    t = {**table, "series": ["S"], "moves": [[0, d - 60, 0, "e1", 1, 1.0], [0, d - 30, 0, "e1", 1, .1], [0, d - 30, 0, "e2", 1, .1], [0, d, 0, "e1", 1, .1]],
         "other_days": [[0, "e1", d - 40, 2, .2], [0, "e2", d - 35, 1, .4], [0, "e1", d + 50, 1, 9.0]]}
    q = us.query("S", "cpi", br.day_iso(d + 10) + "T00:00:00Z", table=t)["releases"]["cpi"]
    assert q["mean_abs_move"] == pytest.approx(1.3 / 4, abs=1e-3) and q["median_release"] == pytest.approx(.1)
    assert q["other_days"] == {"mean_abs_move": .2, "n_event_days": 3}       # the later days are not counted
    assert us.query("S", as_of=br.day_iso(d + 10) + "T00:00:00Z", table=t)["data_through"] <= br.day_iso(d + 9)
    own = {"as_of": br.day_iso(d + 10) + "T00:00:00Z", "event_ticker": "KXOWN"}
    t["moves"] = [[*m[:3], br.event_hash("kalshi", "KXOWN") if m[3] == "e2" else m[3], *m[4:]] for m in t["moves"]]
    out = json.loads(local_tools.update_sizes_tool({"series": "S", "release": "cpi"}, own, t)[0])["releases"]["cpi"]
    assert out["n_event_releases"] == 3                          # the run's own event is out
    assert local_tools.update_sizes_tool({"as_of": "x"}, own, t)[1] and local_tools.update_sizes_tool({"to": "x"}, own, t)[1]
    assert not local_tools.update_sizes_tool({"as_of": own["as_of"], "series": "S"}, own, t)[1]     # the run's own as_of is fine


def test_the_committed_table_is_clean():
    t = us.load_table()
    have = {m[3] for m in t["moves"]} | {o[1] for o in t["other_days"]}
    from implied.forecaster.exclusions import load_exclusions
    assert not have & {br.event_hash("kalshi", e) for e in load_exclusions().kalshi_events}
    assert not have & {br.event_hash("kalshi", e) for e in b.tune_events()}
    assert t["data_through"] < "2026-12-01" and all(r["source"].startswith(("https://www.bls.gov/", "https://www.federalreserve.gov/")) for r in CAL)
    fed = us.query("KXFED", as_of="2026-12-18T00:00:00Z")["releases"]
    assert all(fed[r]["mean_abs_move"] > fed[r]["other_days"]["mean_abs_move"] for r in us.RELEASES)


def test_the_cli_prints_json(capsys):
    assert us.main(["--series", "KXFED", "--release", "cpi", "--as-of", "2026-12-18T00:00:00Z"]) == 0
    assert json.loads(capsys.readouterr().out)["releases"]["cpi"]["ci95"][0] > 0
    assert us.main(["--as-of", "2025-01-02T00:00:00Z"]) == 2 and json.loads(capsys.readouterr().out)["error"]["code"] == "no_data"
    assert us.main(["--list"]) == 0 and "KXFED" in json.loads(capsys.readouterr().out)["series"]


@pytest.mark.parametrize("mode", ["hidden_price", "stale_anchor", "forecast"])
def test_the_tool_uses_the_runs_as_of_and_is_no_base_rate(tmp_path, mode):
    s = ToolServer({"mode": mode, "as_of": "2026-12-12T08:00:00Z", "event_ticker": "KXFED-26DEC", "denied_events": ["KXFED-26DEC"],
                    "tools_log_path": str(tmp_path / "l.jsonl")})
    r = s.call({"name": "update_sizes", "arguments": {"series": "KXFED", "release": "cpi"}})
    out = json.loads(r["content"][0]["text"])
    assert not r["isError"] and out["as_of"] == "2026-12-12T08:00:00Z" and "base_rate" not in out
    assert s.call({"name": "update_sizes", "arguments": {"series": "KXFED", "as_of": "2026-12-30T00:00:00Z"}})["isError"]
    assert s.call({"name": "update_sizes", "arguments": {"exclude_event": "X"}})["isError"]
    assert not provenance.producing("mcp__method__update_sizes") and not provenance.producing("update_sizes")
    task = {"as_of": "2026-12-12T08:00:00Z", "event_ticker": "KXFED-26DEC"}
    assert json.loads(local_tools.update_sizes_tool({"series": "KXFED", "release": "cpi"}, task)[0]) == out
