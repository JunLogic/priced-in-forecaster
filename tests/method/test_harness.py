"""The forecast harness (Prompt 73): market inputs, denial, Step-F checks, the page's JS arithmetic. Offline."""

from __future__ import annotations

import json
import math
import shutil
import subprocess

import pytest

from implied.forecaster.world import LeakError
from implied.method.arithmetic import forecast_arithmetic, logit
from implied.method.harness import assemble, judge, market, pack as P, page
from implied.method.harness.snapshot import Snapshot

AS_OF = 1797531196  # 2026-12-17T18:13:16Z
CLOSE = AS_OF + 40 * 86400


def _row(ticker, event, strike, price, vol24=500.0, oi=3000.0, spread=0.04, title=None, series="KXTESTCPI"):
    return {"market_id": f"kalshi:{ticker}", "ticker": ticker, "event_ticker": event, "series_ticker": series,
            "category": "economics", "tags": [], "title": title or f"Will test CPI be above {strike}%?",
            "market_title": title or f"Will test CPI be above {strike}%?", "yes_sub_title": f"Above {strike}%",
            "no_sub_title": "", "rules_primary": f"If test CPI is above {strike}% then the market resolves to Yes.",
            "rules_secondary": "", "open_time": AS_OF - 30 * 86400, "close_time": CLOSE, "expiration_time": CLOSE,
            "can_close_early": False, "early_close_condition": "", "event_title": "Test CPI in January",
            "event_sub_title": "", "mutually_exclusive": False, "strike_type": "greater", "floor_strike": strike,
            "cap_strike": None, "settlement_sources": [], "price": price, "price_source": "mid",
            "bid": price - spread / 2, "ask": price + spread / 2, "spread": spread, "last_price": price,
            "volume": 5000.0, "volume_24h": vol24, "open_interest": oi, "updated_time": AS_OF - 3600}


def _ladder_snapshot():
    ev = "KXTESTCPI-27JAN"
    rows = [_row(f"{ev}-T{s}", ev, s, p) for s, p in ((2.0, 0.80), (2.5, 0.60), (3.0, 0.45), (3.5, 0.30), (4.0, 0.15))]
    members = [{"ticker": r["ticker"], "status": "active", "market_type": "binary", "strike_type": "greater",
                "floor_strike": r["floor_strike"], "cap_strike": None, "yes_sub_title": r["yes_sub_title"],
                "title": r["title"]} for r in rows]
    events = {ev: {"event_ticker": ev, "series_ticker": "KXTESTCPI", "title": "Test CPI in January", "sub_title": "",
                   "mutually_exclusive": False, "category": "economics", "tags": [], "settlement_sources": [],
                   "markets": members}}
    return Snapshot(rows, events, AS_OF, "fixture")


def _partition_snapshot():
    ev = "KXTESTWIN-27"
    names = (("ALICE", 0.50), ("BOB", 0.30), ("CAROL", 0.15))
    rows = []
    for n, p in names:
        r = _row(f"{ev}-{n}", ev, None, p, title=f"Will {n.title()} win the test race?", series="KXTESTWIN")
        r.update(strike_type="custom", floor_strike=None, yes_sub_title=n.title(), mutually_exclusive=True)
        rows.append(r)
    members = [{"ticker": r["ticker"], "status": "active", "market_type": "binary", "strike_type": "custom",
                "floor_strike": None, "cap_strike": None, "yes_sub_title": r["yes_sub_title"], "title": r["title"]}
               for r in rows]
    events = {ev: {"event_ticker": ev, "series_ticker": "KXTESTWIN", "title": "Test race", "sub_title": "",
                   "mutually_exclusive": True, "category": "politics", "tags": [], "settlement_sources": [],
                   "markets": members}}
    return Snapshot(rows, events, AS_OF, "fixture")


# ------------------------------------------------------------------ Step B
def test_ladder_interpolation_and_bounds():
    snap = _ladder_snapshot()
    tgt = snap.by_ticker["KXTESTCPI-27JAN-T3.0"]
    view = snap.view([tgt["ticker"]])
    rel = market.related_markets(view, tgt, tgt["title"])
    assert tgt["ticker"] not in {m["ticker"] for m in rel}
    items = market.implied_items(view, tgt, rel)
    assert len(items) == 1 and items[0]["kind"] == "ladder"
    it = items[0]
    assert it["sources"] == ["KXTESTCPI-27JAN-T2.5", "KXTESTCPI-27JAN-T3.5"]
    assert it["bound"] == [0.28, 0.62]  # the upper rung's bid and the lower rung's ask (v0.3)
    want = 1 / (1 + math.exp(-(logit(0.6) + 0.5 * (logit(0.3) - logit(0.6)))))
    assert it["implied_p"] == pytest.approx(want, abs=1e-6)


def test_ladder_beyond_last_rung_is_a_bound_only():
    snap = _ladder_snapshot()
    tgt = snap.by_ticker["KXTESTCPI-27JAN-T4.0"]
    view = snap.view([tgt["ticker"]])
    it = market.implied_items(view, tgt, market.related_markets(view, tgt, tgt["title"]))[0]
    assert it["implied_p"] is None and it["bound"] == [0.0, 0.32]  # above the top priced rung: P <= the ask of 3.5


def test_partition_complement():
    snap = _partition_snapshot()
    tgt = snap.by_ticker["KXTESTWIN-27-CAROL"]
    view = snap.view([tgt["ticker"]])
    it = market.implied_items(view, tgt, market.related_markets(view, tgt, tgt["title"]))[0]
    assert it["kind"] == "partition" and it["bound"][1] == pytest.approx(0.24)  # 1 - the bids 0.48 + 0.28
    assert it["implied_p"] == pytest.approx(0.2)
    assert it["weight"] < 0.5  # halved: exhaustiveness is assumed, not known


def test_default_log_lr_moves_towards_implied_and_bounds_do_not_move_inside():
    items = [{"implied_p": 0.2, "bound": [0.1, 0.4], "weight": 0.5}]
    d = market.default_log_lrs(items, 0.5)[0]
    assert d == pytest.approx(0.5 * (logit(0.2) - logit(0.5)), abs=1e-6)
    assert market.default_log_lrs([{"implied_p": None, "bound": [0.1, 0.6], "weight": 0.8}], 0.5) == [0.0]
    up = market.default_log_lrs([{"implied_p": None, "bound": [0.7, 1.0], "weight": 0.8}], 0.5)[0]
    assert up == pytest.approx(logit(0.7) - logit(0.5), abs=1e-6)  # the bound rule: at least the bound's edge


def test_bound_rule_brings_q_to_the_nearest_edge():
    d = market.default_log_lrs([{"implied_p": 0.93, "bound": [0.915, 0.945], "weight": 0.3}], 0.45)[0]
    assert d == pytest.approx(logit(0.915) - logit(0.45), abs=1e-6)
    inside = market.default_log_lrs([{"implied_p": 0.5, "bound": [0.2, 0.8], "weight": 0.3}], 0.45)[0]
    assert inside == pytest.approx(0.3 * (logit(0.5) - logit(0.45)), abs=1e-6)


def test_denied_target_raises_leak_error():
    snap = _ladder_snapshot()
    view = snap.view(["KXTESTCPI-27JAN-T3.0"])
    with pytest.raises(LeakError):
        view.row("KXTESTCPI-27JAN-T3.0")
    assert "KXTESTCPI-27JAN-T3.0" not in {r["ticker"] for r in view.event_rows("KXTESTCPI-27JAN")}


# ------------------------------------------------------------------ Steps A-F
def _pack(snap, ticker, use_target_price=False):
    return P.build_pack(snap, ticker=ticker, news="none", use_target_price=use_target_price)


def test_pack_hides_target_price_and_finish_fills_code_numbers():
    snap = _ladder_snapshot()
    pk = _pack(snap, "KXTESTCPI-27JAN-T3.0")
    assert pk["mode"] == "hidden_price"
    view = P.model_view(pk)
    assert "market_price_of_this_question" not in view
    assert "KXTESTCPI-27JAN-T3.0" not in json.dumps(view["evidence"])
    m1 = pk["market"]["items"][0]
    j = {"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "ladder"}], "summary": "s"}
    assert judge.validate(j, pk, allow_web=False) == []
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    rec = res["record"]
    assert res["valid"], res["failed"]
    e1 = next(e for e in rec["evidence"] if e["id"] == "m1")
    assert e1["log_lr"] == m1["default_log_lr"] and e1["enabled"]
    want = forecast_arithmetic(pk["p0"], [m1["default_log_lr"]])["q"]
    assert rec["q"] == pytest.approx(want, abs=1e-12)
    assert rec["log"]["market_price_seen"] is None
    assert res["l1"]["checks"]["base_rate_tool"]["ok"]


def test_typed_code_number_is_flagged_and_tampered_claim_fails():
    snap = _ladder_snapshot()
    pk = _pack(snap, "KXTESTCPI-27JAN-T3.0")
    m1 = pk["market"]["items"][0]
    j = {"items": [{"id": "m1", "use": True, "accept_default": False, "log_lr": m1["default_log_lr"], "reason": "x"}],
         "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    assert any("typed a code number" in f for f in res["flags"])
    rec = res["record"]
    rec["evidence"][0]["claim"] = "edited"
    assert not assemble.harness_checks(rec, pk)["code_market_items"]["ok"]


@pytest.mark.parametrize("log_lr, reason, ok", [
    (3.0, "my own view of the release", False),
    (3.0, "outside the bound: the neighbour rung's quote is three weeks old", True),
    (-3.0, "Outside the market bounds: the rungs are stale", True),
    (-3.0, "no reason about it", False)])
def test_q_outside_a_hard_bound_fails_without_a_stated_reason(log_lr, reason, ok):
    """D-92.5: a q the other prices do not allow fails L1 unless an evidence item explicitly gives the reason."""
    pk = _pack(_ladder_snapshot(), "KXTESTCPI-27JAN-T3.0")
    j = {"items": [{"id": "m1", "use": True, "accept_default": False, "log_lr": log_lr, "reason": reason}], "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    assert not all(b["ok"] for b in res["bounds"])
    assert res["harness"]["market_bounds"]["ok"] is ok
    assert ("market_bounds" in res["failed"]) is (not ok)
    assert "m1" in res["harness"]["market_bounds"]["detail"]


def test_a_default_rounded_onto_the_edge_is_inside():
    pack = {"market": {"bounds": [{"item": "m1", "lo": 0.795, "hi": 0.975}]}}
    assert assemble.market_bound_checks(0.7949999, pack)[0]["ok"] and not assemble.market_bound_checks(0.7945, pack)[0]["ok"]


def test_the_code_default_stays_inside_the_bounds_and_a_reason_pushing_the_other_way_does_not_count():
    pk = _pack(_ladder_snapshot(), "KXTESTCPI-27JAN-T3.0")
    j = {"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "outside the bound"}], "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    assert all(b["ok"] for b in res["bounds"]) and res["harness"]["market_bounds"]["ok"]
    high = [{"item": "m1", "lo": 0.3, "hi": 0.6, "q": 0.9, "ok": False}]
    rec = {"evidence": [{"id": "w1", "enabled": True, "log_lr": -0.5, "reason": "outside the bound"}]}
    assert not assemble._bounds_verdict(rec, high)["ok"]
    rec["evidence"][0].update(log_lr=0.5)
    assert assemble._bounds_verdict(rec, high)["ok"]
    rec["evidence"][0].update(enabled=False)
    assert not assemble._bounds_verdict(rec, high)["ok"]


def test_validate_rejects_unknown_ids_and_web_items_without_a_search_tool():
    snap = _ladder_snapshot()
    pk = _pack(snap, "KXTESTCPI-27JAN-T3.0")
    bad = {"items": [{"id": "zz", "use": True, "accept_default": True, "log_lr": 0, "reason": "r"}],
           "web_items": [{"claim": "c", "source_url": "https://x.org/a", "published_at": "2026-12-01", "log_lr": 0.1,
                          "reason": "r"}], "summary": "s"}
    errs = judge.validate(bad, pk, allow_web=False)
    assert any("unknown item id" in e for e in errs) and any("not allowed" in e for e in errs)


def test_web_item_not_in_retrieval_log_is_disabled():
    snap = _ladder_snapshot()
    pk = _pack(snap, "KXTESTCPI-27JAN-T3.0")
    j = {"items": [], "web_items": [{"claim": "c", "source_url": "https://example.org/news", "published_at": "2026-12-10",
                                     "log_lr": 0.4, "reason": "r"}], "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test", model_retrieved=[])
    w1 = next(e for e in res["record"]["evidence"] if e["id"] == "w1")
    assert not w1["enabled"] and any("retrieval log" in f for f in res["flags"])
    res2 = assemble.finish(pk, j, runner_id="harness:test", model="test",
                           model_retrieved=[{"url": "https://example.org/news", "retrieved_at": "2026-12-17T18:20:00Z"}])
    assert next(e for e in res2["record"]["evidence"] if e["id"] == "w1")["enabled"]


def test_use_target_price_shows_it_and_records_it():
    snap = _ladder_snapshot()
    pk = _pack(snap, "KXTESTCPI-27JAN-T3.0", use_target_price=True)
    assert pk["mode"] == "forecast" and P.model_view(pk)["market_price_of_this_question"] == 0.45
    res = assemble.finish(pk, {"items": [], "summary": "s"}, runner_id="harness:test", model="test")
    assert res["record"]["log"]["market_price_seen"] == 0.45


def test_parse_json_takes_the_last_object():
    assert judge.parse_json('thinking...\n```json\n{"items": [], "summary": "a"}\n```') == {"items": [], "summary": "a"}
    assert judge.parse_json('x {"a": 1} y {"b": {"c": 2}}') == {"b": {"c": 2}}


# ------------------------------------------------------------------ the page
FIXTURES = [(0.2, [0.7, -0.3]), (0.3, [0.9, 0.4]), (1e-9, [2.0]), (0.999999, [-0.5, 0.1, 0.2]), (0.42, [])]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_arithmetic_matches_python_on_five_fixtures():
    js = page.ARITH_JS + "\nconst F = " + json.dumps(FIXTURES) + ";\nconsole.log(JSON.stringify(F.map(f => forecastArithmetic(f[0], f[1]))));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout
    got = json.loads(out)
    for (prior, lrs), g in zip(FIXTURES, got):
        want = forecast_arithmetic(prior, lrs)
        for k in ("logit_prior", "sum_log_lr", "logit_q_raw", "q_raw", "q"):
            assert g[k] == pytest.approx(want[k], abs=1e-12), (prior, lrs, k)


def test_page_is_self_contained_and_carries_the_arithmetic():
    snap = _ladder_snapshot()
    pk = _pack(snap, "KXTESTCPI-27JAN-T3.0")
    res = assemble.finish(pk, {"items": [], "summary": "s"}, runner_id="harness:test", model="test")
    html = page.render_page(res["record"], {**{k: v for k, v in res.items() if k != "record"}, "target": pk["_target"]}, pk)
    assert "<script src" not in html and "<link" not in html and "@import" not in html
    assert "function forecastArithmetic" in html and "shown last" in html.lower()
    idx = page.render_index([{"question": "q?", "q": 0.4, "market_price": None, "n_market_used": 1, "valid": True,
                              "wall_s": 3, "href": "a/report.html", "model": "m"}])
    assert "<script src" not in idx


# ------------------------------------------------------------------ bench draw rules
def test_bench_draw_excludes_pilot_and_m5_and_takes_one_per_series(monkeypatch):
    from implied.method.harness import bench
    snap = _ladder_snapshot()
    excl = {"events": [], "series": ["KXTESTCPI"], "tickers": [], "sources": ["fixture"], "ref": "fixture"}
    assert bench.draw(snap, n=5, excl=excl)["n"] == 0
    excl["series"] = []
    monkeypatch.setattr("implied.method.bank.sample.excl_mod.load_exclusions", lambda: _NoExcl())
    d = bench.draw(snap, n=5, excl=excl)
    assert d["n"] <= 1  # one task per series


def test_a_bank_by_topic_takes_one_per_series_and_hands_on_empty_places(monkeypatch):
    from implied.method.harness import bench
    snap = _ladder_snapshot()
    monkeypatch.setattr("implied.method.bank.sample.excl_mod.load_exclusions", lambda: _NoExcl())
    excl = {"events": [], "series": [], "tickers": [], "sources": ["fixture"], "ref": "fixture"}
    d = bench.draw_topics(snap, excl, None, {"politics": 2, "economics": 1}, "s")
    assert d["n"] <= 1 and all(t["topic"] == "economics" and "price" not in t for t in d["tasks"])
    assert bench.draw_topics(snap, excl, None, {"politics": 2, "economics": 1}, "s") == d  # seeded
    if d["n"]:
        assert bench.draw_topics(snap, {**excl, "tickers": [r["ticker"] for r in snap.rows]}, None, {"economics": 1}, "s")["n"] == 0


def test_pairs_run_question_by_question_in_lanes_and_go_on_after_a_stop(tmp_path, monkeypatch):
    from implied.method.harness import bench
    tasks = [{"ticker": f"{p}{i}", "topic": p} for p in "ab" for i in range(3)]
    monkeypatch.setattr(bench, "_load_bank", lambda b: ({"tasks": tasks}, {}))
    monkeypatch.setattr(bench, "_bank_dir", lambda b: tmp_path)
    assert bench.paired_order(tasks) == ["a0", "b0", "a1", "b1", "a2", "b2"]
    seen, full = [], []

    def run(bank, arm, n, resume, only, say=None, max_total=None, lane=""):
        seen.append((only[0], arm))
        f = tmp_path / arm / only[0] / "result.json"
        if not (full and only[0] == "a1" and arm == "new"):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text('{"status": "ok"}', encoding="utf-8")
        return {"runs_total": len(seen)}
    full.append(1)
    got = bench.run_pairs("b", ["old", "new"], 9, 0, 2, run=run)
    assert got["why"] == "cap" and got["done"] == ["a0"] and seen == [("a0", "old"), ("a0", "new"), ("a1", "old"), ("a1", "new")]
    full.clear()
    assert bench.run_pairs("b", ["old", "new"], 9, 0, 2, run=run)["done"] == ["a0", "a1", "a2"]


def test_pairs_stop_at_the_accounts_limit_and_keep_no_half_answer(tmp_path, monkeypatch):
    from implied.method.harness import bench
    monkeypatch.setattr(bench, "_load_bank", lambda b: ({"tasks": [{"ticker": x, "topic": "a"} for x in ("q0", "q1")]}, {}))
    monkeypatch.setattr(bench, "_bank_dir", lambda b: tmp_path)
    say = {"old": {"q": 0.1}, "new": {"q": 0.2}}

    def run(bank, arm, n, resume, only, say=None, max_total=None, lane="", _say=say):
        f = tmp_path / arm / only[0] / "result.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(_say[arm]), encoding="utf-8")
        return {"runs_total": 1}
    go = lambda: bench.run_pairs("b", ["old", "new"], 9, run=run)  # noqa: E731
    say["new"] = {"q": 0.2, "meta": {"votes_stopped": "limit"}}
    assert go()["why"] == "limit" and not (tmp_path / "new" / "q0" / "result.json").exists() and (tmp_path / "new" / "q0" / "result_stopped.json").exists()
    say["new"] = {"valid": False, "failed": ["model_limit"]}
    assert go()["stopped_at"] == "q0"
    say["new"] = {"q": 0.2, "meta": {"calls": [{"rate_limit": {"unifiedWindows": {"five_hour": {"utilization": 0.9}}}}]}}
    got = go()
    assert got["stopped_after"] == "q0" and got["done"] == ["q0"] and "90%" in got["why"]


def test_the_cap_of_a_whole_bank_counts_every_runner(tmp_path):
    from implied.method.harness import bench
    a, b = bench.Cap(tmp_path / "runs.json", 99, 3), bench.Cap(tmp_path / "runs.json", 99, 3)
    a("x", "k"), b("y", "k"), a("x", "k")
    with pytest.raises(StopIteration):
        b("y", "k")
    assert json.loads((tmp_path / "runs.json").read_text())["by_arm"] == {"x": 2, "y": 1} and not (tmp_path / "runs.lock").exists()


def test_two_series_about_one_event_are_kin():
    from implied.method.harness import bench
    a = {"series_ticker": "KXMEXICODEPUTIES", "event_ticker": "KXMEXICODEPUTIES-27", "title": "Who will win the next Mexican Chamber of deputies election?"}
    b = {"series_ticker": "KXMEXICODEPUTIES2ND", "event_ticker": "KXMEXICODEPUTIES2ND-27", "title": "Will PAN finish 2nd in the 2027 Mexican Chamber of Deputies election?"}
    c = {"series_ticker": "KXGOVTFULLFUND", "event_ticker": "KXGOVTFULLFUND-27", "title": "Will the next government funding bill become law?"}
    assert bench._kin(a, b) and not bench._kin(a, c)


class _NoExcl:
    def has_market(self, m):
        return False


def test_ladder_with_every_rung_at_the_target_strike_gives_no_item():
    snap = _ladder_snapshot()
    for r in snap.rows:
        r["floor_strike"] = 3.0
    for m in snap.events["KXTESTCPI-27JAN"]["markets"]:
        m["floor_strike"] = 3.0
    tgt = snap.by_ticker["KXTESTCPI-27JAN-T3.0"]
    view = snap.view([tgt["ticker"]])
    assert market.implied_items(view, tgt, market.related_markets(view, tgt, tgt["title"])) == []


def _bank(root, name, snap, tickers, q_by_arm):
    from implied.method.harness import bench
    d = root / name
    d.mkdir(parents=True)
    tasks = [{"task_id": f"bench:{t}", "ticker": t, "event_ticker": snap.by_ticker[t]["event_ticker"],
              "series_ticker": snap.by_ticker[t]["series_ticker"], "cluster": snap.by_ticker[t]["series_ticker"]} for t in tickers]
    (d / "tasks.json").write_text(json.dumps({"as_of": snap.as_of_utc, "n": len(tasks), "tasks": tasks}), encoding="utf-8")
    sha = bench.hashlib.sha256((d / "tasks.json").read_bytes()).hexdigest()
    (d / "frozen.json").write_text(json.dumps({"tasks_sha256": sha, "snapshot_id": name, "snapshot_path": "x"}), encoding="utf-8")
    for arm, q in q_by_arm.items():
        for t in tickers:
            r = d / arm.replace("+", "p") / t
            r.mkdir(parents=True)
            (r / "result.json").write_text(json.dumps({"status": "ok", "q": q, "valid": True}), encoding="utf-8")


def test_a_second_bank_is_disjoint_and_only_disjoint_banks_are_pooled(tmp_path, monkeypatch):
    from implied.method.harness import bench
    a, b = _ladder_snapshot(), _partition_snapshot()
    monkeypatch.setattr(bench, "BENCH_ROOT", tmp_path)
    monkeypatch.setattr(bench.S, "load", lambda p: both)
    both = Snapshot(a.rows + b.rows, {**a.events, **b.events}, AS_OF, "fixture")
    ta, tb = a.rows[0]["ticker"], b.rows[0]["ticker"]
    _bank(tmp_path, "one", both, [ta], {"S+M-GKG": 0.5, "P": 0.4})
    _bank(tmp_path, "two", both, [tb], {"S+M-GKG": 0.5, "P": 0.4})
    _bank(tmp_path, "again", both, [ta], {"P": 0.4})
    excl = bench.with_banks({"events": ["E"], "series": [], "tickers": [], "sources": ["s"], "ref": "r"}, ["one"])
    assert both.by_ticker[ta]["event_ticker"] in excl["events"] and "E" in excl["events"]
    assert both.by_ticker[ta]["series_ticker"] in excl["series"] and excl["sources"] == ["s", "bank:one"]
    rep = bench.score(["one", "two"])
    assert rep["n_tasks"] == 2 and rep["arms"]["P"]["n_results"] == 2 and rep["paired"]["S+M-GKG - P"]["n"] == 2
    assert bench.score("one")["arms"]["P"]["n_results"] == 1
    with pytest.raises(SystemExit, match="cannot be pooled"):
        bench.score(["one", "again"])
