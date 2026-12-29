"""harness-v0.3: the four guards the review of PR #45 found broken (45-M1..M4), and 45-S6/S7."""
import json

import pytest

from implied.method.arithmetic import logit
from implied.method.bank.twins import TwinIndex
from implied.method.harness import assemble, cli, market, pack as P
from implied.method.harness.snapshot import Snapshot
from test_harness import AS_OF, _ladder_snapshot, _partition_snapshot, _row


def _items(snap, ticker):
    tgt = snap.by_ticker[ticker]
    view = snap.view([ticker])
    return market.implied_items(view, tgt, market.related_markets(view, tgt, tgt["title"]))


# ------------------------------------------------------------------ 45-M1: twins
def _twin_snapshot():
    """The target, its twin in another event, and 80 markets that share most of the target's words."""
    q = "Will Zorblatt Quixley resign as minister of fisheries before Feb 2027?"
    rows = [_row("KXQUIX-A", "KXQUIX", None, 0.44, title=q, series="KXQUIX"),
            _row("KXFISH-QX", "KXFISH", None, 0.45, title="Zorblatt Quixley to resign from fisheries?", series="KXFISH")]
    rows += [_row(f"KXNOISE{i}-A", f"KXNOISE{i}", None, 0.3, series=f"KXNOISE{i}",
                  title=f"Will Zorblatt Quixley resign as minister of fisheries before Feb 2027 and visit town{i}?")
             for i in range(80)]
    rows += [_row(f"KXOTHER{i}-A", f"KXOTHER{i}", None, 0.3, series=f"KXOTHER{i}", title=f"Will item{i} beat rival{i}?")
             for i in range(400)]
    for r in rows:
        r.update(event_title=r["title"], yes_sub_title="", rules_primary=r["title"], strike_type="custom")
    events = {r["event_ticker"]: {"event_ticker": r["event_ticker"], "title": r["title"], "markets": []} for r in rows}
    return Snapshot(rows, events, AS_OF, "fixture")


def test_every_twin_by_the_repo_rule_is_denied_also_outside_the_most_similar_rows():
    snap = _twin_snapshot()
    tgt = snap.by_ticker["KXQUIX-A"]
    want = set(TwinIndex(snap.rows).twins("KXQUIX-A"))
    assert want  # the fixture has twins by the project's own rule
    got = market.denied_for(snap, tgt)
    assert set(got["twins"]) == want and set(got["tickers"]) == want | {"KXQUIX-A"}


def test_a_twin_index_that_cannot_be_built_stops_the_forecast(monkeypatch):
    def boom(rows):
        raise RuntimeError("no index")
    monkeypatch.setattr(market, "TwinIndex", boom)
    with pytest.raises(RuntimeError):
        P.build_pack(_ladder_snapshot(), ticker="KXTESTCPI-27JAN-T3.0", news="none")


def test_the_twin_index_is_built_once_per_snapshot(monkeypatch):
    n = []
    monkeypatch.setattr(market, "TwinIndex", lambda rows: n.append(len(rows)) or TwinIndex(rows))
    snap = _ladder_snapshot()
    for t in ("KXTESTCPI-27JAN-T3.0", "KXTESTCPI-27JAN-T2.0"):
        market.denied_for(snap, snap.by_ticker[t])
    assert n == [5]


# ------------------------------------------------------------------ 45-M2: bounds
def _set(snap, ticker, bid, ask, price=None):
    snap.by_ticker[ticker].update(bid=bid, ask=ask, price=(bid + ask) / 2 if price is None else price)


def test_partition_bound_is_one_minus_the_others_bids():
    snap = _partition_snapshot()
    _set(snap, "KXTESTWIN-27-ALICE", 0.45, 0.55)
    _set(snap, "KXTESTWIN-27-BOB", 0.25, 0.35)
    it = _items(snap, "KXTESTWIN-27-CAROL")[0]
    assert it["bound"] == [0.0, pytest.approx(0.30)] and it["implied_p"] == pytest.approx(0.20)
    _set(snap, "KXTESTWIN-27-BOB", None, 0.35, price=0.30)  # no bid: that member forces nothing
    assert _items(snap, "KXTESTWIN-27-CAROL")[0]["bound"][1] == pytest.approx(0.55)


@pytest.mark.parametrize("alice, bob", [((0.53, 0.57), (0.44, 0.48)), ((0.56, 0.58), (0.45, 0.47))])
def test_a_partition_that_sums_over_one_never_forces_q_under_the_floor(alice, bob):
    snap = _partition_snapshot()
    _set(snap, "KXTESTWIN-27-ALICE", *alice)
    _set(snap, "KXTESTWIN-27-BOB", *bob)
    pk = P.build_pack(snap, ticker="KXTESTWIN-27-CAROL", news="none")
    j = {"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "x"}], "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    assert res["q"] >= 0.005 - 1e-6
    assert res["harness"]["market_bounds"]["ok"]


def test_ladder_bound_is_the_lower_rungs_ask_and_the_upper_rungs_bid():
    snap = _ladder_snapshot()
    _set(snap, "KXTESTCPI-27JAN-T2.5", 0.55, 0.65)
    _set(snap, "KXTESTCPI-27JAN-T3.5", 0.24, 0.36)
    assert _items(snap, "KXTESTCPI-27JAN-T3.0")[0]["bound"] == [0.24, 0.65]
    _set(snap, "KXTESTCPI-27JAN-T2.5", 0.55, None, price=0.6)   # no ask: no upper bound
    _set(snap, "KXTESTCPI-27JAN-T3.5", None, 0.36, price=0.3)   # no bid: no lower bound
    assert _items(snap, "KXTESTCPI-27JAN-T3.0")[0]["bound"] == [0.0, 1.0]


def test_a_date_ladder_that_rises_uses_the_quotes_the_other_way_round():
    snap = _ladder_snapshot()
    ev = "KXTESTCPI-27JAN"
    for r in snap.rows + snap.events[ev]["markets"]:
        r.update(strike_type="less", cap_strike=r["floor_strike"], floor_strike=None)
    for t, p in (("T2.0", 0.15), ("T2.5", 0.30), ("T3.0", 0.45), ("T3.5", 0.60), ("T4.0", 0.80)):
        _set(snap, f"{ev}-{t}", p - 0.03, p + 0.03)
    assert _items(snap, f"{ev}-T3.0")[0]["bound"] == [0.27, 0.63]  # below: its bid; above: its ask
    assert _items(snap, f"{ev}-T4.0")[0]["bound"] == [0.57, 1.0]
    assert _items(snap, f"{ev}-T2.0")[0]["bound"] == [0.0, 0.33]


def test_crossed_quotes_give_no_ladder_bound():
    snap = _ladder_snapshot()
    _set(snap, "KXTESTCPI-27JAN-T2.5", 0.28, 0.30)
    _set(snap, "KXTESTCPI-27JAN-T3.5", 0.40, 0.42)  # above the easier rung: the quotes contradict each other
    assert _items(snap, "KXTESTCPI-27JAN-T3.0")[0]["bound"] == [0.0, 1.0]


# ------------------------------------------------------------------ 45-M3: a large push
def _large_push(accept, lr):
    snap = _ladder_snapshot()
    pk = P.build_pack(snap, ticker="KXTESTCPI-27JAN-T3.0", news="none")
    ctx = next(x for x in pk["market"]["items"] if x["kind"] == "market_context")
    ctx["default_log_lr"] = 1.6 if accept else 0.0
    pk["market"]["bounds"] = []
    j = {"items": [{"id": ctx["id"], "use": True, "accept_default": accept, "log_lr": lr, "reason": "my view"}],
         "summary": "s"}
    return assemble.finish(pk, j, runner_id="harness:test", model="test")


def test_a_large_push_the_model_sized_on_a_market_item_fails():
    res = _large_push(False, 3.0)
    assert "large_update_sources" in res["failed"] and not res["valid"]


@pytest.mark.parametrize("by_model, ok", [(0.3, True), (1.4, False)])
def test_what_the_model_adds_to_a_large_code_push_stays_within_one(by_model, ok):
    """R-S1: the code carries the push as long as the model's own part is not itself above 1."""
    pk = P.build_pack(_ladder_snapshot(), ticker="KXTESTCPI-27JAN-T3.0", news="none")
    a, b = [x for x in pk["market"]["items"] if x["kind"] == "market_context"][:2]
    a["default_log_lr"], pk["market"]["bounds"] = 1.84, []
    j = {"items": [{"id": a["id"], "use": True, "accept_default": True, "log_lr": 0, "reason": "x"},
                   {"id": b["id"], "use": True, "accept_default": False, "log_lr": by_model, "reason": "my view"}], "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    assert res["valid"] is ok and ("large_update_sources" in res["failed"]) is (not ok)


@pytest.mark.parametrize("sign", [1, -1])
def test_code_items_that_cancel_out_do_not_cover_a_large_push_of_the_model(sign):
    """The code's part is its NET push: +1.84 and -2.00 say about nothing, so +3.0 from the model is the model's."""
    pk = P.build_pack(_ladder_snapshot(), ticker="KXTESTCPI-27JAN-T3.0", news="none")
    snap_items = [x for x in pk["market"]["items"] if x["kind"] == "market_context"]
    a, b = snap_items[:2]
    c = {**a, "id": "m9"}
    pk["market"]["items"].append(c)
    a["default_log_lr"], b["default_log_lr"], pk["market"]["bounds"] = 1.84 * sign, -2.0 * sign, []
    j = {"items": [{"id": x["id"], "use": True, "accept_default": True, "log_lr": 0, "reason": "x"} for x in (a, b)]
         + [{"id": "m9", "use": True, "accept_default": False, "log_lr": 3.0 * sign, "reason": "my view"}], "summary": "s"}
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    assert "large_update_sources" in res["failed"] and not res["valid"]


def test_a_large_push_sized_by_code_is_a_warning():
    res = _large_push(True, 0)
    assert res["valid"] and "market_large_update" in [w[0] for w in res["l1"]["warnings"]]


# ------------------------------------------------------------------ 45-M4: the price in a session
def _session(tmp_path, capsys, log_lr, reason):
    if not (tmp_path / "pack.json").exists():
        pk = P.build_pack(_ladder_snapshot(), ticker="KXTESTCPI-27JAN-T3.0", news="none")
        (tmp_path / "pack.json").write_text(json.dumps(pk), encoding="utf-8")
    j = {"items": [{"id": "m1", "use": True, "accept_default": log_lr is None, "log_lr": log_lr or 0, "reason": reason}],
         "web_items": [], "summary": "s"}
    (tmp_path / "judgement.json").write_text(json.dumps(j), encoding="utf-8")
    rc = cli.main_forecast(["--stage", "finish", "--out", str(tmp_path)])
    return rc, json.loads(capsys.readouterr().out)


def test_a_failed_finish_shows_no_price_and_may_be_corrected(tmp_path, capsys):
    rc, out = _session(tmp_path, capsys, 3.0, "my view")
    assert rc == 1 and not out["valid"] and out["failed"]
    assert "market_price_shown_last" not in out and "0.45" not in json.dumps(out)
    assert set(out["why"]) == set(out["failed"])
    assert not (tmp_path / "report.html").exists()
    assert "0.45" not in (tmp_path / "result.json").read_text(encoding="utf-8")
    rc, out = _session(tmp_path, capsys, None, "fine")
    assert rc == 0 and out["market_price_shown_last"] == 0.45 and (tmp_path / "report.html").exists()


def test_after_the_price_was_shown_the_judgement_cannot_change(tmp_path, capsys):
    rc, first = _session(tmp_path, capsys, None, "fine")
    assert rc == 0
    before = (tmp_path / "record.json").read_bytes()
    rc, out = _session(tmp_path, capsys, 0.2, "closer to the price")
    assert rc == 2 and not out["ok"] and "0.45" not in json.dumps(out)
    assert (tmp_path / "record.json").read_bytes() == before
    rc, again = _session(tmp_path, capsys, None, "fine")  # the same judgement may be finished again
    assert rc == 0 and again["q"] == first["q"]


def test_a_question_without_a_market_is_not_locked(tmp_path, capsys):
    """R-N1: no price was shown, so there is nothing to protect."""
    spec = {"text": "Will it happen?", "resolution_criteria": "it happens", "deadline": "2027-01-31", "category": "economics"}
    pk = P.build_pack(_ladder_snapshot(), question_spec=spec, use_market=False, news="none")
    (tmp_path / "pack.json").write_text(json.dumps(pk), encoding="utf-8")
    for summary in ("one", "two"):
        (tmp_path / "judgement.json").write_text(json.dumps({"items": [], "web_items": [], "summary": summary}), encoding="utf-8")
        assert cli.main_forecast(["--stage", "finish", "--out", str(tmp_path)]) == 0, capsys.readouterr().out


# ------------------------------------------------------------------ 45-S6, 45-S7
def test_two_snapshots_never_share_a_word_index():
    a, b = _ladder_snapshot(), _partition_snapshot()
    ia = market._index(a)
    assert market._index(b) is not ia and market._index(a) is ia


def test_the_nearest_rung_on_each_side_is_always_kept():
    ev = "KXTESTCPI-27JAN"
    strikes = [-1.0, 0.0] + [2.0 + 0.1 * i for i in range(14)]
    rows = [_row(f"{ev}-T{s:.1f}", ev, s, 0.95 - 0.05 * k) for k, s in enumerate(strikes)]
    members = [{"ticker": r["ticker"], "status": "active", "market_type": "binary", "strike_type": "greater",
                "floor_strike": r["floor_strike"], "cap_strike": None, "yes_sub_title": r["yes_sub_title"],
                "title": r["title"]} for r in rows]
    snap = Snapshot(rows, {ev: {**_ladder_snapshot().events[ev], "markets": members}}, AS_OF, "fixture")
    assert _items(snap, f"{ev}-T2.0")[0]["sources"] == [f"{ev}-T0.0", f"{ev}-T2.1"]


def test_the_bound_rule_stops_at_the_floor():
    d = market.default_log_lrs([{"implied_p": 0.005, "bound": [0.0, 0.0], "weight": 0.3}], 0.4)[0]
    assert d == pytest.approx(logit(0.005) - logit(0.4), abs=1e-5)
