"""The forecast log and the scoreboard (WORKLIST_dec21b item 2). Offline: a fake market endpoint, everything under tmp_path."""

from __future__ import annotations

import json
import math
import re

import pytest

from implied.method.harness import cli, pack as P, scoreboard as B, skill_data as K, snapshot as S
from implied.method.harness.assemble import finish, write_outputs
from implied.method.harness.page import render_index
from tests.method.test_harness import _ladder_snapshot

T3 = "KXTESTCPI-27JAN-T3.0"


def _forecast(folder, ticker=T3, seen=False, model="sonnet", text=None):
    """A finished forecast folder, as the harness writes it."""
    snap = _ladder_snapshot()
    spec = {"text": text, "resolution_criteria": "r it happens", "deadline": "2027-01-31", "category": "economics"} if text else None
    pk = P.build_pack(snap, ticker=None if text else ticker, question_spec=spec, news="none", use_target_price=seen)
    res = finish(pk, {"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "x"}], "summary": "s"},
                 runner_id="t", model=model)
    write_outputs(folder, pk, res, {}, {"model": model})
    rec = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    rec["log"]["finished_at"] = "2026-12-17T18:20:00Z"  # not the wall clock: the fixture answers are dated
    (folder / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    (folder / "report.html").write_text("<html></html>", encoding="utf-8")
    return res


def _market(result="", status="active", settled=None):
    return json.dumps({"market": {"result": result, "status": status, "settlement_ts": settled}}).encode()


class Api:
    def __init__(self, **markets):
        self.markets, self.calls = markets, []

    def get(self, path, params=None):
        self.calls.append(path)
        return self.markets[path.split("/")[-1].replace("-", "_").replace(".", "_")]


KEY = T3.replace("-", "_").replace(".", "_")
YES = {KEY: _market("yes", "finalized", "2027-01-15T14:00:00Z")}


# ------------------------------------------------------------------ the log
def test_a_log_line_has_every_field(tmp_path):
    res = _forecast(tmp_path / "f")
    e = B.append(tmp_path / "f", tmp_path / "log.jsonl")
    got = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert got == e
    assert e["ticker"] == T3 and e["q"] == res["q"] and e["p0"] == res["record"]["base_rate"]["p0"]
    assert e["market_price"] == 0.45 and e["market_price_seen"] is False and e["model"] == "sonnet"
    assert e["question"] and e["time"].endswith("Z") and e["prices_as_of"] == "2026-12-17T18:13:16Z"
    assert e["report"].endswith("report.html") and e["valid"] is True


def test_the_same_forecast_is_logged_once_and_a_redone_one_again(tmp_path):
    _forecast(tmp_path / "f")
    log = tmp_path / "log.jsonl"
    B.append(tmp_path / "f", log)
    assert B.append(tmp_path / "f", log) is None and len(B.read_log(log)) == 1
    r = json.loads((tmp_path / "f" / "record.json").read_text(encoding="utf-8"))
    r["log"]["finished_at"] = "2026-12-18T00:00:00Z"
    (tmp_path / "f" / "record.json").write_text(json.dumps(r), encoding="utf-8")
    assert B.append(tmp_path / "f", log) is not None and len(B.read_log(log)) == 2


def test_the_forecast_command_writes_the_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(cli, "get_snapshot", lambda arg: _ladder_snapshot())
    out = tmp_path / "o"
    assert cli.main_forecast(["--ticker", T3, "--harness", "v0.3", "--stage", "prepare", "--out", str(out)]) == 0
    assert not (tmp_path / "skill" / "forecast_log.jsonl").exists()  # prepared, not forecast yet
    (out / "judgement.json").write_text(json.dumps({"items": [], "summary": "s"}), encoding="utf-8")
    assert cli.main_forecast(["--stage", "finish", "--out", str(out)]) == 0
    log = B.read_log(tmp_path / "skill" / "forecast_log.jsonl")
    assert len(log) == 1 and log[0]["ticker"] == T3
    capsys.readouterr()


def test_a_headless_or_local_forecast_is_logged_too(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(cli, "get_snapshot", lambda arg: _ladder_snapshot())

    def fake(snap, out, **kw):
        return {**{k: v for k, v in _forecast(out, model="ollama:m").items() if k != "record"}, "status": "ok"}
    monkeypatch.setattr(cli, "run_forecast", fake)
    cli.main_forecast(["--ticker", T3, "--model", "ollama:m", "--out", str(tmp_path / "o")])
    assert [x["model"] for x in B.read_log(tmp_path / "skill" / "forecast_log.jsonl")] == ["ollama:m"]
    capsys.readouterr()


def test_a_log_failure_never_loses_the_forecast(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(B, "append", lambda *a, **k: 1 / 0)
    _forecast(tmp_path / "f")
    cli._log_forecast(tmp_path / "f")
    assert "not logged" in capsys.readouterr().err


# ------------------------------------------------------------------ scores
def test_scores_against_the_outcome_and_against_the_market_price(tmp_path):
    res = _forecast(tmp_path / "f")
    log = tmp_path / "log.jsonl"
    B.append(tmp_path / "f", log)
    rep = B.build(log, tmp_path / "outcomes.json", fetch=Api(**YES))
    r, q = rep["rows"][0], res["q"]
    assert r["status"] == "resolved" and r["outcome"] == 1
    assert r["brier"] == pytest.approx((1 - q) ** 2) and r["brier_market"] == pytest.approx((1 - 0.45) ** 2)
    assert r["log_loss"] == pytest.approx(-math.log(q)) and r["log_loss_market"] == pytest.approx(-math.log(0.45))
    a = rep["summary"]["all"]
    assert a["n_forecasts"] == 1 and a["n_questions"] == 1 and a["brier"] == pytest.approx(r["brier"])
    assert a["vs_market"]["n"] == 1 and a["vs_market"]["ci95"] is None  # one question gives no interval


def test_open_void_and_unsettled_are_not_scored(tmp_path):
    _forecast(tmp_path / "f")
    log = tmp_path / "log.jsonl"
    B.append(tmp_path / "f", log)
    for body, want in ((_market(), "open"), (_market("", "closed"), "waiting"), (_market("scalar", "finalized"), "void")):
        rep = B.build(log, tmp_path / f"{want}.json", fetch=Api(**{KEY: body}))
        assert rep["rows"][0]["status"] == want and rep["rows"][0].get("brier") is None
        assert rep["summary"]["all"]["n_forecasts"] == 0


def test_an_answer_is_asked_for_once(tmp_path):
    _forecast(tmp_path / "f")
    log, oc = tmp_path / "log.jsonl", tmp_path / "outcomes.json"
    B.append(tmp_path / "f", log)
    api = Api(**YES)
    B.build(log, oc, fetch=api)
    rep = B.build(log, oc, fetch=api)
    assert len(api.calls) == 1 and rep["rows"][0]["status"] == "resolved"


def test_a_failed_request_is_shown_not_guessed(tmp_path):
    _forecast(tmp_path / "f")
    B.append(tmp_path / "f", tmp_path / "log.jsonl")
    rep = B.build(tmp_path / "log.jsonl", tmp_path / "o.json", fetch=Api())
    assert rep["rows"][0]["status"] == "not checked" and rep["errors"]


def test_a_forecast_made_after_the_answer_is_left_out(tmp_path):
    _forecast(tmp_path / "f")
    B.append(tmp_path / "f", tmp_path / "log.jsonl")
    api = Api(**{KEY: _market("yes", "finalized", "2026-12-17T18:00:00Z")})  # settled before the prices were read
    rep = B.build(tmp_path / "log.jsonl", tmp_path / "o.json", fetch=api)
    assert rep["rows"][0]["status"] == "made after the answer" and rep["summary"]["all"]["n_forecasts"] == 0


def test_invalid_records_and_seen_prices_stay_out_of_the_headline(tmp_path):
    for name, kw in (("a", {}), ("b", {"seen": True}), ("c", {})):
        _forecast(tmp_path / name, **kw)
    p = tmp_path / "c" / "result.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "valid": False}), encoding="utf-8")
    for name in "abc":
        B.append(tmp_path / name, tmp_path / "log.jsonl")
    a = B.build(tmp_path / "log.jsonl", tmp_path / "o.json", fetch=Api(**YES))["summary"]["all"]
    assert a["n_forecasts"] == 2 and a["vs_market"]["n"] == 1 and a["n_invalid_resolved"] == 1


def test_free_text_needs_arjuns_answer(tmp_path):
    _forecast(tmp_path / "f", text="Will the test bank raise its rate in January 2027?")
    log, oc = tmp_path / "log.jsonl", tmp_path / "o.json"
    e = B.append(tmp_path / "f", log)
    assert e["ticker"] is None and e["market_price"] is None
    api = Api()
    rep = B.build(log, oc, fetch=api)
    assert rep["rows"][0]["status"] == "needs your answer" and not api.calls
    B.set_outcome(oc, e["question_id"], "no", "2026-12-19T12:00Z")
    r = B.build(log, oc, fetch=api)["rows"][0]
    assert r["status"] == "resolved" and r["outcome"] == 0 and r["brier"] == pytest.approx(e["q"] ** 2)
    assert r["resolved_at"] == "2026-12-19T12:00:00Z"
    with pytest.raises(ValueError):
        B.set_outcome(oc, e["question_id"], "maybe", "2026-12-19T12:00Z")


def test_a_free_text_answer_carries_when_it_became_known(tmp_path):
    """54-M1: the answer's time is when the event happened, not when Arjun types it. A forecast made after it is not scored."""
    _forecast(tmp_path / "f", text="Will the test bank raise its rate in January 2027?")
    log, oc = tmp_path / "log.jsonl", tmp_path / "o.json"
    e = B.append(tmp_path / "f", log)
    with pytest.raises(ValueError, match="when"):
        B.set_outcome(oc, e["question_id"], "yes")                     # no time: refused
    with pytest.raises(ValueError, match="when"):
        B.set_outcome(oc, e["question_id"], "yes", "next tuesday")
    with pytest.raises(ValueError, match="future"):
        B.set_outcome(oc, e["question_id"], "yes", "2999-01-01T00:00Z")
    B.set_outcome(oc, e["question_id"], "yes", "2026-12-17T00:00Z")   # known on the morning of the forecast day (18:20)
    r = B.build(log, oc, fetch=None)["rows"][0]
    assert r["status"] == "made after the answer"
    assert B.main(["--log", str(log), "--out", str(tmp_path / "s.html"), "--offline", "--outcome", f"{e['question_id']}=yes"]) == 2
    assert B.main(["--log", str(log), "--out", str(tmp_path / "s.html"), "--offline",
                   "--outcome", f"{e['question_id']}=no@2026-12-19T12:00Z"]) == 0


def test_two_forecasts_of_one_question_count_as_one_question(tmp_path):
    for n, m in (("a", "sonnet"), ("b", "ollama:m")):
        _forecast(tmp_path / n, model=m)
        B.append(tmp_path / n, tmp_path / "log.jsonl")
    s = B.build(tmp_path / "log.jsonl", tmp_path / "o.json", fetch=Api(**YES))["summary"]
    assert s["all"]["n_forecasts"] == 2 and s["all"]["n_questions"] == 1
    assert set(s["by_model"]) == {"sonnet", "ollama:m"}


# ------------------------------------------------------------------ the page
def _rep(n, better=True):
    rows = [{"question": f"Q{i}", "question_id": f"kalshi:K{i}", "cluster": f"E{i}", "ticker": f"K{i}", "q": 0.9 if better else 0.2,
             "p0": 0.5, "market_price": 0.6, "market_price_seen": False, "model": "m", "time": "2026-12-18T00:00:00Z",
             "prices_as_of": "2026-12-18T00:00:00Z", "report": "x.html", "valid": True, "status": "resolved", "outcome": 1}
            for i in range(n)]
    return B.summarise(rows, errors=[])


def test_smoke_until_thirty_questions_and_never_a_claim(tmp_path):
    few, many = B.render(_rep(29), tmp_path), B.render(_rep(30), tmp_path)
    assert "SMOKE" in few and "29 of 30" in few and "SMOKE" not in many
    for h in (few, many, B.render(_rep(0), tmp_path)):
        assert not re.search(r"beats? the market|outperform|better than the market|edge", h, re.I)
        assert "http://" not in h and "src=" not in h  # self-contained


def test_the_page_escapes_the_question_and_links_the_report(tmp_path):
    rep = _rep(1)
    rep["rows"][0].update(question="<script>alert(1)</script>", report=str(tmp_path / "forecasts" / "a" / "report.html"))
    h = B.render(rep, tmp_path)
    assert "<script>alert" not in h and 'href="forecasts/a/report.html"' in h


def test_the_command_writes_the_page_and_backfills(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(B, "make_fetch", lambda: Api(**YES))
    _forecast(tmp_path / "demo" / "a")
    args = ["--backfill", str(tmp_path / "demo" / "a"), "--out", str(tmp_path / "demo" / "scoreboard.html")]
    assert B.main(args) == 0 and B.main(args) == 0
    log = B.read_log(tmp_path / "skill" / "forecast_log.jsonl")
    assert len(log) == 1 and log[0]["source"] == "backfill"
    assert "1 of 30" in (tmp_path / "demo" / "scoreboard.html").read_text(encoding="utf-8")
    capsys.readouterr()


def test_the_demo_index_links_the_scoreboard_and_the_traces(tmp_path, capsys):
    from implied.method.harness.cli import main_index
    _forecast(tmp_path / "forecasts" / "a")
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / "d1_home_sales_sonnet_vs_qwen30b.html").write_text("x", encoding="utf-8")
    (tmp_path / "scoreboard.html").write_text("x", encoding="utf-8")
    assert main_index([str(tmp_path / "forecasts" / "a"), "--out", str(tmp_path / "index.html")]) == 0
    h = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'href="scoreboard.html"' in h and 'href="traces/d1_home_sales_sonnet_vs_qwen30b.html"' in h
    assert "scoreboard.html" not in render_index([])  # no link to a page that is not there
    capsys.readouterr()


# ---------------------------------------------------------------- review rb of PR #62 (23 Dec 2026)
def _closed(result, status, close, settled):
    return {KEY: json.dumps({"market": {"result": result, "status": status, "close_time": close, "settlement_ts": settled}}).encode()}


@pytest.mark.parametrize("close, status", [("2026-12-01T00:00:00Z", "made after the answer"), ("2027-01-15T13:00:00Z", "resolved")])
def test_a_forecast_after_the_close_is_not_scored_even_before_the_settlement(tmp_path, close, status):
    """62-M1: Kalshi settles hours or days after the close; the answer can be on the web in between."""
    _forecast(tmp_path / "f")
    B.append(tmp_path / "f", tmp_path / "log.jsonl")
    rep = B.build(tmp_path / "log.jsonl", tmp_path / "oc.json", Api(**_closed("yes", "finalized", close, "2027-01-15T14:00:00Z")))
    assert rep["rows"][0]["status"] == status and rep["summary"]["all"]["n_forecasts"] == (status == "resolved")
    again = B.build(tmp_path / "log.jsonl", tmp_path / "oc.json")          # the stored answer keeps the close time
    assert again["rows"][0]["status"] == status


def test_an_answer_is_kept_only_once_it_is_final(tmp_path):
    """62-S5: a determined result can still be amended."""
    _forecast(tmp_path / "f")
    B.append(tmp_path / "f", tmp_path / "log.jsonl")
    rep = B.build(tmp_path / "log.jsonl", tmp_path / "oc.json", Api(**{KEY: _market("yes", "determined")}))
    assert rep["rows"][0]["status"] == "waiting" and not (tmp_path / "oc.json").exists()
    rep = B.build(tmp_path / "log.jsonl", tmp_path / "oc.json", Api(**{KEY: _market("no", "finalized", "2027-01-16T00:00:00Z")}))
    assert (rep["rows"][0]["status"], rep["rows"][0]["outcome"]) == ("resolved", 0)


def test_an_answer_typed_during_a_check_is_not_lost(tmp_path):
    """62-S6: the check asks Kalshi for minutes and then writes the file."""
    _forecast(tmp_path / "f")
    B.append(tmp_path / "f", tmp_path / "log.jsonl")

    class Slow(Api):
        def get(self, path, params=None):
            B.set_outcome(tmp_path / "oc.json", "free:q", "yes", "2026-12-19T12:00Z")
            return super().get(path, params)

    B.build(tmp_path / "log.jsonl", tmp_path / "oc.json", Slow(**YES))
    assert len(json.loads((tmp_path / "oc.json").read_text(encoding="utf-8"))) == 2


def test_an_old_kalshi_answer_without_a_close_time_is_asked_once_more(tmp_path):
    """62-S8: an answer stored before closed_at existed cannot show that a forecast was made after the close."""
    _forecast(tmp_path / "f")                                                     # made 2026-12-17T18:20:00Z
    B.append(tmp_path / "f", tmp_path / "log.jsonl")
    oc = tmp_path / "outcomes.json"
    old = {"state": "settled", "value": 1, "resolved_at": "2026-12-17T19:48:00Z", "observed_at": "2026-12-20T00:00:00Z",
           "by": "Kalshi public API"}
    hand = {"state": "settled", "value": 0, "resolved_at": "2026-12-19T12:00:00Z", "by": "entered by hand"}
    key = f"kalshi:{T3}"
    oc.write_text(json.dumps({key: old, "free:x": hand}), encoding="utf-8")
    assert B.build(tmp_path / "log.jsonl", oc)["rows"][0]["status"] == "resolved"  # offline: the old answer stands
    m = json.loads(_market("yes", "finalized", "2026-12-17T19:48:00Z"))
    m["market"]["close_time"] = "2026-12-17T18:00:00Z"
    api = Api(**{KEY: json.dumps(m).encode()})
    assert B.build(tmp_path / "log.jsonl", oc, api)["rows"][0]["status"] == "made after the answer"
    got = json.loads(oc.read_text(encoding="utf-8"))
    assert got[key]["closed_at"] == "2026-12-17T18:00:00Z" and got["free:x"] == hand
    B.build(tmp_path / "log.jsonl", oc, api)
    assert len(api.calls) == 1                                                    # and never again

    oc.write_text(json.dumps({key: old}), encoding="utf-8")                       # Kalshi cannot be reached: the old answer stays
    rep = B.build(tmp_path / "log.jsonl", oc, Api())
    assert rep["rows"][0]["status"] == "resolved" and rep["errors"] and json.loads(oc.read_text(encoding="utf-8")) == {key: old}


@pytest.mark.parametrize("sep", [0x0085, 0x2028, 0x2029, 0x000B])
def test_a_title_with_a_rare_line_break_does_not_lose_the_forecast(tmp_path, sep):
    """A log line ends only at \\n: splitlines() cut such a line in two and both halves were skipped."""
    log = tmp_path / "log.jsonl"
    row = {"id": "a", "question": f"left{chr(sep)}right"}
    log.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert B.read_log(log) == [row]
