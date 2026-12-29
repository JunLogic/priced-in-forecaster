"""implied.method.bank.tasks: the agent payload never carries a target (synthetic fixture, offline)."""

import json
from pathlib import Path

import pytest

from implied.forecaster.world import LeakError
from implied.live.collect import kalshi_scope
from implied.method.bank import families, kalshi_live, tasks
from implied.method.bank.tasks import FORECAST, HIDDEN_PRICE, STALE_ANCHOR

FX = json.loads((Path(__file__).parent / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF = FX["as_of"]
BANK = "20261212T060000Z"


def fixture_rows():
    scope = kalshi_scope(FX["series"])
    rows, events = {}, {}
    for p in FX["pages"]:
        r, e, _ = kalshi_live.rows_from_page(p, scope, AS_OF, "p.json", "SHA")
        rows.update({x["ticker"]: x for x in r})
        events.update(e)
    return rows, families.families_of(events)


ROWS, FAMS = fixture_rows()
PRICES = {t: r["price"] for t, r in ROWS.items()}


def build(ticker, mode, anchor=None, row=None):
    r = row or ROWS[ticker]
    fam = FAMS.get(r["event_ticker"])
    return tasks.build_task(r, mode, AS_OF, BANK, family=fam, anchor=anchor, stratum="liquid",
                            snapshot_entry={"key": "k", "seq": 7, "row_hash": "H" * 64}, chain_path="c.jsonl",
                            family_prices={t: PRICES.get(t) for t in (fam["members"] if fam else ())})


FORBIDDEN_063 = ("0.63", ".63", "63c", "63%", "63¢", "63 cents", "63 percent", "0.630", "63.0%")


def test_hidden_price_payload_has_no_target_price_no_family_price_no_url():
    task, target = build("KXPOLX-27-AL", HIDDEN_PRICE)
    assert ROWS["KXPOLX-27-AL"]["price"] == pytest.approx(0.63) and target.snapshot.price == pytest.approx(0.63)
    view = task.agent_view()
    text = json.dumps(view, ensure_ascii=False)
    for token in FORBIDDEN_063 + ("0.62", "62%", "0.64", "64%", "0.21", "21%", "0.07"):  # price, book, family prices
        assert token not in text, token
    assert "kalshi.com" not in text.lower() and "polymarket" not in text.lower()
    assert "visible_price" not in view and "anchor" not in view and "horizon_days" not in view
    assert view["denied_tickers"] == ["KXPOLX-27-AL", "KXPOLX-27-BO", "KXPOLX-27-CA"]  # target + whole family
    assert view["family"]["relation"] == "mutually_exclusive" and view["family"]["members"][view["family"]["position"]] == "KXPOLX-27-AL"
    assert [t.kind for t in target.targets] == ["price_at_as_of"] and target.targets[0].value == pytest.approx(0.63)
    assert target.baselines == {"uniform": 0.5, "stratum_base_rate": None}
    assert target.family_snapshot == {"KXPOLX-27-AL": 0.63, "KXPOLX-27-BO": 0.21, "KXPOLX-27-CA": 0.07}
    assert target.snapshot.chain_seq == 7 and target.notes == []


def test_stale_anchor_payload_shows_the_anchor_only():
    anchor = {"k_days": 3, "price": 0.37, "ts": AS_OF - 3 * 86400, "source": "mid"}
    task, target = build("KXPOLW-28", STALE_ANCHOR, anchor=anchor)
    view = task.agent_view()
    text = json.dumps(view, ensure_ascii=False)
    assert view["anchor"] == {"price": 0.37, "k_days": 3, "at": "2026-12-09T06:00:00Z", "source": "mid"}
    for token in ("0.405", "40.5%", "0.41", "41%", "41c", "0.4,", "40%", "40c"):  # p_t 0.405, bid 0.40, ask 0.41
        assert token not in text, token
    assert "3 days earlier (2026-12-09T06:00:00Z)" in view["instructions"]
    assert view["denied_tickers"] == ["KXPOLW-28"] and "family" not in view and "visible_price" not in view
    assert target.targets[0].value == pytest.approx(0.405) and target.baselines["anchor"] == 0.37
    assert target.anchor.price == 0.37


def test_forecast_payload_shows_the_price_and_targets_are_future():
    task, target = build("KXECONY-27-T25", FORECAST)
    view = task.agent_view()
    assert view["visible_price"]["price"] == pytest.approx(0.45) and view["horizon_days"] == 7
    assert view["denied_tickers"] == [] and "anchor" not in view
    assert view["family"]["relation"] == "ladder_above" and view["family"]["members"] == [
        "KXECONY-27-T2", "KXECONY-27-T25", "KXECONY-27-T3"]
    kinds = {t.kind: t for t in target.targets}
    assert set(kinds) == {"price_t_plus_7", "outcome"} and all(t.value is None for t in target.targets)
    assert kinds["price_t_plus_7"].due_utc == "2026-12-19T06:00:00Z"
    assert target.baselines == {"no_change": pytest.approx(0.45)}


def test_task_has_no_target_fields_and_view_keys_are_fixed():
    assert not set(tasks.Task.model_fields) & {"targets", "snapshot", "stratum", "baselines", "family_snapshot",
                                               "notes", "volume", "open_interest"}
    task, _ = build("KXPOLX-27-AL", HIDDEN_PRICE)
    assert set(task.agent_view()) == {"task_id", "bank_id", "bank_version", "mode", "as_of", "as_of_ts", "venue",
                                      "market_id", "ticker", "event_ticker", "question", "family", "denied_tickers",
                                      "instructions", "evaluation_only"}


def test_task_mode_invariants():
    task, _ = build("KXPOLX-27-AL", HIDDEN_PRICE)
    d = task.model_dump()
    with pytest.raises(ValueError):
        tasks.Task(**{**d, "visible_price": {"price": 0.63, "bid": None, "ask": None, "source": "mid", "at": "x"}})
    with pytest.raises(ValueError):
        tasks.Task(**{**d, "denied_tickers": ["KXPOLX-27-AL"]})  # the family must be denied too
    with pytest.raises(ValueError):
        tasks.Task(**{**d, "mode": "stale_anchor"})  # no anchor
    with pytest.raises(ValueError):
        tasks.Task(**{**d, "extra_field": 1})
    with pytest.raises(ValueError):
        tasks.build_task(ROWS["KXPOLW-28"], STALE_ANCHOR, AS_OF, BANK)  # stale needs an anchor


@pytest.mark.parametrize("text", ["0.63", "0.630", ".63", "63%", "63 %", "63c", "63¢", "63 cents", "63 percent",
                                  "63 per cent", "63 pct", "p=0.63,"])
def test_price_patterns_match(text):
    assert tasks.find_prices(text, [0.63])


@pytest.mark.parametrize("text", ["0.631", "163%", "10.63", "630%", "63 cases", "2063", "KX-T63", "6.3%", "0.36"])
def test_price_patterns_do_not_overmatch(text):
    assert not tasks.find_prices(text, [0.63])


def test_price_patterns_round_values_and_deci_cents():
    assert tasks.find_prices("0.5", [0.5]) and tasks.find_prices("50%", [0.5]) and not tasks.find_prices("0.55", [0.5])
    assert tasks.find_prices("5%", [0.05]) and not tasks.find_prices("15%", [0.05])
    assert tasks.find_prices("63.5%", [0.635]) and tasks.find_prices("0.635", [0.635])


def test_guard_raises_on_injected_price_or_url():
    task, _ = build("KXPOLX-27-AL", HIDDEN_PRICE)
    view = task.agent_view()
    with pytest.raises(LeakError):
        tasks.check_agent_view({**view, "instructions": view["instructions"] + " (crowd: 63%)"}, HIDDEN_PRICE, [0.63])
    with pytest.raises(tasks.TaskLeakError):
        tasks.check_agent_view({**view, "hint": 0.63}, HIDDEN_PRICE, [0.63])
    with pytest.raises(tasks.TaskLeakError):
        q = {**view["question"], "text": view["question"]["text"] + " see https://kalshi.com/markets/kxpolx"}
        tasks.check_agent_view({**view, "question": q}, HIDDEN_PRICE, [0.63])
    with pytest.raises(tasks.TaskLeakError):
        tasks.check_agent_view({**view, "visible_price": {"price": 0.5}}, HIDDEN_PRICE, [0.63])
    with pytest.raises(tasks.TaskLeakError):
        tasks.check_agent_view({**view, "anchor": {"price": 0.5}}, HIDDEN_PRICE, [0.63])
    assert tasks.check_agent_view(view, HIDDEN_PRICE, [0.63]) == []


def test_wording_that_happens_to_contain_the_price_is_noted_not_refused():
    row = {**ROWS["KXPOLX-27-AL"], "rules_primary": "If Alice wins at least 63% of delegates, then Yes."}
    task, target = build("KXPOLX-27-AL", HIDDEN_PRICE, row=row)
    assert target.notes and "63%" in target.notes[0]
    dynamic = {k: v for k, v in task.agent_view().items() if k not in ("question", "family")}
    assert not tasks.find_prices(json.dumps(dynamic), [0.63])


def test_write_bank_keeps_targets_apart_and_check_bank(tmp_path, capsys):
    pairs = [build("KXPOLX-27-AL", HIDDEN_PRICE), build("KXECONY-27-T25", FORECAST),
             build("KXPOLW-28", STALE_ANCHOR, anchor={"k_days": 7, "price": 0.31, "ts": AS_OF - 7 * 86400, "source": "mid"})]
    files = tasks.write_bank(tmp_path, [p[0] for p in pairs], [p[1] for p in pairs])
    assert set(files) == {"tasks/forecast.jsonl", "tasks/hidden_price.jsonl", "tasks/stale_anchor.jsonl",
                          "targets/targets.jsonl"}
    for mode in tasks.MODES:
        body = (tmp_path / "tasks" / f"{mode}.jsonl").read_text(encoding="utf-8")
        assert "price_at_as_of" not in body and "snapshot" not in body and "stratum" not in body
    hidden = (tmp_path / "tasks" / "hidden_price.jsonl").read_text(encoding="utf-8")
    assert not any(t in hidden for t in FORBIDDEN_063)
    assert "price_at_as_of" in (tmp_path / "targets" / "targets.jsonl").read_text(encoding="utf-8")
    r = tasks.check_bank(tmp_path)
    assert r["ok"] and r["tasks"] == 3 and r["d54_guard"] == "passed", r
    assert tasks.cli_main(["show", str(tmp_path), "--mode", "hidden_price", "--i", "0"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["ticker"] == "KXPOLX-27-AL" and "visible_price" not in shown
    assert tasks.cli_main(["check", str(tmp_path)]) == 0
    capsys.readouterr()
    # tamper: a price written into a hidden task is caught by check
    v = json.loads(hidden)
    v["instructions"] += " Crowd says 63c."
    (tmp_path / "tasks" / "hidden_price.jsonl").write_text(json.dumps(v) + "\n", encoding="utf-8")
    r = tasks.check_bank(tmp_path)
    assert not r["ok"] and any("protected price" in p for p in r["problems"])
    assert tasks.cli_main(["check", str(tmp_path)]) == 1


def test_check_bank_runs_the_d54_guard(tmp_path):
    row = {**ROWS["KXPOLW-28"], "market_id": "kalshi:CONTROLH-2028-D", "ticker": "CONTROLH-2028-D",
           "event_ticker": "CONTROLH-2028"}
    t, g = tasks.build_task(row, FORECAST, AS_OF, BANK)
    tasks.write_bank(tmp_path, [t], [g])
    r = tasks.check_bank(tmp_path)
    assert not r["ok"] and r["d54_guard"].startswith("FAILED")
