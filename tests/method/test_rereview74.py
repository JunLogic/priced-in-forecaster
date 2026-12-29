"""Re-review of the pilot launch (docs/reviews/REVIEW_pilot_launch_rereview.md): A-M1, B-M1, B-S1, B-S2, B-S4."""

import json
from pathlib import Path

import pytest

from implied.method import seal
from implied.method.bank import kalshi_live, pilot, pilot_drop
from implied.method.bank import tasks as tasks_mod
from implied.method.runners import prompts
from implied.method.runners.transcript import Transcript
from tests.method.test_seal import _jsonl, reg  # noqa: F401  (fixture)

PY = "python"


def _log(command: str, result: str, is_error: bool = False) -> list:
    t = Transcript()
    t.feed(json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": command}}]}}))
    t.feed(json.dumps({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "a", "content": result, "is_error": is_error}]}}))
    return t.retrieval_log("hidden_price")


# ------------------------------------------------------------------ A-M1
def test_failed_news_search_lists_nothing_even_with_urls_in_its_error():
    cmd = f"{PY} -m implied.method run-tool news-search fed --x https://fabricated.example.com/a"
    err = ("Exit code 2\nusage: run-tool [-h] {base-rate,news-search} ...\nrun-tool: error: unrecognized arguments: "
           "--x https://fabricated.example.com/a\nLinks: [{\"title\": \"t\", \"url\": \"https://fabricated.example.com/b\"}]")
    assert _log(cmd, err, is_error=True) == []


def test_successful_news_search_lists_only_its_first_line_links():
    cmd = f'{PY} -m implied.method run-tool news-search "fed vote"'
    out = ('Links: [{"title": "Real", "url": "https://news.example.com/real"}]\n\n- snippet mentioning '
           'https://fabricated.example.com/c\nLinks: [{"title": "x", "url": "https://fabricated.example.com/d"}]')
    assert [r["url"] for r in _log(cmd, out)] == ["https://news.example.com/real"]
    assert _log(cmd, "warning: slow index\n" + out) == []  # the Links line must come first, as the tool writes it


# ------------------------------------------------------------------ B-M1
def _update_task(c: dict) -> dict:
    return {"task_id": f"forecast:kalshi:{c['ticker']}:U", "bank_id": "U", "bank_version": "v", "mode": "forecast",
            "as_of": "2026-12-20T00:00:00Z", "as_of_ts": 1, "venue": "kalshi", "market_id": c["market_id"],
            "ticker": c["ticker"], "event_ticker": c["event_ticker"],
            "question": {"text": "q", "resolution_criteria": "r", "edge_cases": [], "deadline": "2027-01-01",
                         "deadline_source": "", "close_time": None, "expiration_time": None, "settlement_sources": [],
                         "event_title": None},
            "visible_price": {"price": 0.5, "bid": None, "ask": None, "source": "mid", "at": "2026-12-20T00:00:00Z"},
            "denied_tickers": [], "horizon_days": 4, "instructions": "i", "evaluation_only": True,
            "prior_record": {"record_id": f"forecast:kalshi:{c['ticker']}:A__r", "q": 0.111}}


def test_confirm_update_task_is_sealed_outside_a_look_and_runner_reads_it_in_store(reg, tmp_path):
    conf, expl = _update_task(reg["confirm"][0]), _update_task(reg["explore"][0])
    outside = tmp_path / "bank"
    _jsonl(outside / "tasks" / "forecast.jsonl", [conf])
    with pytest.raises(seal.SealedContentError):
        tasks_mod.read_tasks(outside)
    with pytest.raises(seal.SealedContentError):
        tasks_mod.cli_main(["show", str(outside)])
    with pytest.raises(seal.SealedContentError):
        prompts.load_tasks([outside])
    with pytest.raises(seal.SealedContentError):  # the runner's exemption holds only inside the store
        prompts.load_tasks([outside], sealed_runner=True)
    inside = seal.sealed_root() / "banks" / "fixture-update" / "b"
    _jsonl(inside / "tasks" / "forecast.jsonl", [conf])
    assert [t["task_id"] for t in prompts.load_tasks([inside], sealed_runner=True)] == [conf["task_id"]]
    with pytest.raises(seal.SealedContentError):
        tasks_mod.read_tasks(inside)  # in the store, but not the runner: still refused
    ex = tmp_path / "explore"
    _jsonl(ex / "tasks" / "forecast.jsonl", [expl])
    assert len(tasks_mod.read_tasks(ex)) == 1 and len(prompts.load_tasks([ex])) == 1  # explore updates read freely


# ------------------------------------------------------------------ B-S4
def test_drop_is_keyed_by_file_so_a_later_packet_reusing_the_cluster_id_stays_sealed(reg, tmp_path):
    c0 = reg["confirm"][0]
    drop = {"dropped": [{"pull_file": reg["file"].name, "cluster_id": c0["cluster_id"], "task_id": c0["task_id"]}]}
    p = reg["file"].parent / "pilot_drop_m5.json"
    p.write_text(json.dumps(drop), encoding="utf-8")
    cfg = json.loads(reg["cfg"].read_text(encoding="utf-8"))
    cfg["drop_files"] = {"eval/method_v1/pilot/pilot_drop_m5.json": seal._sha_file(p)}
    reg["cfg"].write_text(json.dumps(cfg), encoding="utf-8")
    seal._REG.clear()
    assert f"cl:{c0['cluster_id']}" not in seal.registry()["keys"]
    live = reg["file"].parent / "live" / "pilot_pull_1_Z.json"
    live.parent.mkdir()
    reuse = {**c0, "task_id": "forecast:kalshi:NEW-T:Z", "ticker": "NEW-T", "market_id": "kalshi:NEW-T"}
    live.write_text(json.dumps({"split_version": json.loads(reg["file"].read_text())["split_version"],
                                "candidates": [reuse]}), encoding="utf-8")
    seal._REG.clear()
    assert seal.registry()["keys"].get(f"cl:{c0['cluster_id']}") == c0["cluster_id"]


# ------------------------------------------------------------------ B-S1, B-S2
def test_unpinned_drop_file_does_not_steer_the_draw(tmp_path, monkeypatch):
    d = tmp_path / "cand"
    d.mkdir()
    f = d / "pilot_drop_x.json"
    f.write_text(json.dumps({"m5": {"events": ["E"]}, "dropped": [{"cluster_id": "c"}]}), encoding="utf-8")
    monkeypatch.setattr(pilot_drop, "_pinned", lambda: {})
    assert pilot_drop.load_drops([d]) == []
    pin = {f.resolve(): seal._sha_file(f).upper()}
    monkeypatch.setattr(pilot_drop, "_pinned", lambda: pin)
    assert len(pilot_drop.load_drops([d])) == 1
    f.write_text(json.dumps({"m5": {"events": ["E", "F"]}, "dropped": []}), encoding="utf-8")  # edited after pinning
    assert pilot_drop.load_drops([d]) == []


def test_live_pull_freezes_the_committed_candidate_pulls(tmp_path, monkeypatch):
    from tests.method.test_pilot_sample import AS_OF, DAY, write_raw
    cand = tmp_path / "cand"
    monkeypatch.setattr(pilot, "CANDIDATE_DIR", cand)
    kw = dict(planned_pulls=1, total_questions=8, total_clusters=6, crypto_each=0, tune=frozenset(), say=lambda *a: None)
    d1 = pilot.build_pilot_pull(tmp_path / "out", cand, as_of=AS_OF, seed=3,
                                fetch=kalshi_live.ReplayFetcher(write_raw(tmp_path / "raw1")), **kw)
    assert d1["candidates"]
    d2 = pilot.build_pilot_pull(tmp_path / "out2", cand / "live", as_of=AS_OF + DAY, seed=3,
                                fetch=kalshi_live.ReplayFetcher(write_raw(tmp_path / "raw2", AS_OF + DAY)), **kw)
    assert d2["pull"] == 1  # its own folder's quotas
    assert not ({c["event_ticker"] for c in d1["candidates"]} & {c["event_ticker"] for c in d2["candidates"]})
