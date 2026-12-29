"""WS-7f: ``method usage`` reads runner usage.csv files and harness bench folders and summarises them."""

from __future__ import annotations

import json

from implied.method import usage


def test_usage_csv_and_bench_summary(tmp_path, capsys):
    csvp = tmp_path / "usage.csv"
    csvp.write_text("batch,task_id,model,mode,started_at,wall_s,num_turns,status\n"
                    "b1,t1,claude-sonnet-5-5,hidden_price,2026-12-12T02:25:39Z,40,9,ok\n"
                    "b1,t2,claude-sonnet-5-5,hidden_price,2026-12-12T02:30:00Z,20,3,timeout\n"
                    "b2,t1,qwen3:8b,hidden_price,2026-12-13T01:00:00Z,10,,ok\n", encoding="utf-8")
    bank = tmp_path / "bank"
    for arm, task, res in (("SpM", "X1", {"valid": True, "meta": {"model": "claude", "started_at": "2026-12-17T18:00:00Z",
                                                                   "wall_s": 18, "calls": [{"status": "ok"}]}}),
                           ("P", "X1", {"status": "ok", "meta": {"model": "claude-sonnet-5-5", "wall_s": 4,
                                                                 "num_turns": 1}}),
                           ("BR", "X1", {"status": "ok", "q": 0.3})):
        d = bank / arm / task
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(res), encoding="utf-8")
    assert usage.main([str(csvp), "--bench", str(bank)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runs"] == 5  # BR is not a model run
    assert out["runs_per_day"]["2026-12-12"] == 2 and out["runs_per_day"]["2026-12-17"] == 1
    s = out["by_model"]["claude-sonnet-5-5"]
    assert s["runs"] == 3 and s["status"] == {"ok": 2, "timeout": 1} and s["median_wall_s"] == 20
    assert out["by_model"]["qwen3:8b"]["median_turns"] is None
    assert out["by_model"]["claude"]["status"] == {"ok": 1}


def test_usage_with_no_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert usage.main([]) == 0
    assert json.loads(capsys.readouterr().out)["runs"] == 0
