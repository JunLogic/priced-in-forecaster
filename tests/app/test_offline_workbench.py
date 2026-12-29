import json
import sqlite3
import zipfile

import pytest
from fastapi.testclient import TestClient

from implied.app.api import create_app
from implied.app.config import load_config
from implied.app.demo import DemoBundleError, build_demo_bundle
from implied.app.llm import FakeLLM, NoLLM
from implied.app.offline import uninstall_offline_guard
from implied.data.models import to_ts
from .helpers import fixture_store, golden, replay_llm
from .test_web_flow import scenario_flow


def test_demo_pack_and_offline_flow(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.pm_db = fixture_store(tmp_path / "pm.db")
    cfg.live_db = fixture_store(tmp_path / "live.db")
    g = golden()
    with sqlite3.connect(cfg.live_db) as conn:
        conn.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO meta VALUES ('last_synced', ?)", (to_ts(g["as_of"]),))
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("ready", encoding="utf-8")
    root = tmp_path / "demo"
    with pytest.raises(DemoBundleError, match="unavailable"):
        build_demo_bundle(root, cfg, web, llm=NoLLM())
    assert not root.exists() and not (tmp_path / "demo-pack.zip").exists()
    recorded = replay_llm()
    def response(task, default):
        def lookup(system, user):
            try:
                return recorded.responses[task](system, user)
            except KeyError:
                return default
        return lookup
    fake = FakeLLM({"parse": response("parse", {"kind":"exact", "event_text":""}),
                    "label": response("label", {"matches":[]})})
    bundle = build_demo_bundle(root, cfg, web, llm=fake)
    assert len(bundle.questions) == 12 and sum(q.mode=="live" for q in bundle.questions) == 2
    assert list(bundle.llm_cache.glob("parse-*.json")) and list(bundle.llm_cache.glob("label-*.json"))
    with zipfile.ZipFile(tmp_path / "demo-pack.zip") as archive:
        assert archive.testzip() is None and "demo/web/index.html" in archive.namelist()
    with pytest.raises(DemoBundleError, match="already exists"):
        build_demo_bundle(root, cfg, web, llm=fake)
    monkeypatch.setenv("IMPLIED_OFFLINE","1")
    def reopen():
        return TestClient(create_app(cfg, demo=True, bundle_dir=root))
    try:
        client = reopen()
        status = client.get("/api/status").json()
        assert status["offline"] and status["mode"] == "demo" and not status["ollama_up"]
        scenario_flow(client, reopen)
        ex = bundle.questions[0]
        cached = client.post("/api/ask", json={"question":ex.question,"as_of":g["as_of"]}).json()
        assert cached["id"] == ex.answer.id
        curve = client.get("/api/answers/"+cached["id"]+"/curve").json()
        assert any(point["target"] == cached["p"] for point in curve)
        rec = client.post("/api/reconstruct", json={"seed":0}).json()
        hidden = set(rec["answer"]["provenance"]["hidden"])
        assert rec["market_id"] in hidden and hidden.isdisjoint(r["market_id"] for r in rec["answer"]["inputs"])
        assert 0 <= rec["price"] <= 1
        assert all("coverage" in r and "vs" in r for r in client.get("/api/evidence").json())
        assert not client.post("/api/sync").json()["ok"]
    finally:
        uninstall_offline_guard()


def test_v11_evidence_labels_the_original_test_and_both_fresh_cohorts(tmp_path):
    from implied.app.workbench import recorded_evidence

    def write(split, version, **payload):
        meta = {"split": split, "version": version, "llm": "none", "created": "2026-11-29"}
        (tmp_path / f"{split}-{version}.json").write_text(json.dumps({"meta": meta, **payload}), encoding="utf-8")

    summary = {"n": 5, "events": 2, "systems": {"app": {"coverage": 0.6, "vs": {}}}}
    arms = {"app": summary, "app_fallback": summary}
    write("dev", "v1.1-none", arms=arms)
    write("test", "planner-v2-audited-app-v1.0-none", summary=summary)
    write("fresh", "v1.1-none", cohorts={"new_events": arms, "continuing_events": arms})
    write("dev2", "v1.1-none", arms=arms)
    rows = recorded_evidence(tmp_path)
    assert len({row["id"] for row in rows}) == len(rows) == 7
    assert [row["label"] for row in rows if row["split"] == "test"] == [
        "v1.0 held-out test (reused as dev2 in v1.1)",
    ]
    assert all("in-sample" in row["label"] for row in rows if row["split"] == "dev")
    fresh = [row for row in rows if row["split"] == "fresh"]
    for label in ("strict D-22", "temporal holdout only"):
        assert {row["arm"] for row in fresh if label in row["label"]} == {"Calculator-only", "Calculator+fallback"}
