"""Exercise the same HTTP requests the scenario controls send, including a server restart."""
from fastapi.testclient import TestClient

from implied.app.api import create_app
from implied.app.config import load_config
from .helpers import fixture_store, golden


def scenario_flow(client, reopen):
    g = golden()
    q = next(q for q in g["questions"] if q["id"] == "g10")
    response = client.post("/api/ask", json={"question": q["question"], "as_of": g["as_of"]})
    assert response.status_code == 200, response.text
    original = current = response.json()
    patches = []
    mid = next(r["market_id"] for r in current["inputs"] if r["role"] == "used")

    def apply(op):
        nonlocal current
        patch = {"ops": [op]}
        result = client.post("/api/recompute", json={"answer_id": current["id"], "patch": patch})
        assert result.status_code == 200, result.text
        current = result.json()
        patches.append(patch)
        assert current["scenario"]

    def row():
        return next(r for r in current["inputs"] if r["market_id"] == mid)

    apply({"op": "set_price", "market_id": mid, "value": 0.61})
    assert row()["overridden"] and row()["price"] == 0.61
    apply({"op": "exclude", "market_id": mid})
    assert row()["role"] == "excluded"
    apply({"op": "include", "market_id": mid})
    assert row()["role"] == "used" and row()["price"] == 0.61
    apply({"op": "set_assumption", "name": "overround", "value": 0.25})
    assert next(k["value"] for k in current["assumptions"] if k["name"] == "overround") == 0.25
    other = next(c["id"] for c in current["candidates"] if c["id"] != current["selected"] and c["valid"])
    apply({"op": "select_candidate", "id": other})
    assert current["selected"] == other
    sc = dict(answer=original, current=current, patches=patches)
    result = client.post("/api/scenarios", json={"scenario": sc})
    assert result.status_code == 200, result.text
    sid = result.json()["id"]
    fresh = reopen()
    assert sid in {s["id"] for s in fresh.get("/api/scenarios").json()["scenarios"]}
    loaded = fresh.get(f"/api/scenarios/{sid}").json()
    assert all(loaded[k] == v for k, v in sc.items())
    assert fresh.post("/api/recompute", json={"answer_id": loaded["current"]["id"],
                                               "patch": patches[0]}).status_code == 200


def test_web_scenario_flow(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.pm_db = fixture_store(tmp_path / "pm.db")
    cfg.no_llm = True
    def reopen():
        return TestClient(create_app(cfg))
    scenario_flow(reopen(), reopen)
