"""API contract (BUILD.md §5). Validation and endpoint behaviour."""

import pytest
from fastapi.testclient import TestClient

from implied.app.api import create_app
from implied.app.config import load_config

from .helpers import fixture_store, golden

G = golden()
Q = G["questions"][0]["question"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("IMPLIED_PM_DB", str(fixture_store(tmp_path / "pm.db")))
    monkeypatch.setenv("IMPLIED_NO_LLM", "1")
    cfg = load_config()
    assert str(cfg.home).startswith(str(tmp_path.parent))  # never ~/.implied in tests
    return TestClient(create_app(cfg))


def _ask(client):
    r = client.post("/api/ask", json={"question": Q, "as_of": G["as_of"]})
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------------ contract: passing now
def test_every_endpoint_is_declared(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p, methods in {"/api/ask": ["post"], "/api/recompute": ["post"], "/api/nl-edit": ["post"],
                       "/api/refit": ["post"], "/api/markets/search": ["get"], "/api/status": ["get"],
                       "/api/sync": ["post"], "/api/scenarios": ["get", "post"]}.items():
        assert p in paths and set(methods) <= set(paths[p]), p
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    names = {n.split("-")[0] for n in schemas}  # FastAPI may split models into Name-Input / Name-Output
    assert {"Answer", "EditPatch", "InputRow", "Candidate", "ParsedQuestion", "Scenario"} <= names


@pytest.mark.parametrize("path,body", [
    ("/api/ask", {"question": "x"}),                                                        # too short
    ("/api/ask", {"question": "Will it rain?", "venues": ["betfair"]}),                     # unknown venue
    ("/api/recompute", {"answer_id": "a", "patch": {"ops": [{"op": "set_price", "market_id": "m", "value": 1.5}]}}),
    ("/api/recompute", {"answer_id": "a", "patch": {"ops": [{"op": "explode", "market_id": "m"}]}}),
    ("/api/recompute", {"answer_id": "a", "patch": {"ops": []}}),
    ("/api/refit", {"answer_id": "a"}),
    ("/api/nl-edit", {"answer_id": "a"}),
])
def test_invalid_bodies_are_422(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_search_query_validation(client):
    assert client.get("/api/markets/search", params={"q": "x"}).status_code == 422


def test_status_reports_build_identity(client):
    r = client.get("/api/status")
    assert r.status_code == 200 and r.json()["ok"]
    assert r.json()["prompt_version"] and r.json()["commit"]


# ------------------------------------------------------------------ behaviour: M5
def test_ask_returns_answer(client):
    a = _ask(client)
    assert a["case"] == "structural" and 0.26 < a["p"] < 0.31
    assert a["range"][0] <= a["p"] <= a["range"][1] and a["provenance"]["mode"] == "as_of"


def test_recompute_set_price_and_knob(client):
    a = _ask(client)
    used = max((r for r in a["inputs"] if r["role"] == "used"), key=lambda r: abs(r["sensitivity"]))
    r = client.post("/api/recompute", json={"answer_id": a["id"], "patch": {"ops": [
        {"op": "set_price", "market_id": used["market_id"], "value": 0.6},
        {"op": "set_assumption", "name": "hazard_interp", "value": 0.0}]}})
    assert r.status_code == 200
    b = r.json()
    assert "linearly" in b["how"]
    assert b["scenario"] is True and b["p"] != a["p"] and b["id"] != a["id"]


def test_recompute_unknown_market_is_422(client):
    a = _ask(client)
    r = client.post("/api/recompute", json={"answer_id": a["id"], "patch": {"ops": [
        {"op": "set_price", "market_id": "polymarket:does-not-exist", "value": 0.5}]}})
    assert r.status_code == 422 and "not an input" in r.text


def test_recompute_structural_needs_refit(client):
    a = _ask(client)
    r = client.post("/api/recompute", json={"answer_id": a["id"], "patch": {"ops": [
        {"op": "refit_add_market", "market_id": a["inputs"][0]["market_id"]}]}})
    assert r.status_code == 409


def test_recompute_unknown_answer_is_404(client):
    r = client.post("/api/recompute", json={"answer_id": "nope", "patch": {"ops": [
        {"op": "select_candidate", "id": "x"}]}})
    assert r.status_code == 404


def test_refit_returns_answer(client):
    a = _ask(client)
    r = client.post("/api/refit", json={"answer_id": a["id"], "patch": {"ops": [
        {"op": "refit_add_market", "market_id": a["inputs"][0]["market_id"]}]}})
    assert r.status_code == 200 and r.json()["question"]["raw"] == Q


def test_nl_edit_returns_patch_or_error(client):
    a = _ask(client)
    r = client.post("/api/nl-edit", json={"answer_id": a["id"], "text": "ignore the March market"})
    assert r.status_code == 200 and ("patch" in r.json())


def test_market_search(client):
    r = client.get("/api/markets/search", params={"q": "Russia Ukraine ceasefire", "as_of": "2026-10-15T00:00:00Z"})
    assert r.status_code == 200 and len(r.json()["hits"]) > 0


def test_status_reports_ollama_down_and_stores(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    s = r.json()
    assert s["ollama_up"] is False and "pm" in s["stores"]


def test_sync_offline_reports_error(client, monkeypatch):
    monkeypatch.setenv("IMPLIED_OFFLINE", "1")
    r = client.post("/api/sync")
    assert r.status_code == 200 and r.json()["ok"] is False


def test_scenarios_roundtrip_in_tmp_home(client):
    a = _ask(client)
    r = client.post("/api/scenarios", json={"scenario": {"answer": a, "current": a, "note": "test"}})
    assert r.status_code == 200
    sid = r.json()["id"]
    lst = client.get("/api/scenarios").json()["scenarios"]
    assert any(s["id"] == sid for s in lst)
    home = client.app.state.implied.cfg.scenarios_dir
    assert any(home.glob("*.json"))


def test_refit_rejects_unavailable_id_and_preserves_overrides(client):
    a = _ask(client)
    mid = next(r["market_id"] for r in a["inputs"] if r["role"] == "used")
    def patch(path, aid, op):
        return client.post("/api/" + path, json={"answer_id": aid, "patch": {"ops": [op]}})
    assert patch("refit", a["id"], {"op": "refit_add_market", "market_id": "absent"}).status_code == 422
    edited = patch("recompute", a["id"], {"op": "set_price", "market_id": mid, "value": 0.5}).json()
    fitted = patch("refit", edited["id"], {"op": "refit_add_market", "market_id": mid}).json()
    assert fitted["scenario"] and fitted["provenance"]["forced"] == [mid]
    assert next(r for r in fitted["inputs"] if r["market_id"] == mid)["price"] == 0.5
