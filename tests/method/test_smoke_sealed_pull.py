"""Equal-tools smoke pull (Prompt 76): ``sample`` drops markets in sealed pilot confirm clusters BEFORE the draw.

On ee6d806 a live ``sample`` pull wrote the targets of 3 registry markets and then failed in ``check_bank`` (the seal
refused its own read), so the smoke never reached a model run. Now those markets never enter the draw.
"""

import json

from implied.method import seal
from implied.method.bank import kalshi_live, sample, tasks
from implied.method.bank.tasks import FORECAST, HIDDEN_PRICE, STALE_ANCHOR

from tests.method.test_bank_sample import AS_OF, write_raw


def _fake_registry(keys):
    return {"keys": dict(keys), "tasks": [], "files": {}, "sha": "test"}


def test_sample_excludes_sealed_registry_markets_before_the_draw(tmp_path, monkeypatch):
    reg = _fake_registry({"ev:KXECONY-27": "cl-confirm-1"})
    monkeypatch.setattr(seal, "registry", lambda cfg=None: reg)
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "empty_store")
    raw = write_raw(tmp_path / "fixture_raw")
    m = sample.build_bank(tmp_path / "bank", as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(raw),
                          chain_path=tmp_path / "chain.jsonl", n={HIDDEN_PRICE: 0, STALE_ANCHOR: 2, FORECAST: 4},
                          say=lambda *a: None)
    targets = tasks.read_targets(m["out"])
    assert targets and "KXECONY-27" not in {t["event_ticker"] for t in targets}
    assert m["filter"]["sealed_pilot_excluded"] >= 1
    raw_targets = (tmp_path / "bank" / m["bank_id"] / "targets" / "targets.jsonl").read_text(encoding="utf-8")
    assert "KXECONY-27" not in raw_targets


def test_sample_without_sealed_overlap_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "registry", lambda cfg=None: _fake_registry({}))
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "empty_store")
    raw = write_raw(tmp_path / "fixture_raw")
    m = sample.build_bank(tmp_path / "bank", as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(raw),
                          chain_path=tmp_path / "chain.jsonl", n={HIDDEN_PRICE: 0, STALE_ANCHOR: 2, FORECAST: 4},
                          say=lambda *a: None)
    assert m["filter"]["sealed_pilot_excluded"] == 0
    assert {t["event_ticker"] for t in tasks.read_targets(m["out"]) if t["mode"] == FORECAST} == \
        {"KXECONY-27", "KXSCIZ-30"}


def test_smoke_cut_bank_passes_check_bank(tmp_path, monkeypatch, capsys):
    """The cut smoke bank's manifest must use check_bank's hash format (upper-case hex). On 7d7a17d the live smoke's
    leak-scan and score refused the cut bank: 'targets/targets.jsonl: changed since the manifest'."""
    import importlib.util
    from pathlib import Path
    monkeypatch.setattr(seal, "registry", lambda cfg=None: _fake_registry({}))
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "empty_store")
    raw = write_raw(tmp_path / "fixture_raw")
    m = sample.build_bank(tmp_path / "bank", as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(raw),
                          chain_path=tmp_path / "chain.jsonl", n={HIDDEN_PRICE: 0, STALE_ANCHOR: 0, FORECAST: 4},
                          say=lambda *a: None)
    path = Path(__file__).resolve().parents[2] / "scripts" / "method" / "smoke_disjoint_bank.py"
    spec = importlib.util.spec_from_file_location("smoke_disjoint_bank_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "pilot_keys", lambda d: set())
    monkeypatch.setattr(mod.pilot_drop, "m5_identities", lambda p: {})
    monkeypatch.setattr(mod.pilot_drop, "overlap_keys", lambda ids: set())

    class _NoRefusal:
        def hits(self, x):
            return False

    monkeypatch.setattr(mod.pilot_refusal, "load_refusal", lambda d: _NoRefusal())
    out = tmp_path / "smoke_bank"
    assert mod.main([m["out"], str(out), "--n", "2", "--mode", FORECAST, "--m5", str(tmp_path)]) == 0
    check = tasks.check_bank(out)
    assert not [p for p in check["problems"] if "manifest" in p], check["problems"]
