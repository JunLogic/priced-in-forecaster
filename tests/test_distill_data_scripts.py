"""Prompt 30 scripts: build_dataset_pm, token_stats helpers, build_contexts helpers (synthetic data only)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from implied.distill import data as D
from implied.forecaster import exclusions

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "distill"


def load(name):
    sys.path.insert(0, str(SCRIPTS))  # token_stats imports train
    spec = importlib.util.spec_from_file_location(f"p30_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pm = load("build_dataset_pm")
bc = load("build_contexts")
synth = load("build_dataset").synthetic


def pm_ctx():
    tr, _, truth = synth(n_train=12, n_tune=2)
    for r in tr.values():
        r["b"], r["venue"] = 0.2, "polymarket"
        r["target_id"] = r["target_id"].replace("synthetic:", "polymarket:synthetic-")
    return tr, truth


def test_pm_rows_have_venue_targets_and_guards():
    ctx, truth = pm_ctx()
    calls = []

    def fn(c):
        calls.append(sorted(c))
        return {t: truth[t] for t in c}

    rows = pm.build_pm_rows(ctx, fn)
    assert len(rows) == 12 and calls == [sorted(ctx)]
    assert {r["venue"] for r in rows} == {"polymarket"} and {r["split"] for r in rows} == {"train"}
    assert all(r["target_source"] == "realised_t7" and r["b"] == 0.2 for r in rows)
    D.check_rows(rows)


def test_pm_truth_not_read_when_eligibility_fails():
    ctx, truth = pm_ctx()
    bad = next(iter(ctx.values()))
    bad["as_of_date"] = "2026-11-30"  # outside the TRAIN window
    called = []
    with pytest.raises(D.RowError):
        pm.build_pm_rows(ctx, lambda c: called.append(1) or truth)
    assert not called


def test_pm_missing_truth_is_an_error():
    ctx, truth = pm_ctx()
    first = sorted(ctx)[0]
    with pytest.raises(D.RowError):
        pm.build_pm_rows(ctx, lambda c: {t: truth[t] for t in c if t != first})


def test_pm_row_with_listed_event_refused():
    ctx, truth = pm_ctx()
    listed = sorted(json.loads(exclusions.EXCLUSION_FILE.read_text(encoding="utf-8"))["polymarket_events"])[0]
    next(iter(ctx.values()))["event"] = listed
    with pytest.raises(Exception):
        pm.build_pm_rows(ctx, lambda c: {t: truth[t] for t in c})


@pytest.mark.parametrize("name", ["dataset.jsonl", "dataset_pm.jsonl"])
def test_built_dataset_files_pass_the_d54_guard(name):
    """The real outputs (when built here) pass the loader guard: windows, D-54 list in fields and prompts, sports, seal."""
    path = ROOT / "runs" / "distill_data" / name
    if not path.exists():
        pytest.skip(f"{name} not built in this checkout")
    rows = D.load_rows(path, require_targets=False)
    assert rows and all((r["target_p"] is None) == (r["split"] == "tune") for r in rows)


def test_touched_and_pct():
    pytest.importorskip("torch")  # token_stats imports the trainer; GitHub installs without the extra "train"
    ts = load("token_stats")
    ctx = {"question": "q" * 301, "clues": [{"question": "a  b", "price": 0.1, "strength": 0.5}]}
    assert ts.touched(ctx) == {"clues": False, "clue_question": False, "target_question": True}
    ctx = {"question": "q", "clues": [{"question": "x" * 161, "price": 0.1, "strength": 0.5}] * 41}
    assert ts.touched(ctx) == {"clues": True, "clue_question": True, "target_question": False}
    p = ts.pct([1, 2, 3, 5000])
    assert p["max"] == 5000 and p["over_4096"] == 1 and p["over_3072"] == 1 and p["rows"] == 4


def test_contexts_writer_is_valid_json_and_sorted(tmp_path):
    path = tmp_path / "c.json"
    bc.write_rows(path, {"split": "train"}, {"b": {"x": 1}, "a": {"y": 2}})
    body = json.loads(path.read_text(encoding="utf-8"))
    assert list(body["rows"]) == ["a", "b"] and body["split"] == "train"
    assert bc.sha256(path) == bc.sha256(path)
