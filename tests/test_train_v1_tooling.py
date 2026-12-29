"""train-v1 Phase 1 tooling: failure categories, generated-length counting, dev metadata reads, the launcher."""

import json
import os
import sys

import numpy as np
import pytest

from implied.forecaster import HeuristicPolicy, TaskBuilder, World, build_context
from implied.forecaster.synthetic import make_event_universe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "train_v1"))
import gpu_common  # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    w = World(make_event_universe(seed=2))
    t = TaskBuilder(w, seed=0).build(5, modes=("masked",), horizon_days=7)[0]
    return build_context(w, t)


def test_failure_categories(ctx):
    good = json.dumps(HeuristicPolicy().propose(ctx, 1)[0].spec)
    cat = gpu_common.classify_failure
    assert cat("<think>hmm</think>" + good, ctx)[0] == "think-block"
    assert cat(good[:-5], ctx, ended_with_eos=False)[0] == "truncated"
    assert cat("no json here", ctx)[0] == "bad JSON"
    assert cat('{"family": "ladder", "inputs": [1, 2}', ctx)[0] == "bad JSON"
    assert cat('{"family": "magic"}', ctx)[0] == "unknown op"
    assert cat('{"family": "nochange"}', ctx)[0] == "unknown op"  # needs history: not allowed in masked mode
    assert cat('{"family": "ladder", "inputs": []}', ctx)[0] == "schema violation"
    assert cat('{"family": "copy", "input": "not-a-shown-id"}', ctx)[0] == "schema violation"
    assert set(gpu_common.FAILURE_CATEGORIES) == {"think-block", "truncated", "bad JSON", "unknown op",
                                                   "schema violation", "other"}


def test_generated_lengths_stop_at_eos():
    ids = np.array([[9, 9, 1, 2, 7, 0, 0], [9, 9, 1, 2, 3, 4, 5], [9, 9, 7, 0, 0, 0, 0]])
    torch = pytest.importorskip("torch")
    got = gpu_common.generated_lengths(torch.tensor(ids), prompt_len=2, eos_ids={7}, pad_id=0)
    assert got == [(3, True), (5, False), (1, True)]


def test_audit_reads_dev_metadata_only(tmp_path):
    import importlib.util

    path = os.path.join(ROOT, "scripts", "train_v1", "audit_leakage.py")
    spec = importlib.util.spec_from_file_location("audit_leakage", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = tmp_path / "dev_masked.jsonl"
    f.write_text(json.dumps({"task_id": "masked:x:2026-10-10:h7", "target_id": "x", "truth": 0.42, "hidden": ["y"],
                             "meta": {"event": "ev", "price_at_as_of": 0.4}}) + "\n", encoding="utf-8")
    rows = mod.dev_metadata(str(f))
    assert rows == [{"task_id": "masked:x:2026-10-10:h7", "target_id": "x", "event": "ev"}]


def test_launcher_returns_the_child_exit_code(tmp_path):
    import run_logged

    log = tmp_path / "stage.log"
    code = run_logged.run([sys.executable, "-c", "import sys; sys.stderr.write('warn\\n'); sys.exit(3)"], str(log),
                          require_free_gpu=False)
    assert code == 3 and (tmp_path / "stage.log.exit").read_text(encoding="utf-8").strip() == "3"
    text = log.read_text(encoding="utf-8")
    assert "warn" in text and "# exit: 3" in text
    assert run_logged.run([sys.executable, "-c", "print('ok')"], str(tmp_path / "ok.log"), require_free_gpu=False) == 0
