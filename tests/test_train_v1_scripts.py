"""train-v1 helper scripts: SFT rows from an LLM policy (scripted, no model) and the seed/LLM merge."""

import importlib.util
import json
import os

import pytest

from implied.forecaster import HeuristicPolicy, LLMPolicy, TaskBuilder, World, build_context, parse_completion
from implied.forecaster.rl import build_sft_rows, completion_text
from implied.forecaster.synthetic import make_event_universe
from implied.nl import ScriptedLLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    path = os.path.join(ROOT, "scripts", "train_v1", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"train_v1_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.dirname(path))
    return mod


@pytest.fixture(scope="module")
def world_tasks():
    w = World(make_event_universe(seed=2))
    return w, TaskBuilder(w, seed=0).build(30, modes=("masked",), horizon_days=7)


def test_llm_policy_rows_are_validated_and_labelled(world_tasks):
    w, tasks = world_tasks
    # The scripted "model" answers task 0 with junk and every later task with that task's own heuristic
    # spec (text only, as a model would). One completion per task, in task order.
    answers = [json.dumps(HeuristicPolicy().propose(build_context(w, t), 1)[0].spec) for t in tasks]
    llm = ScriptedLLM(["not json at all"] + answers[1:], name="scripted")
    rows = build_sft_rows(w, tasks, [LLMPolicy(llm, name="llm:scripted")], n=1, balance=0)
    assert rows and all(r["source"] == "llm:scripted" and r["reward"] > 0 for r in rows)
    assert tasks[0].task_id not in {r["task_id"] for r in rows}  # the invalid first completion is dropped
    by_id = {t.task_id: t for t in tasks}
    for r in rows:  # every kept completion re-validates against its own task's context
        assert parse_completion(completion_text(r["completion"]), build_context(w, by_id[r["task_id"]])).spec is not None


def test_merge_keeps_one_row_per_task_highest_reward():
    traces = _load("add_llm_traces")
    seed = [{"task_id": "a", "reward": 0.2, "source": "heuristic"}, {"task_id": "b", "reward": 0.5, "source": "heuristic"}]
    llm = [{"task_id": "a", "reward": 0.3, "source": "llm"}, {"task_id": "b", "reward": 0.5, "source": "llm"},
           {"task_id": "c", "reward": 0.1, "source": "llm"}]
    got = {r["task_id"]: r["source"] for r in traces.merge(seed, llm)}
    assert got == {"a": "llm", "b": "heuristic", "c": "llm"}


def test_sft_seed_refuses_tasks_outside_train(tmp_path):
    seed = _load("build_sft_seed")
    from implied.data.models import to_ts
    from implied.forecaster.tasks import ForecastTask, save_tasks
    t = ForecastTask("masked:x:2026-08-25:h7", "x", to_ts("2026-08-25"), 7.0, "masked", "isolated", [], 0.5, {})
    save_tasks([t], str(tmp_path / "train_masked.jsonl"))
    with pytest.raises(PermissionError):
        seed.load_train_tasks(str(tmp_path), ["masked"])
