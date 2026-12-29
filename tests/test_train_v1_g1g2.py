"""train-v1 G1/G2 step 6 pieces that run offline: copy-nearest rows, stratified quotas, the trace order, the
reward monitor hook and the D-35 gate verdicts."""

import importlib.util
import json
import os
import sys
from collections import Counter

import pytest

from implied.forecaster import HeuristicPolicy, TaskBuilder, World, build_context
from implied.forecaster.gates import G1_MARGIN, g1_verdict, g2_verdict
from implied.forecaster.rl import make_reward_fn
from implied.forecaster.synthetic import make_event_universe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    path = os.path.join(ROOT, "scripts", "train_v1", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"train_v1_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.dirname(path))
    return mod


@pytest.fixture(scope="module")
def world_tasks():
    w = World(make_event_universe(seed=2))
    return w, TaskBuilder(w, seed=0).build(40, modes=("masked",), horizon_days=7)


def test_stratified_quota_water_fills():
    q = _load("build_final_sft").stratified_quota
    assert q({"a": 10, "b": 3, "c": 0, "d": 100}, 40) == {"a": 10, "b": 3, "c": 0, "d": 27}
    assert q({"a": 50, "b": 50}, 41) == {"a": 21, "b": 20}
    assert sum(q({"a": 2, "b": 2}, 10).values()) == 4  # cannot exceed what is available


def test_copy_nearest_detection(world_tasks):
    is_copy_nearest = _load("build_final_sft").is_copy_nearest
    w, tasks = world_tasks
    seen = Counter()
    for t in tasks:
        ctx = build_context(w, t, k=20)
        if not ctx.candidates:
            continue
        near = max(ctx.candidates, key=lambda c: c.similarity).market_id
        other = next((c.market_id for c in ctx.candidates if c.market_id != near), None)
        assert is_copy_nearest({"family": "copy", "input": near, "complement": False}, ctx)
        assert not is_copy_nearest({"family": "copy", "input": near, "complement": True}, ctx)
        assert not is_copy_nearest({"family": "copy", "input": near, "complement": False, "shrink": 0.1}, ctx)
        if other:
            assert not is_copy_nearest({"family": "copy", "input": other, "complement": False}, ctx)
        spec = HeuristicPolicy().propose(ctx, 1)[0].spec
        seen[(spec["family"], is_copy_nearest(spec, ctx))] += 1
    assert not any(fam != "copy" and flag for fam, flag in seen)


def test_interleaved_order_is_seeded_and_balanced(world_tasks):
    order = _load("run_traces").interleaved_order
    _, tasks = world_tasks
    a, b = order(tasks, 0), order(tasks, 0)
    assert [t.task_id for t in a] == [t.task_id for t in b]
    assert sorted(t.task_id for t in a) == sorted(t.task_id for t in tasks)
    strata = [s for s in ("ladder", "siblings", "isolated", "hidden-event") if any(t.stratum == s for t in tasks)]
    n = min(Counter(t.stratum for t in tasks)[s] for s in strata)
    prefix = Counter(t.stratum for t in a[: n * len(strata)])
    assert set(prefix.values()) == {n}


def test_reward_hook_reports_validity_without_changing_rewards(world_tasks):
    w, tasks = world_tasks
    t = tasks[0]
    ctx = build_context(w, t, k=20)
    good = json.dumps(HeuristicPolicy().propose(ctx, 1)[0].spec)
    seen = []
    plain = make_reward_fn(w, k=20, format_bonus=0.0)
    hooked = make_reward_fn(w, k=20, format_bonus=0.0, on_score=lambda *a: seen.append(a))
    comps = [good, "not json", '{"family": "copy", "input": "nope"}']
    assert hooked(completions=comps, task=[t.to_json()] * 3) == plain(completions=comps, task=[t.to_json()] * 3)
    assert [(x[0].task_id, x[1]) for x in seen] == [(t.task_id, True), (t.task_id, False), (t.task_id, False)]
    assert seen[0][3] == json.loads(good)["family"] and seen[1][3] is None


def _summary(valid_rate, lo):
    return {"overall": {"valid_rate": valid_rate, "vs_heuristic": {"lo": lo}}}


def test_g1_verdict_is_non_inferiority_at_minus_002():
    assert G1_MARGIN == -0.02
    assert g1_verdict(_summary(0.95, -0.019))["pass"]
    assert not g1_verdict(_summary(0.95, -0.02))["pass"]  # strictly above the margin
    assert not g1_verdict(_summary(0.949, 0.1))["pass"]
    assert g1_verdict(_summary(1.0, 0.0))["kl_ok"]


def test_g2_verdict_needs_a_positive_lower_bound():
    assert g2_verdict({"overall": {"lo": 1e-6}})["pass"]
    assert not g2_verdict({"overall": {"lo": 0.0}})["pass"]
    assert not g2_verdict({"overall": {"lo": None}})["pass"]


def test_chunked_generate_splits_rows_and_pads_to_one_width():
    torch = pytest.importorskip("torch")
    chunked_generate = _load("g1g2").chunked_generate
    calls = []

    def fake_generate(input_ids=None, attention_mask=None, generation_config=None):
        calls.append(input_ids.shape[0])
        extra = 3 if input_ids[0, 0].item() == 0 else 5  # chunks stop at different lengths
        return torch.cat([input_ids, torch.full((input_ids.shape[0], extra), 7)], 1)

    class GC:
        pad_token_id = 9

    gen = chunked_generate(fake_generate, 4, torch, log=lambda *a, **k: None)
    ids = torch.tensor([[0, 1]] * 4 + [[2, 1]] * 4)
    out = gen(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=GC())
    assert calls == [4, 4] and out.shape == (8, 7)
    assert out[:4, 5:].eq(9).all() and out[4:, 2:].eq(7).all()  # the shorter chunk is right-padded with pad
    assert gen(input_ids=ids[:2], attention_mask=torch.ones_like(ids[:2])).shape == (2, 5)  # small batch: one call
