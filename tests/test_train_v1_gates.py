"""train-v1 G1/G2 machinery: dev guard, TEST_LOG rows, prompt filter, abort rules, bootstrap reproducibility."""

from datetime import datetime, timezone

import numpy as np
import pytest

from implied.data.models import to_ts
from implied.forecaster.gates import (DEV_LOG_HEADER, AbortRules, DevAccessError, append_dev_invocation,
                                      check_tasks_in_split, cluster_bootstrap, filter_groups, filter_report,
                                      guard_split, paired_arms, reward_std, summarise_gate)
from implied.forecaster.tasks import ForecastTask


# ------------------------------------------------------------------ dev guard
def test_dev_is_refused_without_the_flag():
    with pytest.raises(DevAccessError):
        guard_split("dev")
    with pytest.raises(PermissionError):  # DevAccessError is a PermissionError: callers catching that still stop
        guard_split("dev", allow_dev=False)
    guard_split("val")
    guard_split("train")
    guard_split("dev", allow_dev=True)  # only with the explicit flag
    with pytest.raises(ValueError):
        guard_split("test")


def test_tasks_outside_the_split_window_are_refused():
    inside = ForecastTask("masked:x:2026-09-10:h7", "x", to_ts("2026-09-10"), 7.0, "masked", "isolated", [], 0.5, {})
    late = ForecastTask("masked:x:2026-09-25:h7", "x", to_ts("2026-09-25"), 7.0, "masked", "isolated", [], 0.5, {})
    check_tasks_in_split([inside], "val")
    with pytest.raises(PermissionError):
        check_tasks_in_split([inside, late], "val")  # truth on 2 October falls outside val
    with pytest.raises(PermissionError):
        check_tasks_in_split([inside], "dev")


def test_dev_invocations_append_to_the_test_log(tmp_path):
    log = tmp_path / "TEST_LOG.md"
    log.write_text("# Test log\n\n## Older section\n\ntext\n", encoding="utf-8")
    when = datetime(2026, 12, 1, 3, 4, tzinfo=timezone.utc)
    kw = dict(commit="abc1234", model="Qwen3-1.7B", adapter="runs/sft", prompt_version="forecaster-v0.2",
              gate="G1", tasks_sha256="04160cf8d9d6e7bb" + "0" * 48, n_tasks=800, when=when)
    row = append_dev_invocation(str(log), reason="G1 dev look", **kw)
    append_dev_invocation(str(log), reason="G2 dev look", **dict(kw, gate="G2"))
    text = log.read_text(encoding="utf-8")
    assert text.count(DEV_LOG_HEADER) == 1 and row in text and "| G2 |" in text
    assert text.index("## Older section") < text.index(DEV_LOG_HEADER)
    with pytest.raises(DevAccessError):
        append_dev_invocation(str(log), reason="", **kw)


# ------------------------------------------------------------------ prompt filter
def test_prompt_filter_keeps_only_groups_with_reward_spread():
    groups = [{"task_id": "a", "stratum": "ladder", "rewards": [0.1] * 8},
              {"task_id": "b", "stratum": "ladder", "rewards": [0.1] * 7 + [0.1 + 1e-17]},  # float noise only
              {"task_id": "c", "stratum": "isolated", "rewards": [-1.0] * 4 + [0.0] * 4},
              {"task_id": "d", "stratum": "isolated", "rewards": [-1.0] * 8}]
    kept, dropped = filter_groups(groups)
    assert [g["task_id"] for g in kept] == ["c"] and len(dropped) == 3
    assert reward_std([-1.0] * 4 + [0.0] * 4) == pytest.approx(0.5)
    rep = filter_report(groups)
    assert rep["all"]["kept"] == 1 and rep["ladder"]["kept_share"] == 0 and rep["isolated"]["kept_share"] == 0.5
    assert rep["isolated"]["survivor_reward_sd"]["median"] == pytest.approx(0.5)


# ------------------------------------------------------------------ abort rules
def test_abort_on_50_consecutive_zero_std_steps_only():
    rules = AbortRules()
    for step in range(1, 50):
        assert rules.update(step, 0.75, 32, 32) is None
    assert rules.update(50, 0.25, 32, 32) is None  # the streak resets
    for step in range(51, 100):
        assert rules.update(step, 0.51, 32, 32) is None
    assert "zero-std" in rules.update(100, 0.6, 32, 32)
    assert AbortRules().update(1, 0.5, 32, 32) is None  # exactly 0.5 is not above the limit


def test_abort_on_low_valid_rate_over_the_window():
    rules = AbortRules()
    for step in range(1, 10):
        assert rules.update(step, 0.0, 0, 32) is None  # needs a full 10-step window
    assert "valid-spec" in rules.update(10, 0.0, 0, 32)
    ok = AbortRules()
    for step in range(1, 21):
        assert ok.update(step, 0.0, 26, 32) is None  # 81% valid


def test_abort_state_survives_a_resume():
    a = AbortRules()
    for step in range(1, 30):
        a.update(step, 0.9, 32, 32)
    b = AbortRules()
    b.load_state(a.state())
    for step in range(30, 50):
        assert b.update(step, 0.9, 32, 32) is None
    assert b.update(50, 0.9, 32, 32) is not None


# ------------------------------------------------------------------ bootstrap
def _records(n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        kn = float(rng.uniform(0.01, 0.2))
        out.append({"task_id": f"t{i}", "event": f"e{i % 13}", "stratum": ["ladder", "siblings", "isolated",
                    "hidden-event"][i % 4], "cohort": "new" if i % 10 == 0 else "continuing", "valid": i % 9 != 0,
                    "family": "ladder", "kl_nearest": kn, "kl_heuristic": kn * 0.8, "kl_model": kn * 0.7})
    return out


def test_bootstrap_is_reproducible_with_seed_0():
    d = np.random.default_rng(3).normal(0.01, 0.05, 200)
    c = [i % 31 for i in range(200)]
    a, b = cluster_bootstrap(d, c), cluster_bootstrap(d, c)
    assert a == b and a["clusters"] == 31 and a["lo"] < a["mean"] < a["hi"]
    assert cluster_bootstrap(d, c, seed=1) != a
    from implied.app.evaluate import cluster_bootstrap as app_cluster_bootstrap
    assert app_cluster_bootstrap(d, c) == a  # the same estimator as the app's held-out reports


def test_gate_summary_groups_and_signs():
    recs = _records()
    s = summarise_gate(recs)
    assert s == summarise_gate(recs)  # deterministic
    assert set(s) >= {"overall", "stratum:ladder", "stratum:hidden-event", "cohort:new", "cohort:continuing"}
    o = s["overall"]
    assert o["n"] == 60 and o["events"] == 13 and o["valid"] == 53
    assert o["vs_heuristic"]["mean"] > 0 and o["vs_nearest"]["mean"] > o["vs_heuristic"]["mean"]  # model better
    worse = [dict(r, kl_model=r["kl_nearest"] * 2) for r in recs]
    g2 = paired_arms(recs, worse)
    assert g2["overall"]["mean"] < 0 and g2["overall"]["hi"] < 0  # arm b (worse) loses to arm a
    with pytest.raises(ValueError):
        paired_arms(recs, worse[:-1])


# ------------------------------------------------------------------ reserved-window guard and masked context
def test_reserved_dev_window_is_refused_everywhere(tmp_path):
    from implied.forecaster.gates import refuse_reserved_dev
    from implied.forecaster.tasks import save_tasks

    dev = ForecastTask("masked:x:2026-10-10:h7", "x", to_ts("2026-10-10"), 7.0, "masked", "isolated", [], 0.5, {})
    val = ForecastTask("masked:x:2026-09-10:h7", "x", to_ts("2026-09-10"), 7.0, "masked", "isolated", [], 0.5, {})
    refuse_reserved_dev([val])
    with pytest.raises(DevAccessError):
        refuse_reserved_dev([val, dev])
    refuse_reserved_dev([dev], allow_dev=True)
    with pytest.raises(DevAccessError):
        refuse_reserved_dev(task_ids=["masked:polymarket:1:2026-10-24:h7"])  # SFT rows carry only the task id
    refuse_reserved_dev(task_ids=["masked:polymarket:1:2026-08-24:h7", "no-date"])
    from implied.cli import main

    path = tmp_path / "dev_like.jsonl"
    save_tasks([dev], str(path))
    with pytest.raises(DevAccessError):
        main(["forecaster", "show", "--db", str(tmp_path / "none.db"), "--tasks", str(path)])


def test_masked_context_hides_the_target_price_in_task_metadata():
    from implied.forecaster import TaskBuilder, World, build_context
    from implied.forecaster.synthetic import make_event_universe

    w = World(make_event_universe(seed=2))
    t = TaskBuilder(w, seed=0).build(3, modes=("masked",), horizon_days=7)[0]
    assert "price_at_as_of" in t.meta
    ctx = build_context(w, t)
    assert "truth" not in ctx.task and "price_at_as_of" not in ctx.task["meta"]
    assert ctx.task["meta"].get("event") == t.meta.get("event")
