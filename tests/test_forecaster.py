import json
import math

import numpy as np
import pytest

from implied.data import to_ts
from implied.forecaster import (
    Executor, ForecastTask, HeuristicPolicy, LLMPolicy, LeakError, RandomPolicy, SpecError, TaskBuilder, World,
    build_context, kl, run_bestofn, summarise, validate_spec,
)
from implied.forecaster.ladder import (
    date_ladder_violations, fit_date_ladder, fit_threshold_ladder, isotonic, ladder_axis, parse_key,
)
from implied.forecaster.rl import build_rows, make_reward_fn
from implied.forecaster.synthetic import make_event_universe
from implied.nl import ScriptedLLM

DAY = 86400


@pytest.fixture(scope="module")
def world():
    return World(make_event_universe(seed=1))


@pytest.fixture(scope="module")
def tasks(world):
    return TaskBuilder(world, seed=0).build(80, modes=("masked", "forecast"), horizon_days=7, hide_event_frac=0.15)


# ----------------------------------------------------------------- ladders
@pytest.mark.parametrize("title,kind", [
    ("Strait of Hormuz traffic returns to normal by December 31?", "date"),
    ("Will China invade Taiwan by June 30, 2027?", "date"),
    ("Israel and Saudi Arabia normalize relations before 2027?", "date"),
    ("Will Strait of Hormuz traffic return to normal in November?", "window"),
    ("Will Gold (GC) hit (HIGH) $6,000 by end of December?", "threshold"),
    ("Will 20-24 ships transit the Strait of Hormuz between October 19-October 25?", "bucket"),
    ("Will Spain win the 2026 FIFA World Cup?", "none"),
])
def test_parse_key_kinds(title, kind):
    assert parse_key(title, to_ts("2026-12-31")).kind == kind


def test_ladder_axis_picks_the_varying_key():
    c = to_ts("2026-12-31")
    btc = [parse_key(f"Will Bitcoin reach ${x}k by December 31?", c) for x in (120, 150, 200)]
    assert ladder_axis(btc) == ("threshold", 0)
    tw = [parse_key(t, c) for t in ("Will China invade Taiwan by June 30, 2027?", "Will China invade Taiwan by end of 2026?")]
    assert ladder_axis(tw) == ("date", None)
    idx = [parse_key(f"Will index 7 close above {x} on July 1, 2026?", c) for x in (90, 100)]
    assert ladder_axis(idx) == ("threshold", 1)
    assert ladder_axis([parse_key("Will Alice win?", c), parse_key("Will Bob win?", c)]) == (None, None)


def test_isotonic():
    assert np.allclose(isotonic([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
    assert np.allclose(isotonic([4, 2, 3, 1], increasing=False), [4, 2.5, 2.5, 1])


def test_date_ladder_exact_under_constant_hazard():
    now, lam = 0.0, 0.002 / DAY  # per-second hazard
    keys = [30 * DAY, 90 * DAY, 180 * DAY]
    probs = [1 - math.exp(-lam * k) for k in keys]
    for target in (60 * DAY, 15 * DAY, 240 * DAY):
        got = fit_date_ladder(keys, probs, target, now, extrapolation="constant")
        assert got == pytest.approx(1 - math.exp(-lam * target), rel=1e-6)
    # damped / flat extrapolation trust the trend less beyond the last rung
    beyond = [fit_date_ladder(keys, probs, 240 * DAY, now, extrapolation=e) for e in ("constant", "damped", "flat")]
    assert beyond[0] > beyond[1] > beyond[2] == pytest.approx(probs[-1], rel=1e-6)
    # a rung one day from expiry is only a lower bound, not a hazard estimate
    assert fit_date_ladder([1 * DAY], [0.018], 15 * DAY, now) == pytest.approx(0.018)
    assert fit_date_ladder([1 * DAY, 60 * DAY], [0.018, 0.10], 30 * DAY, now) >= 0.018
    # incoherent rungs are repaired monotonically, and violations are reported
    assert fit_date_ladder(keys, [0.2, 0.1, 0.3], 60 * DAY, now) <= 0.3
    assert date_ladder_violations(keys, [0.2, 0.1, 0.3]) == [(0, 1, pytest.approx(0.1))]


def test_threshold_ladder_monotone_and_direction():
    vals = [80, 90, 100, 110]
    probs = [0.8, 0.6, 0.35, 0.15]  # "above x" decreases in x
    mid = fit_threshold_ladder(vals, probs, 95, "decreasing")
    assert 0.35 < mid < 0.6
    assert fit_threshold_ladder(vals, probs, 120) < 0.15  # extrapolation continues the trend (auto direction)


# ------------------------------------------------------------- leak safety
def test_view_blocks_future_and_hidden(world, tasks):
    t = next(x for x in tasks if x.mode == "masked")
    v = t.view(world)
    with pytest.raises(LeakError):
        v.price(t.target_id)
    other = next(c.market_id for c in build_context(world, t).candidates)
    assert v.price(other) is not None
    with pytest.raises(LeakError):
        v.price(other, t.as_of + DAY)


def test_context_never_shows_target_or_truth_in_masked_mode(world, tasks):
    for t in tasks:
        ctx = build_context(world, t)
        text = ctx.render()
        ids = {c.market_id for c in ctx.candidates}
        assert t.target_id not in ids and not (set(t.hidden) & ids)
        if t.mode == "masked":
            assert t.target_id not in ctx.allowed_ids and "TARGET PRICE" not in text
        assert "truth" not in json.dumps(ctx.task)


def test_hidden_event_tasks_hide_all_siblings(world, tasks):
    he = [t for t in tasks if t.stratum == "hidden-event"]
    assert he
    for t in he:
        ctx = build_context(world, t)
        assert not any(c.same_event for c in ctx.candidates)


# ------------------------------------------------------------------- specs
def test_validate_spec_rules(world, tasks):
    t = next(x for x in tasks if x.mode == "masked")
    ctx = build_context(world, t)
    a = sorted(ctx.allowed_ids)[0]
    assert validate_spec({"family": "copy", "input": a}, ctx.allowed_ids, "masked", t.target_id)["input"] == a
    for bad in ({"family": "copy", "input": t.target_id}, {"family": "copy", "input": "made-up"},
                {"family": "nochange"}, {"family": "linear", "inputs": [a], "weights": [1, 2]},
                {"family": "logic", "atoms": {"A": a}, "formula": "A & B"}, {"family": "nope"},
                {"family": "ensemble", "components": [{"family": "ensemble", "components": [{"family": "ensemble", "components": [
                    {"family": "ensemble", "components": [{"family": "prior", "p": 0.3}]}]}]}]}):
        with pytest.raises(SpecError):
            validate_spec(bad, ctx.allowed_ids, "masked", t.target_id)


def test_executor_families(world, tasks):
    ex = Executor(world)
    t = next(x for x in tasks if x.mode == "forecast" and x.stratum == "ladder")
    ctx = build_context(world, t)
    rungs = [c.market_id for c in ctx.candidates if c.same_event]
    specs = [
        {"family": "nochange"},
        {"family": "ladder", "inputs": rungs},
        {"family": "blend", "anchor": {"family": "ladder", "inputs": rungs}, "kappa": None},
        {"family": "ridge", "inputs": rungs[:2], "features": ["gap", "momentum"]},
        {"family": "logic", "atoms": {"A": rungs[0], "B": rungs[-1]}, "constraints": ["A -> B"], "formula": "B & ~A"},
        {"family": "ensemble", "components": [{"family": "nochange"}, {"family": "prior", "p": 0.4}], "weights": [3, 1]},
        {"family": "prior", "p": 0.3, "shrink": 1.0},
    ]
    preds = [ex.predict(validate_spec(s, ctx.allowed_ids, t.mode, t.target_id), t) for s in specs]
    assert all(0 < p < 1 for p in preds)
    assert preds[0] == pytest.approx(world.cache.at(t.target_id, t.as_of))
    assert preds[-1] == pytest.approx(0.5)


def test_ladder_beats_nearest_on_masked_ladders(world):
    tasks = TaskBuilder(world, seed=3).build(60, modes=("masked",), hide_event_frac=0.0,
                                             strata_quota={"ladder": 1})
    s = summarise(run_bestofn(world, tasks, HeuristicPolicy(), n=1))
    assert s["masked/ladder"]["single"].ci_low > 0


def test_stale_targets_are_predictable_from_fresh_siblings():
    w = World(make_event_universe(seed=2, hazard_vol=0.25, stale_frac=0.6, n_partitions=0, n_isolated=0,
                                  n_thresholds=0, n_ladders=20))
    ts = TaskBuilder(w, seed=0).build(120, modes=("forecast",), horizon_days=5, hide_event_frac=0.0)
    ex = Executor(w)
    gains = []
    for t in ts:
        if w.markets[t.target_id].raw["stale_every"] == 1:
            continue
        ctx = build_context(w, t)
        fresh = [c.market_id for c in ctx.candidates if c.same_event and w.markets[c.market_id].raw["stale_every"] == 1]
        if not fresh:
            continue
        spec = validate_spec({"family": "blend", "anchor": {"family": "ladder", "inputs": fresh}, "kappa": 1.0},
                             ctx.allowed_ids, "forecast", t.target_id)
        gains.append(kl(t.truth, w.cache.at(t.target_id, t.as_of)) - kl(t.truth, ex.predict(spec, t)))
    assert len(gains) > 20 and np.mean(gains) > 0


# ---------------------------------------------------------------- policies
def test_random_policy_valid_and_diverse(world, tasks):
    ctx = build_context(world, tasks[0])
    props = RandomPolicy(seed=0).propose(ctx, 20)
    assert sum(p.spec is not None for p in props) >= 18
    assert len({json.dumps(p.spec, sort_keys=True) for p in props if p.spec}) > 5


def test_llm_policy_parses_thinking_and_rejects_bad_ids(world, tasks):
    t = next(x for x in tasks if x.mode == "masked")
    ctx = build_context(world, t)
    good = ctx.candidates[0].market_id
    llm = ScriptedLLM([f'<think>maybe {{"family":"prior"}}</think>\n```json\n{{"family":"copy","input":"{good}"}}\n```',
                       '{"family":"copy","input":"synthetic:not-a-market"}', "no json at all"])
    props = LLMPolicy(llm).propose(ctx, 3)
    assert props[0].spec == {"family": "copy", "input": good, "complement": False}
    assert props[1].spec is None and "not in the market list" in props[1].error
    assert props[2].spec is None
    assert "MARKETS YOU MAY USE" in llm.calls[0][1]


def test_bestofn_summary_and_null_headroom(world, tasks):
    res = run_bestofn(world, tasks, RandomPolicy(seed=1), n=6)
    s = summarise(res)
    assert "masked/all" in s and "forecast/all" in s
    for r in res:
        assert r.oracle <= r.single + 1e-12 or r.n_valid == 0
        assert r.null_oracle <= r.base + 1e-12


# ---------------------------------------------------------------------- RL
def test_reward_fn_trl_signature(world, tasks):
    rows = build_rows(world, tasks[:3])
    assert rows[0]["prompt"][0]["role"] == "system" and "truth" not in rows[0]["prompt"][1]["content"]
    fn = make_reward_fn(world)
    t = ForecastTask.from_json(rows[0]["task"])
    ctx = build_context(world, t)
    good = ctx.candidates[0].market_id
    comps = [[{"role": "assistant", "content": json.dumps({"family": "copy", "input": good})}],
             [{"role": "assistant", "content": "garbage"}]]
    r = fn(prompts=[rows[0]["prompt"]] * 2, completions=comps, task=[rows[0]["task"]] * 2)
    assert r[1] == -1.0 and -1.0 < r[0] <= 1.05


def test_parse_event_groups_siblings():
    from implied.data.sources.polymarket import parse_event
    e = {"slug": "hormuz", "title": "Hormuz normal by...?", "tags": [{"label": "All"}, {"label": "Geopolitics"}],
         "markets": [{"id": "1", "question": "Hormuz normal by November 30?", "outcomes": '["Yes","No"]',
                      "outcomePrices": '["0.06","0.94"]', "clobTokenIds": '["a","b"]', "volumeNum": 10},
                     {"id": "2", "question": "Hormuz normal by December 31?", "outcomes": '["Yes","No"]',
                      "outcomePrices": '["0.12","0.88"]', "clobTokenIds": '["c","d"]', "volumeNum": 20}]}
    ms = parse_event(e)
    assert [m.series for m in ms] == ["hormuz", "hormuz"] and ms[0].category == "geopolitics"
    assert ms[1].raw["event_title"] == "Hormuz normal by...?"
    assert len(parse_event(e, max_markets=1)) == 1


def test_cli_tasks_show_bestofn(tmp_path, capsys):
    from implied.cli import main
    db = str(tmp_path / "syn.db")
    make_event_universe(seed=4, path=db).close()
    tp = str(tmp_path / "t.jsonl")
    main(["forecaster", "tasks", "--db", db, "--out", tp, "--n", "30"])
    main(["forecaster", "show", "--db", db, "--tasks", tp, "--i", "0"])
    main(["forecaster", "bestofn", "--db", db, "--tasks", tp, "--policy", "random", "--n", "3"])
    main(["forecaster", "export", "--db", db, "--tasks", tp, "--out", str(tmp_path / "g.jsonl")])
    out = capsys.readouterr().out
    assert "wrote 30 tasks" in out and "MARKETS YOU MAY USE" in out and "headroom" in out and "GRPO prompts" in out


def test_year_less_titles_use_open_date_when_close_date_is_unreliable():
    from implied.data import from_ts
    o = to_ts("2025-06-27")
    d = lambda t, c: from_ts(int(parse_key(t, to_ts(c) if c else None, o).date))[:10]
    assert d("Will Monad perform an airdrop by June 30?", "2026-06-30") == "2026-06-30"  # close date agrees
    assert d("Will Monad perform an airdrop by September 30?", None) == "2025-09-30"  # first date after opening
    assert d("Will Monad perform an airdrop by December 31?", "2026-06-30") == "2025-12-31"  # close date ignored


def test_sft_rows_are_balanced(world, tasks):
    from collections import Counter
    from implied.forecaster.rl import build_sft_rows
    rows = build_sft_rows(world, tasks[:40], [HeuristicPolicy(), RandomPolicy(seed=0)], n=4, balance=2.0)
    assert rows and all(r["completion"][0]["role"] == "assistant" for r in rows)
    c = Counter((r["mode"], r["stratum"], r["family"]) for r in rows)
    assert max(c.values()) <= 2 * min(c.values())


def test_sft_rows_record_task_and_revalidate(world, tasks):
    from implied.forecaster.policies import parse_completion
    from implied.forecaster.rl import balance_sft_rows, build_sft_rows
    sub = tasks[:30]
    rows = build_sft_rows(world, sub, [HeuristicPolicy(), RandomPolicy(seed=0)], n=4, balance=0)
    by_id = {t.task_id: t for t in sub}
    assert rows and all(r["reward"] > 0 and r["source"] in ("heuristic", "random") for r in rows)
    for r in rows:
        ctx = build_context(world, by_id[r["task_id"]])
        assert parse_completion(r["completion"][0]["content"], ctx).spec is not None
    again = build_sft_rows(world, sub, [HeuristicPolicy(), RandomPolicy(seed=0)], n=4, balance=0)
    assert [r["completion"] for r in again] == [r["completion"] for r in rows]  # seeded, deterministic
    b1 = balance_sft_rows(rows, 2.0, seed=3)
    assert b1 == balance_sft_rows(rows, 2.0, seed=3)
    from collections import Counter
    c = Counter((r["mode"], r["stratum"], r["family"]) for r in b1)
    assert max(c.values()) <= 2 * min(c.values())


def test_survival_ladders_fall_with_the_date():
    c = to_ts("2026-12-31")
    k = parse_key("Israel x Iran ceasefire continues through October 31?", c)
    assert k.survival and k.kind == "date"
    assert not parse_key("Will China invade Taiwan by June 30, 2027?", c).survival
    now = to_ts("2026-09-03")
    keys = [to_ts(d) for d in ("2026-09-30", "2026-11-30", "2026-12-31")]
    probs = [0.82, 0.635, 0.605]
    mid = fit_date_ladder(keys, probs, to_ts("2026-10-31"), now)  # direction inferred from prices
    assert 0.635 <= mid <= 0.82
    assert fit_date_ladder(keys, probs, to_ts("2026-10-31"), now, survival=True) == pytest.approx(mid)
    assert date_ladder_violations(keys, probs, survival=True) == []
    assert date_ladder_violations(keys, probs) != []  # read as cumulative it looks incoherent
