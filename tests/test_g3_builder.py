"""Event-balanced G3 builder and supply counts (§13 items 2-4), on synthetic snapshots only."""

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from g3_synth import make_snapshot
from implied.data import MarketStore
from implied.data.models import to_ts
from implied.forecaster.g3 import builder as B
from implied.forecaster.g3.common import (BUILDER_SEED, STRATA, enumerate_eligible, sha256_file)
from implied.forecaster.splits import G3, SPLITS_V1, Split, is_sports
from implied.forecaster.tasks import TaskBuilder, load_tasks
from implied.forecaster.world import DAY, World

ROOT = Path(__file__).resolve().parents[1]
SMALL = B.BuildParams(q_max=60, min_n=120, min_events=20)  # scaled-down floors for the small synthetic snapshot


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    return make_snapshot(tmp_path_factory.mktemp("g3snap") / "snap.db")


@pytest.fixture(scope="module")
def world(snap):
    return World(MarketStore(snap, readonly=True))


@pytest.fixture(scope="module")
def days(world):
    return enumerate_eligible(world, [m for m in world.index.markets if not is_sports(m)], G3.start_ts, G3.end_ts)


def test_eligibility_matches_the_registered_builder(world, days):
    """Every task the registered D-32 TaskBuilder can draw is in the enumeration, and the counts equal
    scripts/train_v1/build_tasks.eligible_masked."""
    spec = importlib.util.spec_from_file_location("bt_v1", ROOT / "scripts/train_v1/build_tasks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ns = [m for m in world.index.markets if not is_sports(m)]
    n, ev = mod.eligible_masked(world, ns, G3)
    assert n == len(days) and ev == len({d.event for d in days})
    keys = {(d.market_id, d.t) for d in days}
    ids = {m.id for m in ns}
    tasks = TaskBuilder(world, seed=1).build(300, horizon_days=7.0, start=G3.start_ts, end=G3.end_ts,
                                             min_history_days=0, margin_days=3.0, price_band=(0.03, 0.97),
                                             hide_event_frac=0.25, market_filter=lambda m: m.id in ids, whole_days=True)
    assert tasks and all((t.target_id, t.as_of) in keys for t in tasks)
    truth = {(d.market_id, d.t): d.truth for d in days}
    assert all(truth[(t.target_id, t.as_of)] == t.truth for t in tasks)


def test_window_dates(days):
    assert min(d.t for d in days) >= G3.start_ts
    assert max(d.t for d in days) + 7 * DAY <= G3.end_ts  # last as-of is 24 Dec
    assert max(d.t for d in days) == to_ts("2026-12-24")


def test_round_robin_caps_tasks_per_event():
    pool = {"a": list(range(30)), "b": list(range(30, 32)), "c": list(range(32, 60)), "d": [100]}
    rng = np.random.default_rng(0)
    out = B.round_robin(pool, 20, rng)
    assert len(out) == 20 and len(set(out)) == 20
    per = Counter(next(e for e, v in pool.items() if x in v) for x in out)
    assert per["d"] == 1 and per["b"] == 2  # exhausted events give what they have
    assert abs(per["a"] - per["c"]) <= 1  # the rest are balanced
    assert B.round_robin(pool, 10_000, np.random.default_rng(0)).__len__() == 61  # supply runs out (30 + 2 + 28 + 1)
    assert B.round_robin({}, 5, np.random.default_rng(0)) == []


def test_round_robin_is_seeded():
    pool = {e: list(range(i * 10, i * 10 + 10)) for i, e in enumerate("abcdef")}
    a = B.round_robin(pool, 25, np.random.default_rng(7))
    assert a == B.round_robin(pool, 25, np.random.default_rng(7))
    assert a != B.round_robin(pool, 25, np.random.default_rng(8))


def test_pools_are_disjoint_and_hidden_pool_has_siblings(days):
    pools = B.make_pools(days)
    seen = Counter()
    for s in STRATA:
        for ev, lst in pools[s].items():
            for d in lst:
                seen[(d.market_id, d.t)] += 1
                assert d.event == ev
                if s == "hidden-event":
                    assert d.sibs and d.stratum in ("ladder", "siblings")
                elif s == "isolated":
                    assert not d.sibs
                else:
                    assert d.stratum == s and d.sibs
    assert set(seen.values()) == {1} and len(seen) == len(days)
    n_sib = sum(1 for d in days if d.sibs)
    n_hidden = sum(len(v) for v in pools["hidden-event"].values())
    assert abs(n_hidden / n_sib - 0.25) < 0.03


def test_hide_draw_is_deterministic_and_seeded(days):
    a, b = B.hide_draw(days), B.hide_draw(list(reversed(days)))
    assert a == b  # independent of the order the days arrive in
    assert a != B.hide_draw(days, B.BuildParams(seed=1))


def test_q_is_min_of_800_and_the_smallest_stratum(days):
    big = B.plan_draw(days, B.BuildParams(q_max=10_000, min_n=1, min_events=1))
    assert big.q == min(big.supply.values())
    assert all(len(big.drawn[s]) == big.q for s in STRATA)
    capped = B.plan_draw(days, B.BuildParams(q_max=50, min_n=1, min_events=1))
    assert capped.q == 50 and capped.n == 200
    assert B.Q_MAX == 800 and B.MIN_N == 800 and B.MIN_EVENTS == 100 and BUILDER_SEED == 4040


def test_run_rule_n_and_e(days):
    plan = B.plan_draw(days)  # frozen floors: N >= 800 and E >= 100
    assert plan.n == 4 * plan.q
    assert plan.run == (plan.n >= 800 and plan.events >= 100)
    low_n = B.plan_draw(days, B.BuildParams(q_max=100, min_n=800, min_events=1))
    assert not low_n.run and "N = 400 < 800" in low_n.reason
    low_e = B.plan_draw(days, B.BuildParams(q_max=100, min_n=1, min_events=10_000))
    assert not low_e.run and "E =" in low_e.reason
    empty = B.plan_draw([d for d in days if not d.sibs])  # no sibling strata at all
    assert empty.q == 0 and empty.n == 0 and empty.events == 0 and not empty.run


def test_build_once_writes_tasks_truth_manifest(snap, tmp_path):
    sha = sha256_file(snap)
    man = B.build_once(str(snap), str(tmp_path / "out"), sha, params=SMALL)
    out = tmp_path / "out"
    assert {p.name for p in out.iterdir()} == {"g3_tasks.jsonl", "g3_truth.jsonl", "g3_supply.json", "manifest.json"}
    tasks = load_tasks(str(out / "g3_tasks.jsonl"))
    assert len(tasks) == man["n"] == 4 * SMALL.q_max and man["q"] == SMALL.q_max
    assert all(t.truth is None for t in tasks)  # truth lives in its own file
    assert "truth\": 0" not in (out / "g3_tasks.jsonl").read_text(encoding="utf-8").replace(" ", "")
    for t in tasks:
        assert G3.start_ts <= t.as_of and t.eval_time <= G3.end_ts and t.mode == "masked" and t.horizon_days == 7.0
    per = Counter(t.stratum for t in tasks)
    assert per == {s: SMALL.q_max for s in STRATA}
    m = man
    assert m["snapshot"]["sha256"] == sha and m["builder_seed"] == 4040 and m["split"]["seed"] == 404
    assert m["files"]["g3_tasks.jsonl"]["sha256"] == sha256_file(out / "g3_tasks.jsonl")
    assert m["files"]["g3_truth.jsonl"]["sha256"] == sha256_file(out / "g3_truth.jsonl")
    assert m["fallback"] is False and m["run"] is True and m["events"] == len({t.meta["event"] or t.target_id for t in tasks})
    assert set(m["per_stratum"]) == set(STRATA) and m["as_of_range"][0] >= "2026-12-08" and m["as_of_range"][1] <= "2026-12-24"
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8")) == m
    # truth file = the price at as_of + 7 d of the stored series (checked independently of the builder)
    world = World(MarketStore(snap, readonly=True))
    truth = {json.loads(x)["task_id"]: json.loads(x)["truth"] for x in (out / "g3_truth.jsonl").read_text().splitlines()}
    for t in tasks[:50]:
        assert truth[t.task_id] == world.cache.at(t.target_id, t.as_of + 7 * DAY, max_age=2 * DAY)
    # nothing sports; hidden-event tasks hide their siblings; others do not
    ids = {mk.id: mk for mk in world.index.markets}
    assert not any(is_sports(ids[t.target_id]) for t in tasks)
    for t in tasks:
        assert (t.stratum == "hidden-event") == bool(t.hidden) == ("hidden_stratum" in t.meta)
    # the same inputs give the same files
    B.build_once(str(snap), str(tmp_path / "out2"), sha, params=SMALL)
    for f in ("g3_tasks.jsonl", "g3_truth.jsonl"):
        assert sha256_file(tmp_path / "out" / f) == sha256_file(tmp_path / "out2" / f)


def test_events_are_capped_by_round_robin(snap, tmp_path):
    man = B.build_once(str(snap), str(tmp_path / "o"), sha256_file(snap), params=SMALL)
    for s, v in man["per_stratum"].items():
        assert v["tasks"] == SMALL.q_max
        # round-robin: with q = 60 and many events, no event gets more than a couple of tasks
        assert v["max_tasks_per_event"] <= max(2, -(-v["tasks"] // max(1, v["events"])) + 1), (s, v)


def test_builds_once(snap, tmp_path):
    sha = sha256_file(snap)
    B.build_once(str(snap), str(tmp_path / "o"), sha, params=SMALL)
    with pytest.raises(B.BuildRefused, match="already holds"):
        B.build_once(str(snap), str(tmp_path / "o"), sha, params=SMALL)
    (tmp_path / "o" / "manifest.json").unlink()  # a partial leftover still blocks (tasks file exists)
    with pytest.raises(B.BuildRefused, match="already holds"):
        B.build_once(str(snap), str(tmp_path / "o"), sha, params=SMALL)


def test_refuses_wrong_or_missing_snapshot_hash(snap, tmp_path):
    with pytest.raises(B.BuildRefused, match="!= recorded"):
        B.build_once(str(snap), str(tmp_path / "a"), "0" * 64, params=SMALL)
    with pytest.raises(B.BuildRefused, match="recorded"):
        B.build_once(str(snap), str(tmp_path / "b"), "", params=SMALL)
    with pytest.raises(B.BuildRefused, match="does not exist"):
        B.build_once(str(tmp_path / "nope.db"), str(tmp_path / "c"), "0" * 64, params=SMALL)
    assert not (tmp_path / "a").exists() or not any((tmp_path / "a").iterdir())


def test_refuses_pm_db_by_name_and_by_hash(snap, tmp_path, monkeypatch):
    fake = tmp_path / "pm.db"
    fake.write_bytes(snap.read_bytes())
    with pytest.raises(B.BuildRefused, match="never a G3 snapshot"):
        B.build_once(str(fake), str(tmp_path / "o"), sha256_file(fake), params=SMALL)
    monkeypatch.setattr(B, "PM_DB_SHA256", sha256_file(snap))
    with pytest.raises(B.BuildRefused, match="by hash"):
        B.build_once(str(snap), str(tmp_path / "o2"), sha256_file(snap), params=SMALL)


def test_build_once_refuses_other_splits(snap, tmp_path):
    with pytest.raises(B.BuildRefused, match="g3 split only"):
        B.build_once(str(snap), str(tmp_path / "o"), sha256_file(snap), split=SPLITS_V1[0], params=SMALL)


def test_frozen_parameters_give_not_run_on_a_small_snapshot(tmp_path):
    p = make_snapshot(tmp_path / "tiny.db", n_ladders=4, n_thresholds=2, n_partitions=3, n_isolated=10)
    man = B.build_once(str(p), str(tmp_path / "o"), sha256_file(p))  # frozen floors
    assert man["run"] is False and man["n"] < 800 and "N =" in man["reason"] and "E =" in man["reason"]
    assert man["fallback"] is True and man["q"] < 800


def test_supply_is_written_before_the_draw(snap, tmp_path, monkeypatch):
    order = []
    real_supply, real_plan = B.supply_report, B.plan_draw
    monkeypatch.setattr(B, "supply_report", lambda *a, **k: (order.append("supply"), real_supply(*a, **k))[1])
    monkeypatch.setattr(B, "plan_draw", lambda *a, **k: (order.append("draw"), real_plan(*a, **k))[1])
    B.build_once(str(snap), str(tmp_path / "o"), sha256_file(snap), params=SMALL)
    assert order == ["supply", "draw"]
    sup = json.loads((tmp_path / "o" / "g3_supply.json").read_text(encoding="utf-8"))
    assert sup["sports"]["all"]["market_days"] > 0 and sup["non_sports"]["all"]["market_days"] > 0
    assert 0 < sup["sports_share"]["all"]["market_days"] < 1
    assert set(sup["sports"]) >= {"all"} and "title_audit_non_sports_eligible" in sup
    assert "title_audit_drawn_tasks" in sup


def test_supply_counts_equal_independent_count(world, days):
    from implied.forecaster.g3.supply import supply_report
    rep = supply_report(world, G3, nonsports_days=days)
    ns = rep["non_sports"]
    assert ns["all"]["market_days"] == len(days)
    by = Counter(d.stratum for d in days)
    for s in ("ladder", "siblings", "isolated"):
        assert ns[s]["market_days"] == by[s]
        assert ns[s]["events"] == len({d.event for d in days if d.stratum == s})
    sp = enumerate_eligible(world, [m for m in world.index.markets if is_sports(m)], G3.start_ts, G3.end_ts)
    assert rep["sports"]["all"]["market_days"] == len(sp)
    share = len(sp) / (len(sp) + len(days))
    assert abs(rep["sports_share"]["all"]["market_days"] - share) < 1e-12


def test_title_audit_counts_matches_without_changing_tasks(tmp_path):
    from implied.forecaster.g3.supply import supply_report
    from dataclasses import replace
    p = make_snapshot(tmp_path / "t.db", n_ladders=4, n_thresholds=2, n_partitions=3, n_isolated=12)
    st = MarketStore(p)
    ms = st.all_markets()
    pick = [m for m in ms if m.id.startswith("syn:I")][5]  # not tagged as sports
    st.upsert_markets([replace(pick, title="Will the Lakers win the NBA championship?")])
    st.close()
    w = World(MarketStore(p, readonly=True))
    rep = supply_report(w, G3)
    ta = rep["title_audit_non_sports_eligible"]
    assert ta["markets"] == 1 and ta["market_days"] > 0 and ta["events"] == 1
    assert rep["non_sports"]["all"]["market_days"] > 0
    # the match did not remove the market from the universe: it is still in the registered non-sports eligible count
    days = enumerate_eligible(w, [m for m in w.index.markets if not is_sports(m)], G3.start_ts, G3.end_ts)
    assert any(d.market_id == pick.id for d in days)


def test_dry_run_refuses_g3_and_december(snap):
    with pytest.raises(B.BuildRefused, match="dry run refused"):
        B.dry_run(str(snap), G3, expected_sha256=None)
    with pytest.raises(B.BuildRefused, match="dry run refused"):
        B.dry_run(str(snap), Split("x", "2026-10-08", "2026-11-30", 1), expected_sha256=None)
    with pytest.raises(B.BuildRefused, match="dry run refused"):
        B.dry_run(str(snap), Split("g3", "2026-08-01", "2026-08-31", 1), expected_sha256=None)


def test_dry_run_on_a_synthetic_past_window(tmp_path):
    p = make_snapshot(tmp_path / "past.db", start="2026-06-01", days=60)
    split = Split("synthetic-train", "2026-06-08", "2026-06-30", 101)
    res = B.dry_run(str(p), split, str(tmp_path / "dr.json"), params=SMALL, expected_sha256=None)
    assert res["n"] == 4 * SMALL.q_max and res["db_sha256"]["before"] == res["db_sha256"]["after"]
    assert res["slices"]["crypto"]["tasks"] + res["slices"]["rest"]["tasks"] + res["slices"]["culture"]["tasks"] \
        == res["n"] + res["slices"]["overlap_crypto_and_culture_tasks"]
    assert json.loads((tmp_path / "dr.json").read_text(encoding="utf-8"))["n"] == res["n"]
    assert not list(tmp_path.glob("g3_*"))  # a dry run writes no task file


# ------------------------------------------------------------------ the dry run on the real train window (read-only)
PM_DB = Path("E:/priced-in-pc/pm.db")


@pytest.mark.skipif(not PM_DB.is_file(), reason="pm.db not on this machine")
def test_dry_run_on_the_train_window_reproduces_the_prereg_train_reference(tmp_path):
    """§4.0 train reference: eligible masked market-days sports 80,873 vs non-sports 186,387 (share 30.3%; siblings 43.2%,
    ladder 15.8%, isolated 1.7%), 232 / 314 events, 0 title-audit matches; slices 44 / 20 / 251 events."""
    train = next(s for s in SPLITS_V1 if s.name == "train")
    res = B.dry_run(str(PM_DB), train, str(tmp_path / "dry.json"))
    sup = res["supply"]
    assert sup["sports"]["all"] == {"events": 232, "market_days": 80873}
    assert sup["non_sports"]["all"] == {"events": 314, "market_days": 186387}
    sh = sup["sports_share"]
    assert round(sh["all"]["market_days"], 3) == 0.303 and round(sh["siblings"]["market_days"], 3) == 0.432
    assert round(sh["ladder"]["market_days"], 3) == 0.158 and round(sh["isolated"]["market_days"], 3) == 0.017
    assert sup["title_audit_non_sports_eligible"]["market_days"] == 0 and sup["title_audit_drawn_tasks"]["tasks"] == 0
    assert (res["n"], res["q"], res["fallback"], res["run"]) == (3200, 800, False, True) and res["events"] == 314
    assert [res["slices"][k]["events"] for k in ("crypto", "culture", "rest")] == [44, 20, 251]
    assert sum(p["pool_market_days"] for p in res["per_stratum"].values()) == 186387
    assert res["db_sha256"]["before"] == res["db_sha256"]["after"] == B.PM_DB_SHA256
