"""G3 feasibility scripts (scripts/feasibility/): as-of guard, visibility, usable dates, structural truth."""

import importlib.util
import os
import sys
from datetime import date

import pytest

from implied.app.schemas import ParsedQuestion, RelationLabel, Threshold
from implied.forecaster.ladder import parse_key
from implied.forecaster.synthetic import make_event_universe
from implied.forecaster.tasks import ForecastTask, save_tasks
from implied.forecaster.world import DAY, LeakError, View, World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAS = os.path.join(ROOT, "scripts", "feasibility")


def _load(name):
    path = os.path.join(FEAS, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"feasibility_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, FEAS)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(FEAS)
    return mod


common = _load("common")
hv = _load("history_visibility")
lq = _load("labeller_quality")


@pytest.fixture(scope="module")
def world():
    return World(make_event_universe(n_ladders=2, n_thresholds=1, n_partitions=1, n_isolated=2, days=60,
                                     stale_frac=0.0, seed=3))


def _t0(world):
    return min(world.cache.first_ts(m) for m in world.markets)


def test_reader_asserts_no_read_after_as_of(world):
    as_of = _t0(world) + 30 * DAY
    r = common.AsOfReader(View(world.cache, as_of))
    assert r.price("syn:L0-0", as_of) is not None
    with pytest.raises(AssertionError, match="> as_of"):
        r.price("syn:L0-0", as_of + 1)
    with pytest.raises(AssertionError):
        r.price("syn:L0-0", as_of + 7 * DAY)
    assert r.max_t == as_of and r.n_reads == 1


def test_reader_visibility_matches_view(world):
    as_of = _t0(world) + 30 * DAY
    masked = View(world.cache, as_of, frozenset({"syn:L0-0", "syn:L0-1"}), "syn:L0-0", False)
    r = common.AsOfReader(masked)
    for mid in ("syn:L0-0", "syn:L0-1", "syn:L0-2", "syn:I0"):
        if r.visible(mid):
            masked.price(mid, as_of)
        else:
            with pytest.raises(LeakError):
                masked.price(mid, as_of)
    assert not r.visible("syn:L0-0") and not r.visible("syn:L0-1") and r.visible("syn:L0-2")
    forecast = View(world.cache, as_of, frozenset(), "syn:L0-0", True)
    assert common.AsOfReader(forecast).visible("syn:L0-0")


def test_usable_dates_masked_target_is_zero_and_visible_counts_days(world):
    t0 = _t0(world)
    as_of = t0 + 30 * DAY
    h = 7 * DAY
    first = world.cache.first_ts
    masked = common.AsOfReader(View(world.cache, as_of, frozenset({"syn:L0-0"}), "syn:L0-0", False))
    out = hv.usable_counts(masked, first, "syn:L0-0", ["syn:L0-1"], ["syn:L0-1"], h)
    assert out == {"strict": 0, "event": 0, "own": 0, "any_history": False}
    assert masked.n_reads == 0  # a hidden market is never read
    vis = common.AsOfReader(View(world.cache, as_of, frozenset(), "syn:L0-0", True))
    out = hv.usable_counts(vis, first, "syn:L0-0", ["syn:L0-1", "syn:I0"], ["syn:L0-1"], h)
    assert out["own"] == 24  # daily prices from t0: s = t0 .. as_of - 7d
    assert out["event"] == out["strict"] == 24 and out["any_history"]
    assert vis.max_t <= as_of


def test_usable_dates_respect_context_listing(world):
    t0 = _t0(world)
    as_of = t0 + 30 * DAY
    late = "syn:I1"
    s = world.cache.series[late]
    world.cache.series[late] = (s[0][10:], s[1][10:])  # listed 10 days after t0
    try:
        r = common.AsOfReader(View(world.cache, as_of, frozenset(), "syn:L0-0", True))
        out = hv.usable_counts(r, world.cache.first_ts, "syn:L0-0", [late], [], 7 * DAY)
        assert out["own"] == 24 and out["event"] == 24 and out["strict"] == 14
    finally:
        world.cache.series[late] = s


def test_day_grid_inclusive():
    assert common.day_grid(0, 2 * DAY) == [0, DAY, 2 * DAY]
    assert common.day_grid(1, DAY) == [DAY]
    assert common.day_grid(DAY, 0) == []


def test_ladder_relation_directions():
    by_mar = parse_key("Will X happen by March 31, 2026?")
    by_jun = parse_key("Will X happen by June 30, 2026?")
    assert lq.ladder_relation(by_mar, by_jun) == "implies"  # by March => by June
    assert lq.ladder_relation(by_jun, by_mar) == "implied-by"
    s_mar = parse_key("Will the ceasefire continue through March 31, 2026?")
    s_jun = parse_key("Will the ceasefire continue through June 30, 2026?")
    assert s_mar.survival and s_jun.survival
    assert lq.ladder_relation(s_jun, s_mar) == "implies"  # through June => through March (D-8 flip)
    assert lq.ladder_relation(s_mar, s_jun) == "implied-by"
    up100 = parse_key("Will gold close above 100 on June 30, 2026?")
    up120 = parse_key("Will gold close above 120 on June 30, 2026?")
    assert lq.ladder_relation(up120, up100) == "implies"
    lo100 = parse_key("Will gold close below 100 on June 30, 2026?")
    lo80 = parse_key("Will gold close below 80 on June 30, 2026?")
    assert lq.ladder_relation(lo80, lo100) == "implies"
    assert lq.ladder_relation(by_mar, parse_key("Will Y happen by June 30, 2026?")) is None


def test_label_class_rungs_follow_question_and_survival():
    q = ParsedQuestion(raw="Will X happen by June 30, 2026?", kind="by_deadline", deadline=date(2026, 6, 30))
    lab = RelationLabel(market_id="m", relation="same_event_other_deadline", rung=date(2026, 3, 31))
    assert lq.label_class(lab, q, key_survival=False) == "implies"
    assert lq.label_class(lab, q, key_survival=True) == "implied-by"
    qt = ParsedQuestion(raw="Gold above 100?", kind="threshold", threshold=Threshold(value=100, comparator=">="))
    lab = RelationLabel(market_id="m", relation="same_event_other_threshold", rung=120.0)
    assert lq.label_class(lab, qt, False) == "implies"
    neg = ParsedQuestion(raw="Will X not happen by June 30?", kind="complement", deadline=date(2026, 6, 30))
    assert lq.label_class(RelationLabel(market_id="m", relation="same_event_other_deadline",
                                        rung=date(2026, 3, 31)), neg, False) == "rung?"
    assert lq.label_class(RelationLabel(market_id="m", relation="exact"), q, False) == "same"
    assert lq.label_class(RelationLabel(market_id="m", relation="exclusive_sibling"), q, False) == "exclusive"


def test_structural_truth_on_synthetic(world):
    from collections import Counter

    sizes = Counter(m.series for m in world.markets.values() if m.series)
    assert lq.structural_truth(world, "syn:L0-0", "syn:L0-0", sizes) == "same"
    assert lq.structural_truth(world, "syn:L0-0", "syn:L0-2", sizes) == "implies"  # earlier deadline
    assert lq.structural_truth(world, "syn:L0-3", "syn:L0-2", sizes) == "implied-by"
    assert lq.structural_truth(world, "syn:P0-0", "syn:P0-1", sizes) == "unknown"  # >2-outcome field


def test_pair_price_stats_reads_only_up_to_as_of(world):
    as_of = _t0(world) + 30 * DAY
    r = common.AsOfReader(View(world.cache, as_of, frozenset(), "syn:L0-2", True))
    st = lq.pair_price_stats(r, world.cache.first_ts, "syn:L0-0", "syn:L0-2")
    assert st["n_dates"] == 31 and r.max_t == as_of
    assert st["corr"] is not None and st["corr"] > 0  # same hazard process


def test_load_train_tasks_refuses_other_files_and_windows(tmp_path):
    other = tmp_path / "val_masked.jsonl"
    other.write_text("")
    with pytest.raises(ValueError, match="only the train task file"):
        common.load_train_tasks(str(other))
    bad = tmp_path / "train_masked.jsonl"
    as_of = common.TRAIN.end_ts + 10 * DAY  # after the train window
    save_tasks([ForecastTask("masked:x:2026-09-10:h7", "x", as_of, 7.0, "masked", "isolated")], str(bad))
    with pytest.raises(ValueError, match="outside the train window"):
        common.load_train_tasks(str(bad))
    ok = tmp_path / "ok" / "train_masked.jsonl"
    ok.parent.mkdir()
    save_tasks([ForecastTask("masked:x:2026-08-01:h7", "x", common.TRAIN.end_ts - 30 * DAY, 7.0, "masked",
                             "isolated")], str(ok))
    assert len(common.load_train_tasks(str(ok))) == 1


def test_cluster_boot_is_seeded():
    groups = {"a": [1.0, 2.0], "b": [3.0], "c": [5.0, 1.0]}
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    assert lq.cluster_boot(groups, mean) == lq.cluster_boot(groups, mean)
