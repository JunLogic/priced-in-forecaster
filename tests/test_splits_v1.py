"""The approved train-v1 dates, evaluation cutoff, embargoes, and reserved dev split."""

import pytest

from implied.data.models import to_ts
from implied.forecaster.splits import (MODEL_CUTOFF, SPLITS_V1, TASK_DATE_LIMIT, Split, check_splits,
                                        check_usable, split_of)
from implied.forecaster.synthetic import make_event_universe
from implied.forecaster.tasks import TaskBuilder
from implied.forecaster.world import DAY, World


def test_v1_splits_are_valid_and_ordered():
    check_splits()
    names = [s.name for s in SPLITS_V1]
    assert names == ["train", "val", "dev"]
    assert SPLITS_V1[0].start_ts < to_ts(MODEL_CUTOFF) <= SPLITS_V1[1].start_ts
    assert SPLITS_V1[-1].end_ts < to_ts(TASK_DATE_LIMIT)
    for a, b in zip(SPLITS_V1, SPLITS_V1[1:]):
        assert b.start_ts - a.end_ts == 8 * DAY


@pytest.mark.parametrize("bad", [
    (Split("val", "2025-12-01", "2026-02-01", 1),),                                # before cutoff
    (Split("dev", "2026-10-08", "2026-11-01", 1),),                                # date limit
    (Split("train", "2025-07-01", "2026-08-31", 1), Split("val", "2026-09-07", "2026-09-30", 2)),
    (Split("a", "2026-01-01", "2026-03-01", 1), Split("b", "2026-03-05", "2026-04-01", 2)),  # 4-day gap
    (Split("a", "2026-03-01", "2026-02-01", 1),),                                  # empty
])
def test_bad_splits_are_refused(bad):
    with pytest.raises(ValueError):
        check_splits(bad)


def test_dev_is_reserved():
    check_usable("train")
    check_usable("val")
    with pytest.raises(PermissionError):
        check_usable("dev")
    check_usable("dev", allow_reserved=True)


def test_split_of():
    assert split_of(to_ts("2025-07-01")).name == "train"
    assert split_of(to_ts("2026-09-03")) is None  # inside the train/val gap
    assert split_of(to_ts("2026-09-08")).name == "val"
    assert split_of(to_ts("2026-10-20")).name == "dev"


def test_builder_keeps_truth_inside_the_window():
    w = World(make_event_universe(seed=0))
    first = min(s[0][0] for s in w.cache.series.values())
    start, end = int(first + 30 * DAY), int(first + 60 * DAY)
    tasks = TaskBuilder(w, seed=0).build(40, modes=("masked", "forecast"), horizon_days=7, start=start, end=end)
    assert tasks
    for t in tasks:
        assert start <= t.as_of and t.eval_time <= end


def test_whole_day_builder_can_sample_the_last_as_of_date():
    w = World(make_event_universe(seed=0))
    first = min(s[0][0] for s in w.cache.series.values())
    as_of = (first // DAY + 30) * DAY
    end = as_of + 7 * DAY
    tasks = TaskBuilder(w, seed=0).build(8, start=as_of, end=end, min_history_days=0, whole_days=True)
    assert tasks
    assert all(t.as_of == as_of and t.eval_time == end for t in tasks)
