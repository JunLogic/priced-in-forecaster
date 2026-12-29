"""G3 split (§13 item 1): admitted by check_splits, train-v1 checks unchanged, reserved against every other path."""

import re
from pathlib import Path

import pytest

from implied.data.models import to_ts
from implied.forecaster import splits
from implied.forecaster.gates import DevAccessError, guard_split, refuse_reserved_dev
from implied.forecaster.splits import (DATE_LIMITS, G3, G3_TASK_DATE_LIMIT, SPLITS_V1, SPLITS_WITH_G3, TASK_DATE_LIMIT,
                                        Split, check_splits, check_usable, split_of)
from implied.forecaster.tasks import ForecastTask
from implied.forecaster.world import DAY

ROOT = Path(__file__).resolve().parents[1]


def test_g3_split_definition():
    assert (G3.name, G3.start, G3.end, G3.seed) == ("g3", "2026-12-08", "2026-12-31", 404)
    assert G3.seed * 10 == 4040
    assert SPLITS_WITH_G3[-1] is G3 and SPLITS_WITH_G3[:-1] == SPLITS_V1


def test_check_splits_admits_g3_and_train_v1_checks_are_unchanged():
    check_splits(SPLITS_WITH_G3)
    check_splits()  # default: train-v1 only
    assert TASK_DATE_LIMIT == "2026-11-01" and G3_TASK_DATE_LIMIT == "2027-01-01"
    assert [s.name for s in SPLITS_V1] == ["train", "val", "dev"]
    # the old limit still refuses a non-g3 split that ends in November, and a g3 split that ends in 2027
    with pytest.raises(ValueError):
        check_splits((Split("dev", "2026-10-08", "2026-11-01", 1),))
    with pytest.raises(ValueError):
        check_splits((Split("g3", "2026-12-08", "2027-01-01", 404),))
    with pytest.raises(ValueError):  # gap to dev would be too short
        check_splits(SPLITS_V1 + (Split("g3", "2026-11-05", "2026-11-30", 404),), date_limit="2026-12-15")
    assert DATE_LIMITS == {"g3": G3_TASK_DATE_LIMIT}


def test_g3_window_matches_the_prereg():
    assert (G3.end_ts - G3.start_ts) // DAY == 23
    assert G3.start_ts - SPLITS_V1[-1].end_ts == 38 * DAY  # dev's last truth date to the first G3 as-of date


def test_g3_is_hard_reserved():
    with pytest.raises(PermissionError):
        check_usable("g3")
    with pytest.raises(PermissionError):
        check_usable("g3", allow_reserved=True)  # unlike dev, no flag opens it
    check_usable("dev", allow_reserved=True)
    with pytest.raises(ValueError):
        guard_split("g3", allow_dev=True)  # gates only know the train-v1 splits
    assert split_of(to_ts("2026-12-10")) is None  # default split lookup does not see it


def test_g3_window_refused_by_the_dev_guard_even_with_allow_dev():
    t = ForecastTask("masked:x:2026-12-10:h7", "x", to_ts("2026-12-10"), 7.0, "masked", "isolated")
    for allow in (False, True):
        with pytest.raises(DevAccessError):
            refuse_reserved_dev([t], allow_dev=allow)
        with pytest.raises(DevAccessError):
            refuse_reserved_dev(task_ids=[t.task_id], allow_dev=allow)
    ok = ForecastTask("masked:x:2026-09-10:h7", "x", to_ts("2026-09-10"), 7.0, "masked", "isolated")
    refuse_reserved_dev([ok])


def test_only_the_g3_code_imports_the_g3_split():
    """'Reserved so no other code path can use it': no module outside forecaster/g3, scripts/g3, splits.py itself,
    gates.py (which refuses it) and the tests names ``G3`` / ``SPLITS_WITH_G3`` from splits."""
    allowed = {ROOT / "src/implied/forecaster/splits.py", ROOT / "src/implied/forecaster/gates.py"}
    offenders = []
    for base in ("src", "scripts"):
        for p in (ROOT / base).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if rel.startswith(("src/implied/forecaster/g3/", "scripts/g3/")) or p in allowed:
                continue
            text = p.read_text(encoding="utf-8")
            if re.search(r"from\s+[\w.]*splits\s+import[^\n]*\b(SPLITS_WITH_G3|G3)\b", text) or "splits.G3" in text \
                    or "splits.SPLITS_WITH_G3" in text:
                offenders.append(rel)
    assert not offenders, offenders
    assert splits.G3 is G3
