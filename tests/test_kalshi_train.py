"""Prompt 21: the Kalshi TRAINING task set (TRAIN + TUNE) and its labeller copy.

(a) nothing touches an event or market of excluded_from_training.json (both venues); (b) TRAIN as-of + 7 <= 2026-08-31;
(c) TRAIN and TUNE are event-disjoint; (d) no as-of or truth date on or after 2026-12-01; (e) no truth value is read
before the t+7 eligibility check (the cohort builder decides truth existence from timestamps only); (f) the build is
deterministic. Tests on the committed files skip if the files are not there.
"""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "kalshi_train"))
sys.path.insert(0, str(ROOT / "scripts" / "kalshi_train" / "labels"))

import build_train as bt  # noqa: E402
import run_haiku_ktrain as rk  # noqa: E402

from implied.data.models import to_ts  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster.world import DAY  # noqa: E402

OUT = ROOT / "eval" / "kalshi_train"
SEAL = to_ts("2026-12-01")


def load(name):
    summary = OUT / "build_summary.json"
    if not summary.exists():
        pytest.skip("build_summary.json not built")
    entry = json.loads(summary.read_text(encoding="utf-8"))["files"][name]
    path = ROOT / entry["path"]
    if not path.exists():
        pytest.skip(f"{entry['path']} not on this machine")
    return json.loads(path.read_text(encoding="utf-8")), path, entry


def ids_of(body):
    for t in body["tasks"]:
        yield t["target_id"]
        yield from t["hidden"]
        yield from t["meta"].get("ladder_siblings", ())
        ctx = body["contexts"][t["task_id"]]
        yield from (c["id"] for c in ctx["candidates"])
        yield from (k["id"] for k in ctx["removed_keys"])


# ------------------------------------------------------------------ (a) training guard, (b) to (d) dates, on the files
@pytest.mark.parametrize("name", ["tasks_train.json", "tasks_tune.json"])
def test_a_tasks_pass_the_d54_guard(name):
    body, path, _ = load(name)
    x = exclusions.load_exclusions()
    assert not [e for e in {t["meta"]["event"] for t in body["tasks"]} if x.has_event(e)]
    ids = set(ids_of(body))
    assert ids and all(i.startswith("kalshi:") for i in ids)
    assert not [i for i in ids if x.has_id(i)]
    exclusions.check_rows(path.read_text(encoding="utf-8").splitlines(), name)  # every id written anywhere


def test_a_pairs_pass_the_d54_guard_and_reuse_no_cohort_pair():
    body, path, _ = load("pairs_to_label.json")
    x = exclusions.load_exclusions()
    assert body["pairs"] and not [p for p in body["pairs"] if x.has_id(p[0]) or x.has_id(p[1])]
    exclusions.check_rows(path.read_text(encoding="utf-8").splitlines(), "pairs")
    cohort = json.loads((ROOT / "eval" / "signal_confirm" / "pairs_to_label.json").read_text(encoding="utf-8"))
    assert all(x.has_id(a) or x.has_id(b) for a, b, _ in cohort["pairs"])  # no cohort label could be reused
    assert not {(a, b) for a, b, _ in cohort["pairs"]} & {(a, b) for a, b, _ in body["pairs"]}


def test_b_train_truth_by_end_of_august_and_d_no_date_after_the_seal():
    train, _, _ = load("tasks_train.json")
    tune, _, _ = load("tasks_tune.json")
    for t in train["tasks"]:
        assert to_ts("2025-07-01") <= t["as_of"] and t["as_of"] + 7 * DAY <= to_ts("2026-08-31")
    for t in tune["tasks"]:
        assert to_ts("2026-09-01") <= t["as_of"] <= to_ts("2026-11-23")
    for t in train["tasks"] + tune["tasks"]:
        assert t["truth"] is None and t["horizon_days"] == 7
        assert t["as_of"] + 7 * DAY < SEAL
    pairs, _, _ = load("pairs_to_label.json")
    assert max(p[2] for p in pairs["pairs"]) < "2026-12-01"


def test_c_train_and_tune_are_event_disjoint():
    train, _, _ = load("tasks_train.json")
    tune, _, _ = load("tasks_tune.json")
    a, b = {t["meta"]["event"] for t in train["tasks"]}, {t["meta"]["event"] for t in tune["tasks"]}
    assert a and b and not a & b
    assert not {t["target_id"] for t in train["tasks"]} & {t["target_id"] for t in tune["tasks"]}


def test_at_most_four_tasks_per_event_seven_days_apart():
    for name in ("tasks_train.json", "tasks_tune.json"):
        body, _, _ = load(name)
        by: dict = {}
        for t in body["tasks"]:
            by.setdefault(t["meta"]["event"], []).append(t["as_of"])
        for days in by.values():
            days.sort()
            assert len(days) <= 4 and all(b - a >= 7 * DAY for a, b in zip(days, days[1:]))


def test_files_match_the_recorded_hashes():
    summary = json.loads((OUT / "build_summary.json").read_text(encoding="utf-8")) if (
        OUT / "build_summary.json").exists() else pytest.skip("not built")
    for name, entry in summary["files"].items():
        path = ROOT / entry["path"]
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == entry["sha256"], name


# ------------------------------------------------------------------ (e) no truth read before the t+7 check
def fake_world(stamps_by_market, deadline_hi):
    calls = []

    def at(mid, t, max_age=4 * DAY):
        calls.append(int(t))
        return 0.5

    cache = SimpleNamespace(series={m: (np.array(s, dtype=np.int64), None) for m, s in stamps_by_market.items()},
                            at=at)
    world = SimpleNamespace(
        markets={m: SimpleNamespace(id=m, series="E") for m in stamps_by_market}, cache=cache,
        task_bounds=lambda m, h, mg, mh: (int(stamps_by_market[m.id][0] + 14 * DAY), deadline_hi),
        task_open=lambda mid, t: True, cumulative_volume=lambda mid, t: 1e6)
    return world, calls


def test_e_eligibility_reads_no_price_after_the_as_of_window(monkeypatch):
    first, last = to_ts("2026-03-01"), to_ts("2026-03-20")
    days = [first - 30 * DAY + i * DAY for i in range(80)]  # prices well past last + 7 d
    world, calls = fake_world({"kalshi:A": days, "kalshi:B": days[:45]}, to_ts("2026-06-01"))
    monkeypatch.setattr(bt.bc, "FIRST", "2026-03-01")
    monkeypatch.setattr(bt.bc, "LAST", "2026-03-20")
    stages = bt.bc.eligible_pairs(world, ["kalshi:A", "kalshi:B"])
    assert calls and max(calls) <= last  # only as-of prices: the truth at t+7 is never read
    assert len(stages["truth"]["kalshi:A"]) == 20
    # B's prices stop at first + 14 d: no stamp within 2 days of t+7 for late as-ofs, so fewer truth days
    assert len(stages["truth"].get("kalshi:B", [])) < len(stages["volume"]["kalshi:B"])


def test_e_split_check_refuses_a_task_with_truth_or_outside_its_window():
    spec = bt.SPLITS["train"]
    ok = SimpleNamespace(task_id="x", as_of=to_ts("2026-08-24"), horizon_days=7.0, truth=None)
    bt.check_split_dates([ok], spec)
    for bad in (SimpleNamespace(task_id="x", as_of=to_ts("2026-08-25"), horizon_days=7.0, truth=None),
                SimpleNamespace(task_id="x", as_of=to_ts("2026-08-01"), horizon_days=7.0, truth=0.4),
                SimpleNamespace(task_id="x", as_of=to_ts("2025-06-30"), horizon_days=7.0, truth=None)):
        with pytest.raises(SystemExit):
            bt.check_split_dates([bad], spec)


# ------------------------------------------------------------------ (f) determinism and the split rule
def synthetic_pool():
    base = to_ts("2026-01-05")
    return {f"EV{e}": {f"kalshi:EV{e}-M{m}": [base + d * DAY for d in range(0, 40 + 3 * e, 1 + m)]
                       for m in range(1 + e % 3)} for e in range(12)}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def test_f_same_seed_same_hash_and_another_seed_differs(monkeypatch):
    pool = synthetic_pool()
    monkeypatch.setattr(bt.bc, "SEED", bt.SEED)
    a, b = digest(bt.draw_all(pool)), digest(bt.draw_all(pool))
    assert a == b and bt.SEED == 20261208
    drawn = bt.draw_all(pool)
    assert all(1 <= len(v) <= 4 for v in drawn.values())
    monkeypatch.setattr(bt.bc, "SEED", 20261205)
    assert digest(bt.draw_all(pool)) != a


def test_split_events_drops_events_with_train_tasks_from_tune():
    train, tune, both = bt.split_events({"A": 1, "B": 1}, {"B": 2, "C": 2})
    assert set(train) == {"A", "B"} and set(tune) == {"C"} and both == ["B"]


def test_unique_pairs_keep_the_earliest_as_of():
    t1 = SimpleNamespace(task_id="1", target_id="kalshi:T", as_of=20)
    t2 = SimpleNamespace(task_id="2", target_id="kalshi:T", as_of=10)
    ctx = {"1": {"candidates": [{"id": "kalshi:C"}, {"id": "kalshi:D"}]}, "2": {"candidates": [{"id": "kalshi:C"}]}}
    assert bt.unique_pairs([t1, t2], ctx) == {("kalshi:T", "kalshi:C"): 10, ("kalshi:T", "kalshi:D"): 20}


# ------------------------------------------------------------------ labeller copy (no model)
def pairs_for(n_targets=9):
    return [(f"kalshi:T{t}", f"kalshi:C{t}-{c}", 100 + t, c == 0) for t in range(n_targets) for c in range(1 + t % 4)]


def test_halves_are_disjoint_cover_everything_keep_targets_together_and_are_seeded():
    pairs = pairs_for()
    parts = rk.halves(pairs)
    assert sorted(parts[0] + parts[1]) == sorted(pairs)
    assert not {p[0] for p in parts[0]} & {p[0] for p in parts[1]}
    assert abs(len(parts[0]) - len(parts[1])) <= 4
    assert rk.halves(pairs) == parts


def test_join_halves_refuses_duplicates_and_gaps():
    pairs = pairs_for(3)
    rows = [{"target_id": t, "candidate_id": c, "label": "CLUE"} for t, c, _, _ in pairs]
    assert len(rk.join_halves(pairs, [rows[:2], rows[2:]])) == len(pairs)
    with pytest.raises(rk.eng.Stop):
        rk.join_halves(pairs, [rows, rows[:1]])
    with pytest.raises(rk.eng.Stop):
        rk.join_halves(pairs, [rows[1:]])


def test_labeller_uses_the_frozen_pr5_setup_and_its_own_paths():
    assert rk.pr5.VARIANT == "large-compact-73t-high" and rk.pr5.PER_CALL == 73 and rk.pr5.EFFORT == "high"
    assert rk.claude_cli.MODEL == "claude-haiku-5-5"
    assert rk.DONE.name == "ktrain_labels_done.json" and rk.PROGRESS.name == "ktrain_labels_progress.json"
    assert rk.LABELS == ROOT / "runs" / "kalshi_train" / "labels" / "labels_haiku.jsonl"
    names = {str(p) for k in range(rk.WORKERS) for p in rk.worker_paths(k).values()}
    assert len(names) == 6 * rk.WORKERS and not any("kalshi_confirm" in n for n in names)
    assert rk.split_of(to_ts("2026-08-24")) == "train" and rk.split_of(to_ts("2026-09-01")) == "tune"
