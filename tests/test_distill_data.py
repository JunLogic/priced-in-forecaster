"""Distillation dataset: loader guards, context caps, event folds, builder (synthetic tasks only)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from implied.distill import build, data as D
from implied.forecaster import exclusions

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("distill_build_script", ROOT / "scripts" / "distill" / "build_dataset.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

B = {"ladder": 0.25, "siblings": 0.25, "isolated": 0.16, "hidden-event": 0.25}


def made(**kw):
    tr, tu, truth = script.synthetic(**kw)
    rows = build.build_dataset(tr, tu, B, truth_fn=lambda rs: {t: truth[t] for t in rs})
    return tr, tu, truth, rows


def test_synthetic_build_passes_every_guard():
    _, _, _, rows = made()
    D.check_rows(rows)
    assert {r["split"] for r in rows} == {"train", "tune"}
    assert all(r["target_source"] == "realised_t7" and r["target_p"] is not None for r in rows if r["split"] == "train")
    assert all(r["target_source"] is None and r["target_p"] is None for r in rows if r["split"] == "tune")
    assert all("v12_p" in r for r in rows)  # as-of information only


def test_builder_is_deterministic(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert D.write_rows(made()[3], a) == D.write_rows(made()[3], b)
    assert a.read_bytes() == b.read_bytes()
    assert D.rows_sha256(made()[3]) == D.write_rows(made()[3], tmp_path / "c.jsonl")


def test_truth_reader_sees_train_rows_only_and_after_eligibility():
    tr, tu, truth = script.synthetic()
    seen = []

    def spy(rows):
        seen.extend(rows)
        return {t: truth[t] for t in rows}

    build.build_dataset(tr, tu, B, truth_fn=spy)
    assert set(seen) == set(tr) and not set(seen) & set(tu)
    # an ineligible task (as-of in December) is refused before the truth reader is ever called
    bad = dict(next(iter(tr.values())), as_of_date="2026-12-02", task_id="masked:synthetic:dec:2026-12-02:h7")
    seen.clear()
    with pytest.raises(D.RowError):
        build.build_dataset({**tr, bad["task_id"]: bad}, tu, B, truth_fn=spy)
    assert seen == []


def test_tune_row_with_realised_target_is_refused():
    rows = made()[3]
    tune = next(r for r in rows if r["split"] == "tune")
    tune.update(target_source="realised_t7", target_p=0.4)
    with pytest.raises(D.RowError, match="TUNE row carries a realised"):
        D.check_rows(rows)
    tune.update(target_source=None, target_p=0.4)  # a value with no source is no teacher forecast either
    with pytest.raises(D.RowError):
        D.check_rows(rows)


def test_tune_row_may_carry_a_teacher_forecast_but_train_may_not_lack_a_target():
    tr, tu, truth = script.synthetic()
    teacher = {t: 0.3 for t in tu}
    rows = build.build_dataset(tr, tu, B, truth_fn=lambda rs: {t: truth[t] for t in rs}, teacher=teacher,
                               teacher_name="haiku")
    assert {r["target_source"] for r in rows if r["split"] == "tune"} == {"teacher:haiku"}
    train = next(r for r in rows if r["split"] == "train")
    train.update(target_source=None, target_p=None)
    with pytest.raises(D.RowError, match="no target"):
        D.check_rows(rows)


def test_teacher_ablation_replaces_the_train_target():
    tr, tu, _ = script.synthetic()
    teacher = {t: 0.2 for t in tr}
    rows = build.build_dataset(tr, tu, B, teacher=teacher, teacher_name="m", primary="teacher")
    assert {r["target_source"] for r in rows if r["split"] == "train"} == {"teacher:m"}
    assert {r["target_p"] for r in rows if r["split"] == "train"} == {0.2}
    with pytest.raises(D.RowError, match="no teacher forecast"):
        build.build_dataset(tr, tu, B, teacher={}, teacher_name="m", primary="teacher") if False else \
            build.build_dataset(tr, tu, B, teacher={next(iter(tr)): 0.2}, teacher_name="m", primary="teacher")


def test_excluded_event_is_refused_and_outputs_pass_the_d54_guard():
    x = exclusions.load_exclusions()
    event = sorted(x.kalshi_events)[0]
    tr, tu, truth = script.synthetic()
    t = next(iter(tr))
    tr[t] = dict(tr[t], event=event)
    with pytest.raises(exclusions.ExcludedEventError):
        build.build_dataset(tr, tu, B, truth_fn=lambda rs: {k: truth[k] for k in rs})
    # a clean build's rows pass the guard that every trainer calls
    exclusions.check_rows([dict(r, event=r["event_id"]) for r in made()[3]], "test")
    # a market id of an excluded event hidden inside a prompt is caught too
    tr, tu, truth = script.synthetic()
    t = next(iter(tr))
    mid = sorted(x.market_ids)[0]
    tr[t] = dict(tr[t], question=f"see {mid} for details")
    with pytest.raises(exclusions.ExcludedEventError):
        build.build_dataset(tr, tu, B, truth_fn=lambda rs: {k: truth[k] for k in rs})


@pytest.mark.parametrize("split,as_of,ok", [
    ("train", "2025-07-01", True), ("train", "2025-06-30", False), ("train", "2026-08-24", True),
    ("train", "2026-08-25", False),  # truth would land on 1 September, in TUNE's gap
    ("tune", "2026-09-01", True), ("tune", "2026-11-23", True), ("tune", "2026-11-24", False),
    ("tune", "2026-12-01", False), ("train", "2026-12-05", False), ("train", "garbage", False), ("dev", "2026-10-10", False)])
def test_window_guard(split, as_of, ok):
    assert (D.split_window_ok(split, as_of) is None) is ok


def test_other_guards():
    rows = made()[3]
    for edit, match in [({"category": "Sports"}, "sports"), ({"b": 1.2}, "b "), ({"stratum": "x"}, "stratum"),
                        ({"target_p": 1.5}, "target_p")]:
        bad = [dict(r) for r in rows]
        bad[0].update(edit)
        with pytest.raises(D.RowError, match=match):
            D.check_rows(bad)
    with pytest.raises(D.RowError, match="duplicate"):
        D.check_rows(rows + [dict(rows[0])])
    train_event = next(r["event_id"] for r in rows if r["split"] == "train")
    bad = [dict(r) for r in rows]
    next(r for r in bad if r["split"] == "tune")["event_id"] = train_event
    with pytest.raises(D.RowError, match="both TRAIN and TUNE"):
        D.check_rows(bad)


def test_load_rows_refuses_a_bad_file(tmp_path):
    rows = made()[3]
    next(r for r in rows if r["split"] == "tune").update(target_source="realised_t7", target_p=0.5)
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(D.RowError):
        D.load_rows(path)
    with pytest.raises(D.RowError):
        D.write_rows(rows, tmp_path / "w.jsonl")


def test_context_caps_are_deterministic_and_keep_the_strongest():
    clues = [{"question": "q" * 500, "price": 0.5, "strength": (i % 7) / 10} for i in range(100)]
    row = {"clues": clues, "question": "t" * 900, "as_of_date": "2025-09-01"}
    c = D.cap_context(row)
    assert len(c["clues"]) == D.MAX_CLUES and c == D.cap_context(row)
    assert all(len(x["question"]) <= D.QUESTION_CHARS for x in c["clues"]) and len(c["question"]) <= D.TARGET_CHARS
    strengths = [x["strength"] for x in c["clues"]]
    assert strengths == sorted(strengths, reverse=True) and min(strengths) >= 0.3  # the weakest clues are the ones cut
    assert len(row["clues"]) == 100  # the input is not modified


def test_prompt_is_the_frozen_hp_message():
    from implied.confirm import frozen
    tr, _, _ = script.synthetic()
    row = next(iter(tr.values()))
    assert D.make_prompt(row, 0.25) == frozen.task_message("HP", D.cap_context(row), 0.25)
    assert D.SYSTEM == frozen.SYSTEM
    assert "0.25" in D.make_prompt(row, 0.25) and '"clues"' in D.make_prompt(row, 0.25)


def test_event_folds_keep_events_whole_and_are_seeded():
    rows = made(n_train=60)[3]
    train = [r for r in rows if r["split"] == "train"]
    f = D.event_folds(train, 3, seed=1)
    assert f == D.event_folds(train, 3, seed=1) and f != D.event_folds(train, 3, seed=2)
    assert set(f.values()) == {0, 1, 2}
    assert len({f[r["event_id"]] for r in train if r["event_id"] == train[0]["event_id"]}) == 1
    with pytest.raises(ValueError):
        D.event_folds(train, 1, 0)
