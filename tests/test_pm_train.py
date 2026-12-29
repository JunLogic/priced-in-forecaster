"""Prompt 28 (pm_train): Polymarket TRAIN tasks and clue-only contexts from labels_v1.

Synthetic tests of each step, then checks of the committed outputs (skipped if they are absent)."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "pm_train"))
sys.path.insert(0, str(ROOT / "scripts" / "kalshi_confirm" / "labels"))

import build_pm_train as pm  # noqa: E402
import merge_labels  # noqa: E402

from implied.data.kalshi_twins import DAY, Event  # noqa: E402
from implied.data.kalshi_world import SEAL_TS  # noqa: E402
from implied.data.models import to_ts  # noqa: E402
from implied.forecaster import TaskBuilder, World, exclusions  # noqa: E402
from implied.forecaster.exclusions import ExcludedEventError  # noqa: E402
from implied.forecaster.synthetic import make_event_universe  # noqa: E402
from implied.forecaster.tasks import ForecastTask  # noqa: E402

OUT = ROOT / "eval" / "pm_train"
T0 = to_ts("2026-03-01")


@pytest.fixture(scope="module")
def world():
    return World(make_event_universe(seed=3))


def task(tid, target, as_of, stratum="isolated", event="ev"):
    return ForecastTask(tid, target, as_of, 7.0, "masked", stratum, [], None, {"event": event, "category": "x"})


# ----------------------------------------------------------------- labels: labels_v1 only
def label_row(t, c, label, strength=None, as_of=0, **kw):
    return {"target_id": t, "candidate_id": c, "label": label, "strength": strength, "as_of": as_of,
            "model": "claude-haiku-5-5", "prompt_version": "labels-v1", **kw}


def write_labels(folder: Path, rows) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "labels_haiku.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_labels_read_only_from_labels_v1(tmp_path):
    good = tmp_path / "labels_v1"
    p = write_labels(good, [label_row("a", "b", "CLUE", 0.3), label_row("a", "c", "BOUND")])
    got = pm.read_haiku_labels(p, good, expected_rows=2)
    assert got[("a", "b")] == pm.Label("CLUE", 0.3, 0) and got[("a", "c")].kind == "BOUND"
    other = write_labels(tmp_path / "elsewhere", [label_row("a", "b", "CLUE", 0.3)])
    with pytest.raises(ValueError, match="labels must come from"):
        pm.read_haiku_labels(other, good, expected_rows=1)
    terra = good / "labels_terra.jsonl"
    terra.write_text(json.dumps(label_row("a", "b", "CLUE", 0.3)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="labels must come from"):
        pm.read_haiku_labels(terra, good, expected_rows=1)


def test_labels_refuse_bad_rows(tmp_path):
    d = tmp_path / "labels_v1"
    for rows, msg in [([label_row("a", "b", "CLUE", 0.3)] * 2, "twice"),
                      ([label_row("a", "b", "CLUE", 0.3, model="gpt-6.1-terra")], "Haiku"),
                      ([label_row("a", "b", "CLUE", 1.7)], "strength"),
                      ([label_row("a", "b", "INVALID")], "label")]:
        with pytest.raises(ValueError, match=msg):
            pm.read_haiku_labels(write_labels(d, rows), d, expected_rows=None)
    with pytest.raises(ValueError, match="expected 5"):
        pm.read_haiku_labels(write_labels(d, [label_row("a", "b", "UNRELATED")]), d, expected_rows=5)


def test_default_label_path_is_labels_v1():
    assert pm.LABELS_FILE.parent == pm.LABEL_DIR and pm.LABEL_DIR.parts[-2:] == ("eval", "labels_v1")
    assert pm.LABELS_FILE.name == "labels_haiku.jsonl"


# ----------------------------------------------------------------- merge (D-50/D-60) and the 25% drop
def ctx(cands, keys=()):
    return {"candidates": [{"id": c, "same_event": False} for c in cands],
            "removed_keys": [{"id": k, "label": "BOUND", "why": "ladder:x"} for k in keys]}


def test_merge_keys_clues_and_unlabelled():
    t1, t2 = task("t1", "T", 10 * DAY), task("t2", "T", 20 * DAY)
    contexts = {"t1": ctx(["a", "b", "c", "d", "e", "f", "g", "h"], keys=["k"]), "t2": ctx(["k", "a", "b", "z"])}
    L = pm.Label
    labels = {("T", "a"): L("CLUE", 0.4, 5 * DAY), ("T", "b"): L("UNRELATED", None, 5 * DAY),
              ("T", "c"): L("EQUIVALENT", None, 99 * DAY), ("T", "d"): L("CLUE", 0.2, 15 * DAY),
              ("T", "e"): L("CLUE", 0.1, 0), ("T", "f"): L("CLUE", 0.1, 0), ("T", "g"): L("CLUE", 0.1, 0),
              ("T", "h"): L("CLUE", 0.1, 0)}
    m = pm.merge([t1, t2], contexts, labels)
    c1 = m["contexts"]["t1"]
    assert [c["id"] for c in c1["candidates"]] == ["a", "b", "e", "f", "g", "h"]
    assert {r["id"]: r["by"] for r in c1["removed_keys"]} == {"c": ["haiku"], "k": ["rules"]}  # later key still removes
    assert c1["label_after_as_of"] == ["d"] and c1["no_label"] == []
    # t2: the rules key of t1 is removed here too (pair rule); "z" has no label: 1 of 4 = 25% is kept
    c2 = m["contexts"]["t2"]
    assert [r["id"] for r in c2["removed_keys"]] == ["k"] and c2["no_label"] == ["z"] and c2["lost_share"] == 0.25
    assert m["rows"]["candidates_dropped_no_label"] == 1 and m["rows"]["candidates_dropped_label_after_as_of"] == 1


def test_merge_drops_task_over_a_quarter_unlabelled():
    t = task("t", "T", 10 * DAY)
    labels = {("T", "a"): pm.Label("CLUE", 0.5, 0), ("T", "b"): pm.Label("CLUE", 0.5, 0)}
    m = pm.merge([t], {"t": ctx(["a", "b", "x", "y"], keys=[])}, labels)  # 2 of 4 lost: 50% > 25%
    assert m["contexts"] == {} and list(m["dropped_tasks"]) == ["t"]
    assert "candidates_dropped_no_label" not in m["rows"]  # counted with the dropped task, not twice


def test_merge_equals_the_d60_merge_when_everything_is_labelled():
    tasks = [task("t1", "T", 10 * DAY), task("t2", "U", 10 * DAY)]
    contexts = {"t1": ctx(["a", "b", "c"], keys=["k"]), "t2": ctx(["a", "k"])}
    rows = [label_row("T", "a", "CLUE", 0.3), label_row("T", "b", "UNRELATED"), label_row("T", "c", "BOUND"),
            label_row("U", "a", "CLUE", 0.6), label_row("U", "k", "UNRELATED")]
    labels = {(r["target_id"], r["candidate_id"]): pm.Label(r["label"], r["strength"], 0) for r in rows}
    mine = pm.merge(tasks, contexts, labels)["contexts"]
    body = {"tasks": [json.loads(t.to_json()) for t in tasks], "contexts": contexts}
    pairs = [[r["target_id"], r["candidate_id"], "2026-01-01"] for r in rows]
    ref = merge_labels.merge(body, pairs, rows)["contexts"]
    for tid in ref:
        assert mine[tid]["candidates"] == ref[tid]["candidates"]
        assert mine[tid]["removed_keys"] == ref[tid]["removed_keys"]


# ----------------------------------------------------------------- eligibility, window, no truth read
def test_eligible_days_inside_window_and_whole_days(world):
    first, last = to_ts("2026-03-10"), to_ts("2026-05-20")
    mid = sorted(world.markets)[0]
    e = pm.eligible_days(world, mid, first, last)
    assert e["asof"] and set(e["truth"]) <= set(e["asof"])
    assert all(first <= t <= last and t % DAY == 0 for t in e["asof"])
    lo, hi = world.task_bounds(world.markets[mid], 7, 3.0, 0)
    assert all(lo <= t <= hi for t in e["asof"])


def test_no_price_after_the_as_of_is_read_for_eligibility(world, monkeypatch):
    """The truth test looks at timestamps only: every price read is at the candidate as-of day itself."""
    calls = []
    real = world.cache.at

    def spy(mid, t, max_age=4 * DAY):
        calls.append(t)
        return real(mid, t, max_age)

    monkeypatch.setattr(world.cache, "at", spy)
    first, last = to_ts("2026-03-10"), to_ts("2026-06-10")
    for mid in sorted(world.markets)[:10]:
        before = len(calls)
        e = pm.eligible_days(world, mid, first, last)
        assert calls[before:] == [t for t in calls[before:] if first <= t <= last]
        assert set(e["truth"]) <= set(calls[before:])


def test_make_task_carries_no_truth_and_structural_split(world):
    pm.bc.SEED = pm.SEED
    b = TaskBuilder(world, seed=pm.SEED)
    mid = next(m for m in sorted(world.markets) if world.markets[m].series)
    e = pm.eligible_days(world, mid, to_ts("2026-03-10"), to_ts("2026-06-10"))
    t, c = pm.make_task(world, b, mid, e["truth"][0])
    assert t.truth is None and t.meta["venue"] == "polymarket" and t.task_id.endswith(":h7")
    assert t.meta["event"] == world.markets[mid].series
    assert {k["label"] for k in c["removed_keys"]} <= {"EQUIVALENT", "BOUND"}
    again = pm.make_task(world, TaskBuilder(world, seed=pm.SEED), mid, e["truth"][0])
    assert again[0] == t and again[1] == c  # deterministic


def test_split_window_and_seal():
    ok = task("ok", "m", to_ts("2026-08-24"))
    pm.check_split_dates([ok])
    for bad in (task("early", "m", to_ts("2025-06-30")), task("late", "m", to_ts("2026-08-25")),
                task("seal", "m", to_ts("2026-12-01"))):
        with pytest.raises(ValueError, match="outside the train window"):
            pm.check_split_dates([bad])
    with_truth = task("x", "m", to_ts("2026-01-01"))
    with_truth.truth = 0.4
    with pytest.raises(ValueError, match="truth"):
        pm.check_split_dates([with_truth])


def test_draw_is_seeded_and_spaced():
    pm.bc.SEED = pm.SEED
    days = {"m1": [T0 + i * DAY for i in range(60)], "m2": [T0 + i * DAY for i in range(0, 60, 2)]}
    a, b = pm.bc.draw_tasks("ev", days), pm.bc.draw_tasks("ev", dict(reversed(days.items())))
    assert a == b and len(a) == 4
    ts = sorted(t for _, t in a)
    assert all(y - x >= 7 * DAY for x, y in zip(ts, ts[1:]))


# ----------------------------------------------------------------- D-54 guard, both venues
def plant(monkeypatch, tmp_path, polymarket=(), kalshi=(), ids=()):
    path = tmp_path / "excluded.json"
    path.write_text(json.dumps({"kalshi_events": {e: {"reasons": ["cohort"], "market_ids": []} for e in kalshi},
                                "polymarket_events": {e: {"reasons": ["cohort"], "market_ids": list(ids)}
                                                      for e in polymarket}}), encoding="utf-8")
    monkeypatch.setattr(exclusions, "EXCLUSION_FILE", path)


def test_guard_refuses_listed_events_on_both_venues(world, monkeypatch, tmp_path):
    mid = next(m for m in sorted(world.markets) if world.markets[m].series)
    ev = world.markets[mid].series
    other = next(m for m in sorted(world.markets) if world.markets[m].series not in (None, ev))
    t = task(f"masked:{mid}:2026-04-01:h7", mid, to_ts("2026-04-01"), event=ev)
    contexts = {t.task_id: ctx([other])}
    plant(monkeypatch, tmp_path)
    pm.guard([t], contexts, world, "w")
    plant(monkeypatch, tmp_path, polymarket=[ev])
    with pytest.raises(ExcludedEventError):
        pm.guard([t], contexts, world, "w")
    plant(monkeypatch, tmp_path, polymarket=[world.markets[other].series])
    with pytest.raises(ExcludedEventError, match="candidate"):
        pm.guard([t], contexts, world, "w")
    plant(monkeypatch, tmp_path, kalshi=["KXFOO-26"])
    with pytest.raises(ExcludedEventError):
        exclusions.check_rows([{"task_id": t.task_id, "clues": [{"id": "kalshi:KXFOO-26-B1"}]}], "rows")


# ----------------------------------------------------------------- cross-venue K3 twins
def test_k3_twins_with_tune_events():
    d = to_ts("2026-10-31")
    k = [Event("KXA-26", "Will Alice win the Freedonia presidential election", to_ts("2026-06-01"), d + DAY, (d,)),
         Event("KXB-26", "Bitcoin above 150k on Friday", to_ts("2026-06-01"), d, (d,))]
    p = [Event("freedonia-presidential-election", "Will Alice win the Freedonia presidential election?",
               to_ts("2026-05-01"), to_ts("2026-08-31"), (to_ts("2026-11-01"),)),
         Event("far-away", "Will Alice win the Freedonia presidential election?", to_ts("2025-01-01"),
               to_ts("2025-03-01"), (to_ts("2025-03-01"),)),
         Event("other", "Will the Fed cut rates in March", to_ts("2026-01-01"), to_ts("2026-03-01"),
               (to_ts("2026-03-18"),))]
    hits = pm.k3_twins(k, p, p, [0], [0, 1, 2])
    assert set(hits) == {0} and hits[0][0] == "KXA-26"  # no activity overlap for "far-away"; "other" differs
    assert pm.k3_twins(k, p, p, [1], [0, 1, 2]) == {}


def test_tune_event_list_comes_from_kalshi_train():
    try:
        events, meta = pm.tune_events_from_git()
    except Exception as e:  # no git objects of origin/kalshi-train in this checkout
        pytest.skip(f"origin/kalshi-train not available: {e}")
    assert meta["events"] == len(events) > 0 and all(not e.startswith("kalshi:") for e in events)


def test_b_is_the_v12_train_fit():
    assert pm.stratum_b() == {"ladder": 0.254768, "siblings": 0.249139, "isolated": 0.163064,
                              "hidden-event": 0.254601}


# ----------------------------------------------------------------- the committed outputs
def load_out(name):
    p = OUT / name
    if not p.exists():
        pytest.skip(f"{p} not built")
    return json.loads(p.read_text(encoding="utf-8"))


def test_outputs_window_seal_truth_and_venue():
    body = load_out("tasks_train.json")
    assert body["venue"] == "polymarket" and body["split"] == "train" and body["seed"] == pm.SEED
    lo, hi, by = to_ts("2025-07-01"), to_ts("2026-08-24"), to_ts("2026-08-31")
    per_event = {}
    for t in body["tasks"]:
        assert lo <= t["as_of"] <= hi and t["as_of"] + 7 * DAY <= by < SEAL_TS
        assert t["truth"] is None and t["mode"] == "masked" and t["horizon_days"] == 7.0
        assert t["meta"]["venue"] == "polymarket" and t["target_id"].startswith("polymarket:")
        per_event[t["meta"]["event"]] = per_event.get(t["meta"]["event"], 0) + 1
        assert re.fullmatch(r"masked:polymarket:\d+:(\d{4}-\d{2}-\d{2}):h7", t["task_id"]).group(1) < "2026-12-01"
    assert max(per_event.values()) <= 4
    assert set(body["contexts"]) == {t["task_id"] for t in body["tasks"]}


def test_outputs_pass_the_d54_guard_on_both_venues():
    body = load_out("tasks_train.json")
    ctxs = load_out("contexts_train.json")
    tasks = [ForecastTask(**t) for t in body["tasks"]]
    exclusions.check_tasks(tasks, "pm_train output")
    exclusions.check_ids([c["id"] for x in body["contexts"].values() for c in x["candidates"] + x["removed_keys"]],
                         "pm_train output candidates")
    exclusions.check_rows(list(ctxs["rows"].values()), "pm_train output rows")
    exclusions.check_rows(body["tasks"], "pm_train output tasks")
    x = exclusions.load_exclusions()
    assert not any(x.has_event(t.meta["event"]) for t in tasks)


def test_outputs_contexts_clue_only_from_labels_v1():
    body, ctxs = load_out("tasks_train.json"), load_out("contexts_train.json")
    summary = load_out("build_summary.json")
    assert ctxs["labels_v1_haiku_sha256"] == summary["inputs_sha256"]["labels_v1/labels_haiku.jsonl"]
    assert set(ctxs["rows"]) == {t["task_id"] for t in body["tasks"]}
    assert ctxs["b"] == pm.stratum_b()
    for tid, r in ctxs["rows"].items():
        merged = ctxs["merge"][tid]
        assert r["venue"] == "polymarket" and r["split"] == "train" and r["b"] == ctxs["b"][r["stratum"]]
        keys = {k["id"] for k in merged["removed_keys"]}
        hidden = set(merged["no_label"]) | set(merged["label_after_as_of"]) | keys
        assert not hidden & {c["id"] for c in r["clues"]}
        assert merged["lost_share"] <= pm.MAX_UNLABELLED_SHARE
        assert all(0 <= c["strength"] <= 1 for c in r["clues"])


def test_outputs_no_twin_of_a_kalshi_tune_event_and_no_sports():
    summary = load_out("build_summary.json")
    body = load_out("tasks_train.json")
    events = {t["meta"]["event"] for t in body["tasks"]}
    assert not events & set(summary["twins"]["dropped"])
    assert summary["summary"]["sports_tasks"] == 0
    from implied.forecaster.splits import SPORTS

    assert not any((t["meta"]["category"] or "").lower() in SPORTS for t in body["tasks"])


def test_outputs_hashes_match_the_summary():
    summary = load_out("build_summary.json")
    for name in ("tasks_train.json", "contexts_train.json", "build_report.md"):
        assert pm.bc.sha256(OUT / name) == summary["files"][name]["sha256"]
