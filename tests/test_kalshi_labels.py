"""Kalshi PR 5: the D-59 cohort drop, the copied labels-v1 setup, the Haiku runner (no model) and the D-60 merge."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LABELS_DIR = ROOT / "scripts" / "kalshi_confirm" / "labels"
sys.path.insert(0, str(LABELS_DIR))

import claude_cli  # noqa: E402
import label_engine as eng  # noqa: E402
import merge_labels  # noqa: E402
import run_haiku_kalshi as run  # noqa: E402

from implied.forecaster import World, exclusions  # noqa: E402
from implied.forecaster.synthetic import make_event_universe  # noqa: E402

CONFIRM = ROOT / "eval" / "signal_confirm"


def read(name):
    return json.loads((CONFIRM / name).read_text(encoding="utf-8"))


# ----------------------------------------------------------------- D-59: the reduced cohort
def test_dropped_events_leave_the_cohort_but_stay_excluded():
    cohort, body = read("cohort.json"), read("tasks.json")
    dropped = cohort["parameters"]["dropped_after_selection_d59"]
    assert len(dropped) == 12 and "KXBRPRESADVANCE-26OCT04" in dropped
    assert not set(dropped) & {e["event"] for e in cohort["events"]}
    assert not set(dropped) & {t["meta"]["event"] for t in body["tasks"]}
    listed = exclusions.load_exclusions(CONFIRM / "excluded_from_training.json")
    assert set(dropped) <= listed.kalshi_events
    # D-64a then dropped one task from each of three clusters above 2%: 288 -> 287 events, 872 -> 869 tasks
    assert cohort["summary"]["events"] == len(cohort["events"]) == 287
    assert cohort["summary"]["tasks"] == len(body["tasks"]) == 869


def test_pairs_to_label_are_exactly_the_candidates_of_the_reduced_cohort():
    body = read("tasks.json")
    wanted = {(t["target_id"], c["id"]) for t in body["tasks"] for c in body["contexts"][t["task_id"]]["candidates"]}
    pairs, _ = run.cohort_pairs()
    assert {(t, c) for t, c, _, _ in pairs} == wanted and len(pairs) == len(wanted)
    assert len(pairs) == read("cohort.json")["labelling"]["unique_target_candidate_pairs"]


# ----------------------------------------------------------------- the frozen labels-v1 setup
def test_rubric_and_prompt_builder_are_the_frozen_ones():
    old = ROOT / "scripts" / "label_bakeoff"
    assert (LABELS_DIR / "rubric.txt").read_bytes() == (old / "rubric.txt").read_bytes()
    source = (old / "prompts.py").read_text(encoding="utf-8").splitlines()
    copy = (LABELS_DIR / "frozen_prompts.py").read_text(encoding="utf-8").splitlines()
    assert [x for x in source if x not in copy] == ["from bake_common import LABELS, RUBRIC"]
    assert len(copy) == len(source) + 3
    assert (run.PER_CALL, run.EFFORT, claude_cli.MODEL) == (73, "high", "claude-haiku-5-5")


def test_cli_command_has_tools_off_and_no_api_keys(monkeypatch):
    cmd = claude_cli.claude_command(claude_cli.MODEL, "high")
    assert cmd[cmd.index("--tools") + 1] == "" and "--safe-mode" in cmd and "--no-session-persistence" in cmd
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("CLAUDECODE", "1")
    assert not any(k.upper().startswith(("ANTHROPIC", "CLAUDE")) for k in claude_cli.child_env())
    assert not (LABELS_DIR / "run_codex.py").exists()


def synthetic_groups(n=3):
    world = World(make_event_universe(seed=1))
    ids = sorted(world.markets)
    t = max(world.cache.first_ts(m) for m in ids[:20])
    pairs = [(ids[i], c, t, False) for i in range(n) for c in ids[10:16]]
    return world, eng.ordered_groups(pairs, lambda m, a: eng.market_text(world, m, a)), pairs


def test_market_text_and_prompt_hold_wording_only():
    world, groups, pairs = synthetic_groups()
    assert set(groups[0]["text"]) == {"title", "rules", "rules_truncated", "event_title", "event_others", "open_date"}
    assert max(len(g["pairs"]) for g in groups) == 4
    assert sum(len(g["pairs"]) for g in groups) == len(pairs)
    assert [g["target_id"] for g in groups[:3]] == [g["target_id"] for g in groups[3:6]]  # targets take turns
    prompt = eng.prompt_of(groups)
    assert prompt.count("========== GROUP") == len(groups)
    assert not any(word in prompt.lower() for word in ("price:", "volume", "close date", "outcome:"))
    assert groups == synthetic_groups()[1]  # deterministic


def reply_for(prompt, label="CLUE", skip=()):
    ids = [x.split()[2] for x in prompt.splitlines() if x.startswith("CANDIDATE pair_id ")]
    entries = [{"pair_id": i, "label": label, **({"strength": 0.5} if label == "CLUE" else {})}
               for i in ids if i not in skip]
    return {"status": "reply", "reply": json.dumps({"labels": entries}), "wall_s": 1.0}


def job(tmp_path, groups, per_call=4):
    return eng.Job(tag="t", variant="v", groups=groups, labels=str(tmp_path / "l.jsonl"),
                   attempts=str(tmp_path / "a.jsonl"), progress=str(tmp_path / "p.json"), per_call=per_call,
                   effort="high", ratio=run.RATIO)


def test_engine_sleeps_on_a_limit_retries_marks_invalid_and_resumes(tmp_path):
    _, groups, pairs = synthetic_groups()
    never = groups[0]["pairs"][0]["pair_id"]
    slept, calls = [], []

    def call(prompt, cwd):
        calls.append(prompt)
        if len(calls) == 1:
            return {"status": "limit", "message": "usage limit reached"}
        return reply_for(prompt, skip={never})

    e = eng.Engine(job(tmp_path, groups), call_fn=call, sleep=slept.append, say=lambda s: None)
    assert e.run(max_calls=1) == len(pairs) - sum(len(g["pairs"]) for g in groups[:4])
    assert slept == [eng.LIMIT_SLEEP]
    rows = eng.read_rows(e.job.labels)
    assert [r["label"] for r in rows if r["pair_id"] == never] == ["INVALID"]
    first = len(rows)
    again = eng.Engine(job(tmp_path, groups), call_fn=lambda p, c: reply_for(p), say=lambda s: None)
    assert again.run() == 0
    rows = eng.read_rows(again.job.labels)
    assert len(rows) == len(pairs) > first and len({(r["target_id"], r["candidate_id"]) for r in rows}) == len(rows)
    assert json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))["pairs_done"] == len(pairs)


def test_wrong_model_stops(tmp_path):
    _, groups, _ = synthetic_groups()
    e = eng.Engine(job(tmp_path, groups), call_fn=lambda p, c: {"status": "wrong-model", "message": "other"},
                   say=lambda s: None)
    with pytest.raises(eng.Stop):
        e.run()


def test_check_set_and_its_score():
    rows = run.check_rows()
    assert len(rows) == 280
    keys = {s: sum(r["key"] for r in rows if r["set"] == s) for s in ("pr3-80", "pr3b-200")}
    assert keys == {"pr3-80": 9, "pr3b-200": 14}
    said = {(r["target"], r["clue"]): ("BOUND" if r["key"] else "CLUE") for r in rows}
    first = next(r for r in rows if r["key"])
    said[(first["target"], first["clue"])] = "UNRELATED"
    got = run.score_check(rows, said, {(first["set"], first["n"])})
    assert (got["all_rows"]["keys"], got["all_rows"]["caught"], got["all_rows"]["leaked"]) == (23, 22, 1)
    assert got["rows_the_structure_rules_leave_to_haiku"]["leaked"] == 0
    assert got["note"] == "checked against Claude hand judgements, not human"
    lo, hi = got["all_rows"]["leak_rate_wilson95"]
    assert lo < 1 / 23 < hi


# ----------------------------------------------------------------- the D-60 merge
def synthetic_merge():
    def task(i, target):
        return {"task_id": f"masked:{target}:{i}", "target_id": target}

    def cand(i):
        return {"id": i, "same_event": False}

    body = {"tasks": [task(1, "A"), task(2, "A"), task(1, "B")], "contexts": {
        "masked:A:1": {"candidates": [cand("eq"), cand("bound"), cand("clue"), cand("none"), cand("bad")],
                       "removed_keys": [{"id": "ladder", "label": "BOUND", "why": "threshold-ladder"}]},
        "masked:A:2": {"candidates": [cand("clue"), cand("ladder"), cand("later")],
                       "removed_keys": [{"id": "later2", "label": "EQUIVALENT", "why": "complement"}]},
        "masked:B:1": {"candidates": [cand("clue"), cand("none")], "removed_keys": []}}}
    labels = {("A", "eq"): "EQUIVALENT", ("A", "bound"): "BOUND", ("A", "clue"): "CLUE", ("A", "none"): "UNRELATED",
              ("A", "bad"): "INVALID", ("A", "ladder"): "CLUE", ("A", "later"): "BOUND", ("B", "clue"): "BOUND",
              ("B", "none"): "UNRELATED"}
    pairs = [[t, c, "2026-09-01"] for t, c in labels]
    rows = [{"target_id": t, "candidate_id": c, "label": x, "strength": 0.7 if x == "CLUE" else None}
            for (t, c), x in labels.items()]
    return body, pairs, rows


def test_merge_applies_d60():
    body, pairs, rows = synthetic_merge()
    got = merge_labels.merge(body, pairs, rows)
    first = got["contexts"]["masked:A:1"]
    assert [(c["id"], c["label"], c["strength"]) for c in first["candidates"]] == [
        ("clue", "CLUE", 0.7), ("none", "UNRELATED", None)]
    by = {k["id"]: k["by"] for k in first["removed_keys"]}
    assert by == {"eq": ["haiku"], "bound": ["haiku"], "ladder": ["rules"]}  # rules win over Haiku's CLUE
    assert first["unlabelled"] == ["bad"]
    # a pair the rules removed in one task is removed in the target's other tasks too
    second = got["contexts"]["masked:A:2"]
    assert [c["id"] for c in second["candidates"]] == ["clue"]
    assert {k["id"] for k in second["removed_keys"]} == {"ladder", "later", "later2"}
    other = got["contexts"]["masked:B:1"]  # labels are per target: A's clue is B's key
    assert [c["id"] for c in other["candidates"]] == ["none"]
    s = got["summary"]
    assert s["haiku_class_counts_pairs"] == {"BOUND": 3, "CLUE": 2, "EQUIVALENT": 1, "INVALID": 1, "UNRELATED": 2}
    assert got["pairs_removed_per_target"]["A"] == {"removed": 5, "by_haiku_alone": 3, "clues": 1}
    assert got["pairs_removed_per_target"]["B"] == {"removed": 1, "by_haiku_alone": 1, "clues": 0}
    assert s["targets_left_clue_free"] == 1 and s["targets_left_clue_free_list"] == ["B"]
    assert s["tasks_left_clue_free"] == 1
    assert s["task_candidate_rows"]["removed_by_rules_only_through_another_task"] == 1


def test_merge_refuses_missing_and_double_labels():
    body, pairs, rows = synthetic_merge()
    with pytest.raises(ValueError, match="no label"):
        merge_labels.merge(body, pairs, rows[1:])
    with pytest.raises(ValueError, match="twice"):
        merge_labels.merge(body, pairs, rows + rows[:1])


def test_merge_runs_only_after_the_done_marker(tmp_path):
    body, pairs, rows = synthetic_merge()
    (tmp_path / "tasks.json").write_text(json.dumps(body), encoding="utf-8")
    (tmp_path / "pairs_to_label.json").write_text(json.dumps({"pairs": pairs}), encoding="utf-8")
    labels, done = tmp_path / "labels.jsonl", tmp_path / "done.json"
    labels.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    argv = ["--confirm", str(tmp_path), "--labels", str(labels), "--done", str(done)]
    with pytest.raises(SystemExit, match="no done marker"):
        merge_labels.main(argv)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest().upper()
    marker = {"model": "claude-haiku-5-5", "variant": "v", "tasks_sha256": sha(tmp_path / "tasks.json"),
              "pairs_to_label_sha256": sha(tmp_path / "pairs_to_label.json"), "labels_sha256": "0"}
    done.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(SystemExit, match="labels_sha256"):
        merge_labels.main(argv)
    done.write_text(json.dumps({**marker, "labels_sha256": sha(labels)}), encoding="utf-8")
    assert merge_labels.main(argv) == 0
    out = json.loads((tmp_path / "labels_merged.json").read_text(encoding="utf-8"))
    assert out["summary"]["tasks"] == 3 and "D-60" in out["decisions"]
    assert "Targets left clue-free: 1" in (tmp_path / "labels_merged_summary.md").read_text(encoding="utf-8")
