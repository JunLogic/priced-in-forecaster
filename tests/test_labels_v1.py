"""Production labelling runners (labels v1): compact format, grouping, the resumable engine, the pick rule and the
locks. No model and no database is touched."""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts", "labels_v1"))
sys.path.insert(0, os.path.join(HERE, "scripts", "label_bakeoff"))

import labels_common as lc  # noqa: E402
import prompts  # noqa: E402
import run_haiku  # noqa: E402
import run_terra  # noqa: E402


def _text(name, rules="r" * 150 + "TAIL"):
    return {"title": name, "rules": rules, "rules_truncated": False, "event_title": "", "event_others": [],
            "open_date": "2026-01-01"}


def _pairs(targets=12, per=9):
    return [(f"t{t:02d}", f"t{t:02d}c{c}", 100 + c // 5, c == 0) for t in range(targets) for c in range(per)]


def _groups(tmp_path, **kw):
    pairs = _pairs(**kw)
    paths = lc.Paths(str(tmp_path / "v1"), str(tmp_path))
    signal = lc.signal_targets(pairs, paths, n=4)
    return paths, pairs, signal, lc.ordered_groups(pairs, signal, lambda m, a: _text(f"{m}@{a}"))


def _reply(job, prompt, label="CLUE", drop=()):
    ids = [line.split("pair_id ")[1] for line in prompt.splitlines() if line.startswith("CANDIDATE pair_id ")]
    entries = [{"pair_id": i, "label": label, "strength": 0.5, "confidence": 1} for i in ids if i not in drop]
    return {"status": "reply", "reply": json.dumps({"labels": entries}), "wall_s": 2.0, "stop_reason": "end_turn",
            "tokens": {"input": 1, "cache_write": 999, "cache_read": 0, "output": 30 * len(ids), "reasoning": len(ids)}}


def _job(paths, groups, **kw):
    spec = {"tag": "x", "variant": "v", "model": "m", "per_call": 3, "compact": True, "groups": groups,
            "labels": paths.labels("haiku")}
    return lc.Job(**{**spec, **kw})


def test_compact_prompt_and_parser():
    pairs = {"a": [{"pair_id": f"a-C{j}", "pos": j, "same_event": False, "text": _text(f"c{j}")} for j in (1, 2)]}
    p = prompts.build_compact_prompt([{"key": "a", "text": _text("tgt")}], pairs)
    assert prompts.rubric() in p and 'Give "strength" only when the label is CLUE' in p and "CANDIDATE pair_id a-C2" in p
    ids = ["1", "2", "3", "4", "5"]
    out, counts = prompts.parse_compact(json.dumps({"labels": [
        {"pair_id": "1", "label": "clue", "strength": 0.2}, {"pair_id": "2", "label": "BOUND", "strength": 0.9},
        {"pair_id": "3", "label": "CLUE"}, {"pair_id": "4", "label": "CLUE", "strength": 1},
        {"pair_id": "4", "label": "BOUND"}, {"pair_id": "9", "label": "BOUND"}]}), ids)
    assert out == {"1": {"label": "CLUE", "strength": 0.2}, "2": {"label": "BOUND", "strength": None}}
    assert counts == {"missing": 1, "duplicated": 1, "invalid": 1, "unknown": 1, "unparsable": False}
    assert prompts.parse_compact("no", ids)[1]["missing"] == 5


def test_signal_targets_are_shared_and_groups_hold_one_target_and_date(tmp_path):
    paths, pairs, signal, (first, rest) = _groups(tmp_path)
    assert len(signal) == 4 and lc.signal_targets(pairs, paths, n=4) == signal
    assert {g["target_id"] for g in first} == set(signal)
    assert sum(len(g["pairs"]) for g in first + rest) == len(pairs) and all(len(g["pairs"]) <= 4 for g in first + rest)
    assert len({g["key"] for g in first + rest}) == len(first + rest)
    assert len({g["target_id"] for g in first[:4]}) == 4  # targets take turns
    for g in first + rest:
        assert g["text"]["title"] == f"{g['target_id']}@{g['as_of']}"
        assert all(p["text"]["title"] == f"{p['candidate_id']}@{g['as_of']}" for p in g["pairs"])
    prompt = lc.prompt_of(first[:2], True)
    assert "TAIL" not in prompt and "TAIL" in lc.prompt_of(first[:2], False)
    with open(paths.signal, "w", encoding="utf-8") as f:
        json.dump({"target_ids": ["other"]}, f)
    with pytest.raises(lc.Stop):
        lc.signal_targets(pairs, paths, n=4)


def test_engine_retries_only_incomplete_groups_logs_invalid_and_resumes(tmp_path):
    paths, _, _, (first, rest) = _groups(tmp_path)
    groups = first + rest
    bad = groups[1]["pairs"][0]["pair_id"]
    asked, slept = [], []
    script = ["limit", "error"]

    def call(job, prompt, cwd):
        if script:
            return {"status": script.pop(0), "message": "usage limit reached"}
        rec = _reply(job, prompt, drop=(bad,))
        asked.append(rec["tokens"]["output"] // 30)
        return rec

    engine = lc.Engine("haiku", paths, call, sleep=slept.append, say=lambda s: None)
    engine.run(_job(paths, groups), max_calls=2)
    assert slept == [1800, 60] and asked[1] == len(groups[1]["pairs"])  # the retry holds that group only
    rows = lc.read_rows(paths.labels("haiku"))
    assert [r["label"] for r in rows if r["pair_id"] == bad] == ["INVALID"]
    assert {"target_id", "candidate_id", "label", "strength", "variant", "model", "timestamp"} <= set(rows[0])
    with open(paths.labels("haiku"), "a", encoding="utf-8") as f:
        f.write('{"torn')  # a crash in the middle of a line
    before = len(asked)
    engine.run(_job(paths, groups))
    rows = lc.read_rows(paths.labels("haiku"))
    keys = [(r["target_id"], r["candidate_id"]) for r in rows]
    assert len(keys) == len(set(keys)) == sum(len(g["pairs"]) for g in groups)
    assert sum(asked[before:]) == len(keys) - asked[0] - asked[2]  # nothing labelled is asked again
    state = json.load(open(paths.progress("haiku"), encoding="utf-8"))
    assert state["pairs_done"] == state["pairs_total"] == len(keys) and state["invalid"] == 1


def test_engine_stops_after_the_limit_budget_splits_cut_off_calls_and_gates(tmp_path):
    paths, _, _, (first, _) = _groups(tmp_path)
    engine = lc.Engine("haiku", paths, lambda *a: {"status": "limit", "message": "usage limit"}, sleep=lambda s: None,
                       say=lambda s: None)
    with pytest.raises(lc.Stop) as e:
        engine.run(_job(paths, first))
    assert e.value.code == 10 and engine.waited == 72 * 3600
    sizes = []

    def cut(job, prompt, cwd):
        rec = _reply(job, prompt)
        sizes.append(rec["tokens"]["output"] // 30)
        return rec if len(sizes) > 1 else {**rec, "reply": "", "stop_reason": "max_tokens"}

    engine = lc.Engine("haiku", paths, cut, say=lambda s: None)
    engine.run(_job(paths, first, per_call=4), max_calls=1)
    assert len(sizes) == 3 and sizes[1] + sizes[2] == sizes[0]
    big = lambda job, prompt, cwd: {**_reply(job, prompt), "tokens": {"input": 1, "cache_write": 0, "cache_read": 0,
                                                                     "output": 100_001, "reasoning": 100_000}}
    with pytest.raises(lc.Gated):
        lc.Engine("haiku", paths, big, say=lambda s: None).run(_job(paths, first, labels=str(tmp_path / "g"), gate=True))


def test_pick_rule_and_large_batch(tmp_path):
    ok = {"complete": True, "invalid_rate": 0.02, "leaked": 2, "tokens_per_pair": 900.0}
    results = {"anchor": {**ok, "tokens_per_pair": 1500.0}, "h25-compact": ok,
               "large-compact": {**ok, "tokens_per_pair": 100.0, "leaked": 3}}
    assert run_haiku.pick(results)[0] == "h25-compact"
    results["h25-compact"] = {**ok, "invalid_rate": 0.021}
    assert run_haiku.pick(results)[0] == "anchor"
    results["anchor"]["leaked"] = 9
    assert run_haiku.pick(results) == ("anchor", "no variant met both limits, so the anchor is used")
    paths = lc.Paths(str(tmp_path / "v1"), str(tmp_path))
    groups = [{"key": f"g{i}", "target_id": f"t{i}", "as_of": 1, "text": _text("t"), "pairs": [
        {"pair_id": f"g{i}-C{j}", "candidate_id": f"c{i}-{j}", "same_event": False, "pos": j, "text": _text("c")}
        for j in range(1, 5)]} for i in range(60)]
    assert lc.largest_call(groups, 0.357) == 60 and 25 < lc.largest_call(groups, 1.5) < 60
    record = {"status": "reply", "prompt_chars": 40_000, "pairs": 100, "attempt": 1,
              "tokens": {"input": 681 + 14_000, "cache_write": 0, "cache_read": 0, "output": 30_000, "reasoning": 27_000}}
    lc.append_rows(paths.calls("haiku-grid-h25-compact"), [record])
    spec, why, ratio = run_haiku.large_spec(paths, groups)
    assert spec == {"per_call": 60, "effort": "high", "compact": True} and ratio == pytest.approx(0.35)
    lc.append_rows(paths.calls("haiku-grid-h25-compact"), [{**record, "tokens": {**record["tokens"], "output": 90_000}}] * 3)
    assert "over 100,000" in run_haiku.large_spec(paths, groups)[1]


def test_scoring_fills_in_calls_without_tokens():
    sample = {"pairs": [{"pair_id": str(i)} for i in range(4)]}
    rows = [{"pair_id": str(i), "target": str(i), "w_slot": 1.0, "w_task": 1.0, "truth": "BOUND" if i < 2 else "CLUE"} for i in range(4)]
    labels = [{"pair_id": str(i), "label": x} for i, x in enumerate(["CLUE", "BOUND", "CLUE", "INVALID"])]
    zero = {"missing": 0, "duplicated": 0, "invalid": 0}
    calls = [{"status": "reply", "attempt": 1, "pairs": 2, "wall_s": 4, "counts": zero, "tokens": {"total": 5}},
             {"status": "reply", "attempt": 1, "pairs": 2, "wall_s": 4, "counts": zero,
              "usage": {"input_tokens": 100, "output_tokens": 20, "reasoning_output_tokens": 6}}]
    r = lc.score(sample, rows, labels, calls)
    assert (r["caught"], r["leaked"], r["keys"], r["invalid_rate"]) == (1, 1, 2, 0.25)
    assert r["tokens_per_pair"] == 60 and r["seconds_per_pair"] == 2


def test_lock_and_guarded_runner(tmp_path):
    paths = lc.Paths(str(tmp_path / "v1"), str(tmp_path))
    with lc.Lock(paths.lock("haiku")):
        with pytest.raises(lc.Stop):
            with lc.Lock(paths.lock("haiku")):
                pass
        with lc.Lock(paths.lock("terra")):
            pass

    def interrupted(state):
        raise KeyboardInterrupt

    checks = []
    assert lc.guarded("haiku", paths, interrupted, paths.labels("haiku"), check=checks.append) == 130
    assert checks == ["start", "end"]
    assert lc.guarded("terra", paths, lambda state: None, paths.labels("terra"), check=checks.append) == 0
    text = open(paths.message, encoding="utf-8").read()
    assert text.count("# Production labelling run") == 1 and "haiku runner stopped with Ctrl+C" in text
    assert "terra runner finished" in text


def test_terra_checks_the_header_on_the_first_call_of_a_start(monkeypatch):
    seen = []
    monkeypatch.setattr(run_terra.run_cli, "call_codex", lambda m, e, p, c: seen.append("plain") or (
        {"status": "wrong-header", "message": "x"} if len(seen) == 1 else
        {"status": "reply", "reply": "", "header": {"model": m, "effort": e}}))
    monkeypatch.setattr(run_terra.run_batch, "call_json", lambda *a: seen.append("json") or {"status": "reply"})
    codex = run_terra.Codex(say=lambda s: None)
    for _ in range(3):
        codex(None, "p", "c")
    assert seen == ["plain", "plain", "json"] and (run_terra.MODEL, run_terra.EFFORT) == ("gpt-6.1-terra", "medium")
