"""Prompt 22: Haiku teacher forecasts on TRAIN/TUNE. Synthetic tasks only: no model, no database, no truth.

(a) exclusion guard; (b) batching is deterministic and honours the answer-showing conflict; (c) parser and export
(first reply, re-ask, fallback) with the memory label; (d) a killed run resumes without repeating a finished call;
(e) describe has no truth and handles the two arms.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # the venv's editable `implied` can be another worktree
sys.path.insert(0, str(ROOT / "scripts" / "teacher"))
spec = importlib.util.spec_from_file_location("_run_teacher", ROOT / "scripts" / "teacher" / "run_teacher.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
import describe  # noqa: E402

from implied.confirm import frozen, runner  # noqa: E402
from implied.confirm.parse import parse_amended  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402

DAY = 86400
def test_implied_is_this_worktrees():
    import implied

    assert Path(implied.__file__).resolve().is_relative_to(ROOT)


B = {"ladder": 0.38, "isolated": 0.29, "siblings": 0.38, "hidden-event": 0.37}


def make_rows(n=45, clue_of=None):
    rows = {}
    for i in range(n):
        tid = f"masked:kalshi:KXT{i:03}-26-A:2026-0{1 + i % 8}-10:h7"
        clues = [{"id": f"kalshi:KXC{i:03}-26-Z", "question": f"C{i}?", "price": 0.4, "strength": 0.25}] if i % 3 else []
        rows[tid] = {"task_id": tid, "target_id": f"kalshi:KXT{i:03}-26-A", "event": f"KXT{i:03}-26",
                     "stratum": list(B)[i % 4], "as_of": 1_760_000_000 + i * DAY, "as_of_date": "2026-01-10",
                     "question": f"Will T{i} happen?", "clues": clues, "split": "train" if i < 35 else "tune"}
    if clue_of:
        for tid, ids in clue_of.items():
            rows[tid]["clues"] = [{"id": c, "question": "?", "price": 0.5, "strength": 0.2} for c in ids]
    return rows


# ---------------------------------------------------------------- (a) the D-54 guard
def excluded_sample():
    x = exclusions.load_exclusions()
    return sorted(x.kalshi_events)[0], sorted(x.market_ids)[0]


def test_clean_rows_pass_the_guard():
    rt.guard_rows(make_rows())


def test_guard_refuses_an_excluded_event_target_or_clue():
    event, market = excluded_sample()
    for edit in ({"event": event}, {"target_id": market}, {"clues": [{"id": market, "question": "?", "price": .5, "strength": .2}]}):
        rows = make_rows(3)
        tid = sorted(rows)[0]
        rows[tid].update(edit)
        with pytest.raises(exclusions.ExcludedEventError):
            rt.guard_rows(rows)


def test_guard_refuses_an_excluded_id_hidden_in_a_question():
    _, market = excluded_sample()
    rows = make_rows(3)
    rows[sorted(rows)[0]]["question"] = f"see {market}"
    with pytest.raises(exclusions.ExcludedEventError):
        rt.guard_rows(rows)


# ---------------------------------------------------------------- (b) batching
def test_schedule_is_deterministic_and_covers_every_task_once_per_arm():
    rows = make_rows()
    for arm in frozen.ARMS:
        s1, m1, base = rt.build_arm(rows, B, arm)
        s2, m2, _ = rt.build_arm(rows, B, arm)
        assert s1 == s2 and m1 == m2
        assert sorted(t for _, ids in s1 for t in ids) == sorted(rows)
        assert all(a == arm and len(ids) <= 20 for a, ids in s1)
        assert base[sorted(rows)[0]] == B[rows[sorted(rows)[0]]["stratum"]]
    assert rt.build_arm(rows, B, "HP", seed=1)[0] != rt.build_arm(rows, B, "HP", seed=2)[0]


def test_hp_never_batches_a_task_with_one_whose_context_shows_its_answer():
    rows = make_rows(30)
    ids = sorted(rows)
    a, b = ids[0], ids[1]
    # b's context shows a's target, and b's as-of is >= a's as-of + 7 days: a and b must not share a call
    rows[b]["as_of"] = rows[a]["as_of"] + 8 * DAY
    rows[b]["clues"] = [{"id": rows[a]["target_id"], "question": "?", "price": 0.5, "strength": 0.2}]
    schedule, _, _ = rt.build_arm(rows, B, "HP")
    assert not any(a in ids_ and b in ids_ for _, ids_ in schedule)


def test_hp0_messages_have_no_clues_and_hp_messages_do():
    rows = make_rows(6)
    tid = next(t for t in sorted(rows) if rows[t]["clues"])
    _, hp, _ = rt.build_arm(rows, B, "HP")
    _, h0, _ = rt.build_arm(rows, B, "HP0")
    assert '"clues"' in hp["HP", tid] and '"clues"' not in h0["HP0", tid]
    assert frozen.PROMPT_VERSION == "signal-forecast-v3-commit" and frozen.MODEL == "claude-haiku-5-5"


# ---------------------------------------------------------------- (c) parser, export
def test_parser_is_the_frozen_amended_parser():
    keys = ["k01", "k02", "k03"]
    assert parse_amended('{"k01":0.3,"k02":1.5,"k03":"x"}', keys) == {"k01": 0.3}
    assert parse_amended('```json\n{"k01":0.3,"k02":0.5,"k03":0.99}\n```', keys) == {"k01": 0.3, "k02": 0.5, "k03": 0.99}
    assert parse_amended("no json here", keys) == {}


class Scripted:
    """Keys in ``drop`` misbehave: k02 is omitted the first time it is asked and answered 0.62 on a re-ask; k03 is
    always out of range (so it ends as a fallback). Every other key gets 0.31."""

    def __init__(self, drop=("k02", "k03")):
        self.calls, self.drop, self.seen = [], set(drop), set()

    def __call__(self, prompt):
        self.calls.append(prompt)
        keys = [p[:3] for p in prompt.split("\n\n") if p[:1] == "k" and p[3:4] == "\n"]
        out = {}
        for k in keys:
            if k == "k03" and k in self.drop:
                out[k] = 7.0
            elif k == "k02" and k in self.drop:
                if k in self.seen:
                    out[k] = 0.62
                self.seen.add(k)
            else:
                out[k] = 0.31
        return {"status": "reply", "raw_reply": json.dumps(out), "wall_seconds": 1.0,
                "tokens": {"input": 4, "cache_write": 100, "cache_read": 0, "output": 40, "thinking": 10}}


def run_scripted(tmp_path, rows, arm="HP", llm=None):
    schedule, messages, base = rt.build_arm(rows, B, arm)
    pa = {k: tmp_path / f"{k}_{arm}" for k in ("journal", "progress", "done", "predictions")}
    r = runner.Runner(schedule, messages, base, llm or Scripted(), journal=pa["journal"], progress=pa["progress"],
                      done=pa["done"], predictions=pa["predictions"], config={"arm": arm}, sleep=lambda s: None,
                      say=lambda *a: None)
    return r, pa, schedule


def test_export_records_status_reask_call_tokens_and_the_memory_label(tmp_path):
    rows = make_rows(3)
    r, pa, schedule = run_scripted(tmp_path, rows)
    r.run()
    recs = rt.export_forecasts("HP", rows, pa["journal"])
    assert set(recs) == set(rows) and len(schedule) == 1
    by_key = {v["key"]: v for v in recs.values()}
    assert by_key["k01"]["parse_status"] == "ok" and by_key["k01"]["reask"] is False and by_key["k01"]["raw_p"] == 0.31
    assert by_key["k02"]["parse_status"] == "ok_after_reask" and by_key["k02"]["reask"] is True
    assert by_key["k02"]["raw_p"] == 0.62 and by_key["k02"]["call_id"].endswith(":a2")
    k3 = by_key["k03"]
    assert k3["parse_status"] == "fallback_base_rate" and k3["fallback"] is True and k3["raw_p"] is None
    assert k3["p"] == B[rows[k3["task_id"]]["stratum"]]
    assert by_key["k01"]["call_tokens"]["cache_write"] == 100
    assert abs(by_key["k01"]["tokens_per_task_share"]["cache_write"] - 100 / 3) < 1e-9
    assert all(v["memory_contaminated_possible"] is True and v["prompt_version"] == frozen.PROMPT_VERSION
               for v in recs.values())


# ---------------------------------------------------------------- (d) resume after a kill
class Killed(BaseException):
    pass


class KillAfter:
    def __init__(self, inner, n):
        self.inner, self.n, self.seen = inner, n, 0

    def __call__(self, prompt):
        self.seen += 1
        if self.seen > self.n:
            raise Killed
        return self.inner(prompt)


def test_resume_after_kill_repeats_no_finished_batch_and_matches_an_unbroken_run(tmp_path):
    rows = make_rows(45)  # 3 calls of <= 20
    clean = Scripted(drop=())
    r0, pa0, schedule = run_scripted(tmp_path / "clean", rows, llm=clean)
    r0.run()
    assert len(schedule) == 3 and len(clean.calls) == 3

    inner = Scripted(drop=())
    r1, pa1, _ = run_scripted(tmp_path / "broken", rows, llm=KillAfter(inner, 2))
    with pytest.raises(Killed):
        r1.run()
    assert len(inner.calls) == 2  # two batches finished and journaled, the third was killed before any result
    again = Scripted(drop=())
    r2, pa2, _ = run_scripted(tmp_path / "broken", rows, llm=again)
    marker = r2.run()
    assert len(again.calls) == 1  # only the batch with no result is repeated
    assert marker["counts"]["HP"] == {"tasks": 45, "fallback": 0}
    a = rt.export_forecasts("HP", rows, pa0["journal"])
    b = rt.export_forecasts("HP", rows, pa2["journal"])
    assert {t: v["p"] for t, v in a.items()} == {t: v["p"] for t, v in b.items()}


def test_resume_refuses_a_changed_configuration(tmp_path):
    rows = make_rows(3)
    r, pa, schedule = run_scripted(tmp_path, rows)
    r.run()
    (tmp_path / "done_HP").unlink()
    _, messages, base = rt.build_arm(rows, B, "HP")
    other = runner.Runner(schedule, messages, base, Scripted(), journal=pa["journal"], progress=pa["progress"],
                          done=pa["done"], predictions=pa["predictions"], config={"arm": "HP", "x": 1},
                          sleep=lambda s: None, say=lambda *a: None)
    with pytest.raises(runner.Stop):
        other.run()


def test_gate_waits_then_stops_after_the_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "LABELS_DONE", tmp_path / "done.json")
    monkeypatch.setattr(rt, "LABELS_MERGED", tmp_path / "merged.json")
    monkeypatch.setattr(rt, "STATUS", tmp_path / "status.json")
    waits = []
    with pytest.raises(runner.Stop) as e:
        rt.wait_gate(sleep=lambda s: waits.append(s), poll=0, limit=0)
    assert e.value.code == 5
    (tmp_path / "done.json").write_text("{}")
    (tmp_path / "merged.json").write_text("{}")
    rt.wait_gate(sleep=lambda s: waits.append(s), poll=0, limit=1)


def test_estimate_counts_calls_and_tokens():
    out = rt.estimate(make_rows(45), B)
    assert out["task_forecasts"] == 90 and out["HP"]["tasks"] == 45 and out["HP0"]["tasks"] == 45
    assert out["tokens_estimate_cohort_rates"]["input_cache_write"] > 0


# ---------------------------------------------------------------- (e) describe
def test_describe_has_rates_distributions_agreement_and_no_truth(tmp_path):
    rows = make_rows(45)
    forecasts = {}
    for arm, llm in (("HP", Scripted(drop=())), ("HP0", Scripted(drop=("k02", "k03")))):
        r, pa, _ = run_scripted(tmp_path / arm, rows, arm=arm, llm=llm)
        r.run()
        forecasts[arm] = rt.export_forecasts(arm, rows, pa["journal"])
    d = describe.describe(forecasts)
    assert d["truth_used"] is False and d["memory_contaminated_possible"] is True
    assert d["arms"]["HP"]["all"]["parse"]["fallback_base_rate"] == 0
    assert d["arms"]["HP0"]["all"]["parse"]["fallback_base_rate"] > 0
    assert "stratum=ladder" in d["arms"]["HP"] and "split=tune" in d["arms"]["HP"]
    agree = d["hp_vs_hp0"]["all"]
    assert agree["tasks"] == 45 and agree["mean_abs_diff"] >= 0
    md = describe.markdown(d)
    assert "No truth, no KL" in md
    text = json.dumps(d)
    assert "kl" not in text.lower().replace("kalshi", "")
    assert describe.pearson([1, 2, 3], [2, 4, 6]) == 1.0 and describe.pearson([1, 1, 1], [1, 2, 3]) is None
