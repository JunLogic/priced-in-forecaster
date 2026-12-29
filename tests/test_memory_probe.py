"""Kalshi PR 7: the M1 memory-probe sets, prompt, parser, runner and scorer, with scripted models only (no model call,
no database)."""

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "scripts" / "kalshi_confirm" / "probe"
sys.path[:0] = [str(PROBE_DIR), str(ROOT / "scripts" / "kalshi_confirm" / "labels")]

import label_engine as eng  # noqa: E402
import run_probe as run  # noqa: E402
import score_probe as score_script  # noqa: E402

from implied.eval import memory_probe as mp  # noqa: E402
from implied.nl.llm import ScriptedLLM  # noqa: E402

CONFIRM = ROOT / "eval" / "signal_confirm"


# ----------------------------------------------------------------------------- synthetic items and models
def make_items(n=60, prefix="m"):
    """{key: {id, question, deadline}} and synthetic outcomes {id: 0/1} (30/30)."""
    ids = [f"kalshi:{prefix}{i:02}" for i in range(n)]
    items = mp.opaque_keys(ids, 7)
    items = {k: {"id": i, "question": f"Will thing {i} happen?", "deadline": "2026-10-31"} for k, i in items.items()}
    y = {i: (j % 2) for j, i in enumerate(sorted(ids))}
    return items, y


class OracleLLM:
    """Reads the keys of the prompt and answers 0.95 for items that resolved YES, 0.05 for NO."""

    def __init__(self, items, outcomes, noise=0.0, seed=0):
        self.by_key = {k: outcomes[v["id"]] for k, v in items.items()}
        self.noise, self.rng, self.calls = noise, random.Random(seed), []
        self.name = "oracle"

    def complete(self, system, user):
        self.calls.append((system, user))
        keys = re.findall(r"^(k\d\d)$", user, re.M)
        return json.dumps({k: (0.95 if self.by_key[k] else 0.05) + self.rng.uniform(-self.noise, self.noise)
                           for k in keys})


def reply(keys, value=0.4):
    return json.dumps({k: value for k in keys})


# ----------------------------------------------------------------------------- sets
def test_quotas_follow_the_mix_and_the_supply():
    mix = {"politics": 91, "economics": 66, "elections": 65, "financials": 35, "science": 14}
    q = mp.category_quotas(mix, {c: 100 for c in mix}, 60)
    assert sum(q.values()) == 60 and q["politics"] >= q["economics"] >= q["financials"] >= q["science"]
    short = mp.category_quotas(mix, {"politics": 3, "economics": 100, "elections": 100, "financials": 100,
                                     "science": 100}, 60)
    assert short["politics"] == 3 and sum(short.values()) == 60
    # a category the cohort lacks only takes seats when the rest run out
    other = mp.category_quotas(mix, {"politics": 5, "economics": 5, "elections": 5, "financials": 5, "science": 5,
                                     "health": 40}, 60)
    assert sum(other.values()) == 60 and other["health"] == 60 - 25
    assert mp.category_quotas(mix, {c: 100 for c in mix}, 60) == q  # deterministic
    assert sum(mp.category_quotas(mix, {"politics": 4}, 60).values()) == 4  # not enough supply: all of it


def test_draw_is_seeded_sorted_and_one_per_event():
    pool = [{"event": f"EV{i:03}", "category": ["a", "b", "c"][i % 3]} for i in range(90)]
    quotas = {"a": 10, "b": 6, "c": 4}
    one = mp.draw_events(pool, quotas, mp.SEED)
    assert one == mp.draw_events(list(reversed(pool)), quotas, mp.SEED)  # independent of input order
    assert [e["event"] for e in one] == sorted(e["event"] for e in one)
    assert {c: sum(e["category"] == c for e in one) for c in "abc"} == quotas
    assert one != mp.draw_events(pool, quotas, mp.SEED + 1)
    assert len({e["event"] for e in one}) == 20


def test_opaque_keys_hide_ids_and_are_seeded():
    ids = [f"kalshi:KXSECRET{i}-26AUG" for i in range(60)]
    k = mp.opaque_keys(ids, mp.SEED)
    assert list(k) == [f"k{i:02}" for i in range(1, 61)] and set(k.values()) == set(ids)
    assert k == mp.opaque_keys(list(reversed(ids)), mp.SEED) and k != mp.opaque_keys(ids, mp.SEED + 1)
    assert list(k.values()) != sorted(ids)  # shuffled


# ----------------------------------------------------------------------------- prompt and parser
def test_prompt_shows_question_and_deadline_only():
    items = {"k01": {"id": "kalshi:KXSECRET-26AUG-T5", "question": "Will X exceed 5?", "deadline": "2026-08-31",
                     "category": "economics", "price": 0.42, "event": "KXSECRET-26AUG"}}
    p = mp.build_prompt(items)
    assert "k01" in p and "Will X exceed 5?" in p and "2026-08-31" in p
    for hidden in ("KXSECRET", "economics", "0.42", "kalshi:"):
        assert hidden not in p
    assert "price" not in p.lower() and "base rate" not in p.lower()
    assert "probability" in mp.SYSTEM and "YES" in mp.SYSTEM and "price" not in mp.SYSTEM.lower()


def test_parser_accepts_the_amended_formats_and_rejects_the_rest():
    keys = ["k01", "k02"]
    good = '{"k01": 0.3, "k02": 0.7}'
    assert mp.parse_reply(good, keys) == {"k01": 0.3, "k02": 0.7}
    assert mp.parse_reply("```json\n" + good + "\n```", keys) == {"k01": 0.3, "k02": 0.7}
    assert mp.parse_reply("```\n" + good + "\n```", keys) == {"k01": 0.3, "k02": 0.7}
    assert mp.parse_reply("Here you go: " + good + " Done.", keys) == {"k01": 0.3, "k02": 0.7}
    assert mp.parse_reply('{"k01": 0.3}', keys) == {}  # a key missing: the object is refused
    assert mp.parse_reply('{"k01": 0.3, "k02": 0.7, "k03": 0.1}', keys) == {}  # an extra key
    assert mp.parse_reply('{"k01": 0.3, "k01": 0.4, "k02": 0.7}', keys) == {"k02": 0.7}  # duplicate: that key fails
    assert mp.parse_reply('{"k01": 1.0, "k02": 0.7}', keys) == {"k02": 0.7}  # out of range
    assert mp.parse_reply('{"k01": 0.005, "k02": 0.99}', keys) == {"k02": 0.99}
    assert mp.parse_reply('{"k01": true, "k02": "0.7"}', keys) == {}
    assert mp.parse_reply('{"k01": NaN, "k02": 0.5}', keys) == {"k02": 0.5}
    assert mp.parse_reply("", keys) == {} and mp.parse_reply(None, keys) == {} and mp.parse_reply("[1,2]", keys) == {}


# ----------------------------------------------------------------------------- one batched call, one re-ask, then 0.5
def test_one_call_when_every_key_is_valid():
    items, _ = make_items()
    llm = ScriptedLLM([reply(items, 0.3)])
    rows, replies, prompts = mp.ask_set(items, llm.complete)
    assert len(llm.calls) == 1 and len(replies) == 1 and len(rows) == 60
    assert all(not r["fallback"] and r["p"] == 0.3 for r in rows)
    assert llm.calls[0][0] == mp.SYSTEM and prompts[0].count("Question:") == 60  # the whole set in one call


def test_reask_covers_only_the_missing_keys_then_falls_back_to_one_half():
    items, _ = make_items()
    keys = list(items)
    first = json.dumps({k: 0.8 for k in keys[:50]} | {k: 1.5 for k in keys[50:55]} | {k: 0.2 for k in keys[55:]})
    llm = ScriptedLLM([first])  # the object has every key; 5 values are out of range, so those keys are invalid
    rows, replies, prompts = mp.ask_set(items, llm.complete)
    # one re-ask for those 5 keys; the scripted model repeats the 60-key object, which is not the 5 requested
    assert len(llm.calls) == 2 and prompts[1].count("Question:") == 5
    assert {r["key"] for r in rows if r["fallback"]} == set(keys[50:55])
    assert all(r["p"] == mp.FALLBACK_P for r in rows if r["fallback"])
    assert sum(not r["fallback"] for r in rows) == 55


def test_second_reply_fills_the_gap_and_a_third_call_is_never_made():
    items, _ = make_items()
    keys = list(items)
    llm = ScriptedLLM([reply(keys[:30], 0.1), reply(keys, 0.9)])
    rows, replies, prompts = mp.ask_set(items, llm.complete)
    # an object that lacks keys is refused whole (the amended rule), so the re-ask is for all 60; the second fills it
    assert len(llm.calls) == 2 and prompts[1].count("Question:") == 60
    assert all(not r["fallback"] and r["p"] == 0.9 for r in rows)
    garbage = ScriptedLLM(["I cannot do that.", "still no"])
    rows2, _, _ = mp.ask_set(items, garbage.complete)
    assert len(garbage.calls) == 2 and all(r["fallback"] and r["p"] == 0.5 for r in rows2)


def test_next_step_is_a_pure_function_of_the_replies_so_a_resume_is_exact():
    items, _ = make_items()
    keys = list(items)
    assert mp.next_step(items, [])[0] == 1
    partial = json.dumps({k: 0.5 for k in keys} | {keys[0]: 7})
    step = mp.next_step(items, [partial])
    assert step[0] == 2 and step[2] == [keys[0]] and step[1].count("Question:") == 1
    assert mp.next_step(items, [partial, "junk"]) is None  # the re-ask is used up
    assert mp.next_step(items, [reply(keys)]) is None
    done = mp.replies_to_rows(items, [partial, json.dumps({keys[0]: 0.6})])
    assert [r for r in done if r["key"] == keys[0]][0]["p"] == 0.6 and not any(r["fallback"] for r in done)


# ----------------------------------------------------------------------------- AUC and the flag
def test_auc_oracle_constant_and_inverse():
    y = [1, 0] * 30
    assert mp.auc([0.9 if v else 0.1 for v in y], y) == 1.0
    assert mp.auc([0.1 if v else 0.9 for v in y], y) == 0.0
    assert mp.auc([0.5] * 60, y) == 0.5
    # hand value: positives {0.6, 0.2}, negatives {0.3, 0.6}: pairs 0.6>0.3, 0.6=0.6, 0.2<0.3, 0.2<0.6 -> (1+.5)/4
    assert mp.auc([0.3, 0.6, 0.6, 0.2], [0, 1, 0, 1]) == pytest.approx(1.5 / 4)
    assert np.isnan(mp.auc([0.1, 0.2], [1, 1]))


def test_bootstrap_is_seeded_and_brackets_the_point_estimate():
    y = [1, 0] * 30
    p = [0.9 if v else 0.1 for v in y]
    p[3], p[10] = 0.9, 0.1  # two mistakes
    one = mp.bootstrap_auc(p, y)
    assert one == mp.bootstrap_auc(p, y) and one["draws"] == 2000 and one["seed"] == 0
    assert one["lo"] <= one["auc"] <= one["hi"] and one["lo"] > 0.8
    assert mp.bootstrap_auc(p, y, seed=1) != one
    const = mp.bootstrap_auc([0.5] * 60, y)
    assert (const["auc"], const["lo"], const["hi"]) == (0.5, 0.5, 0.5)
    oracle = mp.bootstrap_auc([0.9 if v else 0.1 for v in y], y)
    assert (oracle["auc"], oracle["lo"], oracle["hi"]) == (1.0, 1.0, 1.0)


def test_flag_rule_and_positive_control():
    rng = random.Random(1)
    ids = {n: [f"{n}{i}" for i in range(60)] for n in ("post_cutoff", "positive_control")}
    y = {i: j % 2 for n in ids for j, i in enumerate(ids[n])}

    def rows(n, f):
        return [{"id": i, "p": f(y[i]), "fallback": False} for i in ids[n]]

    oracle = mp.score_sets({n: rows(n, lambda v: 0.95 if v else 0.05) for n in ids}, y)
    assert oracle["flag"] and oracle["control_detects_memory"] and oracle["sets"]["post_cutoff"]["auc"] == 1.0
    const = mp.score_sets({n: rows(n, lambda v: 0.5) for n in ids}, y)
    assert not const["flag"] and not const["control_detects_memory"] and const["sets"]["post_cutoff"]["auc"] == 0.5
    noisy = mp.score_sets({n: rows(n, lambda v: rng.random()) for n in ids}, y)
    assert not noisy["flag"]  # no signal: the lower bound is far below 0.65
    # memory only before the cutoff: the control sees it, the probe does not flag
    split = mp.score_sets({"post_cutoff": rows("post_cutoff", lambda v: 0.5),
                           "positive_control": rows("positive_control", lambda v: 0.95 if v else 0.05)}, y)
    assert not split["flag"] and split["control_detects_memory"]
    # an AUC above 0.65 whose lower bound is not above it is not flagged: 60 items, AUC about 0.7
    weak = mp.score_sets({"post_cutoff": [{"id": i, "p": (0.7 if y[i] else 0.3) if rng.random() < 0.4
                                           else rng.random(), "fallback": False} for i in ids["post_cutoff"]]}, y)
    assert weak["sets"]["post_cutoff"]["lo"] < weak["sets"]["post_cutoff"]["auc"]


def test_items_without_an_outcome_are_dropped_and_counted():
    ids = [f"i{i}" for i in range(20)]
    y = {i: (j % 2) for j, i in enumerate(ids)} | {"i0": None, "i1": None}
    res = mp.score_sets({"post_cutoff": [{"id": i, "p": 0.9 if y[i] else 0.1, "fallback": False} for i in ids]}, y)
    s = res["sets"]["post_cutoff"]
    assert (s["items"], s["scored"], s["dropped_no_outcome"]) == (20, 18, 2)
    one_class = mp.score_sets({"post_cutoff": [{"id": i, "p": 0.5, "fallback": False} for i in ("a", "b")]},
                              {"a": 1, "b": 1})
    assert one_class["sets"]["post_cutoff"]["auc"] is None and not one_class["flag"]


def test_end_to_end_with_scripted_models():
    """Oracle model, constant model and a model that never answers, through the same procedure and the scorer."""
    res = {}
    for label, make in (("oracle", lambda items, y: OracleLLM(items, y)),
                        ("constant", lambda items, y: ScriptedLLM([reply(items, 0.5)])),
                        ("silent", lambda items, y: ScriptedLLM(["no", "no"]))):
        preds, outcomes = {}, {}
        for name, prefix in (("post_cutoff", "p"), ("positive_control", "c")):
            items, y = make_items(60, prefix)
            outcomes.update(y)
            rows, _, _ = mp.ask_set(items, make(items, y).complete)
            preds[name] = [{"id": r["id"], "p": r["p"], "fallback": r["fallback"]} for r in rows]
        res[label] = mp.score_sets(preds, outcomes)
    assert res["oracle"]["flag"] and res["oracle"]["sets"]["post_cutoff"]["auc"] == 1.0
    assert res["oracle"]["sets"]["positive_control"]["fallbacks"] == 0
    assert res["constant"]["sets"]["post_cutoff"]["auc"] == 0.5 and not res["constant"]["flag"]
    assert res["silent"]["sets"]["post_cutoff"]["fallbacks"] == 60 and res["silent"]["sets"]["post_cutoff"]["auc"] == 0.5


# ----------------------------------------------------------------------------- the runner (scripted call function)
@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setattr(run, "ATTEMPTS", tmp_path / "attempts.jsonl")
    monkeypatch.setattr(run, "PREDICTIONS", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(run, "PROGRESS", tmp_path / "progress.json")
    monkeypatch.setattr(run, "LOG", tmp_path / "runner.log")
    return tmp_path


def scripted_call(replies):
    seq, seen = list(replies), []

    def fn(prompt, cwd):
        seen.append((prompt, cwd))
        rec = seq.pop(0)
        return rec if isinstance(rec, dict) else {"status": "reply", "reply": rec, "wall_s": 1.0, "tokens": {
            "input": 100, "cache_write": 0, "cache_read": 0, "output": 50, "reasoning": 10}}

    fn.seen = seen
    return fn


def test_runner_command_is_the_frozen_cli_with_isolation_flags():
    cmd = run.command()
    assert cmd[1:4] == ["-p", "--model", "claude-haiku-5-5"] and cmd[cmd.index("--effort") + 1] == "high"
    for flag in ("--safe-mode", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in cmd
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--output-format") + 1] == "json"
    assert cmd[-2:] == ["--system-prompt", mp.SYSTEM]
    env = run.claude_cli.child_env()
    assert not any(k.upper().startswith(("CLAUDE", "ANTHROPIC", "OPENAI")) for k in env)


def test_runner_one_call_per_set_logs_and_resumes_without_asking_again(paths):
    items, _ = make_items()
    sets = {"post_cutoff": items}
    fn = scripted_call([reply(items, 0.3)])
    r = run.Runner(sets, call_fn=fn, sleep=lambda s: None)
    rows = r.run_set("post_cutoff")
    assert len(fn.seen) == 1 and len(rows) == 60 and fn.seen[0][1] and not any(Path(fn.seen[0][1]).iterdir())  # empty cwd
    logged = eng.read_rows(str(run.ATTEMPTS))
    assert len(logged) == 1 and logged[0]["status"] == "reply" and logged[0]["set"] == "post_cutoff"
    again = run.Runner(sets, call_fn=scripted_call([]), sleep=lambda s: None)  # nothing left to ask
    assert len(again.run_set("post_cutoff")) == 60
    assert len(eng.read_rows(str(run.PREDICTIONS))) == 60


def test_runner_resumes_after_a_stop_between_attempt_one_and_the_reask(paths):
    items, _ = make_items()
    keys = list(items)
    first = json.dumps({k: 0.5 for k in keys} | {keys[0]: 9})

    class Boom(Exception):
        pass

    def dies(prompt, cwd):
        if len(eng.read_rows(str(run.ATTEMPTS))) >= 1:
            raise Boom
        return {"status": "reply", "reply": first, "wall_s": 1.0}

    with pytest.raises(Boom):
        run.Runner({"post_cutoff": items}, call_fn=dies, sleep=lambda s: None).run_set("post_cutoff")
    fn = scripted_call([json.dumps({keys[0]: 0.6})])
    rows = run.Runner({"post_cutoff": items}, call_fn=fn, sleep=lambda s: None).run_set("post_cutoff")
    assert len(fn.seen) == 1 and fn.seen[0][0].count("Question:") == 1  # only the re-ask, for the one key
    assert [r["p"] for r in rows if r["key"] == keys[0]] == [0.6] and not any(r["fallback"] for r in rows)


def test_runner_sleeps_out_a_usage_limit_and_backs_off_on_errors(paths):
    items, _ = make_items()
    slept = []
    fn = scripted_call([{"status": "limit", "message": "usage limit reached", "wall_s": 0},
                        {"status": "error", "message": "boom", "wall_s": 0}, reply(items, 0.4)])
    r = run.Runner({"post_cutoff": items}, call_fn=fn, sleep=slept.append)
    r.run_set("post_cutoff")
    assert slept == [run.LIMIT_SLEEP, 60] and len(fn.seen) == 3
    statuses = [x["status"] for x in eng.read_rows(str(run.ATTEMPTS))]
    assert statuses == ["limit", "error", "reply"]  # every try is logged, only the reply counts
    bad = scripted_call([{"status": "wrong-model", "message": "asked haiku, reported opus", "wall_s": 0}])
    with pytest.raises(eng.Stop):
        run.Runner({"positive_control": items}, call_fn=bad, sleep=slept.append).run_set("positive_control")


def test_runner_refuses_a_log_that_belongs_to_other_items(paths):
    items, _ = make_items()
    run.Runner({"post_cutoff": items}, call_fn=scripted_call([reply(items)]), sleep=lambda s: None).run_set("post_cutoff")
    for f in (run.PREDICTIONS,):
        f.unlink()
    other, _ = make_items(60, "z")
    with pytest.raises(eng.Stop):
        run.Runner({"post_cutoff": other}, call_fn=scripted_call([]), sleep=lambda s: None).run_set("post_cutoff")


def test_plan_calls_no_model_and_sizes_the_prompts():
    items, _ = make_items()
    p = run.plan({"post_cutoff": items, "positive_control": items})
    assert p["sets"] == {"post_cutoff": 60, "positive_control": 60} and p["calls_if_all_parse"] == 2
    assert p["input_tokens_est"]["post_cutoff"] < 10_000


# ----------------------------------------------------------------------------- the scorer
def write_run(tmp_path, items_by_set, preds_by_set):
    sets = tmp_path / "sets.json"
    sets.write_text(json.dumps({"sets": {n: [{"id": i["id"]} for i in items.values()]
                                         for n, items in items_by_set.items()}}), encoding="utf-8")
    pf = tmp_path / "preds.jsonl"
    pf.write_text("".join(json.dumps({"set": n, **r}) + "\n" for n, rows in preds_by_set.items() for r in rows),
                  encoding="utf-8")
    done = tmp_path / "done.json"
    done.write_text(json.dumps({"sets_file": str(sets), "sets_sha256": score_script.sha256(sets),
                                "predictions_file": str(pf), "predictions_sha256": score_script.sha256(pf)}),
                    encoding="utf-8")
    return done, sets, pf


def oracle_run(tmp_path, constant=False):
    items_by_set, preds, outcomes = {}, {}, {}
    for name, prefix in (("post_cutoff", "p"), ("positive_control", "c")):
        items, y = make_items(60, prefix)
        outcomes.update(y)
        items_by_set[name] = items
        preds[name] = [{"key": k, "id": v["id"], "p": 0.5 if constant else (0.95 if y[v["id"]] else 0.05),
                        "fallback": False} for k, v in items.items()]
    return write_run(tmp_path, items_by_set, preds), outcomes


def test_scorer_refuses_without_the_done_marker(tmp_path):
    with pytest.raises(SystemExit, match="refusing to score"):
        score_script.score(tmp_path / "memory_probe_done.json", lambda i: 1)
    assert not (tmp_path / "result.json").exists()


def test_scorer_reads_outcomes_only_after_the_marker_and_checks_hashes(tmp_path):
    (done, sets, pf), outcomes = oracle_run(tmp_path)
    asked = []
    result = score_script.score(done, lambda i: asked.append(i) or outcomes[i], tmp_path / "result.json", draws=200)
    assert len(asked) == 120 and result["flag"] and result["sets"]["post_cutoff"]["auc"] == 1.0
    assert json.loads((tmp_path / "result.json").read_text())["sets"]["positive_control"]["auc"] == 1.0
    pf.write_text(pf.read_text() + "\n", encoding="utf-8")  # a predictions file changed after the run
    with pytest.raises(SystemExit, match="differs"):
        score_script.score(done, lambda i: 1, None)


def test_scorer_constant_model_is_not_flagged(tmp_path):
    (done, _, _), outcomes = oracle_run(tmp_path, constant=True)
    result = score_script.score(done, outcomes.get, None, draws=200)
    assert not result["flag"] and result["sets"]["post_cutoff"]["auc"] == 0.5


def test_scorer_rejects_predictions_for_other_items(tmp_path):
    (done, sets, pf), outcomes = oracle_run(tmp_path)
    lines = pf.read_text().splitlines()
    pf.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    d = json.loads(done.read_text())
    d["predictions_sha256"] = score_script.sha256(pf)
    done.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="do not match"):
        score_script.score(done, outcomes.get, None)


# ----------------------------------------------------------------------------- blindness and the written sets
def test_only_the_scorer_script_touches_outcomes():
    for name in ("src/implied/eval/memory_probe.py", "scripts/kalshi_confirm/probe/run_probe.py",
                 "scripts/kalshi_confirm/probe/build_sets.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "KalshiScorer" not in text and "kalshi_scorer" not in text and "import sqlite3" not in text, name
    build = (ROOT / "scripts/kalshi_confirm/probe/build_sets.py").read_text(encoding="utf-8")
    assert 'frozenset({"market_id", "settlement_ts"})' in build  # a date; the authorizer refuses every other column
    assert "KalshiScorer" in (ROOT / "scripts/kalshi_confirm/probe/score_probe.py").read_text(encoding="utf-8")


SETS_FILE = CONFIRM / "memory_probe_sets.json"


@pytest.mark.skipif(not SETS_FILE.exists(), reason="the sets file is built from kalshi.db by build_sets.py")
def test_written_sets_are_sized_clean_and_disjoint_from_the_cohort():
    body = json.loads(SETS_FILE.read_text(encoding="utf-8"))
    from implied.forecaster import exclusions

    listed = exclusions.load_exclusions(CONFIRM / "excluded_from_training.json").kalshi_events
    cohort = {e["event"] for e in json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))["events"]}
    assert set(body["sets"]) == {"post_cutoff", "positive_control"}
    seen_events, seen_ids = set(), set()
    for name, rows in body["sets"].items():
        lo, hi = mp.SETS[name]
        assert len(rows) == 60
        for r in rows:
            assert set(r) == {"id", "event", "series", "category", "question", "deadline", "deadline_source", "resolved"}
            assert r["event"] not in listed and r["event"] not in cohort
            assert lo <= r["resolved"] <= hi and r["deadline"] and r["deadline_source"] in (
                "title", "rules", "ticker", "ticker_release", "election_year")
            seen_events.add(r["event"])
            seen_ids.add(r["id"])
        assert len({r["series"] for r in rows}) == 60  # one event per series
    assert len(seen_events) == len(seen_ids) == 120
    text = SETS_FILE.read_text(encoding="utf-8")
    assert '"outcome"' not in text and '"result"' not in text and '"price"' not in text
