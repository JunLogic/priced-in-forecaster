"""Kalshi PR 6: the confirmation's prompts, parser, batching, runner and scorer, tested with scripted models and
synthetic truths only. No model call, no database."""

import ast
import json
import math
import random
import re
from pathlib import Path

import pytest

from implied.confirm import batching, frozen, runner, scoring
from implied.confirm.parse import parse_amended, unwrap_object
from implied.forecaster.reward import kl

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "implied" / "confirm"
DAY = 86400


def assigned(path, name):
    """The value of a module-level string assignment (concatenated literals included), without importing."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


# ------------------------------------------------------------------ frozen text
def test_prompts_are_the_signal_test_text():
    sig = ROOT / "scripts" / "signal_test"
    assert frozen.SYSTEM == assigned(sig / "run_haiku.py", "SYSTEM")
    assert frozen.INTRO == assigned(sig / "run_haiku.py", "INTRO")
    assert frozen.REFERENCE == assigned(sig / "think_common.py", "REFERENCE")
    assert frozen.PROMPT_VERSION == assigned(sig / "think_common.py", "PROMPT_VERSION")
    assert frozen.MODEL == assigned(sig / "run_haiku.py", "MODEL")


def test_cli_matches_the_haiku_freeze_command():
    text = (ROOT / "docs" / "build" / "SIGNAL_HAIKU_FREEZE.md").read_text(encoding="utf-8")
    documented = re.search(r"```text\n(.*?)\n```", text, re.S)[1]
    args = frozen.command("EXE")
    tail = documented.split("claude.exe\" ", 1)[1]
    assert tail == (" ".join(f'"{a}"' if a in ("", frozen.SYSTEM) else a for a in args[1:]))


def test_child_env_removes_keys_and_overrides():
    env = frozen.child_env({"ANTHROPIC_API_KEY": "x", "CLAUDE_CODE_FOO": "1", "OPENAI_API_KEY": "y",
                            "MAX_THINKING_TOKENS": "5", "PATH": "p", "HOME": "h"})
    assert set(env) == {"PATH", "HOME"}


ROW = {"question": "Will X happen by 2027?", "as_of_date": "2026-10-01",
       "clues": [{"id": "kalshi:A", "question": "Will A?", "price": 0.4, "strength": 0.3}]}


def test_task_messages():
    hp = frozen.task_message("HP", ROW, 0.25)
    hp0 = frozen.task_message("HP0", ROW, 0.25)
    assert hp.startswith("Reference point: across many prediction markets of this kind, the typical price seven "
                         "days later is about 0.25 (25%).")
    assert hp.endswith('{"question":"Will X happen by 2027?","as_of_date":"2026-10-01","clues":'
                       '[{"question":"Will A?","price":0.4,"strength":0.3}]}')
    assert hp0.endswith('{"question":"Will X happen by 2027?","as_of_date":"2026-10-01"}')  # no clues key
    assert "kalshi:A" not in hp
    batch = frozen.batch_prompt([("k01", "one"), ("k02", "two")])
    assert batch == frozen.INTRO + "\n\nk01\none\n\nk02\ntwo"


# ------------------------------------------------------------------ parser
def test_amended_parser():
    ok = '{"k01": 0.2, "k02": 0.5}'
    assert parse_amended(ok, ["k01", "k02"]) == {"k01": 0.2, "k02": 0.5}
    assert parse_amended("```json\n" + ok + "\n```", ["k01", "k02"]) == {"k01": 0.2, "k02": 0.5}
    assert parse_amended("Here you go: " + ok + " done", ["k01", "k02"]) == {"k01": 0.2, "k02": 0.5}
    assert unwrap_object("```\n" + ok + "\n```")[1] == "fence"
    assert parse_amended('{"k01": 0.2}', ["k01", "k02"]) == {"k01": 0.2}  # valid keys are kept, k02 is asked again
    assert parse_amended('{"k01": 0.2, "k02": 0.5, "k03": 0.1}', ["k01", "k02"]) == {"k01": 0.2, "k02": 0.5}
    assert parse_amended('{"k01": 0.2, "k02": 1.5}', ["k01", "k02"]) == {"k01": 0.2}
    assert parse_amended('{"k01": true, "k02": "0.5"}', ["k01", "k02"]) == {}
    assert parse_amended('{"k01": 0.2, "k01": 0.3, "k02": 0.5}', ["k01", "k02"]) == {"k02": 0.5}
    assert parse_amended("[0.2, 0.5]", ["k01", "k02"]) == {}
    assert parse_amended("", ["k01"]) == {} and parse_amended(None, ["k01"]) == {}
    assert parse_amended('{"k01": NaN}', ["k01"]) == {}


# ------------------------------------------------------------------ batching (D-64d)
def synthetic_tasks(n, seed=1):
    rng = random.Random(seed)
    tasks = {f"t{i:03}": {"target_id": f"m{i:03}", "as_of": (100 + rng.randrange(60)) * DAY} for i in range(n)}
    shown = {t: set() for t in tasks}
    for t in tasks:  # each context shows a few other targets
        shown[t] = {tasks[u]["target_id"] for u in rng.sample(sorted(tasks), 6) if u != t}
    return tasks, shown


def test_conflicts_use_the_truth_date():
    tasks = {"a": {"target_id": "ma", "as_of": 100 * DAY}, "b": {"target_id": "mb", "as_of": 107 * DAY},
             "c": {"target_id": "mc", "as_of": 106 * DAY + 1}}
    shown = {"a": set(), "b": {"ma"}, "c": {"ma"}}
    got = batching.conflicts(tasks, shown)
    assert got["a"] == {"b"} and got["b"] == {"a"} and got["c"] == set()  # b is at the truth date, c is before it


def test_batches_never_hold_a_conflict_and_cover_every_task():
    tasks, shown = synthetic_tasks(120)
    conflict = batching.conflicts(tasks, shown)
    assert sum(map(len, conflict.values())) > 0
    schedule = batching.plan({"HP": (sorted(tasks), conflict), "HP0": (sorted(tasks), {})}, seed=20261205)
    batching.check(schedule, tasks, {"HP": conflict, "HP0": {t: set() for t in tasks}})
    assert {a for a, _ in schedule} == {"HP", "HP0"}
    assert max(len(b) for _, b in schedule) <= 20
    hp0 = [b for a, b in schedule if a == "HP0"]
    assert sorted(map(len, hp0))[-1] == 20 and sum(map(len, hp0)) == 120
    # deterministic, and the seed matters
    again = batching.plan({"HP": (sorted(tasks), conflict), "HP0": (sorted(tasks), {})}, seed=20261205)
    other = batching.plan({"HP": (sorted(tasks), conflict), "HP0": (sorted(tasks), {})}, seed=7)
    assert again == schedule and other != schedule


def test_an_unavoidable_conflict_runs_alone():
    tasks = {f"t{i}": {"target_id": f"m{i}", "as_of": 0} for i in range(25)}
    conflict = {t: {u for u in tasks if u != t} for t in tasks}  # everything conflicts with everything
    batches, solo = batching.assign(sorted(tasks), conflict, random.Random(0), 20)
    assert len(batches) == 2 and all(len(b) == 1 for b in batches)
    assert len(solo) == 23 and all(len(s) == 1 for s in solo)
    assert sorted(x for b in batches + solo for x in b) == sorted(tasks)


# ------------------------------------------------------------------ the runner with a scripted model
class Scripted:
    """Answers each batch from a script: ``reply(keys, call_number) -> status dict``. Records every prompt."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        keys = re.findall(r"^(k\d\d)$", prompt, re.M)
        out = self.reply(keys, len(self.prompts), prompt)
        return {"wall_seconds": 0.1, "tokens": {"input": 10, "output": 5}, **out}


def good(keys, p=0.4):
    return {"status": "reply", "raw_reply": json.dumps({k: p for k in keys})}


def build(tmp_path, n_tasks=45, call=None, **kw):
    ids = [f"t{i:03}" for i in range(n_tasks)]
    base = {t: 0.25 for t in ids}
    messages = {(a, t): f"{a} content {t}" for a in frozen.ARMS for t in ids}
    schedule = batching.plan({a: (ids, {}) for a in frozen.ARMS}, seed=5)
    paths = dict(journal=tmp_path / "attempts.jsonl", progress=tmp_path / "progress.json", done=tmp_path / "done.json",
                 predictions=tmp_path / "predictions.json")
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("say", lambda *a: None)
    return runner.Runner(schedule, messages, base, call, config={"test": 1}, **paths, **kw), schedule, ids


def test_runner_happy_path_hashes_predictions_before_any_truth(tmp_path):
    llm = Scripted(lambda keys, n, prompt: good(keys, 0.4))
    r, schedule, ids = build(tmp_path, call=llm)
    marker = r.run()
    assert len(llm.prompts) == len(schedule) == 6  # 3 batches per arm
    assert all(p.startswith(frozen.INTRO) for p in llm.prompts)
    assert marker["counts"] == {"HP": {"tasks": 45, "fallback": 0}, "HP0": {"tasks": 45, "fallback": 0}}
    preds = json.loads((tmp_path / "predictions.json").read_text())
    assert set(preds["arms"]["HP"]) == set(ids) and all(v["p"] == 0.4 for v in preds["arms"]["HP"].values())
    assert marker["predictions_sha256"] == runner.sha256_file(tmp_path / "predictions.json")
    assert marker["attempts_sha256"] == runner.sha256_file(tmp_path / "attempts.jsonl")
    # the runner has no way to read a truth: none of its modules imports the scorer or the scoring module
    for name in ("frozen", "parse", "batching", "runner", "contexts"):
        assert not any("kalshi_scorer" in n or n.endswith("scoring") for n in imported(PKG / f"{name}.py")), name


def test_keys_are_opaque_and_one_arm_per_call(tmp_path):
    llm = Scripted(lambda keys, n, prompt: good(keys))
    r, schedule, _ = build(tmp_path, call=llm)
    r.run()
    for prompt in llm.prompts:
        assert re.findall(r"^(k\d\d)$", prompt, re.M) == frozen.keys_for(len(re.findall(r"^k\d\d$", prompt, re.M)))
        arms = set(re.findall(r"^(HP0?) content", prompt, re.M))
        assert len(arms) == 1
        assert "t0" not in "".join(re.findall(r"^k\d\d$", prompt, re.M))


def test_one_reask_for_missing_keys_then_valid(tmp_path):
    def reply(keys, n, prompt):
        if n == 1:  # first call omits k03 and gives k05 an invalid value
            return {"status": "reply", "raw_reply": json.dumps({k: (2.0 if k == "k05" else 0.3) for k in keys if k != "k03"})}
        return good(keys, 0.6)

    llm = Scripted(reply)
    r, schedule, _ = build(tmp_path, n_tasks=20, call=llm)
    r.run()
    assert len(llm.prompts) == len(schedule) + 1
    second = llm.prompts[1] if "content" in llm.prompts[1] else ""
    # the re-ask holds only the missing keys, with their original keys
    reask = [p for p in llm.prompts if re.findall(r"^k\d\d$", p, re.M) == ["k03", "k05"]]
    assert len(reask) == 1
    preds = json.loads((tmp_path / "predictions.json").read_text())["arms"]
    first_arm = schedule[0][0]
    rows = {v["position"]: v["p"] for v in preds[first_arm].values()}
    assert rows[3] == 0.6 and rows[5] == 0.6 and rows[1] == 0.3


def test_base_rate_fallback_after_the_reask(tmp_path):
    def reply(keys, n, prompt):  # never gives k02 a valid number
        return {"status": "reply", "raw_reply": json.dumps({k: (5 if k == "k02" else 0.3) for k in keys})}

    llm = Scripted(reply)
    r, schedule, _ = build(tmp_path, n_tasks=20, call=llm)
    marker = r.run()
    assert len(llm.prompts) == 2 * len(schedule)  # one re-ask per call, never a second
    assert marker["counts"]["HP"]["fallback"] == 1 and marker["counts"]["HP0"]["fallback"] == 1
    preds = json.loads((tmp_path / "predictions.json").read_text())["arms"]
    fb = [v for v in preds["HP"].values() if v["fallback"]]
    assert len(fb) == 1 and fb[0]["p"] == 0.25 and fb[0]["position"] == 2


def test_usage_limit_sleeps_30_minutes_and_does_not_use_the_reask(tmp_path):
    slept = []

    def reply(keys, n, prompt):
        return {"status": "limit", "error": "usage limit reached"} if n in (1, 2) else good(keys)

    llm = Scripted(reply)
    r, schedule, _ = build(tmp_path, n_tasks=20, call=llm, sleep=slept.append)
    marker = r.run()
    assert slept == [1800, 1800] and marker["limits"] == 2
    assert len(llm.prompts) == len(schedule) + 2
    assert marker["counts"]["HP"]["fallback"] == 0


def test_errors_back_off_without_using_the_reask_and_then_stop(tmp_path):
    llm = Scripted(lambda keys, n, prompt: {"status": "error", "error": "boom"})
    slept = []
    r, _, _ = build(tmp_path, n_tasks=20, call=llm, sleep=slept.append)
    with pytest.raises(runner.Stop) as stop:
        r.run()
    assert stop.value.code == 1 and len(llm.prompts) == runner.ERRORS_MAX
    assert slept[:3] == [60, 120, 240]
    assert not (tmp_path / "done.json").exists()


def test_resume_repeats_nothing_that_finished(tmp_path):
    calls = {"n": 0}

    def crashing(keys, n, prompt):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt  # the worker dies in the middle of the third call
        return good(keys)

    r, schedule, _ = build(tmp_path, call=Scripted(crashing))
    with pytest.raises(KeyboardInterrupt):
        r.run()
    done_before = [x for x in runner.read_records(tmp_path / "attempts.jsonl") if x["kind"] == "batch_done"]
    assert len(done_before) == 2
    llm2 = Scripted(lambda keys, n, prompt: good(keys))
    r2, _, _ = build(tmp_path, call=llm2)
    marker = r2.run()
    assert len(llm2.prompts) == len(schedule) - 2
    assert marker["counts"]["HP"]["tasks"] == 45 and marker["counts"]["HP0"]["tasks"] == 45
    with pytest.raises(runner.Stop):  # a finished run is not started again
        build(tmp_path, call=llm2)[0].run()


def test_resume_keeps_valid_keys_of_a_half_finished_batch(tmp_path):
    state = {"n": 0}

    def reply(keys, n, prompt):
        state["n"] += 1
        if state["n"] == 1:  # first reply lacks k02; the worker dies before the re-ask
            return {"status": "reply", "raw_reply": json.dumps({k: 0.3 for k in keys if k != "k02"})}
        if state["n"] == 2:
            raise KeyboardInterrupt
        return good(keys, 0.7)

    r, _, _ = build(tmp_path, n_tasks=20, call=Scripted(reply))
    with pytest.raises(KeyboardInterrupt):
        r.run()
    llm2 = Scripted(lambda keys, n, prompt: good(keys, 0.7))
    r2, schedule, _ = build(tmp_path, n_tasks=20, call=llm2)
    r2.run()
    assert re.findall(r"^k\d\d$", llm2.prompts[0], re.M) == ["k02"]  # only the missing key is asked again
    first = json.loads((tmp_path / "predictions.json").read_text())["arms"][schedule[0][0]]
    assert sorted(v["p"] for v in first.values()).count(0.3) == 19


def test_journal_of_another_configuration_is_refused(tmp_path):
    r, _, _ = build(tmp_path, call=Scripted(lambda keys, n, prompt: good(keys)))
    r.run()
    (tmp_path / "done.json").unlink()
    r2, _, _ = build(tmp_path, call=Scripted(lambda keys, n, prompt: good(keys)))
    r2.config_sha = "other"
    with pytest.raises(runner.Stop):
        r2.run()


# ------------------------------------------------------------------ the scorer on synthetic truths
def synthetic_rows():
    mk = lambda tid, ev, stratum, date, v, crypto=False: {  # noqa: E731
        "task_id": tid, "target_id": "m" + tid, "event": ev, "stratum": stratum, "as_of": 0, "as_of_date": date,
        "crypto": crypto, "structure_class": "NONE", "v": {"p": v, "fallback": False}}
    return {"a": mk("a", "e1", "ladder", "2026-09-10", 0.5), "b": mk("b", "e1", "isolated", "2026-10-20", 0.2),
            "c": mk("c", "e2", "ladder", "2026-11-02", 0.3, True), "d": mk("d", "e2", "siblings", "2026-10-16", 0.1)}


BASE = {"ladder": 0.25, "isolated": 0.15, "siblings": 0.25, "hidden-event": 0.25}
TRUTH = {"a": 0.6, "b": 0.1, "c": 0.35, "d": 0.2}
HP = {"a": 0.5, "b": 0.05, "c": 0.4, "d": 0.3}
HP0 = {"a": 0.26, "b": 0.14, "c": 0.2, "d": 0.2}


def preds(hp=HP, hp0=HP0):
    return {"HP": {t: {"p": p, "fallback": False} for t, p in hp.items()},
            "HP0": {t: {"p": p, "fallback": False} for t, p in hp0.items()}}


def logit(p):
    return math.log(p / (1 - p))


def sigma(x):
    return 1 / (1 + math.exp(-x))


def kl_hand(y, q):
    return y * math.log(y / q) + (1 - y) * math.log((1 - y) / (1 - q))


def test_scorer_numbers_match_a_hand_calculation():
    rows = synthetic_rows()
    out = scoring.analyse(rows, preds(), BASE, TRUTH, sealed={"a": True, "b": False, "c": False, "d": True})
    ids = ["a", "b", "c", "d"]
    stratum = {t: rows[t]["stratum"] for t in ids}
    q = {t: sigma(0.56 * logit(HP[t]) + 0.44 * logit(BASE[stratum[t]])) for t in ids}
    q0 = {t: sigma(0.55 * logit(HP0[t]) + 0.45 * logit(BASE[stratum[t]])) for t in ids}
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    kb = {t: kl_hand(TRUTH[t], BASE[stratum[t]]) for t in ids}
    kv = {t: kl_hand(TRUTH[t], rows[t]["v"]["p"]) for t in ids}
    kq = {t: kl_hand(TRUTH[t], q[t]) for t in ids}
    kq0 = {t: kl_hand(TRUTH[t], q0[t]) for t in ids}
    assert out["n_tasks"] == 4 and out["n_events"] == 2
    assert out["mean_kl"]["B"] == pytest.approx(mean(kb.values()), abs=1e-9)
    assert out["mean_kl"]["HP_shrunk"] == pytest.approx(mean(kq.values()), abs=1e-9)
    assert out["G1"]["mean"] == pytest.approx(mean([kb[t] - kq[t] for t in ids]), abs=1e-9)
    assert out["G2"]["mean"] == pytest.approx(mean([kv[t] - kq[t] for t in ids]), abs=1e-9)
    assert out["secondary"]["HP0_shrunk_minus_HP_shrunk"]["mean"] == pytest.approx(
        mean([kq0[t] - kq[t] for t in ids]), abs=1e-9)
    assert out["G1"]["lo"] <= out["G1"]["mean"] <= out["G1"]["hi"]
    # event-clustered bootstrap: two events, so draws can only take the event means or their mix
    ev = {"e1": ["a", "b"], "e2": ["c", "d"]}
    ev_means = [mean([kb[t] - kq[t] for t in ts]) for ts in ev.values()]
    assert min(ev_means) - 1e-12 <= out["G1"]["lo"] and out["G1"]["hi"] <= max(ev_means) + 1e-12
    # direction on moved tasks (|p - b| >= 0.02): HP0 moves a (+0.01: not moved), b (-0.01: not), c (-0.05), d (-0.05)
    assert out["direction"]["HP0"]["moved"] == 2
    # c moves down (0.25 -> 0.20) but truth is above b: wrong; d moves down and truth is below b: right
    assert out["direction"]["HP0"]["rate"] == 0.5
    assert out["direction"]["HP"]["moved"] == 4  # a -0.0 is 0.25 -> 0.5 (+0.25), b -0.10, c +0.15, d +0.05
    right = [(HP["a"] - 0.25) * (0.6 - 0.25) > 0, (HP["b"] - 0.15) * (0.1 - 0.15) > 0,
             (HP["c"] - 0.25) * (0.35 - 0.25) > 0, (HP["d"] - 0.25) * (0.2 - 0.25) > 0]
    assert out["direction"]["HP"]["rate"] == sum(right) / 4
    # M3: late window is as-of >= 2026-10-15: b, c, d
    late = [kb[t] - kq[t] for t in ("b", "c", "d")]
    assert out["memory"]["M3_G1_late_mean"] == pytest.approx(mean(late), abs=1e-9)
    assert out["memory"]["M3_late_tasks"] == 3
    # slices
    assert out["slices"]["crypto"]["crypto"]["n"] == 1 and out["slices"]["crypto"]["no crypto"]["n"] == 3
    assert out["slices"]["without_crypto_all"]["n"] == 3
    assert out["slices"]["sealed_vs_settled"]["sealed"]["n"] == 2
    assert out["slices"]["stratum"]["ladder"]["n"] == 2
    assert out["reading_before_M1"] in ("confirmed: Haiku 5.5 extracts clue signal zero-shot",
                                        "not confirmed; the exploratory Haiku result does not replicate",
                                        "confounded: possible memory; only the HP-vs-HP0 increment is interpretable")
    assert "reading" not in out  # the final reading needs M1 (D-67e)


def test_fallbacks_over_10_percent_make_it_inconclusive():
    p = preds()
    p["HP"]["a"] = {"p": 0.25, "fallback": True}
    out = scoring.analyse(synthetic_rows(), p, BASE, TRUTH)
    assert out["fallback"]["HP"]["rate"] == 0.25 and out["reading_before_M1"] == "inconclusive: fallbacks"


def test_shrunk_fallback_is_the_base_rate():
    p = preds()
    p["HP"]["a"] = {"p": 0.25, "fallback": True}
    assert scoring.shrink_prob(0.25, 0.25, 0.56, "logit") == pytest.approx(0.25)


def finished_run(tmp_path):
    r, _, _ = build(tmp_path, call=Scripted(lambda keys, n, prompt: good(keys)))
    return r.run()


def test_scorer_refuses_without_the_done_marker(tmp_path):
    (tmp_path / "predictions.json").write_text("{}")
    with pytest.raises(scoring.ScoringRefused, match="no done marker"):
        scoring.require_done(tmp_path / "done.json", tmp_path / "predictions.json")


def test_scorer_refuses_predictions_that_changed_after_the_run(tmp_path):
    finished_run(tmp_path)
    assert scoring.require_done(tmp_path / "done.json", tmp_path / "predictions.json")["batches"] == 6
    with open(tmp_path / "predictions.json", "a") as f:
        f.write(" ")
    with pytest.raises(scoring.ScoringRefused, match="differs"):
        scoring.require_done(tmp_path / "done.json", tmp_path / "predictions.json")


def test_one_look_guard(tmp_path):
    marker = finished_run(tmp_path)
    scoring.claim_one_look(tmp_path / "scored.json", marker)
    with pytest.raises(scoring.ScoringRefused, match="one look"):
        scoring.claim_one_look(tmp_path / "scored.json", marker)


# ------------------------------------------------------------------ the committed inputs (no database)
CONFIRM = ROOT / "eval" / "signal_confirm"


def sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def test_committed_inputs_agree_with_each_other():
    cohort = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    contexts = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))
    tasks = json.loads((CONFIRM / "tasks.json").read_text(encoding="utf-8"))
    assert cohort["tasks_sha256"] == sha(CONFIRM / "tasks.json") == contexts["tasks_sha256"]
    assert contexts["cohort_sha256"] == sha(CONFIRM / "cohort.json")
    assert contexts["labels_merged_sha256"] == sha(CONFIRM / "labels_merged.json")
    assert set(contexts["rows"]) == {t["task_id"] for t in tasks["tasks"]}
    assert len(contexts["rows"]) == 869
    dropped = {d["market"] for d in cohort["parameters"]["dropped_tasks_d64a"]}
    assert len(dropped) == 3 and not any(r["target_id"] in dropped and r["as_of_date"] in
                                         {d["as_of"] for d in cohort["parameters"]["dropped_tasks_d64a"]}
                                         for r in contexts["rows"].values())


def test_contexts_show_clues_only_and_no_key():
    contexts = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))["rows"]
    merged = json.loads((CONFIRM / "labels_merged.json").read_text(encoding="utf-8"))
    shown = 0
    for tid, row in contexts.items():
        said = {c["id"]: c for c in merged["contexts"][tid]["candidates"]}
        removed = {k["id"] for k in merged["contexts"][tid]["removed_keys"]}
        for c in row["clues"]:
            assert said[c["id"]]["label"] == "CLUE" and said[c["id"]]["strength"] == c["strength"]
            assert c["id"] not in removed and c["id"] != row["target_id"]
            shown += 1
        assert len(row["clues"]) == sum(c["label"] == "CLUE" for c in said.values())
        assert set(row) >= {"question", "as_of_date", "stratum", "event", "v"} and "truth" not in row
    assert shown == sum(len(r["clues"]) for r in contexts.values()) > 8000


def test_real_schedule_has_no_leaking_call():
    from implied.confirm import plan

    rows = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))["rows"]
    fit = json.loads((CONFIRM / "b_fit.json").read_text(encoding="utf-8"))
    assert set(fit["b"]) == {"ladder", "siblings", "isolated", "hidden-event"}
    schedule, messages, base, conflicts = plan.build(rows, fit["b"])  # plan.build runs batching.check
    assert sum(len(b) for a, b in schedule if a == "HP") == 869 == sum(len(b) for a, b in schedule if a == "HP0")
    assert sum(bool(v) for v in conflicts["HP"].values()) > 0 and not any(conflicts["HP0"].values())
    # a prompt per task, HP0 without clues, no market id or truth in any message
    for (arm, tid), text in messages.items():
        assert ("clues" in text) == (arm == "HP") and "kalshi:" not in text
        assert text.startswith("Reference point:")


def imported(path):
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or "", *(f"{node.module}.{a.name}" for a in node.names), *("." * node.level + a.name for a in node.names)}
    return names


def test_only_the_scoring_module_imports_the_scorer():
    for path in PKG.glob("*.py"):
        names = imported(path)
        if path.name != "scoring.py":
            assert not any("kalshi_scorer" in n or n.endswith("scoring") for n in names), path.name
    assert any("kalshi_scorer" in n for n in imported(PKG / "scoring.py"))
