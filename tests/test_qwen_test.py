"""Prompt 29: the Qwen cohort test's probe logic, TUNE selection rule, freeze guards, forecast and analysis.

Synthetic data and scripted predictors only: no model, no GPU, no database, no cohort truth. The cohort files are
read only for their hashes and event lists (exclusion checks)."""

import ast
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from implied.confirm import scoring
from implied.eval import memory_probe as mp
from implied.forecaster import exclusions
from implied.qwen_test import analysis as A, cohort as C, probe as P, select as S

ROOT = Path(__file__).resolve().parents[1]
SETS = ROOT / "eval" / "signal_confirm" / "memory_probe_sets.json"
CONFIRM = ROOT / "eval" / "signal_confirm"


def script(name):
    spec = importlib.util.spec_from_file_location(f"qwen_{name}", ROOT / "scripts" / "qwen_test" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ probe: environment, sets, rows, scoring
@pytest.mark.parametrize("env", [{}, {"CUDA_VISIBLE_DEVICES": ""}, {"CUDA_VISIBLE_DEVICES": "  "}])
def test_probe_refuses_without_an_explicit_device_choice(env):
    with pytest.raises(P.ProbeRefused, match="CUDA_VISIBLE_DEVICES"):
        P.require_explicit_cuda_env(env)


def test_probe_accepts_an_explicit_device_choice():
    assert P.require_explicit_cuda_env({"CUDA_VISIBLE_DEVICES": "-1"}) == "-1"
    assert P.require_explicit_cuda_env({"CUDA_VISIBLE_DEVICES": "0"}) == "0"


def test_frozen_probe_sets_load_and_pass_the_d54_guard():
    assert P.sha256_file(SETS) == P.SETS_SHA256
    sets = P.load_sets(SETS)
    assert {n: len(v) for n, v in sets.items()} == {"post_cutoff": 60, "positive_control": 60}
    for items in sets.values():
        assert all(set(it) == {"id", "event", "question", "deadline", "key"} for it in items)  # no outcome field
        assert [it["id"] for it in items] == sorted(it["id"] for it in items)
        exclusions.check_events([it["event"] for it in items], "qwen probe sets")  # raises if listed
        exclusions.check_ids([it["id"] for it in items], "qwen probe sets")
    # the keys are those of the Haiku probe runner
    body = json.loads(SETS.read_text(encoding="utf-8"))
    keys = mp.opaque_keys([r["id"] for r in body["sets"]["post_cutoff"]], mp.SEED)
    assert {it["key"]: it["id"] for it in sets["post_cutoff"]} == keys


def test_probe_refuses_other_sets(tmp_path):
    other = tmp_path / "sets.json"
    other.write_bytes(SETS.read_bytes() + b" ")
    with pytest.raises(P.ProbeRefused, match="frozen"):
        P.load_sets(other)


def test_item_message_shows_question_and_deadline_only():
    m = P.item_message("Will X happen?", "2026-10-31")
    assert m == "Question: Will X happen?\nStated deadline: 2026-10-31\nDid this question resolve YES? Answer Yes or No."


def fake_sets(n=12):
    return {name: [{"id": f"kalshi:{name[:4].upper()}-{i:02}", "event": f"EV{name[:4]}{i:02}", "question": f"Q{i}?",
                    "deadline": "2026-10-01", "key": f"k{i + 1:02}"} for i in range(n)] for name in P.ORDER}


def synthetic_sets_file(tmp_path, sets):
    body = {"sets": {n: [{k: it[k] for k in ("id", "event", "question", "deadline")} for it in items]
                     for n, items in sets.items()}}
    path = tmp_path / "sets.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def run_fake(tmp_path, preds, label="base", meta=None):
    sets = fake_sets()
    sets_file = synthetic_sets_file(tmp_path, sets)
    it = iter(preds)
    rows = P.probe_rows(sets, lambda msgs: [next(it) for _ in msgs])
    P.write_run(tmp_path / label, rows, sets_file=sets_file, meta={"label": label, "test_sets": True, **(meta or {})})
    return rows


def test_probe_run_scores_with_the_haiku_scorer(tmp_path):
    ps = [i / 30 for i in range(24)]
    rows = run_fake(tmp_path, ps)
    outcomes = {r["id"]: int(i % 12 >= 6) for i, r in enumerate(rows)}
    result, got = P.score_run(tmp_path / "base", outcomes.get)
    by = {}
    for r in rows:
        by.setdefault(r["set"], []).append({"id": r["id"], "p": r["p"], "fallback": False, "key": r["key"]})
    ref = mp.score_sets(by, outcomes)
    assert result["sets"] == ref["sets"] and result["flag"] == ref["flag"]
    assert result["sets"]["post_cutoff"]["auc"] == 1.0 and result["flag"] is True  # perfect ranking flags
    assert got == outcomes and "qwen_note" in result


def test_probe_run_refuses_overwrite_and_changed_predictions(tmp_path):
    run_fake(tmp_path, [0.5] * 24)
    with pytest.raises(P.ProbeRefused, match="finished"):
        run_fake(tmp_path, [0.5] * 24)
    with open(tmp_path / "base" / "predictions.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(P.ProbeRefused, match="differs"):
        P.score_run(tmp_path / "base", lambda _: 1)


def test_probe_scoring_refuses_unfinished_runs(tmp_path):
    with pytest.raises(P.ProbeRefused, match="not finished"):
        P.score_run(tmp_path / "nothing", lambda _: 1)


def test_outcomes_are_read_only_after_the_predictions(tmp_path):
    asked = []

    def outcome(i):
        assert (tmp_path / "base" / "done.json").exists()
        asked.append(i)
        return 1

    run_fake(tmp_path, [0.5] * 24)
    P.score_run(tmp_path / "base", outcome)
    assert len(asked) == 24


def test_paired_auc_difference():
    y = [0, 1] * 10
    p = [0.1 + 0.04 * i for i in range(20)]
    same = P.paired_auc_difference(p, p, y)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0
    flipped = P.paired_auc_difference(p, [1 - x for x in p], y)
    assert flipped["diff"] == pytest.approx(mp.auc(p, y) - mp.auc([1 - x for x in p], y))
    assert flipped["lo"] <= flipped["diff"] <= flipped["hi"]
    assert P.paired_auc_difference(p, p, [1] * 20)["diff"] is None


def test_compare_runs_and_train_overlap(tmp_path):
    rows = run_fake(tmp_path, [i / 30 for i in range(24)], "base")
    run_fake(tmp_path, [0.5] * 24, "adapter_x", {"adapter_sha256": "ab" * 32})
    outcomes = {r["id"]: int(i % 12 >= 6) for i, r in enumerate(rows)}
    cmp = P.compare_runs(tmp_path / "adapter_x", tmp_path / "base", outcomes)
    assert cmp["post_cutoff"]["diff"] == pytest.approx(0.5 - 1.0)
    with pytest.raises(P.ProbeRefused, match="not a base-model run"):
        P.compare_runs(tmp_path / "base", tmp_path / "adapter_x", outcomes)
    train = {rows[0]["event"], rows[1]["event"]}
    res, _ = P.score_run(tmp_path / "base", outcomes.get, train_events=train)
    ov = res["train_overlap_descriptive"]
    assert ov["post_cutoff"]["in_train"] == 2 and ov["positive_control"]["in_train"] == 0
    assert ov["post_cutoff"]["scored"] == 10


# ------------------------------------------------------------------ TUNE selection
def candidates(status="registered"):
    caps = {"max_clues": 40, "question_chars": 160, "target_chars": 300}
    return {"status": status, "max_configs": 6, "tie_margin": 0.005, "candidates": [
        {"id": "C1", "model": "Qwen/Qwen3-1.7B", "params_b": 1.7, "target_mode": "soft", "polymarket_train": False,
         "caps": caps},
        {"id": "C2", "model": "Qwen/Qwen3-1.7B", "params_b": 1.7, "target_mode": "text", "polymarket_train": False,
         "caps": caps},
        {"id": "C4", "model": "Qwen/Qwen3-4B-Instruct-2507", "params_b": 4.0, "target_mode": "soft",
         "polymarket_train": False, "caps": caps}]}


TUNE_EVENTS = [f"KXTUNE-{i:03}" for i in range(5)]


def entry(cid, gain, model="Qwen--Qwen3-1.7B", mode="soft", v12=0.01, sens_gain=None, sens_v12=None, **kw):
    e = {"candidate_id": cid, "status": "evaluated", "lambda_source": "train_oof", "tune_rows_sha256": "t" * 64,
         "tune_events": TUNE_EVENTS, "lambda_fit_q0": {"lam": 0.4},
         "run_manifest": {"adapter_sha256": cid.lower() * 32, "head_sha256": "h" * 64, "config_sha256": "c" * 64,
                          "data_sha256": "d" * 64, "config": {"model_path": f"E:/hf/models--{model}/snapshots/x",
                                                              "target_mode": mode, "target_source": "realised_t7",
                                                              "fold": -1, "max_prompt_tokens": 4096}},
         "report": {"lambda_fit": {"lam": 0.5, "mean_kl": 0.1, "n": 100},
                    "tune": {"n": 20, "events": 5, "vs_B": {"mean": gain, "lo": gain - 0.02, "hi": gain + 0.02},
                             "vs_v1.2": {"mean": v12, "lo": -0.01, "hi": 0.03}, "mean_kl": {"q": 0.1}},
                    "sensitivity (D-74)": {"rule": "frozen d74_rule.py", "excluded_tasks": 2,
                                           "excluded_by": {"fed": 1, "count": 1},
                                           "result": {"n": 18, "events": 5,
                                                      "vs_B": {"mean": gain if sens_gain is None else sens_gain},
                                                      "vs_v1.2": {"mean": v12 if sens_v12 is None else sens_v12}}}}}
    e.update(kw)
    return e


def test_selection_picks_the_best_tune_gain():
    res = S.select(candidates(), [entry("C1", 0.010), entry("C2", 0.020, mode="text"),
                                  entry("C4", 0.030, model="Qwen--Qwen3-4B-Instruct-2507")])
    assert res["selected"] == "C4" and res["status"] == "SELECTED"
    fb = res["freeze_block"]
    assert fb["adapter_sha256"] == "c4" * 32 and fb["lambda_Q"] == 0.5 and fb["lambda_Q0"] == 0.5  # D-73.2
    assert res["lambda_Q0_oof_descriptive"] == 0.4 and res["futility (D-73.4)"]["passes"] is True
    assert res["spend_cohort_look_recommended"] is True and res["no_entry"] == []


def test_tie_goes_to_the_smaller_model_then_soft():
    res = S.select(candidates(), [entry("C1", 0.026), entry("C2", 0.027, mode="text"),
                                  entry("C4", 0.030, model="Qwen--Qwen3-4B-Instruct-2507")])
    assert sorted(res["tied_with_leader"]) == ["C1", "C2", "C4"] and res["selected"] == "C1"
    res = S.select(candidates(), [entry("C1", 0.010), entry("C2", 0.027, mode="text"),
                                  entry("C4", 0.030, model="Qwen--Qwen3-4B-Instruct-2507")])
    assert res["selected"] == "C2"


def test_not_run_candidates_are_reported_and_look_recommendation():
    res = S.select(candidates(), [entry("C1", 0.01, v12=-0.002),
                                  {"candidate_id": "C4", "status": "not_run", "reason": "VRAM"}])
    assert res["selected"] == "C1" and res["not_run"] == [{"id": "C4", "reason": "VRAM"}] and res["no_entry"] == ["C2"]
    assert res["spend_cohort_look_recommended"] is False


@pytest.mark.parametrize("bad, match", [
    (dict(candidate_id="C9"), "not a registered"),
    (dict(lambda_source="tune"), "out-of-fold"),
    (dict(tune_events=[]), "event list"),
])
def test_selection_refusals(bad, match):
    with pytest.raises(S.SelectionRefused, match=match):
        S.select(candidates(), [entry("C1", 0.01, **bad)])


def test_selection_refuses_teacher_targets_fold_models_and_wrong_models():
    e = entry("C1", 0.01)
    e["run_manifest"]["config"]["target_source"] = "teacher:claude-haiku-5-5"
    with pytest.raises(S.SelectionRefused, match="ablation"):
        S.select(candidates(), [e])
    e = entry("C1", 0.01)
    e["run_manifest"]["config"]["fold"] = 1
    with pytest.raises(S.SelectionRefused, match="fold model"):
        S.select(candidates(), [e])
    with pytest.raises(S.SelectionRefused, match="registered"):
        S.select(candidates(), [entry("C1", 0.01, model="Qwen--Qwen3-4B-Instruct-2507")])
    with pytest.raises(S.SelectionRefused, match="target_mode"):
        S.select(candidates(), [entry("C1", 0.01, mode="text")])


def test_selection_refuses_different_tune_sets_and_too_many_candidates():
    with pytest.raises(S.SelectionRefused, match="different TUNE"):
        S.select(candidates(), [entry("C1", 0.01), entry("C2", 0.02, mode="text", tune_rows_sha256="u" * 64)])
    many = candidates()
    many["candidates"] = [dict(many["candidates"][0], id=f"C{i}") for i in range(6)]  # D-73: max 5 (C6 removed)
    with pytest.raises(S.SelectionRefused, match="at most 5"):
        S.load_candidates(many)


def test_selection_refuses_excluded_and_cohort_events():
    listed = sorted(exclusions.load_exclusions().kalshi_events)[0]
    with pytest.raises(exclusions.ExcludedEventError):
        S.select(candidates(), [entry("C1", 0.01, tune_events=TUNE_EVENTS[:4] + [listed])])
    with pytest.raises(S.SelectionRefused, match="cohort"):
        S.select(candidates(), [entry("C1", 0.01)], cohort_events={TUNE_EVENTS[0]})


def test_draft_candidate_list_needs_allow_draft():
    with pytest.raises(S.SelectionRefused, match="registered"):
        S.load_candidates(candidates("draft"))
    res = S.select(S.load_candidates(candidates("draft"), allow_draft=True), [entry("C1", 0.01)])
    assert res["status"].startswith("DRAFT")


def test_committed_candidate_list_is_valid_and_matches_the_code():
    body = S.load_candidates(ROOT / "eval" / "qwen_test" / "candidates.json", allow_draft=True)
    assert len(body["candidates"]) <= S.MAX_CONFIGS and body["tie_margin"] == S.TIE_MARGIN
    c1 = body["candidates"][0]
    assert c1["id"] == "C1" and c1["caps"] == {"max_clues": C.D.MAX_CLUES, "question_chars": C.D.QUESTION_CHARS,
                                               "target_chars": C.D.TARGET_CHARS}


def test_select_script(tmp_path):
    mod = script("select_on_tune")
    cands = tmp_path / "c.json"
    cands.write_text(json.dumps(candidates()), encoding="utf-8")
    e = tmp_path / "e1.json"
    e.write_text(json.dumps(entry("C1", 0.01)), encoding="utf-8")
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({"events": [{"event": "KXOTHER"}]}), encoding="utf-8")
    out = tmp_path / "sel.json"
    assert mod.main(["--entries", str(e), "--candidates", str(cands), "--out", str(out)], cohort_path=cohort) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["selected"] == "C1"
    cohort.write_text(json.dumps({"events": [{"event": TUNE_EVENTS[0]}]}), encoding="utf-8")
    assert mod.main(["--entries", str(e), "--candidates", str(cands)], cohort_path=cohort) == 2


# ------------------------------------------------------------------ freeze, messages, forecast
def freeze_block(**kw):
    f = {"candidate_id": "C1", "model": "Qwen/Qwen3-1.7B", "target_mode": "soft", "adapter_sha256": "a" * 64,
         "head_sha256": "b" * 64, "config_sha256": "c" * 64, "data_sha256": "d" * 64, "lambda_Q": 0.6,
         "lambda_Q0": 0.5, "max_prompt_tokens": 4096,
         "caps": {"max_clues": 40, "question_chars": 160, "target_chars": 300},
         "contexts_sha256": C.CONTEXTS_SHA256, "b_fit_sha256": C.B_FIT_SHA256, "probe_sets_sha256": P.SETS_SHA256,
         "q0_construction": "hp_message_empty_clues"}
    f.update(kw)
    return f


def freeze_text(f):
    return "# QWEN_KALSHI_FREEZE\n\nText.\n\n```json qwen-freeze\n" + json.dumps(f, indent=1) + "\n```\n"


def test_parse_freeze():
    assert C.parse_freeze(freeze_text(freeze_block()))["lambda_Q"] == 0.6
    with pytest.raises(C.CohortRefused, match="lacks"):
        C.parse_freeze(freeze_text(freeze_block(lambda_Q0=None)))
    with pytest.raises(C.CohortRefused, match="exactly one"):
        C.parse_freeze("no block")
    with pytest.raises(C.CohortRefused, match="outside"):
        C.parse_freeze(freeze_text(freeze_block(lambda_Q=1.5)))
    assert C.parse_freeze(freeze_text(freeze_block(target_mode="text", head_sha256=None)))["head_sha256"] is None


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def repo_with_freeze(tmp_path, f=None, alone=True):
    root = tmp_path / "repo"
    (root / "docs" / "build").mkdir(parents=True)
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@example.invalid")
    git(root, "config", "user.name", "t")
    (root / "other.txt").write_text("x")
    git(root, "add", "other.txt")
    git(root, "commit", "-q", "-m", "base")
    (root / C.FREEZE_PATH).write_text(freeze_text(f or freeze_block()), encoding="utf-8")
    git(root, "add", C.FREEZE_PATH)
    if not alone:
        (root / "other.txt").write_text("y")
        git(root, "add", "other.txt")
    git(root, "commit", "-q", "-m", "freeze")
    return root


def test_freeze_commit_alone_and_unchanged(tmp_path):
    root = repo_with_freeze(tmp_path)
    assert len(C.freeze_commit(root)) == 40
    (root / C.FREEZE_PATH).write_text("changed", encoding="utf-8")
    with pytest.raises(C.CohortRefused, match="differs"):
        C.freeze_commit(root)


def test_freeze_commit_refuses_a_shared_commit_and_a_missing_freeze(tmp_path):
    with pytest.raises(C.CohortRefused, match="on its own"):
        C.freeze_commit(repo_with_freeze(tmp_path / "a", alone=False))
    root = tmp_path / "empty"
    root.mkdir()
    with pytest.raises(C.CohortRefused, match="does not exist"):
        C.freeze_commit(root)


def test_committed_inputs_have_the_final_table_hashes():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()  # noqa: E731
    assert sha(CONFIRM / "contexts.json") == C.CONTEXTS_SHA256
    assert sha(CONFIRM / "b_fit.json") == C.B_FIT_SHA256
    C.check_inputs(freeze_block(), CONFIRM / "contexts.json", CONFIRM / "b_fit.json")
    with pytest.raises(C.CohortRefused, match="contexts.json"):
        C.check_inputs(freeze_block(contexts_sha256="0" * 64), CONFIRM / "contexts.json", CONFIRM / "b_fit.json")


def adapter_dir(tmp_path, adapter=b"adapter", head=b"head"):
    d = tmp_path / "adapter"
    d.mkdir(exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(adapter)
    (d / "head.pt").write_bytes(head)
    return d


def hx(b):
    return hashlib.sha256(b).hexdigest()


def test_check_adapter_and_caps(tmp_path):
    d = adapter_dir(tmp_path)
    f = freeze_block(adapter_sha256=hx(b"adapter"), head_sha256=hx(b"head"))
    assert C.check_adapter(d, f, {"config_sha256": "c" * 64, "config": {"target_mode": "soft"}})
    with pytest.raises(C.CohortRefused, match="head_sha256"):
        C.check_adapter(d, freeze_block(adapter_sha256=hx(b"adapter")))
    with pytest.raises(C.CohortRefused, match="config hash"):
        C.check_adapter(d, f, {"config_sha256": "e" * 64, "config": {"target_mode": "soft"}})
    C.check_caps(f)
    with pytest.raises(C.CohortRefused, match="caps"):
        C.check_caps(freeze_block(caps={"max_clues": 20, "question_chars": 160, "target_chars": 300}))


def ctx_rows(n=6):
    return {f"t{i}": {"task_id": f"t{i}", "event": f"e{i // 2}", "stratum": ["ladder", "isolated", "siblings"][i % 3],
                      "question": f"Will thing {i} happen?", "as_of_date": "2026-10-01",
                      "clues": [] if i == 0 else [{"id": f"kalshi:X{i}-{j}", "question": f"Clue {j}?", "price": 0.3,
                                                   "strength": 0.1 * j} for j in range(3 if i < 5 else 45)]}
            for i in range(n)}


BASE = {"ladder": 0.377183, "isolated": 0.293825, "siblings": 0.38288, "hidden-event": 0.37575}


def test_q_and_q0_messages_differ_only_by_the_clues():
    row = ctx_rows()["t1"]
    q, q0 = C.q_message(row, 0.3), C.q0_message(row, 0.3)
    head_q, json_q = q.split("\n\n", 1)
    head_q0, json_q0 = q0.split("\n\n", 1)
    assert head_q == head_q0
    a, b = json.loads(json_q), json.loads(json_q0)
    assert b["clues"] == [] and len(a["clues"]) == 3 and {k: v for k, v in a.items() if k != "clues"} == \
        {k: v for k, v in b.items() if k != "clues"}
    # a no-clue task's Q message is its Q0 message
    row0 = ctx_rows()["t0"]
    assert C.q_message(row0, 0.3) == C.q0_message(row0, 0.3)


def test_forecast_covers_every_task_in_both_arms():
    rows = ctx_rows()
    seen = []

    def predict(rs):
        seen.append(rs)
        return [{"task_id": r["task_id"], "p": 0.4, "fallback": False} for r in rs]

    body = C.forecast(rows, BASE, predict)
    assert set(body["arms"]) == {"Q", "Q0"} and all(len(v) == 6 for v in body["arms"].values())
    assert body["caps_descriptive"] == {"tasks": 6, "tasks_with_clues_cut": 1, "tasks_with_question_cut": 0,
                                        "tasks_without_clues": 1}
    assert all('"clues":[]' in r["prompt"] for r in seen[1])
    assert seen[0][1]["b"] == BASE["isolated"]
    with pytest.raises(C.CohortRefused, match="cover"):
        C.forecast(rows, BASE, lambda rs: [{"task_id": r["task_id"], "p": 0.4, "fallback": False} for r in rs[1:]])
    with pytest.raises(C.CohortRefused, match="outside"):
        C.forecast(rows, BASE, lambda rs: [{"task_id": r["task_id"], "p": 1.0, "fallback": False} for r in rs])


def forecast_setup(tmp_path, monkeypatch):
    mod = script("forecast_cohort")
    confirm = tmp_path / "confirm"
    confirm.mkdir()
    (confirm / "contexts.json").write_text(json.dumps({"rows": ctx_rows()}), encoding="utf-8")
    (confirm / "b_fit.json").write_text(json.dumps({"b": BASE}), encoding="utf-8")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()  # noqa: E731
    monkeypatch.setattr(C, "CONTEXTS_SHA256", sha(confirm / "contexts.json"))
    monkeypatch.setattr(C, "B_FIT_SHA256", sha(confirm / "b_fit.json"))
    d = adapter_dir(tmp_path)
    (d / "run_manifest.json").write_text(json.dumps({"config_sha256": "c" * 64, "adapter_sha256": hx(b"adapter"), "config": {
        "target_mode": "soft", "max_prompt_tokens": 4096}}), encoding="utf-8")
    f = freeze_block(adapter_sha256=hx(b"adapter"), head_sha256=hx(b"head"), contexts_sha256=C.CONTEXTS_SHA256,
                     b_fit_sha256=C.B_FIT_SHA256)
    root = repo_with_freeze(tmp_path, f)
    paths = dict(root=root, done=tmp_path / "done.json", guard=tmp_path / "scored.json",
                 predictions=tmp_path / "runs" / "predictions.json", confirm=confirm)
    factory = lambda adir, man: (lambda rs: [{"task_id": r["task_id"], "p": 0.3, "fallback": False}  # noqa: E731
                                             for r in rs])
    return mod, d, paths, factory


def test_forecast_script_end_to_end_hashes_predictions(tmp_path, monkeypatch):
    mod, d, paths, factory = forecast_setup(tmp_path, monkeypatch)
    marker = mod.run(d, **paths, predict_factory=factory, environ={"CUDA_VISIBLE_DEVICES": "-1"})
    assert marker["predictions_sha256"] == P.sha256_file(paths["predictions"])
    assert scoring.require_done(paths["done"], paths["predictions"])["candidate_id"] == "C1"
    with pytest.raises(C.CohortRefused, match="has run"):
        mod.run(d, **paths, predict_factory=factory, environ={"CUDA_VISIBLE_DEVICES": "-1"})


def test_forecast_script_refusals(tmp_path, monkeypatch):
    mod, d, paths, factory = forecast_setup(tmp_path, monkeypatch)
    calls = []
    counting = lambda a, m: calls.append(1) or factory(a, m)  # noqa: E731
    with pytest.raises(P.ProbeRefused):
        mod.run(d, **paths, predict_factory=counting, environ={})
    paths["guard"].write_text("{}")
    with pytest.raises(C.CohortRefused, match="has run"):
        mod.run(d, **paths, predict_factory=counting, environ={"CUDA_VISIBLE_DEVICES": "-1"})
    paths["guard"].unlink()
    (d / "head.pt").write_bytes(b"another head")
    with pytest.raises(C.CohortRefused, match="head_sha256"):
        mod.run(d, **paths, predict_factory=counting, environ={"CUDA_VISIBLE_DEVICES": "-1"})
    (d / "head.pt").write_bytes(b"head")
    (paths["root"] / C.FREEZE_PATH).write_text("edited", encoding="utf-8")
    with pytest.raises(C.CohortRefused, match="differs"):
        mod.run(d, **paths, predict_factory=counting, environ={"CUDA_VISIBLE_DEVICES": "-1"})
    assert calls == [] and not paths["done"].exists()


# ------------------------------------------------------------------ the analysis
def synthetic():
    mk = lambda tid, ev, stratum, date, v, crypto=False: {  # noqa: E731
        "task_id": tid, "target_id": "m" + tid, "event": ev, "stratum": stratum, "as_of": 0, "as_of_date": date,
        "crypto": crypto, "structure_class": "NONE", "v": {"p": v, "fallback": False}}
    rows = {"a": mk("a", "e1", "ladder", "2026-09-10", 0.5), "b": mk("b", "e1", "isolated", "2026-10-20", 0.2),
            "c": mk("c", "e2", "ladder", "2026-11-02", 0.3, True), "d": mk("d", "e2", "siblings", "2026-10-16", 0.1)}
    base = {"ladder": 0.25, "isolated": 0.15, "siblings": 0.25, "hidden-event": 0.25}
    truth = {"a": 0.6, "b": 0.1, "c": 0.35, "d": 0.2}
    q = {"a": 0.5, "b": 0.05, "c": 0.4, "d": 0.3}
    q0 = {"a": 0.26, "b": 0.14, "c": 0.2, "d": 0.2}
    arm = lambda d: {t: {"p": p, "fallback": False} for t, p in d.items()}  # noqa: E731
    return rows, {"Q": arm(q), "Q0": arm(q0)}, base, truth


def test_analysis_is_the_confirmations_with_renamed_arms():
    rows, preds, base, truth = synthetic()
    kw = dict(sealed={"a": True, "b": False, "c": False, "d": True}, pm_base=scoring.PM_TRAIN_B,
              clusters={"e1": "s1", "e2": "s1"})
    ours = A.analyse_qwen(rows, preds, base, truth, {"Q": 0.56, "Q0": 0.55}, **kw)
    ref = scoring.analyse(rows, {"HP": preds["Q"], "HP0": preds["Q0"]}, base, truth, **kw)
    for k in ("reading_before_M1", "reading_note", "lambdas"):
        ours.pop(k)
        ref.pop(k, None)
    ours["memory"].pop("M1")
    ref["memory"].pop("M1")
    assert ours == A.rename_keys(ref)
    assert "Q0_shrunk_minus_Q_shrunk" in ours["secondary"] and "M2_Q0_direction_rate" in ours["memory"]
    assert scoring.LAMBDA == {"HP": 0.56, "HP0": 0.55}


def test_analysis_uses_the_freeze_lambdas_and_restores_the_confirmations():
    rows, preds, base, truth = synthetic()
    a = A.analyse_qwen(rows, preds, base, truth, {"Q": 0.56, "Q0": 0.55})
    b = A.analyse_qwen(rows, preds, base, truth, {"Q": 1.0, "Q0": 0.0})
    assert b["mean_kl"]["Q_shrunk"] == pytest.approx(b["mean_kl"]["Q_raw"])
    assert b["mean_kl"]["Q0_shrunk"] == pytest.approx(b["mean_kl"]["B"])
    assert a["mean_kl"]["Q_shrunk"] != b["mean_kl"]["Q_shrunk"]
    with pytest.raises(KeyError):
        A.analyse_qwen(rows, {"Q": preds["Q"], "Q0": {}}, base, truth, {"Q": 0.3, "Q0": 0.3})
    assert scoring.LAMBDA == {"HP": 0.56, "HP0": 0.55}


def probe_result(lo, adapter=None, auc=0.6):
    return {"sets": {"post_cutoff": {"auc": auc, "lo": lo, "hi": auc + 0.1, "scored": 60, "dropped_no_outcome": 0},
                     "positive_control": {"auc": 0.55, "lo": 0.4, "hi": 0.7}},
            "flag": lo > 0.65, "control_detects_memory": False, "sets_sha256": P.SETS_SHA256,
            "predictions_sha256": "p", "adapter_sha256": adapter,
            "vs_base": {"post_cutoff": {"diff": 0.01, "lo": -0.05, "hi": 0.07}} if adapter else None}


def scored_passing():
    rows, preds, base, truth = synthetic()
    out = A.analyse_qwen(rows, preds, base, truth, {"Q": 0.56, "Q0": 0.55})
    out["primary_pass"] = True
    out["memory"]["M2_flag"] = out["memory"]["M3_flag"] = False
    out["fallback"]["fallback_guard_tripped"] = False
    return out


def test_final_reading_flags_on_the_adapter_only():
    f = freeze_block()
    out = scored_passing()
    clean = A.final_reading_qwen(out, probe_result(0.5, "a" * 64), probe_result(0.9), f, P.SETS_SHA256)
    assert clean["reading"] == A.READINGS["confirmed"] and clean["M1_base_reference"]["M1_flag"] is None
    flagged = A.final_reading_qwen(out, probe_result(0.7, "a" * 64, 0.8), probe_result(0.5), f, P.SETS_SHA256)
    assert flagged["reading"] == A.READINGS["confounded"] and flagged["memory_flags_raised"] == ["M1"]
    out["primary_pass"] = False
    assert A.final_reading_qwen(out, probe_result(0.5, "a" * 64), probe_result(0.5), f)["reading"] == \
        A.READINGS["not_confirmed"]


def test_final_reading_refusals():
    f = freeze_block()
    out = scored_passing()
    with pytest.raises(C.CohortRefused, match="base-model"):
        A.final_reading_qwen(out, probe_result(0.5, "a" * 64), None, f)
    with pytest.raises(C.CohortRefused, match="adapter M1q"):
        A.final_reading_qwen(out, None, probe_result(0.5), f)
    with pytest.raises(C.CohortRefused, match="frozen adapter"):
        A.final_reading_qwen(out, probe_result(0.5, "e" * 64), probe_result(0.5), f)
    with pytest.raises(C.CohortRefused, match="run with an adapter"):
        A.final_reading_qwen(out, probe_result(0.5, "a" * 64), probe_result(0.5, "a" * 64), f)
    with pytest.raises(scoring.ScoringRefused, match="other probe sets"):
        A.final_reading_qwen(out, probe_result(0.5, "a" * 64), probe_result(0.5), f, "0" * 64)
    with pytest.raises(C.CohortRefused, match="no cohort analysis"):
        A.final_reading_qwen(None, probe_result(0.5, "a" * 64), probe_result(0.5), f)


def test_numbers_markdown_is_relabelled():
    out = scored_passing()
    out["caps_descriptive"] = {"tasks": 4}
    final = A.final_reading_qwen(out, probe_result(0.5, "a" * 64), probe_result(0.5), freeze_block())
    text = A.numbers_markdown_qwen(out, final)
    assert text.startswith("# Qwen cohort test") and "HP" not in text and "Q0 - Q" in text
    assert "M1q reference" in text and A.READINGS["confirmed"] in text


def test_score_prechecks_refuse_before_the_guard(tmp_path, monkeypatch):
    mod, d, paths, factory = forecast_setup(tmp_path, monkeypatch)
    script("forecast_cohort").run(d, **paths, predict_factory=factory, environ={"CUDA_VISIBLE_DEVICES": "-1"})
    sc = script("score_qwen_cohort")
    qt = tmp_path / "qt"
    qt.mkdir()
    kw = dict(root=paths["root"], done=paths["done"], predictions=paths["predictions"], qt=qt, probe_sets=SETS)
    with pytest.raises(C.CohortRefused, match="no base M1q"):
        sc.prechecks(**kw)
    (qt / "probe_base.json").write_text(json.dumps(probe_result(0.5)), encoding="utf-8")
    adapter_sha = hx(b"adapter")
    with pytest.raises(C.CohortRefused, match="no adapter M1q"):
        sc.prechecks(**kw)
    (qt / f"probe_adapter_{adapter_sha[:12]}.json").write_text(json.dumps(probe_result(0.5, adapter_sha)),
                                                                encoding="utf-8")
    marker, freeze, pa, pb, sets_sha, preds = sc.prechecks(**kw)
    assert freeze["candidate_id"] == "C1" and set(preds["arms"]) == {"Q", "Q0"}
    assert not paths["guard"].exists()
    with open(paths["predictions"], "a") as f:
        f.write(" ")
    with pytest.raises(scoring.ScoringRefused, match="differs"):
        sc.prechecks(**kw)


# ------------------------------------------------------------------ import hygiene
def imported(path):
    names = set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or "", *(f"{node.module}.{a.name}" for a in node.names)}
    return names


@pytest.mark.parametrize("path", ["src/implied/qwen_test/probe.py", "src/implied/qwen_test/cohort.py",
                                  "src/implied/qwen_test/select.py", "scripts/qwen_test/forecast_cohort.py",
                                  "scripts/qwen_test/select_on_tune.py"])
def test_forecast_side_never_imports_a_scorer(path):
    names = imported(ROOT / path)
    assert not any("kalshi_scorer" in n or n.endswith("scoring") or n.endswith(".analysis") for n in names), names


def test_truth_reads_only_in_the_score_scripts():
    assert any(n.endswith("scoring") for n in imported(ROOT / "scripts/qwen_test/score_qwen_cohort.py"))
    probe_names = imported(ROOT / "scripts/qwen_test/probe_qwen.py")
    assert "implied.data.kalshi_scorer" in probe_names  # imported inside score() only, after the predictions
