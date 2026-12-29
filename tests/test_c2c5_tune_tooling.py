"""Prompt 58 (c2c5_tune_tooling): TUNE predict + freeze + single look for C2..C5, the per-stratum block and the final
selection. Synthetic data only; no truth, no kalshi.db, no GPU. The predict-tune test uses the tiny random Qwen2 in the
offline hf-cache on the CPU (skipped without torch or the tiny model)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from implied.distill import build, candidate as CD, data as D, evalhook as E, tunetruth as TT
from implied.distill.manifest import sha256_file
from implied.qwen_test import select as S

ROOT = Path(__file__).resolve().parents[1]
B = {"ladder": 0.25, "siblings": 0.25, "isolated": 0.16, "hidden-event": 0.25}
STRATA = ("hidden-event", "isolated", "ladder", "siblings")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BUILD = _load("p58_build_dataset", "scripts/distill/build_dataset.py")
TC = _load("p58_tune_candidate", "scripts/qwen_test/tune_candidate.py")
SF = _load("p58_select_final", "scripts/qwen_test/select_final.py")


@pytest.fixture
def real_data(tmp_path):
    """A dataset file in the real row format (loader guard passes), TRAIN + TUNE, four strata."""
    tr, tu, truth = BUILD.synthetic(n_train=24, n_tune=8)
    rows = build.build_dataset(tr, tu, B, truth_fn=lambda rs: {t: truth[t] for t in rs})
    path = tmp_path / "dataset.jsonl"
    D.write_rows(rows, path)
    return path


# ------------------------------------------------------------------ STEP 2: per-stratum, descriptive
def _strata_case(n=40, seed=1):
    rng = np.random.default_rng(seed)
    rows = [{"task_id": f"t{i}", "event_id": f"e{i % 11}", "stratum": STRATA[i % 4], "b": 0.3,
             "v12_p": float(rng.uniform(.1, .6))} for i in range(n)]
    preds = {r["task_id"]: float(rng.uniform(.05, .95)) for r in rows}
    truth = {r["task_id"]: float(rng.uniform(.05, .95)) for r in rows}
    return rows, preds, truth


def test_each_stratum_is_evaluate_on_that_strata_rows_with_the_same_lambda_and_bootstrap():
    rows, preds, truth = _strata_case()
    res = E.evaluate_strata(truth, rows, preds, 0.6)
    assert res["note"].startswith("DESCRIPTIVE") and res["lam"] == 0.6 and res["n"] == 40
    assert set(res["strata"]) == set(STRATA)
    for s in STRATA:
        sub = [r for r in rows if r["stratum"] == s]
        assert res["strata"][s] == E.evaluate(truth, sub, preds, 0.6)  # 2,000 draws, seed 0, events within the stratum
        assert res["strata"][s]["vs_B"]["clusters"] == len({r["event_id"] for r in sub})
        assert res["strata"][s]["vs_v1.2"]["lo"] <= res["strata"][s]["vs_v1.2"]["mean"] <= res["strata"][s]["vs_v1.2"]["hi"]
    assert sum(v["n"] for v in res["strata"].values()) == 40


def test_strata_refuse_an_unknown_or_missing_stratum_and_report_an_empty_one():
    rows, preds, truth = _strata_case()
    with pytest.raises(ValueError, match="stratum"):
        E.evaluate_strata(truth, rows + [{"task_id": "x", "event_id": "e", "b": 0.3}], preds, 0.5)
    only = [r for r in rows if r["stratum"] != "ladder"]
    assert E.evaluate_strata(truth, only, preds, 0.5)["strata"]["ladder"] == {"n": 0, "events": 0}


def test_report_carries_the_per_stratum_block_from_the_same_single_truth_read(tune_case):
    f = tune_case(strata=True)
    f.read_truth()
    res = f.evaluate()
    blk = res[TT.PER_STRATUM]
    assert blk["available"] is True and blk["lam"] == res["tune"]["lam"] == res["lambda_fit"]["lam"]
    assert sum(v["n"] for v in blk["strata"].values()) == res["tune"]["n"] == 30
    assert blk == dict(E.evaluate_strata(f.truth_values, f.tune, {r["task_id"]: 0.6 for r in f.tune},
                                         res["lambda_fit"]["lam"]), available=True)
    # the all-task numbers are unchanged by the block
    assert res["tune"] == E.evaluate(f.truth_values, f.tune, {r["task_id"]: 0.6 for r in f.tune}, res["tune"]["lam"])
    events = [e["event"] for e in TT.log_read(f.log)]
    # one truth read, one evaluate; the block adds no read or log entry
    assert events == ["truth_read_started", "truth_written", "evaluate_started", "report_written"]
    assert json.loads(f.report.read_text())[TT.PER_STRATUM] == json.loads(json.dumps(blk))


def test_rows_without_strata_give_an_unavailable_block_not_an_error(tune_case):
    f = tune_case()
    f.read_truth()
    assert f.evaluate()[TT.PER_STRATUM] == {"available": False, "why": "TUNE rows without a stratum field"}


# ------------------------------------------------------------------ STEP 1: candidate helpers
def test_paths_and_train_args():
    with pytest.raises(CD.CandidateRefused, match="C1's look is spent"):
        CD.paths("C1")
    p = CD.paths("C2", runs_root=r"X:\q", contexts=r"Y:\ctx.json")
    assert p["main_manifest"] == str(Path(r"X:\q") / "C2" / "main" / "run_manifest.json")
    assert p["oof"][2].endswith(str(Path("oof2") / "oof_fold2.jsonl"))
    assert Path(p["freeze"]).parent == Path("eval/qwen_select") and Path(p["truth"]).parts[:2] == ("runs", "qwen_select")
    assert (ROOT / p["log"]).resolve() == TT.LOOKS_LOG.resolve()
    a = CD.train_args(p, "D.jsonl")
    assert a["predict"] == ["predict-tune", "--run", p["runs"]["main"], "--pred-out", p["pred"]]  # no mode/model flags
    for k in ("freeze", "truth", "evaluate"):
        i, j = a[k].index("--data"), a[k].index("--tune-data")
        assert a[k][i + 1] == a[k][j + 1] == "D.jsonl"
    assert "--report" not in a["truth"] and a["evaluate"][-2:] == ["--report", p["report"]]
    assert a["truth"][0] == "tune-truth" and a["evaluate"][a["evaluate"].index("--eval-log") + 1] == p["log"]
    assert "--tune-truth" not in a["freeze"] and "--kalshi-db" not in a["freeze"]


def _manifest(data, mode="text", quant4=False, model="Qwen--Qwen3-1.7B", **cfg):
    c = dict(model_path=f"E:\\hf\\hub\\models--{model}\\snapshots\\x", data=str(data), out="o", target_mode=mode,
             target_source="realised_t7", seed=0, lora_r=16, lr=1e-4, head_lr=1e-3, epochs=2.0, max_steps=0,
             micro_batch=1, grad_accum=16, max_prompt_tokens=4096, skip_overlong=False, save_every=50, warmup_steps=10,
             fold=-1, folds=0, fold_seed=0, device="auto", quant4=quant4, limit_rows=0, grad_checkpointing=True)
    c.update(cfg)
    return {"config": c, "data_sha256": sha256_file(data)}


def make_runs(root, data, cid="C2", mode="text", tag=None, oof_p=0.3, **kw):
    """A finished candidate as the queue leaves it: main + 3 fold runs with done.json, adapters and OOF files.
    ``tag`` and ``oof_p`` give the adapters and the OOF files of another candidate."""
    from implied.distill import config as CF

    base = Path(root) / cid
    train_rows, _ = CD.tune_rows_of(data)
    for name in ("main", "oof0", "oof1", "oof2"):
        d = base / name
        (d / "final").mkdir(parents=True)
        (d / "final" / "adapter_model.safetensors").write_bytes(f"adapter {tag or cid} {name}".encode())
        (d / "final" / "head.pt").write_bytes(f"head {tag or cid} {name}".encode())
        k = -1 if name == "main" else int(name[-1])
        m = _manifest(data, mode, **kw, **({} if k < 0 else {"fold": k, "folds": 3, "out": str(d)}))
        m.update(adapter_sha256=sha256_file(d / "final" / "adapter_model.safetensors"),
                 head_sha256=sha256_file(d / "final" / "head.pt"))
        (d / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
        (d / "done.json").write_text("{}", encoding="utf-8")
        if k >= 0:
            cfg = CF.TrainConfig(**{kk: v for kk, v in m["config"].items() if kk in CF.TrainConfig.__dataclass_fields__})
            _, held = CF.select_rows(cfg, train_rows)
            (d / f"oof_fold{k}.jsonl").write_text("".join(json.dumps({"task_id": r["task_id"], "p": oof_p,
                                                                       "fallback": i == 0}) + "\n"
                                                          for i, r in enumerate(held)), encoding="utf-8")
    # the real freeze files are committed since the looks of 23 Dec; these invented runs get a folder of their own
    return dict(CD.paths(cid, runs_root=str(root), contexts="ctx.json"), freeze=str(Path(root) / "freeze_v2.json"))


def make_c1(tmp, data):
    """C1 as committed: its freeze in the repo ``tmp/c1repo`` -> its run manifest and data file under ``tmp/c1root``.
    Returns the keyword arguments that point precheck at it."""
    root, c1_root = Path(tmp) / "c1repo", Path(tmp) / "c1root"
    man = c1_root / "runs" / "run_manifest.json"
    man.parent.mkdir(parents=True)
    man.write_text(json.dumps(dict(_manifest(data, "soft"), adapter_sha256="1" * 64)), encoding="utf-8")
    frz = root / CD.C1_FREEZE
    frz.parent.mkdir(parents=True)
    frz.write_text(json.dumps({"main_manifest": "runs/run_manifest.json", "main_manifest_sha256": sha256_file(man),
                               "inputs": {"tune_data_sha256": sha256_file(data)}}), encoding="utf-8")
    return {"root": root, "c1_root": c1_root}


@pytest.fixture
def registered(real_data, monkeypatch):
    monkeypatch.setattr(CD, "DATA_SHA256", {False: sha256_file(real_data), True: "f" * 64})
    return real_data


def test_check_registered_accepts_the_registered_run_and_refuses_each_mismatch(registered):
    reg = CD.load_candidates()
    CD.check_registered("C2", _manifest(registered, "text"), reg)
    CD.check_registered("C4", _manifest(registered, "soft", quant4=True, model="Qwen--Qwen3-4B-Instruct-2507"), reg)
    for cid, man, match in [
        ("C2", _manifest(registered, "soft"), "target_mode"),
        ("C2", _manifest(registered, "text", target_source="teacher:opus"), "ablations"),
        ("C4", _manifest(registered, "soft", model="Qwen--Qwen3-4B-Instruct-2507"), "quant4"),
        ("C3", _manifest(registered, "soft"), "polymarket_train True"),
        ("C2", _manifest(registered, "text", model="Qwen--Qwen3-4B-Instruct-2507"), "model"),
        ("C2", _manifest(registered, "text", max_prompt_tokens=3072), "max_prompt_tokens"),
    ]:
        with pytest.raises(CD.CandidateRefused, match=match):
            CD.check_registered(cid, man, reg)


def test_precheck_passes_a_finished_registered_candidate_and_reports_the_text_readout(registered, tmp_path):
    p = make_runs(tmp_path / "qwen_c", registered)
    res = CD.precheck(p, **make_c1(tmp_path, registered))
    assert res["target_mode"] == "text" and res["readout"].startswith("answer text")
    assert res["train_rows"] == 24 and res["tune_rows"] == 8 and len(res["oof"]) == 3 and res["oof_fallbacks"] == 3


@pytest.mark.parametrize("breakage, match", [
    (lambda p: (Path(p["runs"]["oof1"]) / "done.json").unlink(), "oof1: no done.json"),
    (lambda p: Path(p["not_run_src"]).write_text("{}"), "not_run"),
    (lambda p: (Path(p["runs"]["main"]) / "final" / "adapter_model.safetensors").write_bytes(b"x"), "adapter"),
    (lambda p: Path(p["oof"][0]).write_text(Path(p["oof"][0]).read_text().split("\n", 1)[1]), "exactly the TRAIN"),
])
def test_precheck_refusals(registered, tmp_path, breakage, match):
    p = make_runs(tmp_path / "qwen_c", registered)
    breakage(p)
    with pytest.raises((CD.CandidateRefused, ValueError), match=match):
        CD.precheck(p, **make_c1(tmp_path, registered))


def test_main_run_config_reads_the_readout_from_the_manifest_and_refuses_a_fold_run(registered, tmp_path):
    p = make_runs(tmp_path / "qwen_c", registered, mode="text")
    cfg, _ = CD.main_run_config(p["runs"]["main"], "cpu")
    assert cfg.target_mode == "text" and cfg.device == "cpu"
    with pytest.raises(CD.CandidateRefused, match="fold run"):
        CD.main_run_config(p["runs"]["oof0"])
    with pytest.raises(CD.CandidateRefused, match="quant4 needs CUDA"):
        q = make_runs(tmp_path / "q4", registered, cid="C4", mode="soft", quant4=True,
                      model="Qwen--Qwen3-4B-Instruct-2507")
        CD.main_run_config(q["runs"]["main"], "cpu")


def test_record_not_run_copies_the_queue_record_once(registered, tmp_path, monkeypatch):
    p = make_runs(tmp_path / "qwen_c", registered, cid="C4", mode="soft", quant4=True,
                  model="Qwen--Qwen3-4B-Instruct-2507")
    (Path(p["runs"]["oof2"]) / "done.json").unlink()
    Path(p["not_run_src"]).write_text(json.dumps({"id": "C4", "reason": "spill > 512 MiB in oof2"}), encoding="utf-8")
    monkeypatch.setattr(TC, "ROOT", tmp_path)
    rec = TC.record_not_run(p)
    out = tmp_path / p["not_run"]
    assert rec["reason"] == "spill > 512 MiB in oof2" and json.loads(out.read_text())["status"] == "not_run"
    with pytest.raises(FileExistsError):
        TC.record_not_run(p)


# ------------------------------------------------------------------ the one look: state machine
def paths_of(f, cid="C2"):
    """The candidate paths dict of a synthetic case (``tune_case``)."""
    return {"id": cid, **{k: str(getattr(f, k)) for k in ("freeze", "truth", "record", "report", "log")}}


@pytest.fixture
def look(tune_case):
    f = tune_case()
    calls = []
    return paths_of(f), (lambda paths: calls.append([str(x) for x in paths])), calls, f


def test_look_state_truth_then_evaluate_then_refused(look):
    p, committed, calls, f = look
    assert CD.look_state(p, committed=committed) == "truth"
    assert calls == [[p["freeze"], p["log"]]]  # S3: the freeze and the log are committed before the state is trusted
    f.read_truth()
    assert CD.look_state(p, committed=committed) == "evaluate"
    assert [p["record"]] in calls
    f.evaluate()
    with pytest.raises(CD.CandidateRefused, match="look of C2 is taken"):
        CD.look_state(p, committed=committed)
    f.report.rename(f.dir / "moved.json")  # the report is gone or renamed: the log still says the look is taken
    with pytest.raises(TT.LookRefused, match="already holds an evaluate"):
        CD.look_state(p, committed=committed)


def test_look_state_refuses_an_unfinished_or_failed_truth_read_and_a_record_the_log_does_not_hold(look, tune_case):
    p, committed, _, f = look
    key = key_of(f.freeze)
    TT.log_append(p["log"], "truth_read_started", truth_file=p["truth"], **key)  # killed before it wrote anything
    with pytest.raises(TT.LookRefused, match="did not finish"):
        CD.look_state(p, committed=committed)
    g = tune_case(sub="failed")
    with pytest.raises(OSError):
        g.read_truth(fail=OSError("disk"))
    with pytest.raises(TT.LookRefused, match="did not finish .*failed"):
        CD.look_state(paths_of(g), committed=committed)
    h = tune_case(sub="edited")
    h.read_truth()
    h.record.write_text(h.record.read_text() + " ")
    with pytest.raises(TT.LookRefused, match="not the one the looks log recorded.*record_sha256"):
        CD.look_state(paths_of(h), committed=committed)
    j = tune_case(sub="orphan")
    j.truth.write_text("{}")
    with pytest.raises(CD.CandidateRefused, match="without a truth read in the looks log"):
        CD.look_state(paths_of(j), committed=committed)


def test_look_state_refuses_without_freeze_or_with_a_report(look):
    p, committed, _, _ = look
    Path(p["report"]).write_text("{}")
    with pytest.raises(CD.CandidateRefused, match="look of C2 is taken"):
        CD.look_state(p, committed=committed)
    Path(p["freeze"]).unlink()
    with pytest.raises(CD.CandidateRefused, match="no freeze"):
        CD.look_state(p, committed=committed)


def test_look_state_refuses_a_broken_log_chain(look):
    p, committed, _, _ = look
    TT.log_append(p["log"], "truth_read_started", truth_file="other.json")
    TT.log_append(p["log"], "truth_written", truth_sha256="x")
    lines = Path(p["log"]).read_text().splitlines()
    Path(p["log"]).write_text(lines[1] + "\n")
    with pytest.raises(ValueError, match="chain"):
        CD.look_state(p, committed=committed)


def _git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def test_look_runs_only_on_the_cleared_code(tmp_path):
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "src" / "a.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "code")
    cleared = _git(repo, "rev-parse", "HEAD")
    (repo / "eval").mkdir()
    (repo / "eval" / "f.json").write_text("{}")
    (repo / "docs" / "reviews").mkdir(parents=True)
    (repo / "docs" / "reviews" / "r.md").write_text(f"**Verdict: CLEAR.**\n\nReviewed commit: {cleared}\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "freeze and review")
    assert CD.check_cleared(cleared, repo=repo) == _git(repo, "rev-parse", "HEAD")  # data commits after it are fine
    with pytest.raises(CD.CandidateRefused, match="needs -Cleared"):
        CD.check_cleared("", repo=repo)
    (repo / "src" / "a.py").write_text("x = 2\n")
    with pytest.raises(CD.CandidateRefused, match="code changed"):
        CD.check_cleared(cleared, repo=repo)
    _git(repo, "commit", "-qam", "change")
    with pytest.raises(CD.CandidateRefused, match="code changed"):
        CD.check_cleared(cleared, repo=repo)
    with pytest.raises(CD.CandidateRefused, match="not an ancestor"):
        CD.check_cleared("0" * 40, repo=repo)


# ------------------------------------------------------------------ the PowerShell wrapper (static)
PS1 = (ROOT / "scripts" / "qwen_test" / "tune_candidate.ps1").read_text(encoding="utf-8")


def test_ps1_reads_truth_only_in_the_look_branch_after_the_cleared_check():
    look_start = PS1.index("if ($Look) {")
    look_end = PS1.index("# ------------------------------------------------------------------ default")
    assert PS1.index('Invoke-Helper "look-state" @("--cleared", $Cleared)') > look_start
    for s in ("$A.truth", "$A.evaluate", "tune-truth", "evaluate "):
        for i in [k for k in range(len(PS1)) if PS1.startswith(s, k)]:
            assert look_start < i < look_end or i < PS1.index("param("), s  # only the help text or the -Look block
    default = PS1[look_end:]
    assert "$A.predict" in default and "$A.freeze" in default and "Save-Commit @($Plan.freeze)" in default
    assert 'Remove-Item Env:CUDA_VISIBLE_DEVICES' in default and default.count("Get-Gate") >= 3  # gated, twice
    assert '$env:CUDA_VISIBLE_DEVICES = "-1"' in PS1


def test_select_ps1_commits_only_the_selection_and_the_log():
    text = (ROOT / "scripts" / "qwen_test" / "select_final.ps1").read_text(encoding="utf-8")
    assert '"eval\\qwen_test\\selection.json", "eval\\qwen_train1\\tune_looks.log"' in text
    assert "git push" not in text.replace("Write-Host \"Push: git push origin qwen-select\"", "")
    assert "--force" not in text + PS1


# ------------------------------------------------------------------ predict-tune on the tiny model (CPU)
def _tiny():
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub")
    snaps = sorted((hub / "models--trl-internal-testing--tiny-Qwen2ForCausalLM-2.5" / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else None


def test_predict_tune_uses_the_runs_own_text_readout_and_writes_once(real_data, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    tiny = _tiny()
    if tiny is None:
        pytest.skip("tiny model not in the offline hf-cache")
    from implied.distill import trainer as TR

    run = tmp_path / "C2" / "main"
    TR.train(TR.TrainConfig(model_path=tiny, data=str(real_data), out=str(run), device="cpu", target_mode="text",
                            max_steps=1, grad_accum=2, warmup_steps=1, save_every=1, max_prompt_tokens=2048,
                            epochs=1.0), log=lambda *_: None)
    out = tmp_path / "pred" / "tune_pred.jsonl"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1")
    cmd = [sys.executable, "-B", str(ROOT / "scripts" / "distill" / "train.py"), "predict-tune", "--run", str(run),
           "--pred-out", str(out), "--device", "cpu"]  # no --target-mode: the manifest says text
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    man = json.loads((out.parent / "tune_pred_manifest.json").read_text())
    preds = TT.read_jsonl_preds(out)
    _, tune = CD.tune_rows_of(real_data)
    assert man["readout"].startswith("answer text") and man["config"]["target_mode"] == "text"
    assert sorted(x["task_id"] for x in preds) == sorted(r["task_id"] for r in tune) and man["n"] == len(tune)
    b = {r["task_id"]: r["b"] for r in tune}
    assert all(x["p"] == b[x["task_id"]] for x in preds if x["fallback"]) and man["fallbacks"] == sum(
        x["fallback"] for x in preds)
    assert man["pred_sha256"] == sha256_file(out) and man["adapter_sha256"] == json.loads(
        (run / "run_manifest.json").read_text())["adapter_sha256"]
    r2 = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert r2.returncode != 0 and "written once" in (r2.stderr + r2.stdout)


# ------------------------------------------------------------------ STEP 3: final selection
def test_tune_rows_hash_ignores_extra_fields_but_not_eval_fields(real_data):
    _, tune = CD.tune_rows_of(real_data)
    h = SF.tune_rows_sha256(tune)
    assert SF.tune_rows_sha256([dict(r, venue="kalshi") for r in reversed(tune)]) == h
    assert SF.tune_rows_sha256([dict(r, b=0.5) if i == 0 else r for i, r in enumerate(tune)]) != h


def key_of(freeze):
    """The hashes that name a candidate in the looks log, read from its freeze (written out here, not via the code)."""
    frz = json.loads(Path(freeze).read_text(encoding="utf-8"))
    return {"main_adapter_sha256": frz["main_adapter_sha256"], "freeze_sha256": sha256_file(freeze),
            "tune_pred_sha256": frz["tune_pred"]["sha256"], "oof_sha256": sorted(o["sha256"] for o in frz["oof"])}


def log_look(log, key, cid, report_sha256, *, adapter_field=None):
    """The four log entries of one finished look, in C1's field format (no adapter field) or the present one."""
    key = dict(key) if (cid != "C1" if adapter_field is None else adapter_field) else {
        k: v for k, v in key.items() if k != "main_adapter_sha256"}
    TT.log_append(log, "truth_read_started", **key)
    TT.log_append(log, "truth_written", truth_sha256=f"truth {cid}", record_sha256=f"record {cid}")
    TT.log_append(log, "evaluate_started", truth_sha256=f"truth {cid}", record_sha256=f"record {cid}", **key)
    TT.log_append(log, "report_written", report_sha256=report_sha256)


def _sel_setup(tmp_path, data, gains, not_run=("C3",), drop=()):
    """A repo with C1 (eval/qwen_train1) and C2 (eval/qwen_select) reports, C3 not_run; candidates C1..C3."""
    root = tmp_path / "repo"
    caps = {"max_clues": 40, "question_chars": 160, "target_chars": 300}
    cands = {"status": "registered", "max_configs": 5, "tie_margin": 0.005, "candidates": [
        {"id": "C1", "model": "Qwen/Qwen3-1.7B", "params_b": 1.7, "target_mode": "soft", "polymarket_train": False,
         "caps": caps, "max_prompt_tokens": 4096},
        {"id": "C2", "model": "Qwen/Qwen3-1.7B", "params_b": 1.7, "target_mode": "text", "polymarket_train": False,
         "caps": caps, "max_prompt_tokens": 4096},
        {"id": "C3", "model": "Qwen/Qwen3-1.7B", "params_b": 1.7, "target_mode": "soft", "polymarket_train": True,
         "caps": caps, "max_prompt_tokens": 4096}]}
    (root / "eval" / "qwen_test").mkdir(parents=True)
    cpath = root / "eval" / "qwen_test" / "candidates.json"
    cpath.write_text(json.dumps(cands), encoding="utf-8")
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({"events": [{"event": "KXOTHER"}]}), encoding="utf-8")
    _, tune = CD.tune_rows_of(data)
    n, ev = len(tune), len({r["event_id"] for r in tune})
    for cid, (g, v) in gains.items():
        if cid in drop:
            continue
        man_path = tmp_path / "runs" / cid / "run_manifest.json"
        man_path.parent.mkdir(parents=True)
        man = _manifest(data, "text" if cid == "C2" else "soft")
        man.update(adapter_sha256=cid.lower() * 32, head_sha256="h" * 64, config_sha256="c" * 64)
        man_path.write_text(json.dumps(man), encoding="utf-8")
        f = {k: root / v for k, v in SF.files(cid).items() if v is not None}
        f["freeze"].parent.mkdir(parents=True, exist_ok=True)
        dsha = sha256_file(data)
        f["freeze"].write_text(json.dumps({"format": 2, "main_manifest": str(man_path),
                                           "main_manifest_sha256": sha256_file(man_path),
                                           "main_adapter_sha256": man["adapter_sha256"],
                                           "tune_pred": {"sha256": f"pred {cid}"},
                                           "oof": [{"sha256": f"oof {cid} {k}"} for k in range(3)],
                                           "inputs": {"data_sha256": dsha, "tune_data_sha256": dsha}}), encoding="utf-8")
        key = key_of(f["freeze"])
        h = {"freeze_sha256": key["freeze_sha256"], "truth_sha256": f"truth {cid}"}
        res = lambda m: {"n": n, "events": ev, "lam": 0.5, "vs_B": {"mean": m}, "vs_v1.2": {"mean": v}}  # noqa: E731
        f["report"].write_text(json.dumps({
            "label": TT.LABEL, "lambda_fit": {"lam": 0.5}, "tune": res(g),
            "input_hashes": dict(h, data_sha256=dsha, tune_data_sha256=dsha, tune_pred_sha256=f"pred {cid}",
                                 truth_record_sha256=f"record {cid}"),
            "truth_record": dict(h, record_sha256=f"record {cid}"),
            "inputs_freeze": {"tune_fallback_rate": 0.02 if cid == "C2" else 0.0},
            "sensitivity (D-74)": {"rule": "frozen", "excluded_tasks": 0, "excluded_by": {}, "result": res(g)},
            **({TT.PER_STRATUM: {"available": True}} if cid != "C1" else {})}), encoding="utf-8")
        log_look(root / "looks.log", key, cid, sha256_file(f["report"]))
    for cid in not_run:
        p = root / CD.paths(cid)["not_run"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"status": "not_run", "reason": "test"}), encoding="utf-8")
    kw = dict(root=root, candidates=cpath, cohort=cohort, out=root / "eval" / "qwen_test" / "selection.json",
              c1_root=tmp_path, log=root / "looks.log", committed=lambda paths: None)
    return kw


def test_select_final_applies_the_registered_rule_and_writes_once(registered, tmp_path):
    kw = _sel_setup(tmp_path, registered, {"C1": (0.008, 0.13), "C2": (0.012, 0.10)})
    res = SF.run(**kw)
    assert res["status"] == "SELECTED" and res["selected"] == "C1"  # within 0.005: soft before text
    assert res["tied_with_leader"] == ["C1", "C2"] and res["not_run"] == [{"id": "C3", "reason": "test"}]
    assert res["futility (D-73.4)"]["passes"] is True and res["freeze_block"]["lambda_Q0"] == 0.5
    assert res["rule"]["max_configs"] == 5 and res["rule"]["teacher_targets"].startswith("ineligible")
    assert res["descriptive"]["tune_fallback_rate"] == {"C1": 0.0, "C2": 0.02}
    assert res["descriptive"][TT.PER_STRATUM]["C1"].startswith("absent")
    assert json.loads(kw["out"].read_text())["selected"] == "C1"
    log = TT.log_read(kw["log"])
    look = ["truth_read_started", "truth_written", "evaluate_started", "report_written"]
    assert [e["event"] for e in log] == look * 2 + ["selection_written"]
    assert log[-1]["selection_sha256"] == sha256_file(kw["out"])
    assert log[-1]["inputs"]["C2"]["look_log_entries"] == [4, 6]
    with pytest.raises(S.SelectionRefused, match="written once"):
        SF.run(**kw)


def test_select_final_futility_fails_when_v12_is_not_beaten(registered, tmp_path):
    kw = _sel_setup(tmp_path, registered, {"C1": (0.008, -0.01), "C2": (0.002, 0.10)})
    res = SF.run(**dict(kw, dry_run=True))
    assert res["selected"] == "C1" and res["futility (D-73.4)"]["passes"] is False
    assert res["futility (D-73.4)"]["text"] == "Qwen cohort test: not run (futility on TUNE)"
    assert not kw["out"].exists() and len(TT.log_read(kw["log"])) == 8  # dry run: nothing written or logged


def test_select_final_refuses_a_missing_or_uncommitted_report_and_a_broken_chain(registered, tmp_path):
    kw = _sel_setup(tmp_path, registered, {"C1": (0.008, 0.1), "C2": (0.01, 0.1)}, drop=("C2",), not_run=())
    with pytest.raises(S.SelectionRefused, match="C2: no committed report"):
        SF.run(**kw)

    def not_committed(paths):
        raise TT.TruthRefused(f"{paths[0]} is not committed: commit it first")

    kw = _sel_setup(tmp_path / "b", registered, {"C1": (0.008, 0.1), "C2": (0.01, 0.1)})
    with pytest.raises(TT.TruthRefused, match="not committed"):
        SF.run(**dict(kw, committed=not_committed))
    fz = kw["root"] / SF.files("C2")["freeze"]
    fz.write_text(fz.read_text() + " ")
    with pytest.raises(S.SelectionRefused, match="not computed from"):
        SF.run(**kw)


def test_select_final_refuses_an_unregistered_run(registered, tmp_path, monkeypatch):
    kw = _sel_setup(tmp_path, registered, {"C1": (0.008, 0.1), "C2": (0.01, 0.1)})
    monkeypatch.setattr(CD, "DATA_SHA256", {False: "0" * 64, True: "f" * 64})
    with pytest.raises(S.SelectionRefused, match="not the registered candidate"):
        SF.run(**kw)


def test_registered_candidates_file_still_matches_the_tooling():
    reg = CD.load_candidates()
    assert sorted(reg) == ["C1", "C2", "C3", "C4", "C5"] and len(reg) <= S.MAX_CONFIGS == 5
    assert {c: reg[c]["polymarket_train"] for c in reg} == {"C1": False, "C2": False, "C3": True, "C4": False,
                                                            "C5": True}
    assert reg["C2"]["target_mode"] == "text" and reg["C4"]["quant4"] and reg["C5"]["quant4"]
