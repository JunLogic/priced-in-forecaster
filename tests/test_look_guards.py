"""Fixes for docs/reviews/REVIEW_qwen_select_452f8e6.md (B1, S1-S5, N2, N4): one TUNE look per candidate, enforced by
hash inside the functions that open truth, checked again by the final selection, and resting on a pushed log.

Synthetic data only (``tmp_path``): no kalshi.db, no real TUNE truth, no report of a real candidate. The one real file
read is the committed looks log with C1's committed freeze, for hashes and event names, to show that C1 counts as looked.
The git and command tests (real scripts in a temporary repository) are in ``test_look_guards_cli.py``."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from implied.distill import candidate as CD, d74, data as D, evalhook as E, tunetruth as TT
from implied.distill.manifest import sha256_file
from implied.qwen_test import select as S
from test_c2c5_tune_tooling import (ROOT, SF, _git, _sel_setup, key_of, log_look, make_c1, make_runs, paths_of,  # noqa: F401
                                    real_data, registered)

OK = lambda paths: None  # noqa: E731  (stands for require_committed where the test has no git repository)


def _events(log):
    return [e["event"] for e in TT.log_read(log)]


def _refreeze(f, name, *, pred=None, oof=None, adapter=None):
    """A second freeze of the same data, with other predictions, OOF files or adapter hash."""
    man = f.manifest
    if adapter:
        man = f.dir / f"{name}_manifest.json"
        man.write_text(json.dumps(dict(json.loads(f.manifest.read_text()), adapter_sha256=adapter)))
    out = f.dir / f"{name}.json"
    TT.freeze_inputs(man, pred or f.pred, oof or f.oof, f.train, f.tune, out, ctx_rows=f.ctx, **f.inputs)
    return out


def _other_pred(f, p=0.61):
    out = f.dir / f"pred_{p}.jsonl"
    out.write_text(f.pred.read_text().replace('"p": 0.6', f'"p": {p}'))
    return out


def _other_oof(f, p=0.51):
    out = []
    for k, src in enumerate(f.oof):
        d = f.dir / f"other{p}" / f"oof{k}"
        shutil.copytree(src.parent, d)
        (d / src.name).write_text(src.read_text().replace('"p": 0.5', f'"p": {p}'))
        out.append(d / src.name)
    return out


# ------------------------------------------------------------------ B1: by hash, in the functions that open truth
def test_P1_second_evaluate_with_a_renamed_report_is_refused(tune_case):
    f = tune_case(strata=True)
    f.read_truth()
    f.evaluate()
    with pytest.raises(TT.TruthRefused, match="one look per candidate.*evaluate_started at log entry 2"):
        f.evaluate(report_path=f.dir / "tune_report_v2.json")
    assert not (f.dir / "tune_report_v2.json").exists()
    assert _events(f.log).count("evaluate_started") == 1 and _events(f.log)[-1] == "evaluate_refused"


def test_P2_second_truth_read_with_renamed_paths_is_refused(tune_case):
    f = tune_case()
    f.read_truth()
    with pytest.raises(TT.TruthRefused, match="one look per candidate.*truth_read_started at log entry 0"):
        f.read_truth(truth=f.dir / "t2.json", record=f.dir / "r2.json")
    assert not (f.dir / "t2.json").exists() and not (f.dir / "r2.json").exists()
    assert _events(f.log) == ["truth_read_started", "truth_written", "truth_read_refused"]


@pytest.mark.parametrize("same", ["adapter", "predictions", "oof", "one oof file"])
def test_a_new_freeze_of_the_same_candidate_is_still_the_same_candidate(tune_case, same):
    """One shared hash is enough: re-predicted with the same adapter, or an adapter hash changed around the same files."""
    f = tune_case()
    f.read_truth()
    new = {"adapter": "b" * 64, "pred": _other_pred(f), "oof": _other_oof(f)}
    if same == "one oof file":
        new["oof"][0] = f.oof[0]
    else:
        new.pop({"adapter": "adapter", "predictions": "pred", "oof": "oof"}[same])
    again = _refreeze(f, "freeze2", **new)
    with pytest.raises(TT.TruthRefused, match="one look per candidate"):
        f.read_truth(freeze=again, pred=new.get("pred"), oof=new.get("oof"), truth=f.dir / "t2.json",
                     record=f.dir / "r2.json")
    assert not (f.dir / "t2.json").exists()


def test_another_candidate_is_not_blocked(tune_case):
    f = tune_case()
    assert TT.look_key(f.freeze) == key_of(f.freeze)
    f.read_truth()
    f.evaluate()
    pred, oof = _other_pred(f), _other_oof(f)
    frz = _refreeze(f, "other", pred=pred, oof=oof, adapter="b" * 64)
    files = dict(truth_path=f.dir / "t2.json", record_path=f.dir / "r2.json")
    f.read_truth(freeze=frz, pred=pred, oof=oof, truth=files["truth_path"], record=files["record_path"])
    f.evaluate(freeze_path=frz, tune_pred_path=pred, oof_paths=oof, report_path=f.dir / "rep2.json", **files)
    assert _events(f.log) == ["truth_read_started", "truth_written", "evaluate_started", "report_written"] * 2
    for fz in (f.freeze, frz):
        prior = TT.prior_looks(TT.log_read(f.log), TT.look_key(fz))
        assert [len(prior[k]) for k in ("truth", "evaluate")] == [1, 1]


def test_an_evaluate_needs_exactly_its_own_logged_truth_read(tune_case):
    f = tune_case()
    TT.write_truth_record(f.truth_values, truth_path=f.truth, record_path=f.record, freeze_path=f.freeze,
                          contexts_path=f.contexts, tune_data_path=f.data, kalshi_db_sha256=TT.KALSHI_DB_SHA256)
    with pytest.raises(TT.TruthRefused, match="holds 0 truth reads of this candidate"):  # recorded, but not logged
        f.evaluate()
    assert not f.report.exists() and _events(f.log) == ["evaluate_refused"]


def test_N2_a_failed_read_or_evaluate_spends_the_look_and_a_refusal_before_truth_does_not(tune_case, monkeypatch):
    f = tune_case()
    good = f.contexts.read_text()
    f.contexts.write_text(good + "\n")
    with pytest.raises(TT.FreezeRefused):  # a touched input file is refused before anything is read
        f.read_truth()
    assert _events(f.log) == ["truth_read_refused"]
    f.contexts.write_text(good)
    f.read_truth()  # still allowed
    f.contexts.write_text(good + "\n")
    with pytest.raises(TT.TruthRefused, match="contexts_sha256"):
        f.evaluate()
    f.contexts.write_text(good)
    with monkeypatch.context() as m:
        m.setattr(TT, "report", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            f.evaluate()
    assert _events(f.log)[-3:] == ["evaluate_refused", "evaluate_started", "evaluate_failed"]
    with pytest.raises(TT.TruthRefused, match=r"one look per candidate.*\(failed\)"):
        f.evaluate()
    g = tune_case(sub="g")
    with pytest.raises(OSError):
        g.read_truth(fail=OSError("disk"))
    with pytest.raises(TT.TruthRefused, match=r"one look per candidate.*\(failed\)"):
        g.read_truth()


def test_P7_a_look_outside_the_wrapper_paths_is_seen_by_look_state(tune_case):
    f = tune_case()
    assert CD.look_state(paths_of(f), committed=OK) == "truth"
    files = dict(truth_path=f.dir / "hand_truth.json", record_path=f.dir / "hand_record.json")
    f.read_truth(truth=files["truth_path"], record=files["record_path"])
    with pytest.raises((CD.CandidateRefused, TT.TruthRefused), match="not the one the looks log recorded"):
        CD.look_state(paths_of(f), committed=OK)
    f.evaluate(report_path=f.dir / "hand_report.json", **files)
    with pytest.raises((CD.CandidateRefused, TT.TruthRefused), match="already holds an evaluate of this candidate"):
        CD.look_state(paths_of(f), committed=OK)


def test_look_state_refuses_the_candidates_file_names_logged_with_other_hashes(tune_case):
    f = tune_case()
    f.read_truth()  # for example: C2 was retrained and refrozen after its look
    f.evaluate()
    new = dict(pred=_other_pred(f), oof=_other_oof(f), adapter="b" * 64)
    p = dict(paths_of(f), freeze=str(_refreeze(f, "retrained", **new)))
    for k in ("truth", "record", "report"):
        Path(p[k]).rename(Path(p[k]).with_suffix(".old"))
    with pytest.raises(CD.CandidateRefused, match="from other inputs"):
        CD.look_state(p, committed=OK)


def test_log_entries_that_name_no_candidate_or_no_run_fail_closed(tune_case):
    f = tune_case()
    TT.log_append(f.log, "truth_read_started", truth_file="x.json")
    with pytest.raises(TT.TruthRefused, match="holds no hash that names its candidate"):
        f.read_truth()
    other = f.dir / "orphan.log"
    TT.log_append(other, "report_written", report_sha256="x")
    with pytest.raises(TT.TruthRefused, match="belongs to no started run"):
        f.read_truth(log=other)


def test_N4_a_second_look_at_the_same_time_is_refused_and_the_lock_is_released(tune_case):
    f = tune_case()
    with TT.look_lock(f.log):
        with pytest.raises(TT.LookRefused, match="another look is running"):
            f.read_truth()
    assert not f.log.exists()  # the refused run wrote nothing
    f.read_truth()
    assert not Path(str(f.log) + ".lock").exists()


# ------------------------------------------------------------------ C1's look, logged before the new fields
def test_C1_counts_as_looked_from_the_committed_log_in_its_old_format():
    entries = TT.log_read(TT.LOOKS_LOG)[:4]
    assert [e["event"] for e in entries] == ["truth_read_started", "truth_written", "evaluate_started", "report_written"]
    assert not any("main_adapter_sha256" in e or "started_seq" in e for e in entries)  # the log was not rewritten
    c1 = TT.look_key(ROOT / CD.C1_FREEZE)
    assert TT.LEGACY_LOOK_ADAPTERS == {c1["freeze_sha256"]: c1["main_adapter_sha256"]}
    prior = TT.prior_looks(entries, c1)
    assert [(r["outcome"], r["started"]["seq"]) for r in prior["truth"] + prior["evaluate"]] == [("written", 0),
                                                                                                 ("written", 2)]
    # C1's adapter under a new freeze with new predictions and new OOF files: still C1
    new = {"freeze_sha256": "0" * 64, "tune_pred_sha256": "1" * 64, "oof_sha256": ["2" * 64],
           "main_adapter_sha256": c1["main_adapter_sha256"]}
    with pytest.raises(TT.TruthRefused, match="one look per candidate"):
        TT.check_no_truth_read(entries, new)
    with pytest.raises(TT.TruthRefused, match="one look per candidate"):
        TT.check_no_evaluate(entries, new)
    TT.check_no_truth_read(entries, dict(new, main_adapter_sha256="3" * 64))  # another candidate is free to look


# ------------------------------------------------------------------ S1: select_final reads the looks log
GAINS = {"C1": (0.008, 0.13), "C2": (0.012, 0.10)}


def _key(kw, cid):
    return key_of(kw["root"] / SF.files(cid)["freeze"])


@pytest.mark.parametrize("cid", ["C1", "C2"])
def test_S1_a_report_from_a_second_look_is_refused(registered, tmp_path, cid):  # noqa: F811
    kw = _sel_setup(tmp_path, registered, GAINS)
    log_look(kw["log"], _key(kw, cid), cid, sha256_file(kw["root"] / SF.files(cid)["report"]), adapter_field=cid != "C1")
    with pytest.raises(S.SelectionRefused, match=f"{cid}: .*exactly one finished truth read.* holds 2"):
        SF.run(**kw)
    assert not kw["out"].exists()


def test_S1_one_truth_read_but_two_evaluates_is_refused(registered, tmp_path):  # noqa: F811
    kw = _sel_setup(tmp_path, registered, GAINS)
    TT.log_append(kw["log"], "evaluate_started", **_key(kw, "C2"))
    with pytest.raises(S.SelectionRefused, match="C2: .*exactly one finished evaluate.* holds 2"):
        SF.run(**kw)


def test_S1_an_edited_report_is_refused(registered, tmp_path):  # noqa: F811
    kw = _sel_setup(tmp_path, registered, GAINS)
    rep = kw["root"] / SF.files("C2")["report"]
    body = json.loads(rep.read_text())
    body["tune"]["vs_B"]["mean"] = 0.5
    rep.write_text(json.dumps(body))
    with pytest.raises(S.SelectionRefused, match=r"C2: .*not the one the looks log recorded: \['report_sha256'\]"):
        SF.run(**kw)


@pytest.mark.parametrize("block, field", [("truth_record", "record_sha256"), ("input_hashes", "truth_sha256"),
                                          ("input_hashes", "tune_pred_sha256"), ("truth_record", "freeze_sha256")])
def test_S1_every_hash_chains_from_the_log_to_the_report(registered, tmp_path, block, field):  # noqa: F811
    kw = _sel_setup(tmp_path, registered, GAINS)
    rep = json.loads((kw["root"] / SF.files("C2")["report"]).read_text())
    sha = sha256_file(kw["root"] / SF.files("C2")["report"])
    look = TT.check_spent_look(TT.log_read(kw["log"]), _key(kw, "C2"), report=rep, report_sha256=sha)
    assert [r["started"]["seq"] for r in look] == [4, 6]
    for value in ("other", None):
        rep[block][field] = value
        with pytest.raises(TT.TruthRefused, match=field):
            TT.check_spent_look(TT.log_read(kw["log"]), _key(kw, "C2"), report=rep, report_sha256=sha)


def test_S1_a_look_that_belongs_to_no_evaluated_candidate_is_refused(registered, tmp_path):  # noqa: F811
    """For example a retrained C2 (new adapter, predictions and OOF files), or C3, recorded not_run after a look."""
    kw = _sel_setup(tmp_path, registered, GAINS)
    TT.log_append(kw["log"], "truth_read_started", main_adapter_sha256="n" * 64, freeze_sha256="m" * 64)
    with pytest.raises(S.SelectionRefused, match=r"belong to no evaluated candidate \(entries \[8\]\)"):
        SF.run(**kw)


def test_S1_the_looks_log_must_be_committed_first(registered, tmp_path):  # noqa: F811
    kw = _sel_setup(tmp_path, registered, GAINS)

    def committed(paths):
        if any(Path(p) == kw["log"] for p in paths):
            raise TT.TruthRefused(f"{paths[0]} has uncommitted changes: commit it first")

    with pytest.raises(TT.TruthRefused, match="uncommitted"):
        SF.run(**dict(kw, committed=committed))
    assert not kw["out"].exists()


# ------------------------------------------------------------------ S4: TUNE rows comparable before any look
def data_with(src, out, change):
    rows = [json.loads(x) for x in Path(src).read_text(encoding="utf-8").splitlines()]
    D.write_rows([change(r) if r["split"] == "tune" else r for r in rows], out)
    return out


def test_S4_precheck_refuses_tune_rows_that_differ_from_C1s(real_data, tmp_path, monkeypatch):  # noqa: F811
    c1 = make_c1(tmp_path, real_data)
    kpm = data_with(real_data, tmp_path / "kpm.jsonl", lambda r: dict(r, b=r["b"] + 0.01))
    monkeypatch.setattr(CD, "DATA_SHA256", {False: sha256_file(kpm), True: "f" * 64})
    p = make_runs(tmp_path / "qwen_c", kpm)
    with pytest.raises(CD.CandidateRefused, match=r"the TUNE rows are not C1's: 8 rows vs 8, 0 task ids.*\['b'\].*no look"):
        CD.precheck(p, **c1)


def test_S4_extra_metadata_is_fine_and_a_missing_C1_file_refuses(real_data, tmp_path, monkeypatch):  # noqa: F811
    c1 = make_c1(tmp_path, real_data)
    kpm = data_with(real_data, tmp_path / "kpm.jsonl", lambda r: dict(r, venue="kalshi"))
    monkeypatch.setattr(CD, "DATA_SHA256", {False: sha256_file(kpm), True: "f" * 64})
    p = make_runs(tmp_path / "qwen_c", kpm)
    assert CD.precheck(p, **c1)["tune_rows_sha256"] == CD.tune_rows_sha256(CD.tune_rows_of(real_data)[1])
    with pytest.raises(CD.CandidateRefused, match="a file is missing"):
        CD.precheck(p, root=c1["root"], c1_root=tmp_path / "nowhere")
    _, tune = CD.tune_rows_of(kpm)
    with pytest.raises(CD.CandidateRefused, match="7 rows vs 8, 1 task ids in only one"):
        CD.check_tune_rows(tune[1:], **c1)


# ------------------------------------------------------------------ S5: a per-stratum interval known by hand
def test_S5_the_per_stratum_interval_is_the_exact_one():
    """One stratum, four events with one task each and gains +g, 0, 0, -g with g = KL(.5 || .25) = 0.143841. Of the 256
    resamples 1 has mean -g and 8 have -3g/4, so the exact 2.5% point is -3g/4 and the 97.5% point +3g/4 = 0.107881.
    Another stratum shares the events: resampling anything but this stratum's rows would move the interval."""
    rows = [{"task_id": f"t{i}", "event_id": f"e{i}", "stratum": "ladder", "b": b} for i, b in
            enumerate((0.25, 0.5, 0.5, 0.5))]
    preds = {"t0": 0.5, "t1": 0.5, "t2": 0.5, "t3": 0.25}
    rows += [{"task_id": f"s{i}", "event_id": f"e{i % 4}", "stratum": "siblings", "b": 0.1} for i in range(8)]
    preds.update({f"s{i}": 0.5 for i in range(8)})
    res = E.evaluate_strata({t: 0.5 for t in preds}, rows, preds, 1.0)["strata"]["ladder"]["vs_B"]
    assert res["mean"] == pytest.approx(0.0, abs=1e-12) and res["clusters"] == 4
    assert (res["lo"], res["hi"]) == (pytest.approx(-0.107881, abs=1e-6), pytest.approx(0.107881, abs=1e-6))


# ------------------------------------------------------------------ S5: end to end through the real functions
def contexts_for(tune, path, monkeypatch=None):
    """TUNE contexts and the D-74 list for these rows; with ``monkeypatch`` the D-74 pins point at them."""
    ctx = {r["task_id"]: {"task_id": r["task_id"], "target_id": f"kalshi:KXIPO-26-{i}", "event": f"KXIPO-26-{i}",
                          "clues": []} for i, r in enumerate(tune)}
    path.write_text(json.dumps({"split": "tune", "window": list(TT.TUNE_WINDOW), "rows": ctx}), encoding="utf-8")
    excluded = path.with_name("d74_excluded_tune.json")
    excluded.write_text(json.dumps({"contexts_tune_sha256": sha256_file(path).upper(), "excluded": d74.excluded_tasks(ctx)}),
                        encoding="utf-8")
    if monkeypatch is not None:
        monkeypatch.setattr(d74, "CONTEXTS_TUNE_SHA256", sha256_file(path))
        monkeypatch.setattr(d74, "EXCLUDED_FILE", excluded)
        monkeypatch.setattr(d74, "EXCLUDED_SHA256", d74.sha256_lf(excluded))
    return ctx, excluded


def write_preds(path, tune, p):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"task_id": r["task_id"], "p": p, "fallback": False}) + "\n" for r in tune),
                    encoding="utf-8")


def test_S5_end_to_end_truth_look_state_evaluate_look_state_selection(registered, tmp_path, monkeypatch):  # noqa: F811
    """record_tune_truth -> look_state -> evaluate_logged -> look_state -> select_final, all through one log, for C2 after
    a C1 with its own look. Only the kalshi.db reader is replaced."""
    data = registered
    train, tune = CD.tune_rows_of(data)
    ctx, _ = contexts_for(tune, tmp_path / "contexts.json", monkeypatch)
    monkeypatch.setattr(TT, "read_tune_truth", lambda *a, audit=None, **k: {r["task_id"]: 0.35 for r in tune})
    kw = _sel_setup(tmp_path, data, {}, not_run=("C3",))
    log = kw["log"]
    TT.log_append(log, "log_opened")

    def look(cid, mode, p_pred, oof_p, tag):
        runs = make_runs(tmp_path / f"runs_{cid}", data, mode=mode, tag=tag, oof_p=oof_p)
        f = {k: kw["root"] / v for k, v in SF.files(cid).items() if v is not None}
        f.update(pred=tmp_path / cid / "pred.jsonl", truth=tmp_path / cid / "truth.json", log=log,
                 record=f["report"].with_name(f"{cid}_record.json"))
        write_preds(f["pred"], tune, p_pred)
        TT.freeze_inputs(runs["main_manifest"], f["pred"], runs["oof"], train, tune, f["freeze"], ctx_rows=ctx,
                         data_path=data, tune_data_path=data, contexts_path=tmp_path / "contexts.json")
        common = dict(freeze_path=f["freeze"], contexts_path=tmp_path / "contexts.json", tune_data_path=data, data_path=data,
                      truth_path=f["truth"], record_path=f["record"], log_path=log, tune_pred_path=f["pred"],
                      oof_paths=runs["oof"])
        p = {"id": cid, **{k: str(f[k]) for k in ("freeze", "truth", "record", "report", "log")}}
        assert CD.look_state(p, committed=OK) == "truth"
        with pytest.raises(S.SelectionRefused, match=f"{cid}: no committed report"):
            SF.run(**kw)
        TT.record_tune_truth(ctx, {}, tune, "x.db", **common)
        assert CD.look_state(p, committed=OK) == "evaluate"
        TT.evaluate_logged(train, tune, ctx, report_path=f["report"], **common)
        with pytest.raises(CD.CandidateRefused, match="is taken"):
            CD.look_state(p, committed=OK)
        with pytest.raises(TT.TruthRefused, match="one look per candidate"):
            TT.record_tune_truth(ctx, {}, tune, "x.db", **dict(common, truth_path=tmp_path / cid / "t2.json",
                                                              record_path=tmp_path / cid / "r2.json"))
        with pytest.raises(TT.TruthRefused, match="one look per candidate"):
            TT.evaluate_logged(train, tune, ctx, report_path=tmp_path / cid / "rep2.json", **common)

    look("C1", "soft", 0.34, 0.30, "one")
    look("C2", "text", 0.36, 0.31, "two")
    res = SF.run(**kw)
    assert res["status"] == "SELECTED" and res["selected"] in ("C1", "C2") and res["not_run"][0]["id"] == "C3"
    entries = TT.log_read(log)
    one = ["truth_read_started", "truth_written", "evaluate_started", "report_written", "truth_read_refused",
           "evaluate_refused"]
    assert [e["event"] for e in entries] == ["log_opened"] + one * 2 + ["selection_written"]
    assert {c: entries[-1]["inputs"][c]["look_log_entries"] for c in ("C1", "C2")} == {"C1": [1, 3], "C2": [7, 9]}
    assert json.loads(kw["out"].read_text())["inputs"]["C2"]["look_log_entries"] == [7, 9]


# the git helpers of test_look_guards_cli.py
def identity(r):
    for k, v in (("user.email", "t@example.invalid"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(r, "config", k, v)


def commit(r, msg, push=False):
    _git(r, "add", ".")
    _git(r, "commit", "-qm", msg)
    if push:
        _git(r, "push", "-q", "origin", "HEAD")
    return _git(r, "rev-parse", "HEAD")


def write_review(r, sha, text="**Verdict: CLEAR.** One NIT.\n\nReviewed commit: {sha}\n", name="REVIEW_x.md"):
    f = r / "docs" / "reviews" / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text.format(sha=sha), encoding="utf-8")


def clone(origin, dest, branch):
    subprocess.run(["git", "clone", "-q", "-b", branch, str(origin), str(dest)], check=True)
    identity(dest)
    return dest


@pytest.mark.parametrize("freeze", sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("eval/qwen_*/*tune_inputs_freeze*.json")))
def test_the_real_log_refuses_a_second_look_at_C1_to_C5(freeze):
    """The committed log and the committed freezes: every one of these looks is spent."""
    entries, key = TT.log_read(ROOT / "eval/qwen_train1/tune_looks.log"), TT.look_key(ROOT / freeze)
    with pytest.raises(TT.LookRefused):
        TT.check_no_truth_read(entries, key)
    with pytest.raises(TT.LookRefused):
        TT.check_no_evaluate(entries, key)
