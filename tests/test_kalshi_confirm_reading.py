"""D-67e: the final reading of the Kalshi confirmation is combined with M1 in code, from scored.json and
memory_probe_result.json, and refuses without either. Synthetic data only; no model call, no database, no truth."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from implied.confirm import batching, frozen, runner, scoring

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "kalshi_confirm"
GO = "confirmed: Haiku 5.5 extracts clue signal zero-shot"
CONFOUNDED = "confounded: possible memory; only the HP-vs-HP0 increment is interpretable"
NOT_CONFIRMED = "not confirmed; the exploratory Haiku result does not replicate"
INCONCLUSIVE = "inconclusive: fallbacks"
SETS_SHA = "AB" * 32


def scored(g1=True, g2=True, m2=False, m3=False, fallbacks=False):
    """The fields of a scored.json that the reading uses, as ``scoring.analyse`` writes them."""
    out = {"G1": {"mean": 0.03 if g1 else -0.01, "lo": 0.01 if g1 else -0.02, "hi": 0.05, "pass": g1},
           "G2": {"mean": 0.04, "lo": 0.02 if g2 else -0.01, "hi": 0.06, "pass": g2},
           "primary_pass": g1 and g2,
           "memory": {"M2_flag": m2, "M2_HP0_direction_rate": 0.8 if m2 else 0.6, "M2_lower_95": 0.75 if m2 else 0.5,
                      "M3_flag": m3, "M3_G1_late_mean": -0.01 if m3 else 0.02, "M3_late_tasks": 400},
           "fallback": {"fallback_guard_tripped": fallbacks}}
    out["reading_before_M1"] = scoring.reading(out)
    return out


def probe(lo=0.55, flag=None, sets_sha=SETS_SHA, auc=0.6):
    post = {"items": 60, "scored": 58, "dropped_no_outcome": 2, "auc": auc, "lo": lo, "hi": 0.8}
    return {"sets_sha256": sets_sha, "predictions_sha256": "CD" * 32, "flag_rule": "post_cutoff AUC lower 95% bound > 0.65",
            "sets": {"post_cutoff": post, "positive_control": {"auc": 0.9, "lo": 0.8, "hi": 0.97, "scored": 60}},
            "flag": bool(lo is not None and lo > 0.65) if flag is None else flag, "control_detects_memory": True}


def test_go_needs_g1_g2_and_no_flag_from_m1_m2_m3():
    f = scoring.final_reading(scored(), probe(lo=0.55), SETS_SHA)
    assert f["reading"] == GO and f["memory_flags_raised"] == [] and not f["changed_by_M1"]
    assert f["M1"]["M1_flag"] is False and f["M1"]["post_cutoff_lower_95"] == 0.55


def test_m1_flag_turns_a_go_into_confounded():
    s = scored()
    assert s["reading_before_M1"] == GO
    f = scoring.final_reading(s, probe(lo=0.70), SETS_SHA)
    assert f["reading"] == CONFOUNDED and f["memory_flags_raised"] == ["M1"] and f["changed_by_M1"]


def test_m1_threshold_is_strictly_above_065():
    assert scoring.final_reading(scored(), probe(lo=0.65), SETS_SHA)["reading"] == GO
    assert scoring.final_reading(scored(), probe(lo=0.6501), SETS_SHA)["reading"] == CONFOUNDED


def test_m2_flag_gives_confounded_without_m1():
    f = scoring.final_reading(scored(m2=True), probe(lo=0.40), SETS_SHA)
    assert f["reading"] == CONFOUNDED and f["memory_flags_raised"] == ["M2"] and not f["changed_by_M1"]


def test_m3_flag_gives_confounded():
    f = scoring.final_reading(scored(m3=True), probe(lo=0.40), SETS_SHA)
    assert f["reading"] == CONFOUNDED and f["memory_flags_raised"] == ["M3"]


def test_not_confirmed_when_a_gate_fails_whatever_the_flags():
    for kw in ({"g1": False}, {"g2": False}, {"g1": False, "m2": True}):
        f = scoring.final_reading(scored(**kw), probe(lo=0.9), SETS_SHA)
        assert f["reading"] == NOT_CONFIRMED and "M1" in f["memory_flags_raised"]


def test_fallbacks_come_first():
    assert scoring.final_reading(scored(fallbacks=True), probe(lo=0.9), SETS_SHA)["reading"] == INCONCLUSIVE


def test_refuses_without_m1():
    with pytest.raises(scoring.ScoringRefused, match="no final reading without M1"):
        scoring.final_reading(scored(), None, SETS_SHA)
    with pytest.raises(scoring.ScoringRefused, match="no cohort analysis"):
        scoring.final_reading(None, probe(), SETS_SHA)


def test_refuses_a_malformed_or_inconsistent_m1_result():
    with pytest.raises(scoring.ScoringRefused, match="post_cutoff"):
        scoring.final_reading(scored(), {"sets": {}}, SETS_SHA)
    with pytest.raises(scoring.ScoringRefused, match="flag"):
        scoring.final_reading(scored(), probe(lo=0.70, flag=False), SETS_SHA)
    with pytest.raises(scoring.ScoringRefused, match="other probe sets"):
        scoring.final_reading(scored(), probe(sets_sha="EF" * 32), SETS_SHA)


def test_one_class_post_cutoff_set_cannot_flag_and_says_so():
    p = probe(lo=None, auc=None)
    p["sets"]["post_cutoff"] = {"items": 60, "scored": 30, "dropped_no_outcome": 30, "auc": None,
                                "note": "needs both outcomes"}
    f = scoring.final_reading(scored(), p, SETS_SHA)
    assert f["reading"] == GO and f["M1"]["auc_computable"] is False and f["M1"]["M1_flag"] is False
    nan = probe(lo=float("nan"))
    nan["flag"] = False
    assert scoring.final_reading(scored(), nan, SETS_SHA)["M1"]["auc_computable"] is False


def test_final_reading_from_files_refuses_if_either_file_is_missing(tmp_path):
    s, m = tmp_path / "scored.json", tmp_path / "memory_probe_result.json"
    with pytest.raises(scoring.ScoringRefused, match="cohort analysis"):
        scoring.final_reading_files(s, m, SETS_SHA)
    s.write_text(json.dumps(scored()), encoding="utf-8")
    with pytest.raises(scoring.ScoringRefused, match="M1 result"):
        scoring.final_reading_files(s, m, SETS_SHA)
    m.write_text(json.dumps(probe(lo=0.7)), encoding="utf-8")
    assert scoring.final_reading_files(s, m, SETS_SHA)["reading"] == CONFOUNDED


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"_kc_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_final_reading_script_prints_no_reading_without_m1(tmp_path, capsys):
    fr = load_script("final_reading")
    sets = tmp_path / "sets.json"
    sets.write_text("{}", encoding="utf-8")
    s = tmp_path / "scored.json"
    s.write_text(json.dumps(scored()), encoding="utf-8")
    assert fr.main(s, tmp_path / "missing.json", sets) == 2
    text = capsys.readouterr().out
    assert "REFUSED" in text and "FINAL READING" not in text and GO not in text
    m = tmp_path / "m1.json"
    m.write_text(json.dumps(probe(lo=0.3, sets_sha=scoring.sha256_file(sets))), encoding="utf-8")
    assert fr.main(s, m, sets) == 0
    assert f"FINAL READING (D-67e, with M1): {GO}" in capsys.readouterr().out


def test_score_confirm_refuses_without_m1_before_spending_the_look(tmp_path, monkeypatch):
    ids = [f"t{i:03}" for i in range(5)]
    sched = batching.plan({a: (ids, {}) for a in frozen.ARMS}, seed=5)
    msgs = {(a, t): f"{a} {t}" for a in frozen.ARMS for t in ids}

    def call(prompt):
        import re
        return {"status": "reply", "raw_reply": json.dumps({k: 0.4 for k in re.findall(r"^(k\d\d)$", prompt, re.M)})}

    r = runner.Runner(sched, msgs, {t: 0.25 for t in ids}, call, journal=tmp_path / "a.jsonl",
                      progress=tmp_path / "p.json", done=tmp_path / "done.json", predictions=tmp_path / "pred.json",
                      config={"t": 1}, sleep=lambda s: None, say=lambda *a: None)
    r.run()
    sc = load_script("score_confirm")
    monkeypatch.setattr(sc, "DONE", tmp_path / "done.json")
    monkeypatch.setattr(sc, "PREDICTIONS", tmp_path / "pred.json")
    monkeypatch.setattr(sc, "GUARD", tmp_path / "scored_guard.json")
    monkeypatch.setattr(sc, "M1_RESULT", tmp_path / "memory_probe_result.json")
    monkeypatch.setattr(sc, "load_kalshi_world", lambda *a, **k: pytest.fail("truth must not be read"))
    with pytest.raises(scoring.ScoringRefused, match="run score_probe.py first"):
        sc.main()
    assert not (tmp_path / "scored_guard.json").exists()


def test_end_to_end_with_analyse_on_synthetic_truths():
    rows = {t: {"task_id": t, "target_id": "m" + t, "event": e, "stratum": "ladder", "as_of": 0, "as_of_date": d,
                "crypto": False, "structure_class": "NONE", "v": {"p": 0.25, "fallback": False}}
            for t, e, d in (("a", "e1", "2026-09-10"), ("b", "e2", "2026-10-20"), ("c", "e3", "2026-11-02"),
                            ("d", "e4", "2026-10-16"))}
    truth = {"a": 0.7, "b": 0.8, "c": 0.75, "d": 0.65}
    hp = {"HP": {t: {"p": 0.7, "fallback": False} for t in rows}, "HP0": {t: {"p": 0.3, "fallback": False} for t in rows}}
    out = scoring.analyse(rows, hp, {"ladder": 0.25}, truth)
    assert out["G1"]["pass"] and out["G2"]["pass"] and out["reading_before_M1"] in (GO, CONFOUNDED)
    f0 = scoring.final_reading(out, probe(lo=0.3), SETS_SHA)
    assert f0["reading"] == out["reading_before_M1"]
    f1 = scoring.final_reading(out, probe(lo=0.8), SETS_SHA)
    assert f1["reading"] == CONFOUNDED


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
