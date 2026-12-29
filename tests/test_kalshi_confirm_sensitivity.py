"""D-67d: the confirmation scorer's reported-only additions (prediction distribution, Polymarket B in the shrink step,
bootstrap by situation cluster) and the numbers file. Synthetic data only; no model call, no database, no truth."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from implied.confirm import scoring
from implied.forecaster.gates import cluster_bootstrap

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = ROOT / "eval" / "signal_confirm"

BASE = {"ladder": 0.38, "isolated": 0.29, "siblings": 0.38, "hidden-event": 0.38}
TRUTH = {"a": 0.6, "b": 0.1, "c": 0.35, "d": 0.2, "e": 0.5, "f": 0.45}
HP = {"a": 0.5, "b": 0.05, "c": 0.4, "d": 0.3, "e": 0.62, "f": 0.4}
HP0 = {"a": 0.36, "b": 0.24, "c": 0.3, "d": 0.33, "e": 0.4, "f": 0.38}


def rows():
    mk = lambda tid, ev, stratum, date: {  # noqa: E731
        "task_id": tid, "target_id": "m" + tid, "event": ev, "stratum": stratum, "as_of": 0, "as_of_date": date,
        "crypto": False, "structure_class": "NONE", "v": {"p": 0.3, "fallback": False}}
    return {"a": mk("a", "e1", "ladder", "2026-09-10"), "b": mk("b", "e1", "isolated", "2026-10-20"),
            "c": mk("c", "e2", "ladder", "2026-11-02"), "d": mk("d", "e2", "siblings", "2026-10-16"),
            "e": mk("e", "e3", "ladder", "2026-09-20"), "f": mk("f", "e4", "isolated", "2026-11-12")}


def preds():
    return {"HP": {t: {"p": p, "fallback": False} for t, p in HP.items()},
            "HP0": {t: {"p": p, "fallback": False} for t, p in HP0.items()}}


def sigma(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    return math.log(p / (1 - p))


def kl_hand(y, q):
    return y * math.log(y / q) + (1 - y) * math.log((1 - y) / (1 - q))


CLUSTERS = {"e1": "c1", "e2": "c1", "e3": "c2", "e4": "c3"}


def full():
    return scoring.analyse(rows(), preds(), BASE, TRUTH, pm_base=scoring.PM_TRAIN_B, clusters=CLUSTERS)


def test_registered_polymarket_values_and_b_fit_agree():
    assert scoring.PM_TRAIN_B == {"ladder": 0.255, "siblings": 0.249, "isolated": 0.163, "hidden-event": 0.255}
    fit = json.loads((CONFIRM / "b_fit.json").read_text(encoding="utf-8"))
    assert fit["sensitivity_pm_train_b"] == scoring.PM_TRAIN_B


def test_polymarket_b_changes_the_shrink_step_only():
    out, r = full(), rows()
    s = out["sensitivity"]["polymarket_b_in_shrink"]
    pm = scoring.PM_TRAIN_B
    q = {t: sigma(0.56 * logit(HP[t]) + 0.44 * logit(pm[r[t]["stratum"]])) for t in r}
    q0 = {t: sigma(0.55 * logit(HP0[t]) + 0.45 * logit(pm[r[t]["stratum"]])) for t in r}
    kb = {t: kl_hand(TRUTH[t], BASE[r[t]["stratum"]]) for t in r}  # the reference is still the Kalshi B
    kv = {t: kl_hand(TRUTH[t], 0.3) for t in r}
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    assert s["G1"]["mean"] == pytest.approx(mean([kb[t] - kl_hand(TRUTH[t], q[t]) for t in r]), abs=1e-9)
    assert s["G2"]["mean"] == pytest.approx(mean([kv[t] - kl_hand(TRUTH[t], q[t]) for t in r]), abs=1e-9)
    assert s["HP0_shrunk_minus_HP_shrunk"]["mean"] == pytest.approx(
        mean([kl_hand(TRUTH[t], q0[t]) - kl_hand(TRUTH[t], q[t]) for t in r]), abs=1e-9)
    # the pre-registered numbers do not move
    base_only = scoring.analyse(rows(), preds(), BASE, TRUTH)
    for k in ("G1", "G2", "mean_kl", "primary_pass", "memory", "reading_before_M1"):
        assert out[k] == base_only[k]
    assert "polymarket_b_in_shrink" not in base_only["sensitivity"]


def test_situation_cluster_bootstrap_resamples_clusters_not_events():
    out = full()
    s = out["sensitivity"]["situation_cluster_bootstrap"]
    assert s["clusters"] == 3 and s["G1"]["clusters"] == 3 and out["G1"]["clusters"] == 4
    assert s["G1"]["mean"] == pytest.approx(out["G1"]["mean"])
    r = rows()
    ids = sorted(r)
    g1 = np.array([kl_hand(TRUTH[t], BASE[r[t]["stratum"]]) -
                   kl_hand(TRUTH[t], sigma(0.56 * logit(HP[t]) + 0.44 * logit(BASE[r[t]["stratum"]]))) for t in ids])
    want = cluster_bootstrap(g1, [CLUSTERS[r[t]["event"]] for t in ids], n_boot=2000, seed=0)
    assert s["G1"]["lo"] == pytest.approx(want["lo"]) and s["G1"]["hi"] == pytest.approx(want["hi"])
    # one cluster per event gives the event bootstrap back
    same = scoring.analyse(rows(), preds(), BASE, TRUTH, clusters={e: e for e in CLUSTERS})
    assert same["sensitivity"]["situation_cluster_bootstrap"]["G1"] == {k: v for k, v in out["G1"].items() if k != "pass"}


def test_a_task_without_a_situation_cluster_is_refused():
    with pytest.raises(scoring.ScoringRefused, match="no situation cluster"):
        scoring.analyse(rows(), preds(), BASE, TRUTH, clusters={"e1": "c1"})


def test_prediction_distribution_deciles_per_stratum():
    out, r = full(), rows()
    d = out["sensitivity"]["prediction_distribution"]
    assert d["percentiles"] == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert set(d) == {"percentiles", "all", "ladder", "isolated", "siblings"}
    assert d["all"]["n"] == 6 and d["ladder"]["n"] == 3
    lad = sorted(t for t in r if r[t]["stratum"] == "ladder")
    q = [sigma(0.56 * logit(HP[t]) + 0.44 * logit(BASE["ladder"])) for t in lad]
    assert d["ladder"]["HP_shrunk"] == pytest.approx(list(np.percentile(q, range(0, 101, 10))), abs=1e-6)
    assert d["ladder"]["B"] == [0.38] * 11 and d["isolated"]["B"] == [0.29] * 11
    assert d["all"]["HP0_shrunk"][0] == pytest.approx(min(
        sigma(0.55 * logit(HP0[t]) + 0.45 * logit(BASE[r[t]["stratum"]])) for t in r), abs=1e-6)


def test_numbers_file_puts_the_final_reading_first_and_labels_the_sensitivities():
    out = full()
    probe = {"sets_sha256": "AB" * 32, "flag": False,
             "sets": {"post_cutoff": {"auc": 0.55, "lo": 0.41, "hi": 0.69, "scored": 59},
                      "positive_control": {"auc": 0.91, "lo": 0.83}}}
    final = scoring.final_reading(out, probe, "AB" * 32)
    text = scoring.numbers_markdown(out, final)
    first = [l for l in text.splitlines() if l.strip()][1]
    assert first == f"**Final reading (D-67e, code-combined with M1): {final['reading']}**"
    assert "## SENSITIVITY (D-67d; reported only, never GO)" in text
    assert text.index("## PRIMARY") < text.index("## SENSITIVITY")
    assert "Polymarket B in the shrink step" in text and "bootstrap by situation cluster (3 clusters)" in text
    assert f"{out['G1']['mean']:+.4f}" in text and "| ladder | 3 | HP_shrunk |" in text


def test_score_confirm_docstring_names_the_numbers_file_it_writes():
    src = (ROOT / "scripts" / "kalshi_confirm" / "score_confirm.py").read_text(encoding="utf-8")
    assert "SIGNAL_CONFIRM_RESULT_numbers.md" in src.split('"""')[1]
    assert '"SIGNAL_CONFIRM_RESULT_numbers.md").write_text(scoring.numbers_markdown(' in src


def test_score_confirm_end_to_end_on_synthetic_inputs(tmp_path, monkeypatch):
    """score_confirm.main with every path in tmp_path and the truth readers replaced: it writes scored.json (with the
    sensitivities and the final reading) and the numbers file, and spends the one look exactly once."""
    import importlib.util

    from implied.confirm import runner

    spec = importlib.util.spec_from_file_location("_kc_score_confirm_e2e", ROOT / "scripts" / "kalshi_confirm" /
                                                  "score_confirm.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    conf = tmp_path / "eval"
    conf.mkdir()
    (conf / "contexts.json").write_text(json.dumps({"rows": rows()}), encoding="utf-8")
    (conf / "b_fit.json").write_text(json.dumps({"b": BASE, "sensitivity_pm_train_b": scoring.PM_TRAIN_B}),
                                     encoding="utf-8")
    (conf / "cohort.json").write_text(json.dumps({"events": [{"event": e, "situation_cluster": c}
                                                             for e, c in CLUSTERS.items()]}), encoding="utf-8")
    (conf / "memory_probe_sets.json").write_text("{}", encoding="utf-8")
    sets_sha = runner.sha256_file(conf / "memory_probe_sets.json")
    (conf / "memory_probe_result.json").write_text(json.dumps(
        {"sets_sha256": sets_sha, "flag": False, "sets": {"post_cutoff": {"auc": 0.5, "lo": 0.35, "hi": 0.65}}}),
        encoding="utf-8")
    pred = tmp_path / "predictions.json"
    pred.write_text(json.dumps({"arms": preds()}), encoding="utf-8")
    (tmp_path / "done.json").write_text(json.dumps({"predictions_sha256": runner.sha256_file(pred),
                                                    "config_sha256": "X"}), encoding="utf-8")
    for name, value in {"CONFIRM": conf, "DONE": tmp_path / "done.json", "PREDICTIONS": pred,
                        "GUARD": tmp_path / "guard.json", "M1_RESULT": conf / "memory_probe_result.json",
                        "PROBE_SETS": conf / "memory_probe_sets.json", "RESULTS": conf / "results"}.items():
        monkeypatch.setattr(sc, name, value)
    monkeypatch.setattr(sc, "load_kalshi_world", lambda *a, **k: None)
    monkeypatch.setattr(sc.scoring, "load_truths", lambda world, r: dict(TRUTH))
    monkeypatch.setattr(sc.scoring, "sealed_flags", lambda db, r: {t: False for t in r})
    assert sc.main() == 0
    out = json.loads((conf / "results" / "scored.json").read_text(encoding="utf-8"))
    assert out["final"]["reading"] == scoring.reading(out) and out["final"]["M1"]["M1_flag"] is False
    assert {"polymarket_b_in_shrink", "situation_cluster_bootstrap", "prediction_distribution"} <= set(out["sensitivity"])
    text = (conf / "results" / "SIGNAL_CONFIRM_RESULT_numbers.md").read_text(encoding="utf-8")
    assert out["final"]["reading"] in text.splitlines()[2]
    with pytest.raises(scoring.ScoringRefused, match="one look"):
        sc.main()


def test_every_cohort_event_has_a_situation_cluster():
    cohort = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    rows_ = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))["rows"]
    clusters = {e["event"]: e["situation_cluster"] for e in cohort["events"]}
    assert {r["event"] for r in rows_.values()} <= set(clusters)
    assert len(set(clusters.values())) == 228
