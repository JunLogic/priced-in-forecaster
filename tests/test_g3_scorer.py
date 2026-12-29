"""G3 scorer (§13 item 5): four arms, H1 with its 95% lower bound, strata, slices, §6.2, predictions before truth.
Synthetic snapshots and a throwaway git repo only; the train-reference tests use pm.db and the train task file
READ-ONLY and are skipped when they are absent."""

import json
from pathlib import Path

import numpy as np
import pytest

from g3_gitrepo import make_repo
from g3_synth import make_snapshot
from implied.data import MarketStore
from implied.forecaster.g3 import builder as B
from implied.forecaster.g3 import guards as G
from implied.forecaster.g3 import scorer as S
from implied.forecaster.g3.common import STRATA, sha256_file, slice_counts
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import SHRINK_CONFIGS, shrink_prob
from implied.forecaster.tasks import load_tasks
from implied.forecaster.world import World

ROOT = Path(__file__).resolve().parents[1]
PM_DB = Path("E:/priced-in-pc/pm.db")
TRAIN_TASKS = Path("E:/priced-in-pc/priced-in/runs/tasks/train_v1_d32/train_masked.jsonl")
TRAIN_TABLE = Path("E:/priced-in-pc/priced-in/runs/shrinkage/table_train.jsonl")
real_data = pytest.mark.skipif(not (PM_DB.is_file() and TRAIN_TASKS.is_file()), reason="pm.db / train task file not on this machine")


def rec(i, stratum="isolated", event=None, q11=0.3, q12=0.25, near=0.4, base=0.16, flags=None, kind="copy_cross",
        cohort="continuing"):
    return {"task_id": f"t{i}", "event": event or f"e{i}", "stratum": stratum, "as_of": 1_800_000_000 + i * 86400,
            "cohort": cohort, "kind": kind, "family_v11": "copy", "family_v12": "ensemble", "q_v11": q11, "q_v12": q12,
            "p_nearest": near, "p_base": base, "fallback": False, "fallback_v12_only": False,
            "flags": flags or {"crypto": False, "culture": False, "rest": True, "without_crypto": True},
            "sports_candidate_in_context": i % 4 == 0, "sports_input_v11": i % 10 == 0, "sports_input_v12": False}


def test_klv_equals_the_registered_loss():
    y, p = np.array([0.0, 0.2, 1.0, 0.5]), np.array([0.3, 0.0, 0.9, 0.5])
    assert np.allclose(S.klv(y, p), [kl(a, b) for a, b in zip(y, p)])


def test_h1_statistic_and_pass_rule():
    rng = np.random.default_rng(0)
    n = 300
    truth_v = rng.uniform(0.05, 0.6, n)
    recs, truth = [], {}
    for i in range(n):
        y = float(truth_v[i])
        # v1.2 closer to y than v1.1 for most tasks
        recs.append(rec(i, event=f"e{i % 60}", q11=min(0.97, y + 0.25), q12=min(0.97, y + 0.05), near=0.5, base=0.2))
        truth[f"t{i}"] = y
    res = S.compute_statistics(recs, truth, edges=list(np.linspace(0.3, 3.5, 9)))
    d = np.array([kl(truth[r["task_id"]], r["q_v11"]) - kl(truth[r["task_id"]], r["q_v12"]) for r in recs])
    assert res["H1"]["mean"] == pytest.approx(d.mean()) and res["n"] == n and res["events"] == 60
    assert res["H1"]["lo"] > 0 and res["H1"]["lower_bound_gt_0"] and res["H1"]["verdict"] == "H1 supported"
    # reversed arms: v1.2 worse, bound below zero, "not supported" reported
    bad = [dict(r, q_v11=r["q_v12"], q_v12=r["q_v11"]) for r in recs]
    res2 = S.compute_statistics(bad, truth, edges=list(np.linspace(0.3, 3.5, 9)))
    assert res2["H1"]["verdict"] == "H1 not supported" and not res2["H1"]["lower_bound_gt_0"]
    # the bootstrap is the registered one (events, 2,000 draws, seed 0)
    from implied.forecaster.gates import cluster_bootstrap
    ref = cluster_bootstrap(list(d), [r["event"] for r in recs], 2000, 0)
    assert (res["H1"]["lo"], res["H1"]["hi"]) == (ref["lo"], ref["hi"])


def test_zero_effect_does_not_pass():
    recs = [rec(i, event=f"e{i % 40}", q11=0.3, q12=0.3) for i in range(200)]
    truth = {r["task_id"]: 0.2 for r in recs}
    res = S.compute_statistics(recs, truth, edges=list(np.linspace(0.3, 3.5, 9)))
    assert res["H1"]["mean"] == 0 and not res["H1"]["lower_bound_gt_0"]


def test_strata_slices_and_descriptive_blocks():
    recs, truth = [], {}
    flagsets = [{"crypto": True, "culture": False, "rest": False, "without_crypto": False},
                {"crypto": False, "culture": True, "rest": False, "without_crypto": True},
                {"crypto": True, "culture": True, "rest": False, "without_crypto": False},
                {"crypto": False, "culture": False, "rest": True, "without_crypto": True}]
    for i in range(160):
        s = STRATA[i % 4]
        recs.append(rec(i, stratum=s, event=f"e{i % 40}", flags=flagsets[(i // 4) % 4], q11=0.4, q12=0.3,
                        cohort="new" if i % 5 == 0 else "continuing", kind=["copy_cross", "ladder"][i % 2]))
        truth[f"t{i}"] = 0.1 + (i % 7) / 20
    res = S.compute_statistics(recs, truth, edges=list(np.linspace(0.3, 3.5, 9)))
    assert set(res["strata"]) == set(STRATA) | {"siblings+hidden-event"}
    assert res["strata"]["ladder"]["n"] == 40 and res["strata"]["siblings+hidden-event"]["n"] == 80
    sl = res["slices"]
    assert sl["crypto"]["n"] == 80 and sl["culture"]["n"] == 80 and sl["rest"]["n"] == 40 and sl["without_crypto"]["n"] == 80
    assert sl["overlap_crypto_and_culture_tasks"] == 40
    assert sl["crypto"]["share_tasks"] == pytest.approx(0.5) and sl["crypto"]["events"] > 0
    for k in ("crypto", "culture", "rest", "without_crypto"):
        assert set(sl[k]["mean_kl"]) == set(S.ARMS) and sl[k]["delta"]["n"] == sl[k]["n"]
    assert set(res["pairs"]) == {"v1.2_vs_nearest", "v1.2_vs_base_rate", "v1.1_vs_nearest"}
    assert res["cohort"]["new"]["n"] == 32 and res["cohort"]["continuing"]["n"] == 128
    assert set(res["v11_spec_kind"]) == {"copy_cross", "ladder"}
    assert res["abs_logit_q_decile_10"] is None or res["abs_logit_q_decile_10"]["n"] >= 0
    assert res["fallbacks_to_nearest"] == {"v1.1_failed": 0, "v1.2_only_failed": 0}
    assert res["sports"]["share_contexts_with_sports_candidate"] == pytest.approx(0.25)
    a = res["achieved"]
    assert a["n"] == 160 and a["events"] == 40 and a["m_eff"] == pytest.approx(4.0)
    assert a["projection_train"]["mde_x1.13"] > 0 and set(res["reliability_train_bins"]) == {"v1.1", "v1.2"}
    assert [x["group"] for x in res["strata"].values()][:1] == ["ladder"]


def test_an_empty_slice_is_reported_as_n_zero():
    recs = [rec(i, event=f"e{i % 20}") for i in range(60)]
    res = S.compute_statistics(recs, {r["task_id"]: 0.2 for r in recs}, edges=list(np.linspace(0.3, 3.5, 9)))
    assert res["slices"]["crypto"]["n"] == 0 and res["slices"]["crypto"]["delta"] is None
    assert res["slices"]["culture"]["share_tasks"] == 0 and res["slices"]["rest"]["n"] == 60


def test_decile_10_uses_the_frozen_train_edges():
    edges = S.decile_edges()
    assert len(edges) == 9 and edges[0] == pytest.approx(0.34333332700115804)
    hi = [rec(i, event=f"e{i}", q11=0.0005) for i in range(30)]  # |logit| = 7.6 > every edge -> decile 10
    res = S.compute_statistics(hi, {r["task_id"]: 0.1 for r in hi}, edges=edges)
    assert res["abs_logit_q_decile_10"]["n"] == 30 and res["abs_logit_q_decile_10"]["abs_logit_range"][0] == edges[8]


# ------------------------------------------------------------------ the train reference numbers (§6.1, §13)
@real_data
def test_slice_rule_reproduces_the_train_reference_counts():
    tasks = load_tasks(str(TRAIN_TASKS))
    store = MarketStore(PM_DB, readonly=True)
    by_id = {m.id: m for m in store.all_markets()}
    store.conn.close()
    sc = slice_counts(tasks, by_id)
    assert len(tasks) == 6000
    assert sc["crypto"]["tasks"] == 1094 and sc["crypto"]["events"] == 44
    assert sc["culture"]["tasks"] == 438 and sc["culture"]["events"] == 20
    assert sc["rest"]["tasks"] == 4476 and sc["rest"]["events"] == 251
    assert sc["overlap_crypto_and_culture_tasks"] == 8  # 1,094 + 438 - 1,524 flagged
    assert sc["crypto"]["share_tasks"] == pytest.approx(0.1823, abs=1e-3) and sc["culture"]["share_tasks"] == pytest.approx(0.073)
    assert sc["without_crypto"]["tasks"] == 6000 - 1094


@real_data
def test_prediction_path_reproduces_the_train_table():
    """predict_all on real train tasks (read-only pm.db) equals the registered build_table.py rows: v1.1 q, v1.2 q_v12,
    nearest and the stratum / kind labels."""
    if not TRAIN_TABLE.is_file():
        pytest.skip("train table not on this machine")
    tasks = load_tasks(str(TRAIN_TASKS))
    rows = {json.loads(x)["task_id"]: json.loads(x) for x in TRAIN_TABLE.read_text(encoding="utf-8").splitlines() if x.strip()}
    pick = tasks[::100][:60]
    for t in pick:
        t.truth = None  # the scorer's path never needs it
    world = World(MarketStore(PM_DB, readonly=True))
    out = S.predict_all(world, pick)
    world.store.conn.close()
    for r in out:
        row = rows[r["task_id"]]
        assert r["q_v11"] == pytest.approx(row["q"], abs=1e-9) and r["q_v12"] == pytest.approx(row["q_v12"], abs=1e-9)
        assert r["kind"] == row["kind"] and r["fallback"] == row["fallback"] and r["stratum"] == row["stratum"]
        assert r["p_nearest"] == pytest.approx(row["p_nearest"], abs=1e-9)


@real_data
def test_statistics_reproduce_the_train_in_sample_delta():
    """compute_statistics on the whole train table gives eval/shrinkage/train_cv.json's in-sample v1.2 - v1.1 numbers."""
    if not TRAIN_TABLE.is_file():
        pytest.skip("train table not on this machine")
    rows = [json.loads(x) for x in TRAIN_TABLE.read_text(encoding="utf-8").splitlines() if x.strip()]
    recs = [rec(i, stratum=r["stratum"], event=r["event"], q11=r["q"], q12=r["q_v12"], near=r["p_nearest"] or 0.5,
                base=dict(SHRINK_CONFIGS["v1.2"].base_rates)[r["stratum"]], kind=r["kind"]) | {"task_id": r["task_id"]}
            for i, r in enumerate(rows)]
    truth = {r["task_id"]: r["y"] for r in rows}
    res = S.compute_statistics(recs, truth)
    ref = json.loads((ROOT / "eval/shrinkage/train_cv.json").read_text(encoding="utf-8"))["train_breakdown_insample_refit"]
    for key, got in (("overall", res["H1"]),) + tuple((f"stratum:{s}", res["strata"][s]["delta"]) for s in STRATA):
        assert got["mean"] == pytest.approx(ref[key]["mean"], abs=2e-4), key  # frozen v1.2 vs the refit: same constants
        assert got["n"] == ref[key]["n"] and got["clusters"] == ref[key]["clusters"]
    assert res["n"] == 6000 and res["events"] == 314


# ------------------------------------------------------------------ predictions on a synthetic snapshot
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("g3score")
    snap = make_snapshot(d / "snap.db")
    out = d / "tasks"
    man = B.build_once(str(snap), str(out), sha256_file(snap), params=B.BuildParams(q_max=15, min_n=40, min_events=10))
    world = World(MarketStore(snap, readonly=True))
    tasks = S.load_public_tasks(str(out / "g3_tasks.jsonl"))
    return {"snap": snap, "dir": out, "man": man, "world": world, "tasks": tasks, "pred": S.predict_all(world, tasks)}


def test_v12_prediction_is_the_frozen_per_stratum_transform(synth):
    cfg = SHRINK_CONFIGS["v1.2"]
    lam, br = dict(cfg.params), dict(cfg.base_rates)
    for r in synth["pred"]:
        if r["fallback"]:
            assert r["q_v12"] == r["q_v11"] == r["p_nearest"]
        else:
            assert r["q_v12"] == pytest.approx(shrink_prob(r["q_v11"], br[r["stratum"]], lam[r["stratum"]], "logit"), abs=1e-9)
        assert r["p_base"] == br[r["stratum"]]


def test_prediction_records_carry_no_truth_and_label_cohorts(synth):
    assert all("truth" not in r and "y" not in r for r in synth["pred"])
    assert {r["cohort"] for r in synth["pred"]} <= {"new", "continuing"}
    assert len(synth["pred"]) == len(synth["tasks"]) == 60
    ss = S.sports_input_stats(synth["pred"])
    assert ss["tasks"] == 60 and 0 <= ss["share_contexts_with_sports_candidate"] <= 1


def test_the_task_file_without_truth_is_enforced(synth, tmp_path):
    p = tmp_path / "t.jsonl"
    t = synth["tasks"][0]
    t.truth = 0.3
    p.write_text(t.to_json() + "\n", encoding="utf-8")
    t.truth = None
    with pytest.raises(G.GuardError, match="must not carry truth"):
        S.load_public_tasks(str(p))


# ------------------------------------------------------------------ the guarded run, end to end
@pytest.fixture
def staged(tmp_path):
    repo = make_repo(tmp_path)
    snap = make_snapshot(tmp_path / "pm-test.db")  # a throwaway synthetic file, never pm-2027-01.db
    cfg = repo.cfg
    G.record_snapshot(cfg, sha256_file(snap), start_utc="2027-01-04T00:00:00Z", end_utc="2027-01-04T01:00:00Z", failed_fetches=0)
    repo.commit_all("record snapshot")
    out = tmp_path / "tasks"
    man = B.build_once(str(snap), str(out), G.recorded_snapshot_sha(cfg),
                       params=B.BuildParams(q_max=15, min_n=40, min_events=10))
    G.record_build(cfg, man)
    repo.commit_all("record build")
    return {"repo": repo, "cfg": cfg, "snap": snap, "tasks": out, "score": tmp_path / "score", "man": man}


def run_score(st):
    return S.score_run(st["cfg"], str(st["snap"]), str(st["tasks"]), str(st["score"]), log=lambda *_: None)


def test_full_run_order_log_row_before_truth_marker_before_statistics(staged, monkeypatch):
    cfg, events = staged["cfg"], []
    real_truth, real_stats = S.load_truth, S.compute_statistics

    def spy_truth(path):
        rows = G.exec_rows(cfg)
        events.append(("truth", [r["event"] for r in rows], (staged["score"] / "attempt-1" / "predictions.jsonl").is_file(),
                       (staged["score"] / "STATISTICS_STARTED.json").exists()))
        return real_truth(path)

    def spy_stats(*a, **k):
        events.append(("stats", [r["event"] for r in G.exec_rows(cfg)], (staged["score"] / "STATISTICS_STARTED.json").is_file()))
        return real_stats(*a, **k)

    monkeypatch.setattr(S, "load_truth", spy_truth)
    monkeypatch.setattr(S, "compute_statistics", spy_stats)
    res = run_score(staged)
    assert events[0] == ("truth", ["scoring started"], True, False)  # row + predictions exist, no marker yet, before truth
    assert events[1] == ("stats", ["scoring started", "statistics started"], True)  # marker (file + row) before any statistic
    assert [r["event"] for r in G.exec_rows(cfg)] == ["scoring started", "statistics started", "scoring completed"]
    assert res["statistics"]["n"] == 60 and "verdict" in res["statistics"]["H1"]
    on_disk = json.loads((staged["score"] / "results.json").read_text(encoding="utf-8"))
    assert on_disk["predictions_sha256"] == sha256_file(staged["score"] / "attempt-1" / "predictions.jsonl")
    assert on_disk["tasks_sha256"] == staged["man"]["files"]["g3_tasks.jsonl"]["sha256"]
    # one look: a second run is refused, whatever happens next
    staged["repo"].commit_all("scored")
    with pytest.raises(G.GuardError, match="statistics had started"):
        run_score(staged)


def test_refused_when_a_guard_fails(staged):
    repo = staged["repo"]
    (repo.path / "src/implied/forecaster/other.py").write_text("x = 5\n")  # dirty tree + changed stage-2 code
    with pytest.raises(G.GuardError) as e:
        run_score(staged)
    assert "tracked tree is clean" in str(e.value) and "stage-2 code unchanged" in str(e.value)
    assert not (staged["score"] / "attempt-1").exists()  # nothing was started
    assert G.exec_rows(staged["cfg"]) == []


def test_refused_when_the_snapshot_or_task_hash_differs(staged):
    with open(staged["snap"], "ab") as f:
        f.write(b"x")
    with pytest.raises(G.GuardError, match="snapshot SHA-256"):
        run_score(staged)


def test_refused_when_the_build_was_not_run(staged):
    mp = staged["tasks"] / "manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["run"], man["reason"] = False, "N = 400 < 800"
    mp.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(G.GuardError, match="manifest says the run is on"):
        run_score(staged)


def test_refused_before_the_stage2_commit_is_named(tmp_path):
    repo = make_repo(tmp_path, with_stage2=False)
    snap = make_snapshot(tmp_path / "pm-test.db")
    with pytest.raises(G.GuardError, match="stage-2 commit named"):
        S.score_run(repo.cfg, str(snap), str(tmp_path / "none"), str(tmp_path / "s")) if False else \
            G.raise_if_failed(G.check_repo_state(repo.cfg), "G3 scorer")


def test_a_crash_before_the_log_row_is_restartable_and_leaves_no_row(staged, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("crash in predictions")
    monkeypatch.setattr(S, "predict_all", boom)
    with pytest.raises(RuntimeError):
        run_score(staged)
    assert G.exec_rows(staged["cfg"]) == [] and (staged["score"] / "attempt-1").is_dir()
    monkeypatch.undo()
    res = run_score(staged)  # a clean second start: the partial attempt directory is kept, a new one is used
    assert (staged["score"] / "attempt-2" / "predictions.jsonl").is_file() and res["attempt"] == 1


def test_crash_after_the_row_before_any_statistic_restarts_with_its_own_row(staged, monkeypatch):
    real = S.load_truth
    monkeypatch.setattr(S, "load_truth", lambda p: (_ for _ in ()).throw(RuntimeError("crash after the row")))
    with pytest.raises(RuntimeError):
        run_score(staged)
    assert [r["event"] for r in G.exec_rows(staged["cfg"])] == ["scoring started"]
    assert not (staged["score"] / "STATISTICS_STARTED.json").exists()
    monkeypatch.setattr(S, "load_truth", real)
    with pytest.raises(G.GuardError, match="tracked tree is clean"):  # the crashed run's row must be committed + pushed
        run_score(staged)
    staged["repo"].commit_all("crashed run row")
    res = run_score(staged)
    assert res["attempt"] == 2 and res["restart"] is True
    ev = [(r["event"], r["attempt"]) for r in G.exec_rows(staged["cfg"])]
    assert ev == [("scoring started", "1"), ("scoring started", "2"), ("statistics started", "2"), ("scoring completed", "2")]


def test_crash_after_the_marker_is_final(staged, monkeypatch):
    monkeypatch.setattr(S, "compute_statistics", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("crash in statistics")))
    with pytest.raises(RuntimeError):
        run_score(staged)
    assert (staged["score"] / "STATISTICS_STARTED.json").is_file()
    monkeypatch.undo()
    staged["repo"].commit_all("crashed after statistics started")
    with pytest.raises(G.GuardError, match="statistics had started"):
        run_score(staged)
