"""G3 stage-2 guards (§13 item 6): hashes, Status FINAL, frozen text, stage-2 commit, HEAD == origin, clean tree,
one look, TEST_LOG row, statistics-started marker, restart rule, "not run" row. A throwaway git repo stands in for
the branch; the last tests pin the constants against the real frozen text."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from g3_gitrepo import BODY, freeze_block, make_repo, run
from implied.forecaster.g3 import common
from implied.forecaster.g3 import guards as G
from implied.forecaster.g3.common import CRYPTO, CULTURE, sha256_bytes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path)


def failed(checks):
    return {n for n, ok, _ in checks if not ok}


def test_good_repo_passes_every_guard(repo):
    cfg = repo.cfg
    assert not failed(G.check_repo_state(cfg)), failed(G.check_repo_state(cfg))
    G.raise_if_failed(G.check_repo_state(cfg), "good")


def test_status_must_be_final(repo):
    p = repo.path / "docs/build/G3_PREREG_DRAFT.md"
    text = p.read_text(encoding="utf-8")
    p.write_bytes(text.replace("Status: FINAL", "Status: DRAFT").encode())
    bad = failed(G.check_prereg(repo.cfg))
    assert "Status: FINAL" in bad and "text outside the freeze block == Amendment 1 copy (A1.8)" in bad


def test_text_outside_the_freeze_block_must_equal_the_amendment_copy(repo):
    p = repo.path / "docs/build/G3_PREREG_DRAFT.md"
    p.write_bytes(p.read_bytes().replace(b"Frozen text. H1 only.", b"Frozen text. H1 and H2."))
    assert "text outside the freeze block == Amendment 1 copy (A1.8)" in failed(G.check_prereg(repo.cfg))
    # editing only the freeze block is allowed (it is how the stage-2 hash gets written)
    p.write_bytes(p.read_bytes().replace(b"Frozen text. H1 and H2.", b"Frozen text. H1 only.")
                  .replace(b"**Freeze record.**", b"**Freeze record.** edited"))
    assert not failed(G.check_prereg(repo.cfg))


def test_crlf_checkout_is_tolerated(repo):
    p = repo.path / "docs/build/G3_PREREG_DRAFT.md"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert not failed(G.check_prereg(repo.cfg))


def test_reference_hash_must_match_the_recorded_one(repo):
    p = repo.path / "docs/build/G3_PREREG_DRAFT.md"
    text = p.read_text(encoding="utf-8")
    old = re.search(r"the reference copy\):\*\* `([0-9a-f]{64})`", text).group(1)
    p.write_bytes(text.replace(old, "0" * 64).encode())
    assert "reference copy SHA-256 == freeze block" in failed(G.check_prereg(repo.cfg))
    bad_cfg = G.GuardConfig(**{**repo.cfg.__dict__, "amendment_sha256": "1" * 64})
    assert "reference copy SHA-256 == frozen constant" in failed(G.check_prereg(bad_cfg))


def test_missing_or_two_freeze_blocks_fail(repo):
    p = repo.path / "docs/build/G3_PREREG_DRAFT.md"
    p.write_bytes(p.read_bytes().replace(G.FREEZE_END.encode(), b""))
    assert "freeze block" in failed(G.check_prereg(repo.cfg))


def test_stage2_commit_pending_fails(tmp_path):
    r = make_repo(tmp_path, with_stage2=False)
    assert failed(G.check_stage2_commit(r.cfg)) == {"stage-2 commit named in the freeze block"}


def test_stage2_code_must_be_unchanged_since_the_commit(repo):
    cfg = repo.cfg
    assert not failed(G.check_stage2_commit(cfg))
    repo.write("src/implied/app/not_scoring.py", "y = 2\n")  # outside the stage-2 code paths: allowed
    assert not failed(G.check_stage2_commit(cfg))
    repo.write("scripts/g3/score.py", "print('edited')\n")  # uncommitted edit of stage-2 code
    assert "stage-2 code unchanged since the stage-2 commit" in failed(G.check_stage2_commit(cfg))
    run(repo.path, "checkout", "--", "scripts/g3/score.py")
    repo.write("src/implied/forecaster/other.py", "x = 2\n")
    repo.commit_all("a later change to stage-2 code")  # committed and pushed, still refused
    assert "stage-2 code unchanged since the stage-2 commit" in failed(G.check_stage2_commit(cfg))


def test_stage2_commit_must_be_an_ancestor_of_head(repo):
    p = repo.path / "docs/build/G3_PREREG_DRAFT.md"
    text = p.read_text(encoding="utf-8")
    p.write_bytes(text.replace(repo.stage2, "f" * 40).encode())
    bad = failed(G.check_stage2_commit(repo.cfg))
    assert "stage-2 commit exists" in bad


def test_frozen_v12_and_ingest_code(repo):
    cfg = repo.cfg
    assert not failed(G.check_frozen_code(cfg))
    repo.write("src/implied/forecaster/shrinkage.py", "# tampered\n")
    assert "src/implied/forecaster/shrinkage.py == " + cfg.v12_commit[:7] in failed(G.check_frozen_code(cfg))
    run(repo.path, "checkout", "--", "src/implied/forecaster/shrinkage.py")
    repo.write("src/implied/data/ingest.py", "# patched ingest\n")
    assert "src/implied/data/ingest.py unchanged since the stage-1 commit" in failed(G.check_frozen_code(cfg))


def test_head_must_equal_origin(repo):
    cfg = repo.cfg
    assert not failed(G.check_head_equals_origin(cfg))
    repo.write("docs/note.md", "local only\n")
    repo.commit_all("unpushed", push=False)
    assert failed(G.check_head_equals_origin(cfg)) == {"HEAD == origin/g3-prereg"}
    run(repo.path, "push", "-q", "origin", "HEAD:g3-prereg")
    assert not failed(G.check_head_equals_origin(cfg))
    cfg2 = G.GuardConfig(**{**cfg.__dict__, "remote": "nowhere"})
    assert failed(G.check_head_equals_origin(cfg2))  # unreachable remote fails closed


def test_tree_must_be_clean(repo):
    cfg = repo.cfg
    assert not failed(G.check_clean_tree(cfg))
    (repo.path / "untracked.txt").write_text("x")
    assert not failed(G.check_clean_tree(cfg))  # §7: the TRACKED tree
    repo.write("src/implied/forecaster/other.py", "x = 99\n")
    assert failed(G.check_clean_tree(cfg))


def test_file_hash_guard(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert not failed(G.check_file_hash("a", f, sha256_bytes(b"abc")))
    assert failed(G.check_file_hash("a", f, "0" * 64))
    assert failed(G.check_file_hash("a", f, None))
    assert failed(G.check_file_hash("a", tmp_path / "missing", "0" * 64))


def test_raise_if_failed_lists_every_failure():
    with pytest.raises(G.GuardError) as e:
        G.raise_if_failed([("a", False, "x"), ("b", True, ""), ("c", False, "")], "scoring")
    assert "2 guard(s) failed" in str(e.value) and "- a: x" in str(e.value) and "- c" in str(e.value)


# ------------------------------------------------------------------ TEST_LOG rows, one look, restart
S, T, P = "a" * 64, "b" * 64, "c" * 64


def test_exec_rows_start_empty_and_registration_records_are_not_rows(repo):
    cfg = repo.cfg
    assert G.exec_rows(cfg) == []
    G.record_snapshot(cfg, S, start_utc="2027-01-04T00:05:00Z", end_utc="2027-01-04T02:00:00Z", failed_fetches=3)
    assert G.exec_rows(cfg) == []  # a snapshot record is not an execution row
    assert G.recorded_snapshot_sha(cfg) is None  # not committed yet
    repo.commit_all("record snapshot")
    assert G.recorded_snapshot_sha(cfg) == S


def test_one_look_first_look_then_refusal(repo, tmp_path):
    cfg, out = repo.cfg, tmp_path / "score"
    out.mkdir()
    d = G.decide_look(cfg, out, snapshot_sha=S, tasks_sha=T)
    assert (d.attempt, d.restart) == (1, False)
    G.append_exec_row(cfg, G.EV_STARTED, attempt=1, snapshot_sha=S, tasks_sha=T, predictions_sha=P, n=3200,
                      stage2=repo.stage2)
    rows = G.exec_rows(cfg)
    assert len(rows) == 1 and rows[0]["event"] == "scoring started" and rows[0]["tasks"] == T[:16]
    G.write_stats_marker(cfg, out, attempt=1, snapshot_sha=S, tasks_sha=T, predictions_sha=P, n=3200)
    assert (out / "STATISTICS_STARTED.json").is_file()
    assert [r["event"] for r in G.exec_rows(cfg)] == ["scoring started", "statistics started"]
    with pytest.raises(G.GuardError, match="statistics had started"):
        G.decide_look(cfg, out, snapshot_sha=S, tasks_sha=T)
    with pytest.raises(FileExistsError):  # the marker is exclusive-create: no second marker
        G.write_stats_marker(cfg, out, attempt=2, snapshot_sha=S, tasks_sha=T, predictions_sha=P, n=3200)


def test_marker_in_the_log_alone_also_blocks_a_restart(repo, tmp_path):
    """If the output directory was lost, the committed 'statistics started' row still refuses a second run."""
    cfg = repo.cfg
    G.append_exec_row(cfg, G.EV_STARTED, attempt=1, snapshot_sha=S, tasks_sha=T, n=1, stage2=repo.stage2)
    G.append_exec_row(cfg, G.EV_STATS, attempt=1, snapshot_sha=S, tasks_sha=T, n=1, stage2=repo.stage2)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    with pytest.raises(G.GuardError, match="one look only"):
        G.decide_look(cfg, fresh, snapshot_sha=S, tasks_sha=T)


def test_restart_allowed_only_before_any_statistic_with_identical_inputs(repo, tmp_path):
    cfg, out = repo.cfg, tmp_path / "score"
    out.mkdir()
    G.append_exec_row(cfg, G.EV_STARTED, attempt=1, snapshot_sha=S, tasks_sha=T, predictions_sha=P, n=3200,
                      stage2=repo.stage2)  # the run crashed after this row, before any statistic
    d = G.decide_look(cfg, out, snapshot_sha=S, tasks_sha=T)
    assert (d.attempt, d.restart) == (2, True) and len(d.prior_attempts) == 1
    # identical code and hashes only: a different task file, snapshot or stage-2 commit is not a restart
    with pytest.raises(G.GuardError, match="identical code and hashes"):
        G.decide_look(cfg, out, snapshot_sha=S, tasks_sha="d" * 64)
    with pytest.raises(G.GuardError, match="identical code and hashes"):
        G.decide_look(cfg, out, snapshot_sha="e" * 64, tasks_sha=T)
    G.append_exec_row(cfg, G.EV_STARTED, attempt=2, snapshot_sha=S, tasks_sha=T, n=3200, stage2="0" * 40)
    with pytest.raises(G.GuardError, match="identical code and hashes"):
        G.decide_look(cfg, out, snapshot_sha=S, tasks_sha=T)


def test_not_run_row_is_final(repo, tmp_path):
    cfg = repo.cfg
    man = {"snapshot": {"sha256": S}, "files": {"g3_tasks.jsonl": {"sha256": T}}, "n": 400, "q": 100, "events": 80,
           "reason": "N = 400 < 800; E = 80 < 100", "run": False}
    row = G.record_build(cfg, man)
    assert "not run" in row and "N = 400 < 800" in row
    rows = G.exec_rows(cfg)
    assert rows[0]["event"] == "not run" and rows[0]["n"] == "400"
    with pytest.raises(G.GuardError, match="'not run' row"):
        G.decide_look(cfg, tmp_path, snapshot_sha=S, tasks_sha=T)


def test_record_build_for_a_run_logs_hashes(repo):
    cfg = repo.cfg
    man = {"snapshot": {"sha256": S}, "files": {"g3_tasks.jsonl": {"sha256": T}, "g3_truth.jsonl": {"sha256": P}},
           "n": 3200, "q": 800, "events": 230, "fallback": False, "as_of_range": ["2026-12-08", "2026-12-24"], "run": True}
    G.record_build(cfg, man)
    assert G.recorded_task_hashes(cfg) is None  # not committed
    repo.commit_all("task build record")
    assert G.recorded_task_hashes(cfg) == {"tasks": T, "truth": P}
    assert G.exec_rows(cfg) == []


def test_exec_log_must_be_the_last_section(repo):
    cfg = repo.cfg
    G.append_exec_row(cfg, G.EV_STARTED, attempt=1, stage2=repo.stage2)
    G.record_snapshot(cfg, S, start_utc="a", end_utc="b", failed_fetches=0)  # a later section
    with pytest.raises(G.GuardError, match="last section"):
        G.append_exec_row(cfg, G.EV_STATS, attempt=1, stage2=repo.stage2)


# ------------------------------------------------------------------ constants against the real frozen text
REAL = (ROOT / "docs/build/G3_PREREG_DRAFT.md").read_text(encoding="utf-8")


def _set_from_text(name: str) -> set:
    block = re.search(rf"{name}\s*=\s*\{{(.*?)\}}", REAL, re.S).group(1)
    return set(re.findall(r'"([^"]+)"', block))


def test_slice_tag_lists_equal_the_frozen_section_6_1():
    assert _set_from_text("CRYPTO") == set(CRYPTO) and len(CRYPTO) == 18
    assert _set_from_text("CULTURE") == set(CULTURE) and len(CULTURE) == 10


def test_constants_equal_the_freeze_block_and_amendment():
    rec = G.parse_freeze_block(REAL)
    assert rec["stage1_commit"] == common.STAGE1_COMMIT and rec["stage1_sha256"] == common.STAGE1_FILE_SHA256
    assert rec["amendment_commit"] == common.AMENDMENT1_COMMIT and rec["amendment_sha256"] == common.AMENDMENT1_FILE_SHA256
    assert common.V12_COMMIT in REAL and common.PM_DB_SHA256.upper() in REAL
    for f, blob in common.INGEST_BLOBS.items():
        assert blob in REAL
    assert common.BUILDER_SEED == 4040 and common.SPLIT_SEED == 404 and common.Q_MAX == 800


def test_real_repo_reference_copies_match_the_recorded_hashes():
    cfg = G.GuardConfig()
    if subprocess.run(["git", "cat-file", "-e", f"{cfg.amendment_commit}^{{commit}}"], cwd=ROOT).returncode != 0:
        pytest.skip("Amendment 1 commit not present in this clone")
    assert not failed(G.check_prereg(cfg)), failed(G.check_prereg(cfg))
    assert not failed(G.check_frozen_code(cfg))


def test_v12_constants_equal_the_frozen_table():
    from implied.forecaster.shrinkage import SHRINK_CONFIGS
    cfg = SHRINK_CONFIGS["v1.2"]
    rows = re.findall(r"^\| (ladder|siblings|isolated|hidden-event) \| ([0-9.]+) \| ([0-9.]+) \|$", REAL, re.M)
    assert {r[0]: (float(r[1]), float(r[2])) for r in rows} == {
        k: (dict(cfg.params)[k], dict(cfg.base_rates)[k]) for k in dict(cfg.params)}


def test_code_paths_cover_forecaster_data_and_g3_scripts():
    assert set(G.STAGE2_CODE_PATHS) == {"src/implied/forecaster", "src/implied/data", "scripts/g3",
                                        "eval/shrinkage/train_cv.json"}
