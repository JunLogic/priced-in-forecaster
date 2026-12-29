"""Fixes for docs/reviews/REVIEW_qwen_select_452f8e6.md, the git side (S2, S3) and the real commands (S5): every test runs
in a temporary repository with its own bare "origin". ``Box`` holds a copy of the package and the scripts, C1's committed
looks log (hashes only) and a synthetic C2; only the kalshi.db reader is replaced there. No network, no real data."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from implied.distill import candidate as CD, d74, tunetruth as TT
from implied.distill.manifest import sha256_file
from test_c2c5_tune_tooling import ROOT, _git, make_c1, make_runs, real_data  # noqa: F401
from test_look_guards import clone, commit, contexts_for, data_with, identity, write_preds, write_review

PY = r"E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"  # the interpreter tune_candidate.ps1 names


# ------------------------------------------------------------------ S2: -Cleared
@pytest.fixture
def repo(tmp_path):
    """A repository with its bare origin: branch qwen-select, code, a looks log, all pushed."""
    (tmp_path / "origin").mkdir()
    _git(tmp_path / "origin", "init", "-q", "--bare")
    r = tmp_path / "wt"
    (r / "src").mkdir(parents=True)
    _git(r, "init", "-q", "-b", "qwen-select")
    identity(r)
    _git(r, "remote", "add", "origin", str(tmp_path / "origin"))
    (r / "src" / "a.py").write_text("x = 1\n")
    (r / ".gitattributes").write_text("* text=auto eol=lf\n")
    log = r / "eval" / "qwen_train1" / "tune_looks.log"
    TT.log_append(log, "truth_read_started", freeze_sha256="c1")
    commit(r, "code and log")
    _git(r, "push", "-q", "origin", "qwen-select", "qwen-select:main")
    _git(r, "fetch", "-q", "origin")
    return r, log


def test_P5_S2_only_a_full_commit_sha_counts_as_cleared(repo):
    r, _ = repo
    head = _git(r, "rev-parse", "HEAD")
    write_review(r, head)
    top = commit(r, "review")
    for ref in ("qwen-select", "HEAD^{commit}", "HEAD@{0}", "origin/qwen-select", head[:12], head.upper(), head + " ",
                "HEAD", "", None):
        with pytest.raises(CD.CandidateRefused, match="full 40-character SHA"):
            CD.check_cleared(ref, repo=r)
    assert CD.check_cleared(head, repo=r) == top
    with pytest.raises(CD.CandidateRefused, match="not an ancestor"):  # a tree, not a commit
        CD.check_cleared(_git(r, "rev-parse", "HEAD^{tree}"), repo=r)


def test_S2_the_sha_needs_a_committed_clear_review(repo):
    r, _ = repo
    sha = _git(r, "rev-parse", "HEAD")
    with pytest.raises(CD.CandidateRefused, match="no committed review clears"):  # HEAD itself, reviewed by nobody
        CD.check_cleared(sha, repo=r)
    write_review(r, sha)
    with pytest.raises(CD.CandidateRefused, match="no committed review clears"):  # written but not committed
        CD.check_cleared(sha, repo=r)
    commit(r, "review")
    CD.check_cleared(sha, repo=r)
    assert CD.find_review(sha, r) == "HEAD:docs/reviews/REVIEW_x.md"
    write_review(r, sha, "**Verdict: BLOCK.** One finding.\n\nReviewed commit: {sha}\n")
    commit(r, "blocked")
    with pytest.raises(CD.CandidateRefused, match="no committed review clears"):
        CD.check_cleared(sha, repo=r)


def test_S2_a_review_on_origin_main_counts(repo, tmp_path):
    r, _ = repo
    sha = _git(r, "rev-parse", "HEAD")
    other = clone(tmp_path / "origin", tmp_path / "other", "main")
    write_review(other, sha)
    commit(other, "review on main", push=True)
    _git(r, "fetch", "-q", "origin")
    CD.check_cleared(sha, repo=r)
    assert CD.find_review(sha, r) == "origin/main:docs/reviews/REVIEW_x.md"


@pytest.mark.parametrize("text, ok", [
    ("**Verdict: CLEAR.** Nothing blocks.\nCommit {sha}", True), ("# Review\n\nVerdict: CLEAR\n{sha}", True),
    ("**Verdict:** CLEAR on {sha}", True), ("- Verdict: CLEAR for `{sha}`.", True),
    ("Verdict: CLEAR", False), ("{sha}", False), ("Verdict: CLEARLY not. {sha}", False),
    ("Verdict: CLEAR once B1 is fixed. {sha}", False), ("Verdict: BLOCK. {sha}", False),
    ("Verdict: NOT CLEAR. {sha}", False), ("Verdict: BLOCK {sha}\nVerdict: CLEAR", False),
    ("Verdict: CLEAR\nVerdict: BLOCK for C3\n{sha}", False), ("The earlier review said CLEAR for {sha}", False)])
def test_S2_what_a_clear_review_says(text, ok):
    sha = "0123456789abcdef0123456789abcdef01234567"
    assert CD.review_clears(text.format(sha=sha), sha) is ok
    assert not CD.review_clears(text.format(sha=sha + "0"), sha) and not CD.review_clears(text.format(sha=sha[:12]), sha)


# ------------------------------------------------------------------ S3: the guard state is committed and on origin
def test_S3_passes_only_when_the_log_is_committed_and_head_is_on_origin(repo):
    r, log = repo
    assert CD.check_guard_state(repo=r, log_path=log) == {"head": _git(r, "rev-parse", "HEAD"), "branch": "qwen-select"}
    TT.log_append(log, "truth_read_started", freeze_sha256="c2")
    with pytest.raises(TT.TruthRefused, match="uncommitted changes"):
        CD.check_guard_state(repo=r, log_path=log)
    commit(r, "look")
    with pytest.raises(CD.CandidateRefused, match="is not origin/qwen-select"):
        CD.check_guard_state(repo=r, log_path=log)
    _git(r, "push", "-q", "origin", "HEAD")
    CD.check_guard_state(repo=r, log_path=log)
    _git(r, "checkout", "-q", "--detach")
    with pytest.raises(CD.CandidateRefused, match="detached"):
        CD.check_guard_state(repo=r, log_path=log)
    _git(r, "checkout", "-q", "qwen-select")
    log.unlink()
    with pytest.raises(TT.TruthRefused, match="uncommitted changes"):  # P3: the log deleted
        CD.check_guard_state(repo=r, log_path=log)


def test_S3_P4_a_look_commit_that_was_reset_or_reverted_is_still_seen(repo):
    r, log = repo
    before, old = _git(r, "rev-parse", "HEAD"), log.read_bytes()
    TT.log_append(log, "truth_read_started", freeze_sha256="c2")
    commit(r, "look, never pushed")
    _git(r, "reset", "-q", "--hard", before)  # P4: the state from before the look, HEAD == origin
    with pytest.raises(CD.CandidateRefused, match="holds entries this one lacks"):
        CD.check_guard_state(repo=r, log_path=log)
    _git(r, "reflog", "expire", "--expire=now", "--all")
    CD.check_guard_state(repo=r, log_path=log)  # nothing left that shows it: why the wrapper pushes each look commit
    TT.log_append(log, "truth_read_started", freeze_sha256="c2")
    commit(r, "look", push=True)
    log.write_bytes(old)
    commit(r, "revert the look", push=True)
    with pytest.raises(CD.CandidateRefused, match="holds entries this one lacks"):
        CD.check_guard_state(repo=r, log_path=log)


def test_S3_a_look_pushed_from_another_branch_or_clone_is_seen(repo, tmp_path):
    r, log = repo
    other = clone(tmp_path / "origin", tmp_path / "second", "qwen-select")
    _git(other, "checkout", "-q", "-b", "side")
    TT.log_append(other / log.relative_to(r), "truth_read_started", freeze_sha256="c2")
    commit(other, "look on a side branch", push=True)
    with pytest.raises(CD.CandidateRefused, match="holds entries this one lacks"):  # it fetches by itself
        CD.check_guard_state(repo=r, log_path=log)


def test_S3_no_fetch_means_no_look(repo, tmp_path):
    r, log = repo
    (tmp_path / "origin").rename(tmp_path / "gone")
    with pytest.raises(CD.CandidateRefused, match="git fetch origin failed"):
        CD.check_guard_state(repo=r, log_path=log)


# ------------------------------------------------------------------ S5: the real scripts in a temporary repository
SHIM = '''"""Test shim: the real train.py with the D-74 pins of the synthetic contexts and a synthetic kalshi.db reader."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from implied.distill import d74, tunetruth as TT

cfg = json.loads((ROOT.parent / "shim.json").read_text(encoding="utf-8"))
d74.CONTEXTS_TUNE_SHA256, d74.EXCLUDED_SHA256 = cfg["contexts"], cfg["excluded"]


def reader(*_a, audit=None, **_k):
    if cfg["fail"]:
        raise OSError("synthetic reader failure")
    audit.update(kalshi_db_sha256_before=TT.KALSHI_DB_SHA256, kalshi_db_sha256_after=TT.KALSHI_DB_SHA256)
    return cfg["truth"]


TT.read_tune_truth = reader
import train_real

sys.exit(train_real.main())
'''


class Box:
    """A temporary repository (branch qwen-select, bare origin) with the real package and scripts, C1's committed looks
    log, and a finished, frozen and pushed synthetic C2. ``code`` is the commit a review would clear."""

    def __init__(self, tmp, data):
        self.tmp, self.wt = tmp, tmp / "wt"
        wt = self.wt
        for d in ("src/implied", "scripts/qwen_test", "scripts/distill"):
            shutil.copytree(ROOT / d, wt / d, ignore=shutil.ignore_patterns("__pycache__"))
        (wt / "scripts/distill/train.py").rename(wt / "scripts/distill/train_real.py")
        (wt / "scripts/distill/train.py").write_text(SHIM, encoding="utf-8")
        for f in (".gitattributes", ".gitignore", "pyproject.toml", "eval/qwen_train1/tune_looks.log",
                  "eval/qwen_test/candidates.json", "eval/signal_confirm/excluded_from_training.json"):
            (wt / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / f, wt / f)
        # C2 to C5 were looked at on 23 Dec 2026, and the committed log says so. This box starts before that, with C1's four lines.
        looks = wt / "eval/qwen_train1/tune_looks.log"
        looks.write_bytes(b"".join(looks.read_bytes().splitlines(keepends=True)[:4]))
        _, tune = CD.tune_rows_of(data)
        self.contexts = tmp / "contexts_tune.json"
        _, excluded = contexts_for(tune, self.contexts)
        shutil.copyfile(excluded, wt / "eval/qwen_train1/d74_excluded_tune.json")
        c1 = make_c1(tmp, data)  # C1's TUNE rows: the synthetic data file, through a synthetic C1 freeze
        shutil.copyfile(c1["root"] / CD.C1_FREEZE, wt / CD.C1_FREEZE)
        self.c1_root, self.runs, self.data = c1["c1_root"], tmp / "qwen_c", data
        make_runs(self.runs, data)
        self.p = CD.paths("C2", runs_root=str(self.runs), contexts=str(self.contexts))
        self.args = CD.train_args(self.p, str(data))
        self.log = wt / self.p["log"]
        self.n_c1 = len(TT.log_read(self.log))
        self.shim = {"contexts": sha256_file(self.contexts), "excluded": d74.sha256_lf(excluded),
                     "truth": {r["task_id"]: 0.35 for r in tune}}
        self.reader(fail=False)
        (tmp / "origin").mkdir()
        _git(tmp / "origin", "init", "-q", "--bare")
        _git(wt, "init", "-q", "-b", "qwen-select")
        identity(wt)
        _git(wt, "remote", "add", "origin", str(tmp / "origin"))
        self.code = commit(wt, "code")
        _git(wt, "push", "-q", "origin", "qwen-select", "qwen-select:main")
        write_preds(wt / self.p["pred"], tune, 0.36)
        r = self.py("scripts/distill/train.py", *self.args["freeze"])
        assert r.returncode == 0, r.stderr[-2000:]
        commit(wt, "C2 freeze", push=True)

    def reader(self, fail):
        (self.tmp / "shim.json").write_text(json.dumps(dict(self.shim, fail=fail)), encoding="utf-8")

    def env(self):
        return dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(self.wt / "src"), PYTHONUTF8="1")

    def py(self, *args):
        return subprocess.run([sys.executable, "-B", *args], cwd=self.wt, env=self.env(), capture_output=True, text=True,
                              encoding="utf-8")

    def state(self, cleared=None):
        r = self.py("scripts/qwen_test/tune_candidate.py", "look-state", "--id", "C2", "--runs-root", str(self.runs),
                    "--contexts", str(self.contexts), "--c1-root", str(self.c1_root), "--cleared", cleared or self.code)
        assert r.stdout.strip(), r.stderr[-2000:]
        body = json.loads(r.stdout.splitlines()[-1])
        assert (r.returncode, "refused" in body) in ((0, False), (2, True))
        return body.get("state") or body["refused"]

    def train(self, step, *extra, cleared=None):
        c1 = ["--c1-root", str(self.c1_root)] if step == "truth" else []
        return self.py("scripts/distill/train.py", *self.args[step], "--cleared", cleared or self.code, *c1, *extra)

    def events(self):
        return [e["event"] for e in TT.log_read(self.log)][self.n_c1:]

    def clear(self):
        write_review(self.wt, self.code)
        commit(self.wt, "review", push=True)


@pytest.fixture
def box(real_data, tmp_path):  # noqa: F811
    (tmp_path / "box").mkdir()
    return Box(tmp_path / "box", real_data)


def test_S5_the_commands_take_one_look_and_refuse_every_way_to_a_second(box):
    b = box
    assert "no committed review clears" in b.state()
    r = b.train("truth")  # the command by hand, without the wrapper: the same gate
    assert r.returncode != 0 and "no committed review clears" in r.stderr and b.events() == []
    b.clear()
    assert "full 40-character SHA" in b.state("qwen-select")
    r = b.train("truth", cleared="HEAD")
    assert r.returncode != 0 and "full 40-character SHA" in r.stderr and b.events() == []
    assert b.state() == "truth"
    r = b.train("truth")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "uncommitted changes" in b.state() and "uncommitted changes" in b.train("evaluate").stderr
    commit(b.wt, "truth record")
    assert "is not origin/qwen-select" in b.state() and "is not origin/qwen-select" in b.train("evaluate").stderr
    _git(b.wt, "push", "-q", "origin", "HEAD")
    assert b.state() == "evaluate"
    r = b.train("evaluate")
    assert r.returncode == 0, r.stderr[-2000:]
    assert b.events() == ["truth_read_started", "truth_written", "evaluate_started", "report_written"]
    commit(b.wt, "report", push=True)
    assert "is taken" in b.state()
    # P1 and P2 through the command line: new output names, same candidate
    r = b.train("evaluate", "--report", "eval/qwen_select/C2_again.json")
    assert r.returncode != 0 and "one look per candidate" in r.stderr
    commit(b.wt, "log", push=True)
    r = b.train("truth", "--tune-truth", "runs/t2.json", "--truth-record", "eval/qwen_select/r2.json")
    assert r.returncode != 0 and "one look per candidate" in r.stderr
    assert not (b.wt / "runs/t2.json").exists() and not (b.wt / "eval/qwen_select/C2_again.json").exists()
    assert b.events()[4:] == ["evaluate_refused", "truth_read_refused"]
    # the selection command asks for the committed, pushed log before it reads a report
    select = lambda: b.py("scripts/qwen_test/select_final.py", "--dry-run", "--c1-root", str(b.c1_root), "--cleared", b.code)  # noqa: E731
    r = select()
    assert r.returncode == 2 and "uncommitted changes" in r.stdout
    commit(b.wt, "log", push=True)
    r = select()
    assert r.returncode == 2 and "C1: no committed report" in r.stdout


def test_S4_tune_truth_itself_refuses_rows_that_are_not_C1s(box):
    b = box
    b.clear()
    other = b.tmp / "other"
    other.mkdir()
    c1 = make_c1(other, data_with(b.data, other / "d.jsonl", lambda r: dict(r, b=r["b"] + 0.01)))
    shutil.copyfile(c1["root"] / CD.C1_FREEZE, b.wt / CD.C1_FREEZE)
    commit(b.wt, "another C1", push=True)
    b.c1_root = c1["c1_root"]
    r = b.train("truth")
    assert r.returncode != 0 and "the TUNE rows are not C1's" in r.stderr and b.events() == []


@pytest.mark.skipif(sys.platform != "win32" or not Path(PY).exists(), reason="runs tune_candidate.ps1 with its own Python")
def test_S5_the_wrapper_takes_the_look_pushes_each_commit_and_keeps_a_failed_look(box):
    b = box

    def look(*extra):
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(b.wt / "scripts/qwen_test/tune_candidate.ps1"), "-Id", "C2", "-Look", "-Cleared", b.code,
                            "-Repo", str(b.wt), "-RunsRoot", str(b.runs), "-Contexts", str(b.contexts), "-C1Root",
                            str(b.c1_root), *extra], env=b.env(), capture_output=True, text=True, errors="replace")
        return r.returncode, r.stdout + r.stderr

    def head():
        return _git(b.wt, "rev-parse", "HEAD")

    def on_origin():
        return _git(b.wt, "ls-remote", "origin", "refs/heads/qwen-select").split()[0] == head()

    code, out = look()
    assert code == 2 and "no committed review clears" in out, out
    b.clear()
    start = head()
    code, out = look("-DryRun")
    assert code == 0 and "look state: truth" in out and b.events() == [] and head() == start, out

    # a truth read that fails: the spent look is committed and pushed, and the next -Look refuses
    b.reader(fail=True)
    code, out = look()
    assert code == 3 and b.events() == ["truth_read_started", "truth_read_failed"] and on_origin(), out
    assert _git(b.wt, "status", "--porcelain") == ""
    b.reader(fail=False)
    code, out = look()
    assert code == 2 and "did not finish" in out and len(b.events()) == 2, out

    # the temporary repository goes back to before the look, on its origin and in its reflog too, for a look that works
    _git(b.wt, "reset", "-q", "--hard", start)
    _git(b.wt, "push", "-q", "--force", "origin", "qwen-select")
    _git(b.wt, "reflog", "expire", "--expire=now", "--all")
    code, out = look()
    assert code == 0, out
    assert b.events() == ["truth_read_started", "truth_written", "evaluate_started", "report_written"] and on_origin()
    assert _git(b.wt, "log", "--format=%s", f"{start}..HEAD").splitlines() == [
        "C2 TUNE eval (TUNE, model selection, not a test)", "C2 TUNE truth record (look log)"]
    assert _git(b.wt, "status", "--porcelain") == ""
    code, out = look()
    assert code == 2 and "look of C2 is taken" in out and len(b.events()) == 4, out
