"""Supervisor attempt numbering (scripts/distill/train.py): a restart after a crash uses the next free attempt log.

Temp dirs and a fake runner only: no child process, no GPU, no training."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "distill"


def load_train():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("supervise_under_test", SCRIPTS / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load_train()


def quiet(*a, **k):
    pass


class FakeRunner:
    """Behaves like run_logged.run: creates the log with mode "x" (so an existing log raises), writes the .exit file."""

    def __init__(self, out, codes, done_on=None):
        self.out, self.codes, self.done_on, self.logs = Path(out), list(codes), done_on, []

    def __call__(self, cmd, log):
        with open(log, "x", encoding="utf-8") as f:  # the real runner does exactly this: FileExistsError on a reused log
            f.write("# fake\n")
        code = self.codes.pop(0)
        Path(log + ".exit").write_text(f"{code}\n", encoding="utf-8")
        self.logs.append(Path(log).name)
        if self.done_on == len(self.logs):
            (self.out / "done.json").write_text("{}", encoding="utf-8")
        return code


def sup(out, runner, **kw):
    return T.supervise(["child"], out, runner, say=quiet, **kw)


def test_fresh_run_uses_attempt_1_and_stops_at_success(tmp_path):
    r = FakeRunner(tmp_path, [1, 0], done_on=2)
    assert sup(tmp_path, r) == 0
    assert r.logs == ["train.attempt1.log", "train.attempt2.log"]
    meta = json.loads((tmp_path / "supervisor.json").read_text())
    assert meta["attempts"] == 2 and meta["ran_this_session"] == 2 and meta["last_exit"] == 0


def test_restart_after_a_crash_takes_the_next_free_number_and_never_reuses_a_log(tmp_path):
    first = FakeRunner(tmp_path, [1, 1])
    first_cap = 2
    assert sup(tmp_path, first, max_attempts=first_cap) == 1  # session 1: two crashes, then the cap of THAT call is used
    before = {p.name: p.read_text() for p in tmp_path.glob("train.attempt*")}
    assert sorted(before) == ["train.attempt1.log", "train.attempt1.log.exit", "train.attempt2.log", "train.attempt2.log.exit"]
    second = FakeRunner(tmp_path, [0], done_on=1)  # session 2 (the restart): must not raise FileExistsError
    assert sup(tmp_path, second) == 0
    assert second.logs == ["train.attempt3.log"]
    for name, text in before.items():  # earlier attempt logs untouched
        assert (tmp_path / name).read_text() == text
    meta = json.loads((tmp_path / "supervisor.json").read_text())
    assert meta["attempts"] == 3 and meta["ran_this_session"] == 1


def test_the_old_behaviour_would_have_collided(tmp_path):
    (tmp_path / "train.attempt1.log").write_text("# old\n")
    with pytest.raises(FileExistsError):
        FakeRunner(tmp_path, [0])(["child"], str(tmp_path / "train.attempt1.log"))  # the bug: attempt numbering restarting at 1


def test_gaps_and_a_log_without_an_exit_file_count(tmp_path):
    (tmp_path / "train.attempt4.log").write_text("# supervisor was killed mid-attempt: no .exit\n")
    (tmp_path / "train.attempt2.log").write_text("x")
    (tmp_path / "train.attempt2.log.exit").write_text("1\n")
    (tmp_path / "train.attempt7x.log").write_text("not an attempt log")
    (tmp_path / "queue_stdout.log").write_text("not an attempt log")
    assert T.existing_attempts(tmp_path) == [2, 4]
    r = FakeRunner(tmp_path, [1, 1, 1])
    assert sup(tmp_path, r) == 1
    assert r.logs == ["train.attempt5.log", "train.attempt6.log"]  # 4 used, cap 6: two left, the old attempts count
    assert T.existing_attempts(tmp_path) == [2, 4, 5, 6]


def test_earlier_crashed_attempts_count_toward_the_cap_so_a_restart_cannot_loop_forever(tmp_path):
    for n in range(1, T.MAX_ATTEMPTS + 1):
        (tmp_path / f"train.attempt{n}.log").write_text("x")
        (tmp_path / f"train.attempt{n}.log.exit").write_text("3\n")
    r = FakeRunner(tmp_path, [0])
    assert sup(tmp_path, r) == 3  # no child started; the last recorded exit code comes back
    assert r.logs == [] and r.codes == [0]
    meta = json.loads((tmp_path / "supervisor.json").read_text())
    assert meta["attempts"] == T.MAX_ATTEMPTS and meta["ran_this_session"] == 0 and meta["last_exit"] == 3
    # moving the old logs aside (never deleting) is the documented way to run again
    aside = tmp_path / "old"
    aside.mkdir()
    for p in list(tmp_path.glob("train.attempt*")):
        p.rename(aside / p.name)
    again = FakeRunner(tmp_path, [0], done_on=1)
    assert sup(tmp_path, again) == 0 and again.logs == ["train.attempt1.log"]


def test_cap_is_total_attempts_not_per_session(tmp_path):
    a = FakeRunner(tmp_path, [1, 1, 1, 1])
    assert sup(tmp_path, a, max_attempts=4) == 1 and len(a.logs) == 4
    b = FakeRunner(tmp_path, [1, 1, 1, 1])
    assert sup(tmp_path, b, max_attempts=6) == 1 and b.logs == ["train.attempt5.log", "train.attempt6.log"]
    c = FakeRunner(tmp_path, [1])
    assert sup(tmp_path, c, max_attempts=6) == 1 and c.logs == []


def test_a_finished_run_is_never_started_again(tmp_path):
    (tmp_path / "done.json").write_text("{}")
    (tmp_path / "train.attempt1.log").write_text("x")
    r = FakeRunner(tmp_path, [1])
    assert sup(tmp_path, r) == 0 and r.logs == []


def test_success_without_done_json_stops_like_before(tmp_path):
    r = FakeRunner(tmp_path, [0, 1])  # exit 0 ends the loop, as it always did; the exit code is returned
    assert sup(tmp_path, r) == 0 and r.logs == ["train.attempt1.log"]


def test_default_cap_is_six_attempts_as_before(tmp_path):
    assert T.MAX_ATTEMPTS == 6
    r = FakeRunner(tmp_path, [1] * 10)
    assert sup(tmp_path, r) == 1 and len(r.logs) == 6 and r.logs[-1] == "train.attempt6.log"


def test_cmd_supervise_passes_the_command_through(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, log, *a, **k):
        seen.setdefault("cmds", []).append(cmd)
        return FakeRunner(tmp_path, [0], done_on=1)(cmd, log)

    import types
    monkeypatch.setitem(sys.modules, "run_logged", types.SimpleNamespace(run=fake_run))
    monkeypatch.setattr(sys, "argv", ["train.py", "supervise", "--data", "d.jsonl", "--out", str(tmp_path)])
    assert T.cmd_supervise(types.SimpleNamespace(out=str(tmp_path))) == 0
    cmd = seen["cmds"][0]
    assert cmd[1:2] == ["-B"] and cmd[3:] == ["train", "--data", "d.jsonl", "--out", str(tmp_path)]
