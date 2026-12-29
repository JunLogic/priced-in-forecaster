"""The old-against-new runner: resumes, never asks a finished question again, moves what was cut off, refuses changed code. No model is called."""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("local_ab", Path(__file__).resolve().parents[2] / "scripts" / "method" / "local_ab.py")
AB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AB)

STUB = '''
import json, os, sys, time
a = sys.argv; bank, arm, t = a[a.index("--bank") + 1], a[a.index("--arm") + 1], a[a.index("--only") + 1]
d = os.path.join(os.environ["IMPLIED_HARNESS_ROOT"], "bench", bank, arm.replace("+", "p"), t); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "started"), "a").write("x")
if os.path.exists(os.path.join(os.environ["IMPLIED_HARNESS_ROOT"], "hang")): time.sleep(60)
err = "URLError: refused" if os.path.exists(os.path.join(os.environ["IMPLIED_HARNESS_ROOT"], "away")) else None
json.dump({"q": 0.4, "valid": True, "error": err}, open(os.path.join(d, "result.json"), "w"))
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    code = []
    for n in ("old", "new"):
        c = tmp_path / n
        (c / "src/implied/method").mkdir(parents=True)
        (c / "src/implied/__init__.py").write_text("")
        (c / "src/implied/method/__init__.py").write_text("")
        (c / "src/implied/method/__main__.py").write_text(STUB)
        (c / ".gitignore").write_text("__pycache__/\n")
        for x in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x"]):
            subprocess.run(["git", "-C", str(c), *x], check=True, capture_output=True)
        code.append(c)
    d = tmp_path / "root/old/bench/b"
    d.mkdir(parents=True)
    raw = json.dumps({"tasks": [{"ticker": "T1", "cluster": "A"}, {"ticker": "T2", "cluster": "B"}]}).encode()
    (d / "tasks.json").write_bytes(raw)
    (d / "frozen.json").write_text(json.dumps({"tasks_sha256": hashlib.sha256(raw).hexdigest(), "snapshot_path": "x"}))
    monkeypatch.setattr(AB, "unload", lambda: None)
    args = ["run", "--root", str(tmp_path / "root"), "--bank", "b", "--arm", f"old=V4L30+M@{code[0]}", "--arm", f"new=V4L30+M@{code[1]}", "--done", str(tmp_path / "done.json")]
    return tmp_path, args


def test_runs_all_once_and_goes_on(world):
    tmp, args = world
    assert AB.main(args) == 0 and json.loads((tmp / "done.json").read_text())["failed"] == []
    assert AB.main(args) == 0                                                       # a second start asks nothing again
    got = sorted(p.read_text() for p in (tmp / "root").glob("*/bench/b/V4L30pM/*/started"))
    assert got == ["x"] * 4


def test_a_stop_moves_the_half_done_question_away(world, monkeypatch):
    tmp, args = world
    (tmp / "root/old/hang").write_text("")
    n = iter([False, False, False, True])
    monkeypatch.setattr(AB, "should_stop", lambda: next(n, True))
    assert AB.main(args) == AB.STOPPED
    assert not (tmp / "root/old/bench/b/V4L30pM/T1").exists() and len(list((tmp / "root/_cut").glob("*-old-T1/T1/started"))) == 1


def test_no_forecast_when_ollama_is_away(world):
    tmp, args = world
    (tmp / "root/old/away").write_text("")
    (tmp / "root/new").mkdir()
    (tmp / "root/new/away").write_text("")
    with pytest.raises(SystemExit, match="three questions"):
        AB.main(args)
    assert not list((tmp / "root").glob("*/bench/b/V4L30pM/*/result.json"))


def test_changed_code_or_a_claude_arm_is_refused(world):
    tmp, args = world
    assert AB.main(args) == 0
    f = tmp / "new/src/implied/method/__main__.py"
    f.write_text(STUB + "\n# changed")
    with pytest.raises(SystemExit, match="not committed"):
        AB.main(args)
    subprocess.run(["git", "-C", str(tmp / "new"), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qam", "y"], check=True)
    with pytest.raises(SystemExit, match="changed since"):
        AB.main(args)
    with pytest.raises(SystemExit, match="not a local arm"):
        AB.main([*args, "--arm", f"c=S+M@{tmp / 'old'}"])
