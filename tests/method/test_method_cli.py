"""CLI: python -m implied.method (registry, dispatch, exit codes) and the check command."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from implied.method import cli, commands

FIX = Path(__file__).resolve().parent / "fixtures"
SRC = Path(__file__).resolve().parents[2] / "src"
GOOD = sorted(p.stem for p in FIX.glob("fx*.json"))


def write_jsonl(path, names):
    path.write_text("".join(json.dumps(json.loads((FIX / f"{n}.json").read_text(encoding="utf-8"))) + "\n"
                            for n in names), encoding="utf-8")
    return path


def run_module(*args):
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               CUDA_VISIBLE_DEVICES="-1")
    return subprocess.run([sys.executable, "-m", "implied.method", *args], capture_output=True,
                          text=True, env=env, timeout=120)


def test_registry_shape():
    assert commands.COMMANDS["check"] == "implied.method.l1:main"
    for name, target in commands.COMMANDS.items():
        module, sep, func = target.partition(":")
        assert sep and module.startswith("implied.method.") and func, (name, target)


def test_help_lists_commands(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "check" in out and "implied.method.l1:main" in out and "method-v0.7" in out
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "method-v0.7"


def test_missing_and_unknown_command_exit_2(capsys):
    assert cli.main([]) == 2
    assert "no command" in capsys.readouterr().err
    assert cli.main(["frobnicate"]) == 2
    err = capsys.readouterr().err
    assert "unknown command 'frobnicate'" in err and "check" in err


@pytest.mark.parametrize("target,needle", [
    ("implied.method.no_such_module:main", "cannot import implied.method.no_such_module"),
    ("implied.method.l1:no_such_function", "has no function 'no_such_function'"),
    ("implied.method.l1", "malformed target"),
])
def test_unresolvable_targets_exit_2(monkeypatch, capsys, target, needle):
    monkeypatch.setitem(commands.COMMANDS, "ghost", target)
    assert cli.main(["ghost", "x"]) == 2
    assert needle in capsys.readouterr().err


def test_dispatch_passes_argv_and_return_code(monkeypatch):
    seen = {}

    def fake(argv):
        seen["argv"] = argv
        return 7
    import implied.method.l1 as l1
    monkeypatch.setattr(l1, "fake_cmd", fake, raising=False)
    monkeypatch.setitem(commands.COMMANDS, "fake", "implied.method.l1:fake_cmd")
    assert cli.main(["fake", "a", "--b"]) == 7 and seen["argv"] == ["a", "--b"]


def test_check_exit_codes(tmp_path, capsys):
    good = write_jsonl(tmp_path / "good.jsonl", GOOD)
    assert cli.main(["check", str(good)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["n_pass"] == len(GOOD) and len(report["records"]) == len(GOOD)
    mixed = write_jsonl(tmp_path / "mixed.jsonl", GOOD + ["bad01_violations"])
    assert cli.main(["check", str(mixed)]) == 1
    capsys.readouterr()
    assert cli.main(["check", str(tmp_path / "missing.jsonl")]) == 2
    assert "no such file" in capsys.readouterr().err
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    assert cli.main(["check", str(empty)]) == 2
    assert "no records" in capsys.readouterr().err
    assert cli.main(["check"]) == 2          # argparse usage error
    assert cli.main(["check", "--help"]) == 0


def test_check_out_writes_report_and_prints_summary(tmp_path, capsys):
    mixed = write_jsonl(tmp_path / "mixed.jsonl", GOOD + ["bad01_violations"])
    out = tmp_path / "sub" / "report.json"
    assert cli.main(["check", str(mixed), "--out", str(out)]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_records"] == len(GOOD) + 1 and summary["n_pass"] == len(GOOD)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"] == summary
    bad = [r for r in report["records"] if not r["pass"]]
    assert [r["record_id"] for r in bad] == ["bad01_violations"]


def test_python_dash_m_end_to_end(tmp_path):
    r = run_module("--help")
    assert r.returncode == 0 and "check" in r.stdout
    assert run_module().returncode == 2
    r = run_module("nope")
    assert r.returncode == 2 and "unknown command" in r.stderr
    good = write_jsonl(tmp_path / "good.jsonl", GOOD)
    r = run_module("check", str(good), "--out", str(tmp_path / "rep.json"))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["pass_rate"] == 1.0
    bad = write_jsonl(tmp_path / "bad.jsonl", ["bad01_violations"])
    assert run_module("check", str(bad)).returncode == 1
