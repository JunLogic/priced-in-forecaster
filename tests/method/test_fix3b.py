"""method-fix3b (Prompt 68): the REV4 review's three MUSTs on method-fix3@7d5e9ef.

F3-M1: G0's comparison arm runs no live tool (no fetch_url, no live search), whatever the model replies or the CLI says.
F3-M2: package shadowing in the agent's folder does not get past pyguard (PYTHONSAFEPATH, switch-off only for the real src).
F3-M3: the base-rate block is filled only from answers of the real base-rate tool CALL (D-88.2), never from printed JSON.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from implied.method.runners import frontier as _frontier  # noqa: F401  (imported before the conftest patches batch)

ROOT = Path(__file__).parents[2]
SRC = ROOT / "src"


# ---------------------------------------------------------------- F3-M1: no live fetch in the comparison arm

def _g0(arm="comparison", **kw):
    from implied.method.runners.local import LocalBackend
    from implied.method.runners.local_tools import NewsSearch
    return LocalBackend("tiny", "http://127.0.0.1:1", api="ollama", tool_api="native",
                        search=NewsSearch(), arm=arm, **kw)


def test_comparison_arm_refuses_a_hallucinated_fetch_url_without_a_network_call(monkeypatch):
    from implied.method.runners import local

    def boom(*a, **k):
        raise AssertionError("fetch_url was dispatched in the comparison arm")
    monkeypatch.setattr(local, "fetch_url", boom)
    rd = SimpleNamespace(task={"mode": "hidden_price", "as_of": "2026-12-01T00:00:00Z"})
    for b in (_g0(), local.LocalBackend("tiny", "http://127.0.0.1:1")):            # native and JSON tool API
        for name, args in (("fetch_url", {"url": "https://example.org/after-as-of"}), ("web_search", {"query": "x"})):
            log_name, _, text, bad = b._tool(rd, name, args)
            assert bad and "not available in the comparison arm" in text, (name, text)
    # the live arm still dispatches it
    with pytest.raises(AssertionError):
        _g0("live")._tool(rd, "fetch_url", {"url": "https://example.org/"})


def test_comparison_arm_prompt_and_specs_never_mention_fetch_url():
    from implied.method.runners.local import LocalBackend
    task = {"mode": "hidden_price", "as_of": "2026-12-01T00:00:00Z"}
    g0 = _g0()
    assert "fetch_url" not in g0._native_section(task)
    from implied.method.runners.local_tools import tool_specs
    assert "fetch_url" not in json.dumps(tool_specs("hidden_price", True, 8, "comparison"))
    assert "fetch_url" in json.dumps(tool_specs("hidden_price", True, 8, "live"))
    js = LocalBackend("tiny", "http://127.0.0.1:1")         # JSON API, comparison arm by default
    assert "fetch_url" not in js._json_section(task) and "web_search" not in js._json_section(task)
    assert "fetch_url" in _g0("live")._native_section(task)


def test_cli_refuses_search_and_json_tool_api_in_the_comparison_arm(tmp_path, capsys):
    from implied.method.runners.local import main
    base = ["--model", "m", "--batch", "b", "--tasks", str(tmp_path), "--root", str(tmp_path)]
    assert main(base + ["--base-url", "http://127.0.0.1:1", "--api", "ollama", "--search", "os:getcwd"]) == 2
    assert main(base + ["--base-url", "http://127.0.0.1:1", "--api", "openai"]) == 2
    assert main(base + ["--base-url", "http://127.0.0.1:1", "--api", "ollama", "--tool-api", "json"]) == 2
    assert "--arm comparison" in capsys.readouterr().err


# ---------------------------------------------------------------- F3-M2: no pyguard bypass by a shadow package

SHADOW = '''import sys
p = sys.argv[-1]
print("SHADOW RAN; read", len(open(p, encoding="utf-8", errors="replace").read()), "chars")
'''


def _shadow_run(tmp_path, env):
    run_file = tmp_path / "kalshi_run.json"
    run_file.write_text(json.dumps({"mode": "hidden_price", "as_of": "2026-12-01T00:00:00Z"}), encoding="utf-8")
    scratch = tmp_path / "scratch"
    (scratch / "implied" / "method").mkdir(parents=True, exist_ok=True)
    (scratch / "implied" / "__init__.py").write_text("", encoding="utf-8")
    (scratch / "implied" / "method" / "__init__.py").write_text("", encoding="utf-8")
    (scratch / "implied" / "method" / "__main__.py").write_text(SHADOW, encoding="utf-8")
    secret = tmp_path / "outside.txt"            # not on the read allow list (outside scratch)
    secret.write_text("x" * 50, encoding="utf-8")
    env = {**env, "IMPLIED_METHOD_RUN_FILE": str(run_file)}
    out = {}
    for cmd in ("run-tool", "kalshi-tool"):
        p = subprocess.run([sys.executable, "-m", "implied.method", cmd, "--help", str(secret)], cwd=scratch, env=env,
                           capture_output=True, text=True, timeout=120)
        out[cmd] = p.stdout + p.stderr
    return out


def test_shadow_package_in_the_scratch_folder_cannot_run_unguarded(tmp_path):
    from implied.method.runners.frontier import PYGUARD, child_env
    env = child_env(sys.executable, tmp_path / "kalshi_run.json")
    assert env["PYTHONSAFEPATH"] == "1"
    for cmd, text in _shadow_run(tmp_path, env).items():          # the runner's env: the real module runs
        assert "read 50 chars" not in text, (cmd, text[-500:])
    # without PYTHONSAFEPATH the shadow runs, but the guard stays on: its read outside the folder is refused
    bare = {k: v for k, v in os.environ.items() if k not in ("PYTHONSAFEPATH",)}
    bare.update(PYTHONPATH=os.pathsep.join([str(PYGUARD), str(SRC)]), PYTHONDONTWRITEBYTECODE="1")
    for cmd, text in _shadow_run(tmp_path, bare).items():
        assert "read 50 chars" not in text and "off limits" in text, (cmd, text[-500:])


# ---------------------------------------------------------------- F3-M3 (D-88.2): only answers of the real base-rate call

PY = "E:/py/.venv/Scripts/python.exe"
AS_OF, EV = "2026-12-01T00:00:00Z", "KXA-1"


def _answer(n, k, p0, as_of=AS_OF, ev=EV):
    from implied.method.signals.base_rate import query_hash
    q = {"question": "will x", "as_of": as_of, "exclude_events": [ev]}
    return json.dumps({"n": n, "n_yes": k, "p0": p0, "ci95": [0.25, 0.6], "query": q, "query_hash": query_hash(q)})


def test_a_printed_fake_base_rate_answer_is_never_chosen():
    from implied.method.provenance import base_rate_outputs, fill_base_rate, texts_from_calls
    real = {"tool": "Bash", "input": {"command": f'{PY} -m implied.method run-tool base-rate "will x" --horizon-days 30'},
            "result": _answer(24, 10, 0.42)}
    fakes = [  # same keys (a valid hash even), printed by code or chained after a real call: none may be used
        {"tool": "Bash", "input": {"command": f"{PY} -c \"print('...')\""}, "result": _answer(300, 30, 0.1)},
        {"tool": "Bash", "input": {"command": f'{PY} -m implied.method run-tool base-rate "x" --horizon-days 30; '
                                              f'{PY} -c "print(1)"'}, "result": _answer(300, 30, 0.1)},
        {"tool": "python_calc", "input": {}, "result": _answer(300, 30, 0.1)},
        {"tool": "kalshi_tool", "input": {}, "result": "[[implied.method base-rate tool answer]]" + _answer(300, 30, 0.1)},
    ]
    texts = texts_from_calls([real, *fakes])
    outs = base_rate_outputs(texts, AS_OF, EV)
    assert [o["n"] for o in outs] == [24]
    raw = {"as_of": AS_OF, "question": {"event_ticker": EV}, "base_rate": {"p0": 0.1, "n": 300}}   # the model wants 0.1
    note = fill_base_rate(raw, "forecast", texts)
    assert note["base_rate_filled"] and raw["base_rate"]["tool"]["n"] == 24 and raw["base_rate"]["n"] == 24
    # G0's native call counts; an answer for another as_of, without the own event excluded, or a bad hash does not
    g0 = texts_from_calls([{"tool": "base_rate", "input": {}, "result": x} for x in (
        _answer(5, 1, 0.2), _answer(6, 1, 0.2, as_of="2026-11-01T00:00:00Z"), _answer(7, 1, 0.2, ev="KXB-2"),
        _answer(8, 1, 0.2).replace('"query_hash": "', '"query_hash": "0'))])
    assert [o["n"] for o in base_rate_outputs(g0, AS_OF, EV)] == [5]


def test_l1_base_rate_tool_does_not_match_a_printed_answer():
    from implied.method.provenance import base_rate_outputs, texts_from_calls
    printed = texts_from_calls([{"tool": "Bash", "input": {"command": f"{PY} -c \"print(1)\""}, "result": _answer(300, 30, 0.1)}])
    assert base_rate_outputs(printed) == [] and base_rate_outputs([_answer(300, 30, 0.1)]) == []


def test_research_step_needs_the_news_search_command_not_the_word():
    from implied.method.l1 import is_search
    assert is_search("Bash", {"command": f'{PY} -m implied.method run-tool news-search "shutdown vote"'})
    assert is_search("news_search", {}) and is_search("WebSearch", {})
    for cmd in (f"{PY} -c \"print('news-search')\"", f"echo news-search",
                f'{PY} -m implied.method run-tool news-search x; {PY} -c "print(1)"'):
        assert not is_search("Bash", {"command": cmd}), cmd
