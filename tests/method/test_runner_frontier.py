"""implied.method.runners: deny rules, prompts, the headless run, caps, resume, usage limits (fake claude, offline)."""

import builtins
import csv
import io
import json
import sys
from pathlib import Path

import pytest
from runner_helpers import fake_backend, fake_calls, make_bank

from implied.method import chain, l1, schema
from implied.method.bank.tasks import TaskLeakError
from implied.method.runners import denylist, frontier, prompts
from implied.method.runners.batch import BatchRunner, Lock, RunDir, Stop
from implied.method.runners.frontier import ClaudeBackend
from implied.method.runners.transcript import _search_hits


@pytest.fixture()
def bank(tmp_path):
    return make_bank(tmp_path / "bank")


def runner(tmp_path, backend, **kw):
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("say", lambda s: None)
    return BatchRunner(backend, kw.pop("batch", "b1"), root=tmp_path / "runs", **kw)


def run_dir(tmp_path, task, batch="b1"):
    return RunDir(tmp_path / "runs" / batch, task)


# ------------------------------------------------------------------ deny list
def test_command_line_denies_every_listed_domain_in_denied_modes():
    cfg = denylist.load()
    for mode in ("hidden_price", "stale_anchor"):
        argv = ClaudeBackend("sonnet").argv(mode)
        deny = argv[argv.index("--disallowedTools") + 1:]
        for dom in (d for g in cfg["domains"].values() for d in g):
            assert f"WebFetch(domain:{dom})" in deny and f"WebFetch(domain:*.{dom})" in deny and f"Bash(*{dom}*)" in deny
        for host in cfg["hosts"]:
            assert f"WebFetch(domain:{host})" in deny, host
        for cmd in ("curl", "wget", "Invoke-WebRequest"):
            assert f"Bash({cmd} *)" in deny
    must = {"kalshi.com", "polymarket.com", "predictit.org", "manifold.markets", "metaculus.com", "electionbettingodds.com",
            "oddschecker.com", "cmegroup.com"}
    assert must <= set(denylist.domains_for("hidden_price"))
    assert {"api.elections.kalshi.com", "gamma-api.polymarket.com"} <= set(cfg["hosts"])


def test_forecast_mode_denies_live_market_pages_only():
    doms = denylist.domains_for("forecast")
    assert "kalshi.com" in doms and "polymarket.com" in doms and "metaculus.com" not in doms and "cmegroup.com" not in doms
    assert denylist.denied_by("https://www.cmegroup.com/x", "forecast") is None


@pytest.mark.parametrize("url,hit", [
    ("https://kalshi.com/markets/kxfed", "kalshi.com"), ("https://API.elections.kalshi.com/v2", "kalshi.com"),
    ("http://web.archive.org/web/2026/https://kalshi.com/markets", "kalshi.com"),
    ("https://proxy.example/?u=https%3A%2F%2Fpolymarket.com%2Fevent", "polymarket.com"),
    ("https://www.investing.com/central-banks/fed-rate-monitor", "pattern:fed-rate-monitor"),
    ("https://notkalshi.com/x", None), ("https://www.reuters.com/markets/kalshi-raises-money", None),
    ("https://example.com/covers.community", None)])
def test_denied_by(url, hit):
    assert denylist.denied_by(url, "hidden_price") == hit


def test_command_line_shape(tmp_path):
    argv = ClaudeBackend("opus", python="C:/py/python.exe", max_turns=7).argv("hidden_price")
    assert argv[1:4] == ["-p", "--model", "opus"] and argv[argv.index("--max-turns") + 1] == "7"
    assert argv[argv.index("--output-format") + 1] == "stream-json" and "--verbose" in argv and "--restricted" in argv
    assert argv[argv.index("--setting-sources") + 1] == "" and "--no-session-persistence" in argv
    allow = argv[argv.index("--allowedTools") + 1:argv.index("--disallowedTools")]
    # D-88.1: the comparison arm has no live web; the base-rate and news-search tools are allowed
    assert "WebSearch" not in allow and "WebFetch" not in allow and "Bash(C:/py/python.exe -c *)" in allow
    # D-92.1: they come from the runner's own server, and no shell command offers them
    assert {"mcp__method__base_rate", "mcp__method__news_search", "Write(./**)"} <= set(allow) and "Bash" not in allow
    assert not [a for a in allow if "run-tool" in a or "tool-server" in a]
    cfg = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]
    assert list(cfg) == ["method"] and cfg["method"]["args"] == ["-m", "implied.method", "tool-server"]
    assert "pyguard" not in cfg["method"]["env"]["PYTHONPATH"] and "--strict-mcp-config" in argv
    assert not [a for a in allow if a in ("Bash(*)", "Bash(C:/py/python.exe *)", "Bash(python *)")]  # -I would skip the guard
    assert "--dangerously-skip-permissions" not in argv and "bypassPermissions" not in argv
    assert sum(len(a) + 3 for a in argv) < 30000  # the Windows command-line limit is 32,767


# ------------------------------------------------------------------ tasks and prompts
def test_prompt_is_skill_plus_agent_view_and_never_reads_targets(tmp_path, bank, monkeypatch):
    b = ClaudeBackend("sonnet")
    before = [runner(tmp_path, b).prompt_for(t) for t in prompts.load_tasks([bank])]
    (bank / "targets" / "targets.jsonl").write_text("{\"task_id\": \"poison\", \"price\": 0.987654}\nnot json\n", encoding="utf-8")
    opened, real, real_io = [], builtins.open, io.open
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: opened.append(str(p)) or real(p, *a, **k))
    monkeypatch.setattr(io, "open", lambda p, *a, **k: opened.append(str(p)) or real_io(p, *a, **k))
    after = [runner(tmp_path, b).prompt_for(t) for t in prompts.load_tasks([bank])]
    assert after == before and len(after) == 4 and opened
    assert not [p for p in opened if "targets" in p.lower()]
    assert all(prompts.skill_text().strip() in p and "987654" not in p for p in after)
    hidden = next(p for p in after if "- mode: hidden_price" in p and "kalshi:KXPOLX-27-AL:" in p)
    for token in ("0.63", "63%", "63c", "0.21", "0.62", "0.64"):  # price, family price, book (test_bank_tasks)
        assert token not in hidden.split("# YOUR TASK")[1], token
    for p in after:  # no path of the repo, the runs or the bank: only the Python to call
        for place in (tmp_path, prompts.REPO, prompts.REPO / "runs"):
            assert str(place).lower() not in p.lower() and place.as_posix().lower() not in p.lower()
        assert "targets" not in p.split("# YOUR TASK")[1].lower() and "snapshots" not in p.lower()
    for path in (bank / "targets", bank / "targets" / "targets.jsonl"):
        with pytest.raises(TaskLeakError):
            prompts.load_tasks([path])


def test_a_task_line_with_a_price_in_hidden_mode_is_refused(tmp_path, bank):
    v = prompts.load_tasks([bank / "tasks" / "hidden_price.jsonl"])[0]
    v["visible_price"] = {"price": 0.63, "bid": None, "ask": None, "source": "mid", "at": v["as_of"]}
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(ValueError):
        prompts.load_tasks([p])


def test_select_tasks_orders_modes_and_caps_events(bank):
    ts = prompts.load_tasks([str(bank / "tasks" / "*.jsonl"), bank])  # duplicates are dropped
    assert len(ts) == 4
    got = prompts.select_tasks(ts, {"hidden_price": 5, "forecast": 1}, per_event=1)
    assert [t["mode"] for t in got] == ["hidden_price", "forecast"]
    assert prompts.select_tasks(ts, ids=["KXPOLW-28"])[0]["mode"] == "stale_anchor"


def test_safe_name_is_short_unique_and_windows_safe():
    a = prompts.safe_name("hidden_price:kalshi:KXA-27|x/y:20261212T060000Z")
    assert a == "hidden_price_kalshi_KXA-27_x_y_20261212T060000Z"
    long = [prompts.safe_name("m:" + "K" * 200 + s) for s in "ab"]
    assert long[0] != long[1] and max(map(len, long)) <= 90 and prompts.safe_name("CON") != "CON"


# ------------------------------------------------------------------ runs with the fake claude
def test_a_valid_run_writes_every_file_and_the_chain(tmp_path, bank, monkeypatch):
    home = tmp_path / "fake"
    monkeypatch.setenv("CLAUDE_PARENT_VAR", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("MY_SECRET_TOKEN", "x")
    b = fake_backend(home, ["ok"], monkeypatch)
    ts = prompts.load_tasks([bank])
    s = runner(tmp_path, b).run(ts)
    assert s["outcomes"] == {"valid": 4} and s["runs_used"] == 4
    d = tmp_path / "runs" / "b1"
    for name in ("batch.json", "attempts.jsonl", "counter.json", "progress.json", "done.json", "records.jsonl"):
        assert (d / name).exists(), name
    recs = schema.load_records(d / "records.jsonl")
    assert len(recs) == 4 and l1.check_file(d / "records.jsonl")["summary"]["n_pass"] == 4
    v = chain.verify(tmp_path / "runs" / "chain" / "records.jsonl")
    assert v["ok"] and v["kinds"] == {"record": 4}
    for t in ts:
        rd = run_dir(tmp_path, t)
        for p in (rd.prompt, rd.command, rd.transcript, rd.tool_log, rd.retrieval_log, rd.record, rd.status, rd.run_file):
            assert p.exists(), p
        st, rec = rd.read_status(), json.loads(rd.record.read_text(encoding="utf-8"))
        assert st["state"] == "done" and st["l1_pass"] and st["pages_fetched"] == 1 and st["pages_listed"] == 2
        assert st["denied_domain_urls"] == ["WebSearch:kalshi.com"]  # a leaky search hit is flagged, not dropped
        setup = rec["log"]["tool_calls"][0]
        assert setup["tool"] == "runner:setup" and setup["input"]["method_version"] == rec["log"]["method_version"]
        assert setup["input"]["skill_sha256"] == prompts.sha256_text(prompts.skill_text())
        assert rec["log"]["model"] == "claude-fake-5" and rec["log"]["transcript_path"].startswith("b1/")
        assert (tmp_path / "runs" / rec["log"]["transcript_path"]).exists() and rec["chain"]["hash"]
        assert [r["url"] for r in rec["log"]["retrieval_log"]] == [
            "https://example.org/news/bill", "https://kalshi.com/markets/x", "https://example.com/a"]
        assert all(r["retrieved_at"] for r in rec["log"]["retrieval_log"])
    vis = json.loads(run_dir(tmp_path, next(t for t in ts if t["mode"] == "forecast")).record.read_text(encoding="utf-8"))
    assert vis["log"]["market_price_seen"] == pytest.approx(0.07)
    rows = list(csv.DictReader(open(tmp_path / "runs" / "usage.csv", encoding="utf-8")))
    assert list(rows[0]) == ["batch", "task_id", "model", "mode", "started_at", "wall_s", "num_turns", "status"]
    assert len(rows) == 4 and {r["status"] for r in rows} == {"ok"}
    for c in fake_calls(home):  # the child: scratch cwd, clean environment, guarded Python
        assert Path(c["cwd"]).name == "scratch" and Path(c["cwd"]).is_relative_to((tmp_path / "runs" / "b1").resolve())
        assert not [k for k in c["env"] if k.upper().startswith("ANTHROPIC") or k in ("CLAUDE_PARENT_VAR", "MY_SECRET_TOKEN")]
        assert c["pythonpath"].split(frontier.os.pathsep)[0].endswith("pyguard") and c["cuda"] == "-1"
        deny = json.loads(Path(c["run_file"]).read_text(encoding="utf-8"))
        if deny["mode"] != "forecast":
            assert deny["denied_tickers"] and deny["denied_events"]


def test_one_repair_then_give_up(tmp_path, bank, monkeypatch):
    ts = prompts.load_tasks([bank])[:2]
    b = fake_backend(tmp_path / "fake", ["bad_arithmetic", "ok", "malformed", "malformed"], monkeypatch)
    s = runner(tmp_path, b).run(ts)
    assert s["outcomes"] == {"no_record": 1, "valid": 1} and s["runs_used"] == 4  # repairs count
    calls = fake_calls(tmp_path / "fake")
    assert "# REPAIR" in calls[1]["prompt"] and "arithmetic" in calls[1]["prompt"].split("# REPAIR")[1]
    assert "does not parse" in calls[3]["prompt"].split("# REPAIR")[1]
    st = run_dir(tmp_path, ts[1]).read_status()
    assert st["outcome"] == "no_record" and not st["l1_pass"] and len(st["runs"]) == 2
    assert len(schema.load_records(tmp_path / "runs" / "b1" / "records.jsonl")) == 1


def test_l1_failure_is_kept_and_marked(tmp_path, bank, monkeypatch):
    t = prompts.load_tasks([bank])[:1]
    s = runner(tmp_path, fake_backend(tmp_path / "fake", ["bad_arithmetic"], monkeypatch), repair=False).run(t)
    assert s["outcomes"] == {"l1_fail": 1}
    st = run_dir(tmp_path, t[0]).read_status()
    assert st["l1_checks"]["arithmetic"] is False and st["q"] == 0.5
    assert len(schema.load_records(tmp_path / "runs" / "b1" / "records.jsonl")) == 1


def test_runner_owns_the_facts_and_reports_unretrieved_sources(tmp_path, bank, monkeypatch):
    t = prompts.load_tasks([bank])[:1]
    runner(tmp_path, fake_backend(tmp_path / "fake", ["wrong_facts"], monkeypatch)).run(t)
    rd = run_dir(tmp_path, t[0])
    rec, st = json.loads(rd.record.read_text(encoding="utf-8")), rd.read_status()
    assert rec["as_of"] == t[0]["as_of"] and rec["mode"] == t[0]["mode"] and rec["record_id"] == st["record_id"]
    assert st["task_mismatches"]["as_of"] == "2030-01-01T00:00:00Z" and {"mode", "record_id"} <= set(st["task_mismatches"])
    assert st["unretrieved_sources"] == ["https://never-opened.example.net/x"]


def test_a_future_as_of_does_not_excuse_a_late_source(bank):
    """Review M1-S2: L1 trusts the record's as_of, so the runner puts the task's there first."""
    t = prompts.load_tasks([bank])[0]
    fx = json.loads((Path(__file__).parent / "fixtures" / "fx01_forecast_base_rate.json").read_text(encoding="utf-8"))
    fx.update(as_of="2099-01-01T00:00:00Z", mode=t["mode"])
    fx["evidence"][0]["published_at"] = "2026-12-20"  # after the task's as_of, before 2099
    kw = dict(runner_id="r", model="m", setup={}, tool_log=[], retrieval_log=[], transcript_path="t", started_at=t["as_of"],
              finished_at=t["as_of"])
    rec, notes = prompts.finalise(fx, t, **kw)
    assert rec["as_of"] == t["as_of"] and notes["task_mismatches"]["as_of"] == "2099-01-01T00:00:00Z"
    assert {"question.question_id", "question.market_ticker"} <= set(notes["task_mismatches"])
    assert prompts.task_mismatches(rec, t, "r") == {}
    checks = l1.check_records([rec])["records"][0]["checks"]
    assert checks["schema"]["ok"] and not checks["source_dates"]["ok"]


def test_every_question_block_is_a_record_question(bank):
    for t in prompts.load_tasks([bank]):
        assert schema.Question.model_validate(prompts.question_block(t)).market_ticker == t["ticker"]


def test_banks_and_chains_are_denied_by_path(tmp_path, bank, capsysbinary):
    store = tmp_path / "bank"  # the fixture bank sits in <tmp>/bank; a real one in runs/method/bank/<as_of>
    nested = make_bank(tmp_path / "elsewhere" / "bank" / "20261212T060000Z")
    assert prompts.bank_roots([bank]) == [store.resolve()]
    for src in (nested, nested / "tasks", nested / "tasks" / "hidden_price.jsonl", nested / "tasks" / "*.jsonl"):
        assert prompts.bank_roots([src]) == [nested.parent.resolve()]  # every bank beside it, not this one only
    for mode in ("hidden_price", "stale_anchor", "forecast"):
        argv = ClaudeBackend("sonnet", protect=[nested.parent]).argv(mode)
        deny = argv[argv.index("--disallowedTools") + 1:]
        p = nested.parent.as_posix()
        absolute = f"/{p[0].lower()}{p[2:]}" if p[1] == ":" else p
        assert f"Read(/{absolute}/**)" in deny and f"Bash(*{p}*)" in deny
        assert {"Read(//**/bank/**)", "Read(//**/chain/**)", "Bash(*/bank/*)", "Bash(*method/chain*)", "Bash(*../*)"} <= set(deny)
    rc = frontier.main(["--batch", "dry", "--tasks", str(nested), "--dry-run", "--limit", "1", "--root", str(tmp_path / "runs")])
    out = capsysbinary.readouterr().out.decode("utf-8")
    assert rc == 0 and nested.parent.as_posix() in out.split("- prompt -")[0]  # the CLI passes the bank to the deny rules
    assert nested.parent.as_posix() not in out.split("- prompt -")[1]


def test_cap_survives_a_restart(tmp_path, bank, monkeypatch):
    ts = prompts.load_tasks([bank])
    b = fake_backend(tmp_path / "fake", ["ok"], monkeypatch)
    with pytest.raises(Stop) as e:
        runner(tmp_path, b, max_runs=2).run(ts)
    assert e.value.code == 5
    with pytest.raises(Stop) as e:  # a new process, the same cap: nothing more runs
        runner(tmp_path, b, max_runs=2, resume=True).run(ts)
    assert e.value.code == 5 and len(fake_calls(tmp_path / "fake")) == 2
    assert json.loads((tmp_path / "runs" / "b1" / "counter.json").read_text())["runs_used"] == 2
    s = runner(tmp_path, b, max_runs=9, resume=True).run(ts)
    assert s["runs_used"] == 4 and s["outcomes"] == {"valid": 4} and len(fake_calls(tmp_path / "fake")) == 4


def test_resume_redoes_a_half_written_run_and_skips_finished_ones(tmp_path, bank, monkeypatch):
    ts = prompts.load_tasks([bank])[:2]
    b = fake_backend(tmp_path / "fake", ["ok"], monkeypatch)
    runner(tmp_path, b).run(ts[:1])
    rd = run_dir(tmp_path, ts[1])  # what a killed runner leaves behind
    rd.scratch.mkdir(parents=True)
    rd.transcript.write_text('{"type": "assistant", "mess', encoding="utf-8")
    rd.status.write_text('{"state": "running"}', encoding="utf-8")
    with pytest.raises(Stop) as e:
        runner(tmp_path, b).run(ts)  # an existing batch needs --resume
    assert e.value.code == 2
    s = runner(tmp_path, b, resume=True).run(ts)
    assert s["outcomes"] == {"valid": 2} and len(fake_calls(tmp_path / "fake")) == 2
    assert (rd.path / "aborted_1" / "transcript.jsonl").read_text(encoding="utf-8") == '{"type": "assistant", "mess'
    assert rd.read_status()["outcome"] == "valid"


def test_crash_between_record_and_status_does_not_run_again(tmp_path, bank, monkeypatch):
    t = prompts.load_tasks([bank])[:1]
    b = fake_backend(tmp_path / "fake", ["ok"], monkeypatch)
    runner(tmp_path, b).run(t)
    rd = run_dir(tmp_path, t[0])
    rd.status.write_text('{"state": "running"}', encoding="utf-8")
    runner(tmp_path, b, resume=True).run(t)
    assert len(fake_calls(tmp_path / "fake")) == 1 and rd.read_status()["recovered"]


def test_usage_limit_sleeps_and_repeats_without_using_the_cap_or_the_re_ask(tmp_path, bank, monkeypatch):
    t, naps = prompts.load_tasks([bank])[:1], []
    b = fake_backend(tmp_path / "fake", ["limit", "limit", "ok"], monkeypatch)
    br = runner(tmp_path, b, max_runs=1, limit_sleep=0.01, sleep=naps.append)
    s = br.run(t)
    assert s["outcomes"] == {"valid": 1} and s["runs_used"] == 1 and s["limit_hits"] == 2
    assert len(fake_calls(tmp_path / "fake")) == 3
    br2 = runner(tmp_path, b, max_runs=1, resume=True)
    br2._replay()
    assert br2.used == 1 and br2.limits == 2  # the counter replays the same way


def test_timeout_kills_the_child_and_is_recorded(tmp_path, bank, monkeypatch):
    t = prompts.load_tasks([bank])[:1]
    b = fake_backend(tmp_path / "fake", ["hang"], monkeypatch, timeout_s=3)
    s = runner(tmp_path, b, repair=False).run(t)
    assert s["outcomes"] == {"no_record": 1}
    assert run_dir(tmp_path, t[0]).read_status()["runs"][0]["status"] == "timeout"


def test_cli_error_is_retried_once_and_max_turns_goes_to_repair(tmp_path, bank, monkeypatch):
    ts = prompts.load_tasks([bank])[:2]
    b = fake_backend(tmp_path / "fake", ["crash", "ok", "max_turns", "ok"], monkeypatch)
    s = runner(tmp_path, b).run(ts)
    assert s["outcomes"] == {"valid": 2} and s["runs_used"] == 4
    assert [r["status"] for r in run_dir(tmp_path, ts[1]).read_status()["runs"]] == ["max_turns", "ok"]


def test_workers_share_the_cap_and_the_chain(tmp_path, bank, monkeypatch):
    b = fake_backend(tmp_path / "fake", ["ok"], monkeypatch)
    s = runner(tmp_path, b, workers=3).run(prompts.load_tasks([bank]))
    assert s["outcomes"] == {"valid": 4} and chain.verify(tmp_path / "runs" / "chain" / "records.jsonl")["rows"] == 4


def test_lock_and_changed_configuration(tmp_path, bank, monkeypatch):
    t = prompts.load_tasks([bank])[:1]
    b = fake_backend(tmp_path / "fake", ["ok"], monkeypatch)
    runner(tmp_path, b).run(t)
    with Lock(tmp_path / "runs" / "b1" / "runner.lock"), pytest.raises(Stop) as e:
        runner(tmp_path, b, resume=True).run(t)
    assert e.value.code == 4
    with pytest.raises(Stop) as e:
        runner(tmp_path, b, resume=True, skill="another skill").run(t)
    assert e.value.code == 3 and "skill_sha256" in e.value.reason


# ------------------------------------------------------------------ CLI
def test_dry_run_prints_commands_and_writes_nothing(tmp_path, bank, capsysbinary):
    rc = frontier.main(["--batch", "dry", "--tasks", str(bank), "--per-mode", "hidden_price=1,stale_anchor=1", "--dry-run",
                        "--max-runs", "3", "--root", str(tmp_path / "runs")])
    out = capsysbinary.readouterr().out.decode("utf-8")
    assert rc == 0 and out.count("# YOUR TASK") == 2 and "WebFetch(domain:kalshi.com)" in out
    assert not (tmp_path / "runs").exists()


def test_cli_rejects_targets_and_bad_options(tmp_path, bank, capsys):
    assert frontier.main(["--batch", "x", "--tasks", str(bank / "targets"), "--root", str(tmp_path)]) == 2
    assert "never reads targets" in capsys.readouterr().err
    assert frontier.main(["--batch", "x", "--tasks", str(bank), "--per-mode", "nope=1"]) == 2
    assert frontier.main(["--batch", "a/b", "--tasks", str(bank), "--root", str(tmp_path)]) == 2


def test_check_record_reads_a_pretty_printed_record(tmp_path, capsys):
    from implied.method.runners import check_record
    fx = json.loads((Path(__file__).parent / "fixtures" / "fx01_forecast_base_rate.json").read_text(encoding="utf-8"))
    p = tmp_path / "record.json"
    p.write_text(json.dumps(fx, indent=2), encoding="utf-8")
    assert check_record.main([str(p)]) == 0 and json.loads(capsys.readouterr().out)["pass"]
    fx["q"] = 0.9
    p.write_text(json.dumps(fx, indent=2), encoding="utf-8")
    assert check_record.main([str(p)]) == 1 and "calibration" in json.loads(capsys.readouterr().out)["failed"]
    p.write_text("{", encoding="utf-8")
    assert check_record.main([str(p)]) == 2 and check_record.main([]) == 2


def test_python_guard_blocks_network_and_targets(tmp_path):
    import subprocess
    run = tmp_path / "runs" / "b1" / "task"
    scratch, bank = run / "scratch", tmp_path / "runs" / "bank" / "B" / "tasks"
    scratch.mkdir(parents=True)
    bank.mkdir(parents=True)
    (bank / "forecast.jsonl").write_text("secret", encoding="utf-8")
    (run / "kalshi_run.json").write_text("{}", encoding="utf-8")
    env = frontier.child_env(sys.executable, run / "kalshi_run.json")
    repo = prompts.REPO.as_posix()

    def py(*args):
        return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, cwd=scratch)

    for code in ("import socket; socket.create_connection(('127.0.0.1', 9))",
                 "import urllib.request as u; u.urlopen('http://example.com')",
                 f"print(open('{(bank / 'forecast.jsonl').as_posix()}').read())", "print(open('../../../bank/B/tasks/forecast.jsonl').read())",
                 f"import os; print(os.listdir('{(tmp_path / 'runs').as_posix()}'))", "print(open('../kalshi_run.json').read())",
                 f"print(open('{repo}/README.md').read())", f"import os; print(os.listdir('{repo}/..'))",
                 f"import sqlite3, os; os.scandir('{repo}/runs')", "import subprocess; subprocess.run(['whoami'])",
                 f"open('{(tmp_path / 'x.txt').as_posix()}', 'w')", "import os; os.remove('../kalshi_run.json')"):
        r = py("-c", code)
        assert r.returncode != 0 and ("off limits" in r.stderr or "in an agent run" in r.stderr), (code, r.stdout, r.stderr)
    r = py("-c", "import math, json; json.dump({'a': math.log(2)}, open('record.json', 'w')); print(open('record.json').read())")
    assert r.returncode == 0 and '"a": 0.69' in r.stdout, r.stderr
    r = py("-m", "implied.method", "check-record", "record.json")  # the commands the prompt names still work
    assert r.returncode == 1 and '"schema"' in r.stdout, r.stderr


def test_search_hit_with_a_space_in_its_url_is_listed_once():
    text = ('Web search results for query: "x"\n\nLinks: [{"title": "County", "url": "https://esd.wa.gov/Labor reports by county"},'
            ' {"title": "A", "url": "https://a.org/1"}]\n\nSee https://a.org/1 and https://b.org/2.')
    assert _search_hits(text, "x") == [("https://esd.wa.gov/Labor reports by county", "County"), ("https://a.org/1", "A")]
    assert _search_hits("Links: [broken] https://c.org/3") == []  # B2-S2: prose is never scraped


def test_the_agents_own_check_uses_the_runners_rules(tmp_path, bank, monkeypatch):
    """check-record inside a run, under the Python guard: the record against its task and the run's real retrieval log."""
    import subprocess
    b = fake_backend(tmp_path / "home", ["ok"], monkeypatch)
    t = prompts.load_tasks([bank])[0]
    br = runner(tmp_path, b)
    assert br.run([t])["outcomes"] == {"valid": 1}
    rd = run_dir(tmp_path, t)
    env = frontier.child_env(sys.executable, rd.run_file)

    def check(**changes):
        rec = json.loads(rd.output.read_text(encoding="utf-8"))
        for k, v in changes.items():
            rec[k] = v
        (rd.scratch / "mine.json").write_text(json.dumps(rec), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "implied.method", "check-record", "mine.json"], env=env, capture_output=True,
                           text=True, cwd=rd.scratch)
        return r.returncode, json.loads(r.stdout)

    code, out = check()
    assert code == 0 and {"task_match", "sources_retrieved"} <= set(out["ok"]), out
    ev = json.loads(rd.output.read_text(encoding="utf-8"))["evidence"]
    ev[0]["source_url"] = "https://never-opened.example.net/x"
    code, out = check(evidence=ev)
    assert code == 1 and "never opened or listed" in out["failed"]["sources_retrieved"]
    code, out = check(as_of="2026-12-12T05:00:00Z")
    assert code == 1 and "as_of" in out["failed"]["task_match"]
