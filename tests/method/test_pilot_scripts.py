"""The pilot's PowerShell scripts run end to end (re-review 6, RR6-S4) in a throwaway checkout. Only Python is a stub: it
answers like each real command, makes no pull and calls no model. One test per refusal, so a removed guard call fails here."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the pilot scripts are Windows PowerShell")
ROOT = Path(__file__).resolve().parents[2]
PY = r"E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
NAMES = ("pilot_asof.ps1", "pilot_pull.ps1", "pilot_day.ps1", "midweek.ps1", "daily.ps1", "pilot_guard.py", "pilot_explore_check.py")
SEAL = "src/implied/method/config/seal.json"
STUB = r'''
import datetime as dt, json, os, pathlib, subprocess, sys
a, root = sys.argv[1:], pathlib.Path.cwd()
if a[0].endswith("pilot_guard.py"):
    sys.exit(subprocess.run([sys.executable, *a]).returncode)
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps(a) + "\n")
as_of = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=140)
live, sealed = root / "runs/method/live-pilot", root / "runs/method/sealed"
def out(**d):
    sys.stderr.write("a progress line\n"); print(json.dumps(d, indent=1)); sys.exit(0)
if a[0] == "-c" and "sealed_root" in a[1]:
    print(sealed)
elif a[0] == "-c":                                  # the pin of the live packet
    p = root / "SEALPATH"; c = json.loads(p.read_text()); c["pinned_candidates"][a[2]] = "A" * 64; p.write_text(json.dumps(c))
elif a[0].endswith("pilot_explore_check.py") and a[1].startswith("runs"):
    print(6)
elif a[0].endswith("pilot_explore_check.py"):
    print(5) if a[1].startswith("preflight") else pathlib.Path(a[-1]).write_text("{}")
elif a[1] == "implied.news":
    out(status=os.environ.get("STUB_NEWS", "complete"), snapshot={"leak_check": {"HARD_PASS": True}, "snapshot_id": "refresh-x",
                                                                  "covered_until": a[a.index("--until") + 1]})
elif a[2] == "sample":
    if os.environ.get("STUB_COMMIT"):
        (root / "src/a.py").write_text("x = 9\n"); subprocess.run(["git", "commit", "-qam", "not signed off"], check=True)
    pid = as_of.strftime("%Y%m%dT%H%M%SZ")
    c = root / f"eval/method_v1/pilot/live/pilot_pull_1_{pid}.json"; c.parent.mkdir(parents=True, exist_ok=True); c.write_text("{}\n")
    (sealed / "banks" / pid / "tasks").mkdir(parents=True); (sealed / "banks" / pid / "tasks/forecast.jsonl").write_text("{}\n")
    out(ok=True, pull_id=pid, candidate_file=str(c), counts={"a": 1}, shortfalls={})
elif a[2] == "run":
    led = live / "opus_ledger.json"
    if os.environ.get("STUB_OTHER"):                # another batch starts while this one runs
        d = json.loads(led.read_text(encoding="utf-8-sig")); d[next(iter(d))].append({"batch": "other", "b_runs": 12, "at": "x"}); led.write_text(json.dumps(d))
    with open(os.environ["STUB_LOG"] + ".ledger", "a") as f:
        f.write(json.dumps([x["b_runs"] for v in json.loads(led.read_text(encoding="utf-8-sig")).values() for x in v]) + "\n")
elif a[2] == "update-bank":
    if os.environ.get("STUB_COMMIT"):
        (root / "src/a.py").write_text("x = 9\n"); subprocess.run(["git", "commit", "-qam", "not signed off"], check=True)
    out(ok=True, out=str(live / "updates/u1"), as_of=int(as_of.timestamp()), counts={"b": {"tasks": 5}}, update_id="u1")
elif a[2] == "ollama-check":
    sys.exit(int(os.environ.get("STUB_OLLAMA_RC", "0")))
elif a[2:4] == ["chain", "head"]:
    out(ok=True, seq=int(os.environ.get("STUB_SEQ", "9")), head="ab" * 32)
'''.replace("SEALPATH", SEAL)


def MELBOURNE_TODAY():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Australia/Melbourne")).strftime("%Y-%m-%d")


class Pilot:
    def __init__(self, tmp):
        self.d, self.plans, self.log, self.env = tmp / "launch", tmp / "plans", tmp / "calls.jsonl", {}
        here = self.d / "scripts" / "method"
        here.mkdir(parents=True)
        (tmp / "stub.py").write_text(STUB, encoding="utf-8")
        stub = tmp / "stub.ps1"
        stub.write_text(f"& '{sys.executable}' '{tmp / 'stub.py'}' @args\n", encoding="utf-8")
        hour = datetime.now(timezone.utc).hour               # a "Melbourne" where it is noon now: as_of and now share a date
        for n in NAMES:
            s = (ROOT / "scripts" / "method" / n).read_text(encoding="utf-8")
            s = s.replace(f"$guardPy = '{PY}'", f"$guardPy = '{sys.executable}'").replace(f"$py = '{PY}'", f"$py = '{stub}'")
            s = s.replace('LAUNCH = Path(r"E:\\priced-in-pc\\priced-in-launch74")', f"LAUNCH = Path({str(self.d)!r})")
            s = s.replace('TZ = ZoneInfo("Australia/Melbourne")', f"TZ = timezone(timedelta(hours={12 - hour}))")
            s = s.replace("LAG = timedelta(hours=2)", 'LAG = timedelta(minutes=float(__import__("os").environ.get("LAG_MIN", "120")))')
            s = s.replace("Start-Sleep -Seconds ($waitS + 5)", "if ($env:EDIT_IN_WAIT) { Add-Content src/a.py 'x = 2' }")
            s = s.replace("Start-Sleep -Seconds ($wait + 5)", "")
            assert f"$py = '{PY}'" not in s and not (n == "pilot_guard.py" and "priced-in-launch74\")" in s)   # never the real ones
            (here / n).write_text(s, encoding="utf-8")
        for rel, text in (("src/a.py", "x = 1\n"), (SEAL, json.dumps({"pinned_candidates": {}})), (".gitignore", "runs/\n")):
            (self.d / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.d / rel).write_text(text, encoding="utf-8")
        (self.d / "runs/method/sealed").mkdir(parents=True)
        (self.d / "runs/method/sealed/STORE.json").write_text("{}", encoding="utf-8")
        self.git("init", "-q", "-b", "pilot")
        for k, v in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false"), ("core.autocrlf", "false")):
            self.git("config", k, v)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "signed off")
        self.sha = self.git("rev-parse", "HEAD")
        self.day = self.plans / f"day-{datetime.now(timezone.utc) + timedelta(hours=12 - hour):%Y%m%d}.json"

    def git(self, *a):
        p = subprocess.run(["git", "-C", str(self.d), *a], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return p.stdout.strip()

    def ps(self, script, *a, **env):
        p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                            str(self.d / "scripts" / "method" / script), *a, "-PlansDir", str(self.plans)], cwd=self.d, capture_output=True,
                           text=True, timeout=120, env={**os.environ, "STUB_LOG": str(self.log), **env})
        return p.returncode, " ".join((p.stdout + p.stderr).split())

    def asof(self, *a, **env):
        return self.ps("pilot_asof.ps1", "-SignedOff", self.sha, "-Checkout", str(self.d), *a, **env)

    def calls(self, *words):
        rows = [json.loads(x) for x in self.log.read_text(encoding="utf-8").split("\n") if x] if self.log.exists() else []
        return [r for r in rows if all(w in r for w in words)]


    def ledger(self):
        p = self.d / "runs/method/live-pilot/opus_ledger.json"
        return {x["batch"]: x["b_runs"] for v in json.loads(p.read_text(encoding="utf-8-sig")).values() for x in v}

    def ledger_during_runs(self):
        return [json.loads(x) for x in Path(str(self.log) + ".ledger").read_text().split("\n") if x]


@pytest.fixture
def pilot(tmp_path):
    return Pilot(tmp_path)


def test_a_whole_cycle_runs_on_the_one_signed_off_commit(pilot):
    rc, out = pilot.asof()
    assert rc == 0, out
    plan = json.loads(pilot.day.read_text(encoding="utf-8-sig"))
    assert plan["head"] == pilot.git("rev-parse", "HEAD") != pilot.sha and plan["sealed_bank"]   # the packet commit came on top
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto")
    assert rc == 0, out
    runs = pilot.calls("run")
    assert len(runs) == 2 and len(pilot.calls("run-local")) == 2
    assert all(r[r.index("--limit") + 1] == "5" and r[r.index("--max-runs") + 1] == "7" for r in runs)  # 2 in reserve (RR6-S1)
    assert all("claude-opus-5-5" in r and "refresh-x" in r and "--resume" in r for r in runs)
    assert len(pilot.calls("refresh", "--cap-gb", "10")) == 1
    assert pilot.ledger_during_runs() == [[14], [14]]           # the reserve counts while B runs (RR7-N5) ...
    assert list(pilot.ledger().values()) == [12]                 # ... and the unused part is given back (RR7-N6)
    assert pilot.calls("runs-sealed")[0][-1].endswith("-c-b")
    head = pilot.git("rev-parse", "HEAD")
    assert pilot.git("show", "--name-only", "--format=", "HEAD").startswith("eval/method_v1/chain_heads/")
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto")    # the same day again: allowed (--resume), no second commit
    assert rc == 0 and pilot.git("rev-parse", "HEAD") == head, out
    stamp = datetime.strptime(pilot.day.stem[4:], "%Y%m%d") - timedelta(days=3)
    shutil.copy(pilot.day, pilot.plans / f"day-{stamp:%Y%m%d}.json")                 # 3 days later
    rc, out = pilot.asof("-Midweek")
    assert rc == 0, out
    rc, out = pilot.ps("midweek.ps1", "-PlanFile", "auto", "-NewsCapGb", "20", STUB_SEQ="12")
    assert rc == 0 and len(pilot.calls("refresh", "--cap-gb", "20")) == 1, out
    assert pilot.git("status", "--porcelain") == ""


def test_the_pull_is_refused_on_any_other_code(pilot):
    (pilot.d / "src/a.py").write_text("x = 2\n", encoding="utf-8")
    rc, out = pilot.asof()
    assert rc == 1 and "uncommitted changes" in out and not pilot.calls() and not pilot.day.exists()


def test_the_day_run_is_refused_when_the_code_changed_also_during_the_wait(pilot):
    assert pilot.asof()[0] == 0
    n = len(pilot.calls())
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto", LAG_MIN="141", EDIT_IN_WAIT="1")  # edited while it waits (RR6-S2)
    assert rc == 1 and "uncommitted changes" in out and len(pilot.calls()) == n
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto")    # still edited: refused at once
    assert rc == 1 and "uncommitted changes" in out and len(pilot.calls()) == n


@pytest.mark.parametrize("other, spare", [(27, 1), (29, 0), (31, None)])
def test_the_reserve_stays_inside_the_daily_cap(pilot, other, spare):                  # RR7-N5
    assert pilot.asof()[0] == 0
    p = pilot.d / "runs/method/live-pilot/opus_ledger.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({MELBOURNE_TODAY(): [{"batch": "other", "b_runs": other, "at": "x"}]}), encoding="utf-8")
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto")
    runs = pilot.calls("run")
    if spare is None:
        assert rc == 1 and "Daily Opus cap" in out and not runs
        return
    assert rc == 0 and [r[r.index("--max-runs") + 1] for r in runs] == [str(5 + spare)] * 2, out
    assert pilot.ledger_during_runs()[0] == [other, 10 + 2 * spare] and pilot.ledger()["other"] == other


def test_the_news_cap_stops_the_day_before_any_model_call(pilot):
    assert pilot.asof()[0] == 0
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto", STUB_NEWS="cap")
    assert rc == 1 and "raise -NewsCapGb" in out and not pilot.calls("run") and not pilot.calls("run-local")


def test_no_ollama_stops_the_day_before_any_opus_run(pilot):
    assert pilot.asof()[0] == 0
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto", STUB_OLLAMA_RC="1")
    assert rc == 1 and "start ollama, then start this task again" in out
    assert not pilot.calls("run") and not pilot.calls("run-local") and not pilot.calls("refresh")
    assert not (pilot.d / "runs/method/live-pilot/opus_ledger.json").exists()
    assert pilot.ps("pilot_day.ps1", "-PlanFile", "auto")[0] == 0 and len(pilot.calls("run")) == 2     # ollama is back


def test_the_daily_loop_updates_the_same_questions_and_logs_each_change(pilot):
    rc, out = pilot.asof()
    assert rc == 0, out
    today = pilot.day.name
    plan0 = json.loads(pilot.day.read_text(encoding="utf-8-sig"))
    rc, out = pilot.ps("daily.ps1", "-Step", "Pull", "-FromPlan", str(pilot.day), "-Checkout", str(pilot.d), "-SignedOff", pilot.sha)
    assert rc and "today is a pilot day" in out                  # the as-of plan is of today
    pilot.day = pilot.day.replace(pilot.day.with_name("day-20260101.json"))
    rc, out = pilot.ps("daily.ps1", "-Step", "Pull", "-FromPlan", str(pilot.day), "-Checkout", str(pilot.d), "-SignedOff", pilot.sha)
    assert rc and "No finished as-of batch" in out
    root = pilot.d / "runs/method/live-pilot"
    for name in ("-b", "-g0", "-midweek-b", "-d20261219-midweek-b", "-d20261219-midweek-g0"):
        (root / (plan0["batch"] + name)).mkdir(parents=True)
        (root / (plan0["batch"] + name) / "records.jsonl").write_text("{}\n", encoding="utf-8")
    daily = pilot.plans / today.replace("day-", "daily-")
    args = ("-FromPlan", str(pilot.day), "-Checkout", str(pilot.d))
    rc, out = pilot.ps("daily.ps1", "-Step", "Pull", *args, "-DryRun")
    assert rc == 0 and "20 explore questions" in out and not pilot.calls("update-bank") and not daily.exists()
    rc, out = pilot.ps("daily.ps1", "-Step", "Pull", *args, "-SignedOff", "0" * 40)
    assert rc and "Refused" in out and not pilot.calls("update-bank")
    sha = pilot.git("rev-parse", "HEAD")                         # the as-of pull committed its packet
    assert pilot.ps("daily.ps1", "-Step", "Pull", *args, "-SignedOff", pilot.sha, STUB_COMMIT="1")[0] and not daily.exists()
    pilot.git("reset", "-q", "--hard", sha)
    pilot.log.unlink()
    rc, out = pilot.ps("daily.ps1", "-Step", "Pull", *args, "-SignedOff", pilot.sha)
    assert rc == 0, out
    (c,) = pilot.calls("update-bank")
    assert c[c.index("--subset") + 1] == "20" and c[c.index("--seed") + 1] == plan0["batch"] and "--sealed" not in c
    assert [x.split("=")[0] for x in c if "=" in x] == ["b", "b", "b", "g0", "g0"]
    plan = json.loads(daily.read_text(encoding="utf-8-sig"))
    assert plan["head"] == sha and plan["daily"] and plan["sealed_bank"] is None and plan["max_opus_runs"] == 20
    rc, out = pilot.ps("daily.ps1", "-Step", "Pull", *args, "-SignedOff", pilot.sha)
    assert rc and "never overwritten" in out
    rc, out = pilot.ps("daily.ps1", "-Step", "Run", *args)
    assert rc == 0, out
    logs = pilot.calls("update-log")
    assert len(pilot.calls("run")) == 1 and [x[x.index("--bank") + 1][-2:].strip("\\") for x in logs] == ["b", "g0"]
    rows = pilot.calls()
    assert rows.index(logs[0]) > max(i for i, r in enumerate(rows) if "run-local" in r)
    assert "after the update log" in pilot.git("log", "--format=%s", "-1")           # the entries' chain head is committed too
    assert len(list((pilot.d / "eval/method_v1/chain_heads").glob(plan["batch"] + "-updates-*.json"))) == 1


def test_the_daily_run_refuses_changed_code_and_a_plan_that_is_not_daily(pilot):
    assert pilot.asof()[0] == 0
    daily = pilot.plans / pilot.day.name.replace("day-", "daily-")
    pilot.day = pilot.day.replace(pilot.day.with_name("day-20260101.json"))
    args = ("-Step", "Run", "-FromPlan", str(pilot.day), "-Checkout", str(pilot.d))
    plan = json.loads(pilot.day.read_text(encoding="utf-8-sig"))
    daily.write_text(json.dumps({**plan, "midweek": True}), encoding="utf-8")
    rc, out = pilot.ps("daily.ps1", *args)
    assert rc and "not a daily plan" in out
    daily.write_text(json.dumps({**plan, "midweek": True, "daily": True, "sealed_bank": None}), encoding="utf-8")
    (pilot.d / "src/a.py").write_text("x = 3\n", encoding="utf-8")
    rc, out = pilot.ps("daily.ps1", *args)
    assert rc and "Refused" in out and not pilot.calls("run") and not pilot.calls("update-log")


def test_code_committed_during_the_pull_is_not_pinned(pilot):
    rc, out = pilot.asof(STUB_COMMIT="1")
    assert rc and "Refused after the pull" in out and not pilot.day.exists()


def test_a_batch_that_starts_meanwhile_stays_in_the_ledger(pilot):
    assert pilot.asof()[0] == 0
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto", STUB_OTHER="1")
    assert rc == 0, out
    led = json.loads((pilot.d / "runs/method/live-pilot/opus_ledger.json").read_text(encoding="utf-8-sig"))
    rows = next(iter(led.values()))
    assert sorted(r["b_runs"] for r in rows if r["batch"] == "other")[:1] == [12] and any(r["batch"] != "other" for r in rows)


def test_an_empty_ledger_is_refused_and_not_read_as_no_runs(pilot):
    assert pilot.asof()[0] == 0
    led = pilot.d / "runs/method/live-pilot/opus_ledger.json"
    led.parent.mkdir(parents=True, exist_ok=True)
    led.write_text("", encoding="utf-8")
    rc, out = pilot.ps("pilot_day.ps1", "-PlanFile", "auto")
    assert rc and "ledger is empty" in out and not pilot.calls("run")
