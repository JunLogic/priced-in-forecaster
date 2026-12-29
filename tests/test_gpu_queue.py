"""The GPU queue (scripts/gpu_queue): the rule for the live experiment on a fake clock, and the supervisor with small real processes."""

import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / "scripts" / "gpu_queue"
sys.path.insert(0, str(CODE))
import gpuq  # noqa: E402
import gpuq_core as core  # noqa: E402
import gpuq_pilot as pilot  # noqa: E402

windows = pytest.mark.skipif(sys.platform != "win32", reason="the supervisor runs on Windows only")
XML = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Triggers><CalendarTrigger>
<StartBoundary>{start}</StartBoundary><EndBoundary>{end}</EndBoundary><ScheduleByDay><DaysInterval>4</DaysInterval></ScheduleByDay>
</CalendarTrigger></Triggers></Task>"""


def tasks(day="Ready", pull="Ready", mid="Disabled", weekly="Ready"):
    t = lambda s, e, state: pilot.parse_task_xml(XML.format(start=s, end=e), state)  # noqa: E731
    return {"PricedInPilotPull": t("2026-12-20T12:00:00", "2027-01-14T00:00:00", pull),
            "PricedInPilotDay": t("2026-12-20T14:00:00", "2027-01-14T00:00:00", day),
            "PricedInPilotMidweekPull": t("2026-12-23T12:00:00", "2027-01-17T00:00:00", mid),
            "PricedInPilotMidweek": t("2026-12-23T14:00:00", "2027-01-17T00:00:00", mid),
            "PricedInLiveWeekly": pilot.Task(weekly.lower())}


def at(s):
    return datetime.fromisoformat("2026-" + s if s[:2] == "12" else "2027-" + s)


def started(s, script="pilot_day.ps1"):
    return f"[{at(s):%Y-%m-%d %H:%M:%S}] run_hidden: {script} -PlanFile auto -NewsCapGb 20 started (process 1)\r\n"


def ended(s, code=0, script="pilot_day.ps1"):
    return f"[{at(s):%Y-%m-%d %H:%M:%S}] run_hidden: {script} -PlanFile auto -NewsCapGb 20 ended with exit code {code} after 300.0 min\r\n"


OLD_LOG = "[2026-12-20T11:31:43Z] run 17 -> ok (406s, 19 turns)\n[2026-12-20T11:31:59Z] run 1/19 forecast: forecast:kalshi:X\r\n"
DAY24 = OLD_LOG + started("12-24 14:00") + "[2026-12-24T09:00:00Z] run 1/20\n"
DONE24 = DAY24 + ended("12-24 21:00")


def state(now, log=OLD_LOG, t=None, **k):
    v = pilot.verdict(at(now), tasks() if t is None else t, log, **k)
    return "stop" if v.stop else "no start" if v.no_start else "free"


# ------------------------------------------------------------------ the live experiment
@pytest.mark.parametrize("now, log, want", [
    ("12-23 05:00", OLD_LOG, "free"), ("12-24 09:59", OLD_LOG, "free"),
    ("12-24 10:00", OLD_LOG, "no start"), ("12-24 10:14", OLD_LOG, "no start"), ("12-24 10:15", OLD_LOG, "stop"),
    ("12-24 13:00", OLD_LOG, "stop"),                                       # the pull is over, the run has not started
    ("12-24 20:00", DAY24, "stop"), ("12-25 09:00", DAY24, "stop"),         # no end line, as on 20 Dec: stays stopped, days later too
    ("12-26 12:00", OLD_LOG, "stop"),                                       # it never started although its task is on
    ("12-24 21:03", DONE24, "stop"), ("12-24 21:06", DONE24, "free"),       # settles for 5 minutes
    ("12-24 21:06", DAY24 + ended("12-24 21:00", 1), "stop"),               # failed: may be started again the same day
    ("12-25 00:31", DAY24 + ended("12-24 21:00", 1), "free"),
    ("12-24 23:00", DONE24 + started("12-24 22:00"), "stop"),               # started again
    ("12-25 03:00", DAY24 + ended("12-25 02:30"), "free"),                  # ran past midnight
    ("12-25 11:30", DONE24, "free"),
    ("12-27 10:14", DONE24, "no start"), ("12-27 10:15", DONE24, "stop"), ("12-27 20:00", DONE24, "stop"),
    ("12-28 01:00", DONE24, "no start"),                                    # 27 Dec: task off and day over; 28 Dec: nothing starts from 00:00
    ("12-28 10:15", DONE24, "stop"),
    ("12-28 22:00", DONE24 + started("12-28 14:00") + ended("12-28 21:00"), "free"),
    ("12-29 09:00", DONE24 + started("12-28 14:00") + ended("12-28 21:00"), "free"),
])
def test_the_live_experiment_goes_first(now, log, want):
    assert state(now, log) == want


def test_all_pilot_days_block_starts_and_match_the_tasks():
    assert sorted(pilot.CALENDAR) == [date(2026, 12, 24), date(2026, 12, 27), date(2026, 12, 28)] + [date(2027, 1, d) for d in (1, 5, 9, 13)]
    log = DONE24
    t = tasks()
    for d in sorted(set(pilot.CALENDAR) - set(pilot.HARD_DAYS)):
        s = f"{d:%m-%d}"
        assert pilot.planned_today(t, d) == {"day": datetime(d.year, d.month, d.day, 12)}
        assert state(f"{s} 00:30", log) == "no start" and state(f"{s} 10:15", log) == "stop"
        log += started(f"{s} 14:00") + ended(f"{s} 20:00")
        assert state(f"{s} 20:10", log) == "free"
    assert pilot.planned_today(tasks(mid="Ready"), date(2026, 12, 27)) == {"midweek": datetime(2026, 12, 27, 12)}
    assert pilot.planned_today(t, date(2026, 12, 27)) == {}


def test_midweek_day_needs_its_own_run():
    t = tasks(mid="Ready")
    log = DONE24 + started("12-27 14:00", "midweek.ps1")
    assert state("12-27 18:00", log, t) == "stop"
    assert state("12-27 18:00", log + ended("12-27 17:50"), t) == "stop"        # the other script's end does not count
    assert state("12-27 18:00", log + ended("12-27 17:50", 0, "midweek.ps1"), t) == "free"
    later = log + ended("12-27 17:50", 0, "midweek.ps1") + started("12-28 14:00") + ended("12-28 20:00")
    assert state("12-31 09:00", later, t) == "no start" and state("12-31 11:00", later, t) == "stop"
    assert state("12-31 11:00", later, tasks()) == "free"                       # that task is switched off: no run that day


def test_a_running_task_or_an_unreadable_one_always_counts():
    for k in ("day", "pull", "mid", "weekly"):
        assert state("12-25 12:00", DONE24, tasks(**{k: "Running"})) == "stop"
    assert state("12-23 12:00", t={}) == "no start"
    assert pilot.verdict(at("12-24 12:00"), None, None).stop                    # nothing can be read on a pilot day: stopped
    assert state("12-23 12:00", t={**tasks(), "PricedInPilotDay": pilot.Task("could not get status")}) == "no start"
    weekly = pilot.parse_task_xml(XML.format(start="2026-12-24T14:00:00", end="2027-01-14T00:00:00").replace("ScheduleByDay", "ScheduleByWeek"), "Ready")
    assert not weekly.readable and state("12-23 12:00", t={**tasks(), "PricedInPilotDay": weekly}) == "no start"


def test_a_moved_trigger_is_followed():
    t = tasks()
    t["PricedInPilotPull"].triggers = [(datetime(2026, 12, 25, 9), None, None)]
    assert state("12-25 07:14", DONE24, t) == "no start" and state("12-25 07:15", DONE24, t) == "stop"


def test_release_needs_the_day_to_be_past_its_start():
    assert pilot.may_release(at("12-24 13:00"), date(2026, 12, 24), tasks())
    assert pilot.may_release(at("12-23 13:00"), date(2026, 12, 24), tasks(day="Disabled", pull="Disabled"))
    assert pilot.may_release(at("12-24 23:00"), date(2026, 12, 24), tasks(day="Running"))
    assert pilot.may_release(at("12-24 23:00"), date(2026, 12, 24), None)
    assert pilot.may_release(at("12-24 23:00"), date(2026, 12, 24), tasks()) is None
    assert state("12-24 23:00", DAY24, released={date(2026, 12, 24)}) == "free"
    assert state("12-24 23:00", DAY24, tasks(day="Running"), released={date(2026, 12, 24)}) == "stop"


# ------------------------------------------------------------------ the supervisor, with a fake PC and real small processes
class FakePC:
    def __init__(self, start):
        import gpuq_win
        self.clock, self.t, self.log, self.free, self.disk = at(start), tasks(), DONE24, 9000, 300
        self.awake, self.unloaded, self.loaded, self.pilot, self.win = False, [], [], [], gpuq_win

    def now(self): return self.clock
    def sleep(self, s): self.clock += timedelta(seconds=s); time.sleep(0.02)
    def gpu(self): return {"free_mib": self.free, "used_mib": 10240 - self.free, "total_mib": 10240, "temp_c": 40, "util_pct": 0}
    def shared_mib(self, pids): return 0.0
    def disk_free_gb(self): return self.disk
    def tasks(self): return self.t
    def day_log_text(self): return self.log
    def pilot_processes(self): return self.pilot
    def ollama_loaded(self): return self.loaded
    def ollama_unload(self, m): self.unloaded.append(m); self.loaded = []; self.free = 9000
    def keep_awake(self, on): self.awake = on
    def spawn(self, *a):
        """The job is a real process and reads the real clock, so its stop time is moved by the difference to the fake clock."""
        for env in (x for x in a if isinstance(x, dict) and "GPUQ_STOP_AT" in x):
            env["GPUQ_STOP_AT"] = str(float(env["GPUQ_STOP_AT"]) - self.clock.timestamp() + time.time())
        return self.win.Proc(*a)
    def started(self, pid): return self.win.pid_started(pid)
    def end_tree(self, pid): self.win.Machine().end_tree(pid)


COUNT = """
    import json, os, sys, time
    from gpuq_job import should_stop, progress, STOPPED
    n = json.load(open('ckpt')) if os.path.exists('ckpt') else 0
    open('starts', 'a').write(f'{n} {sys.argv[1:]}\\n')
    while n < 40:
        n += 1; progress(f'step {n}'); json.dump(n, open('ckpt', 'w')); time.sleep(0.02)
        if should_stop() and '--deaf' not in sys.argv: sys.exit(STOPPED)
    open('out', 'w').write('ok')
"""


@pytest.fixture
def lab(tmp_path):
    class Lab:
        def __init__(self):
            self.pc = FakePC("12-25 12:00")
            self.root = tmp_path / "gpu_queue"
            self.new()

        def new(self):
            self.s = core.Supervisor(self.root, self.pc)
            self.q = self.s.q
            self.s.recover()

        def job(self, name, code, args=(), **k):
            d = tmp_path / name
            d.mkdir(exist_ok=True)
            (d / "j.py").write_text(textwrap.dedent(code), encoding="utf-8")
            self.q.add({"name": name, "argv": [sys.executable, "j.py", *args], "cwd": str(d), "expected_output": "out", **k}, self.pc.now())
            return d

        def until(self, cond, seconds=20, step=5):
            end = time.time() + seconds
            while not cond():
                assert time.time() < end, (self.q.root / "logs" / "supervisor.log").read_text(encoding="utf-8")
                self.s.tick()
                self.pc.sleep(step)

        def is_in(self, name, state): return lambda: self.q.state_of(name) == state and self.s.job is None
        def run(self, name): return (self.q.load(self.q.state_of(name), name) or {})["run"]
        def status(self): self.s.beat(self.pc.now()); return core.read_json(self.root / "status.json")
    x = Lab()
    yield x
    if x.s.proc:
        x.s.proc.end()


OK = "open('out', 'w').write('ok')"


@windows
def test_success_priority_and_keep_awake(lab):
    lab.job("low", OK, priority=1)
    lab.job("high", "import time; time.sleep(0.3); print('half way'); " + OK, priority=9)
    lab.s.tick()
    assert lab.s.job["name"] == "high" and lab.pc.awake
    lab.until(lab.is_in("low", "done"))
    assert lab.q.names("done") == ["high", "low"] and not lab.pc.awake
    assert "half way" in (lab.root / "logs" / "high.log").read_text(encoding="utf-8")


@windows
def test_a_crash_is_tried_again_then_failed_and_never_blocks(lab):
    lab.job("bad", "import sys; print('CUDA out of memory'); sys.exit(1)", priority=90)
    lab.job("child", OK, depends_on=["bad"], priority=80)
    lab.job("lies", "print('fine')", max_retries=0)                     # exit code 0 without its output is a failure
    lab.job("good", OK)
    lab.until(lambda: lab.q.state_of("good") == "done")
    assert lab.q.state_of("bad") == "pending" and lab.run("bad")["failures"] < 3      # the good one did not wait for it
    lab.until(lab.is_in("bad", "failed"))
    assert lab.run("bad")["failures"] == 3 and "missing" in lab.run("lies")["result"]
    lab.s.tick()
    assert lab.q.state_of("child") == "pending" and lab.s.waits["child"] == "blocked: bad has failed"
    assert lab.status()["queue"][0]["waiting"].startswith("blocked")


@windows
def test_a_hanging_job_and_its_children_are_ended(lab):
    d = lab.job("hang", """
        import subprocess, sys, time
        p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
        open('child', 'w').write(str(p.pid)); time.sleep(600)
    """, stall_minutes=1, max_retries=0)
    lab.until(lambda: (d / "child").exists() and (d / "child").read_text())
    pid = int((d / "child").read_text())
    assert lab.pc.started(pid)
    lab.job("next", OK)
    lab.until(lab.is_in("next", "done"))
    assert lab.q.state_of("hang") == "failed" and "no output" in lab.run("hang")["result"]
    assert not lab.pc.started(pid)


@windows
def test_the_time_limit_is_final(lab):
    lab.job("long", "import time\nwhile True: print('x', flush=True); time.sleep(0.02)", max_minutes=1)
    lab.until(lab.is_in("long", "failed"))
    assert "used its 1 minutes" in lab.run("long")["result"]


@windows
@pytest.mark.parametrize("name", ["GPU_PAUSE.txt", "GPU_PAUSE.txt.txt"])
def test_pause_file_saves_and_resumes_with_the_resume_command(lab, name):
    py = sys.executable
    d = lab.job("train", COUNT, resume_argv=[py, "j.py", "--resume"])
    lab.until(lambda: (d / "ckpt").exists(), step=0.1)
    pause = lab.root.parent / name
    pause.write_text("")
    t0 = lab.pc.now()
    lab.until(lambda: lab.s.job is None)
    assert (lab.pc.now() - t0).total_seconds() < 120 and not lab.pc.awake
    for _ in range(5):
        lab.s.tick()
    assert lab.s.job is None and "GPU_PAUSE" in lab.status()["message"] and lab.s.freed["free"]
    pause.rename(pause.with_name("moved"))
    lab.until(lab.is_in("train", "done"))
    first, second = (d / "starts").read_text().splitlines()
    assert first == "0 []" and second.endswith("['--resume']") and int(second.split()[0]) > 0
    assert "failures" not in lab.run("train")


@windows
def test_a_job_that_ignores_the_request_is_ended_in_time(lab):
    d = lab.job("deaf", "import time; open('up', 'w'); time.sleep(600)")
    lab.until(lambda: (d / "up").exists())
    lab.q.request("pause")
    t0 = lab.pc.now()
    lab.until(lambda: lab.s.job is None)
    assert 85 <= (lab.pc.now() - t0).total_seconds() < 120
    assert lab.q.state_of("deaf") == "pending" and "exit code None" in lab.run("deaf")["result"]


@windows
def test_hard_stop_on_24_dec(lab):
    """Started at 09:50 on the 24th: asked at 10:15, gone before 10:30, nothing starts until the run's end line, then it goes on."""
    lab.pc.clock, lab.pc.log = at("12-24 09:50"), OLD_LOG
    lab.new()
    d = lab.job("train", COUNT.replace("n < 40", "n < 400 or not os.path.exists('go')"), max_minutes=2000)
    lab.until(lambda: (d / "ckpt").exists())
    assert lab.s.gate.next_stop == at("12-24 10:15")
    lab.until(lambda: lab.s.job is None)
    log = (lab.root / "logs" / "supervisor.log").read_text(encoding="utf-8")
    assert "2026-12-24 10:15:0" in log.split("asked to stop")[0].splitlines()[-1]
    lab.until(lambda: lab.s.freed)
    assert lab.pc.now() < at("12-24 10:30") and lab.s.freed["free"]
    lab.job("eager", OK, priority=99)
    for hour, text, t in (("11:59", OLD_LOG, tasks()), ("12:01", OLD_LOG, tasks(pull="Running")), ("14:01", DAY24, tasks(day="Running")),
                          ("20:59", DAY24, tasks(day="Running")), ("21:02", DONE24, tasks())):
        lab.pc.clock, lab.pc.log, lab.pc.t = at(f"12-24 {hour}"), text, t
        for _ in range(8):
            lab.s.tick()
            lab.pc.sleep(5)
        assert lab.s.job is None and lab.q.names("pending") == ["eager", "train"], hour
    (d / "go").write_text("")
    lab.pc.clock = at("12-24 21:10")
    lab.until(lab.is_in("train", "done"))
    assert lab.q.state_of("eager") == "done"


@windows
def test_the_pilot_starting_by_itself_stops_a_job_at_once(lab):
    d = lab.job("train", COUNT.replace("n < 40", "n < 4000"))
    lab.until(lambda: (d / "ckpt").exists())
    lab.pc.t = tasks(day="Running")
    t0 = lab.pc.now()
    lab.until(lambda: lab.s.job is None)
    assert (lab.pc.now() - t0).total_seconds() < 120 and "PricedInPilotDay is running" in lab.run("train")["result"]


@windows
def test_nothing_starts_while_a_program_of_the_pilot_lives_or_the_disk_is_full(lab):
    lab.job("a", OK)
    lab.pc.disk = 184
    lab.s.tick()
    assert lab.s.job is None and "184 GB free" in lab.s.message
    lab.pc.disk, lab.pc.pilot = 300, ["12 python -m implied.method run ... priced-in-launch74"]
    lab.s.tick()
    assert lab.s.job is None and "its folder" in lab.s.message
    lab.pc.pilot = None
    lab.pc.sleep(61)
    lab.s.tick()
    assert lab.s.job is None
    lab.pc.pilot = []
    lab.pc.sleep(61)
    lab.until(lab.is_in("a", "done"))


@windows
def test_gpu_memory_and_ollama(lab):
    lab.pc.free, lab.pc.loaded = 2000, ["qwen3:8b"]
    lab.job("a", OK)
    lab.pc.t = tasks(day="Running")
    lab.s.tick()
    assert lab.pc.unloaded == []                                        # never while the pilot runs
    lab.pc.t = tasks()
    lab.pc.sleep(31)
    lab.until(lab.is_in("a", "done"))
    assert lab.pc.unloaded == ["qwen3:8b"]
    lab.pc.free = 3000                                                  # somebody else holds it: the small job goes first
    lab.job("big", OK, priority=99)
    lab.job("small", OK, min_free_mib=1000)
    lab.until(lab.is_in("small", "done"))
    assert "needs 8500 MiB" in lab.s.waits["big"]


@windows
def test_a_killed_supervisor_takes_its_job_down_and_the_next_one_goes_on(lab, tmp_path):
    d = lab.job("train", COUNT.replace("n < 40", "n < 400 or not os.path.exists('go')"))
    sup = tmp_path / "sup.py"
    sup.write_text(textwrap.dedent(f"""
        import sys; sys.path[:0] = [{str(CODE)!r}, {str(Path(__file__).parent)!r}]
        import gpuq_core as core, test_gpu_queue as t
        pc = t.FakePC('12-25 12:00'); lock = core.Lock({str(lab.root)!r}, pc.started)
        if not lock.take(): sys.exit(3)
        core.Supervisor({str(lab.root)!r}, pc).run()
    """), encoding="utf-8")
    p = subprocess.Popen([sys.executable, str(sup)])
    end = time.time() + 30
    while not (d / "ckpt").exists() or not (lab.q.load("running", "train") or {}).get("run", {}).get("pid"):
        assert time.time() < end and p.poll() is None
        time.sleep(0.05)
    assert core.alive(lab.root, lab.pc.started)
    assert subprocess.run([sys.executable, str(sup)], timeout=30).returncode == 3      # a second one refuses
    pid = lab.q.load("running", "train")["run"]["pid"]
    real = core.alive(lab.root, lab.pc.started)["pid"]
    lab.pc.end_tree(real)
    p.wait(20)
    for _ in range(100):
        if not lab.pc.started(pid):
            break
        time.sleep(0.05)
    assert not lab.pc.started(pid) and not core.alive(lab.root, lab.pc.started)
    lock = core.Lock(lab.root, lab.pc.started)
    assert lock.take()                                                  # the dead one's lock does not block
    lock.free()
    lab.new()
    assert lab.q.state_of("train") == "pending" and "supervisor ended" in lab.run("train")["result"]
    (d / "go").write_text("")
    lab.until(lab.is_in("train", "done"))
    assert int((d / "starts").read_text().splitlines()[1].split()[0]) > 0


@windows
def test_an_old_lock_with_a_reused_pid_does_not_count(lab):
    core.write_json(lab.root / "supervisor.json", {"pid": os.getppid(), "started": 1})
    lock = core.Lock(lab.root, lab.pc.started)
    assert core.alive(lab.root, lab.pc.started) is None and lock.take()
    lock.free()


@windows
def test_command_line(lab, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(gpuq, "alive", lambda root: None)
    run = lambda *a: gpuq.main(["--root", str(lab.root), *a])  # noqa: E731
    base = ["add", "--name", "a", "--cwd", str(tmp_path), "--output", "out", "--env", "X=1"]
    assert run(*base, "--priority", "7", "--", "python", "x.py", "--fast") == 0
    job = lab.q.load("pending", "a")
    assert job["argv"] == ["python", "x.py", "--fast"] and job["env"] == {"X": "1"} and job["priority"] == 7
    assert run(*base, "--", "python") == 1 and "already" in capsys.readouterr().out
    assert run("add", "--name", "b", "--cwd", r"E:\priced-in-pc\priced-in-launch74", "--output", "o", "--", "python") == 1
    assert run("add", "--name", "b", "--cwd", str(tmp_path), "--output", "o", "--after", "nobody", "--", "python") == 1
    assert run("cancel", "a") == 0 and lab.q.state_of("a") == "stopped"
    assert run("retry", "a") == 0 and lab.q.state_of("a") == "pending"
    assert run("pause") == 0 and lab.q.requested("pause")
    (tmp_path / "GPU_PAUSE.txt").write_text("")
    capsys.readouterr()
    assert run("resume") == 0 and "still exists" in capsys.readouterr().out and (tmp_path / "GPU_PAUSE.txt").exists()
    (lab.root / "pending" / "broken.json").write_text("{", encoding="utf-8")
    os.utime(lab.root / "pending" / "broken.json", (1, 1))
    (tmp_path / "GPU_PAUSE.txt").rename(tmp_path / "gone")
    lab.s.tick()
    assert lab.q.state_of("broken") == "failed"


@windows
def test_a_running_job_can_be_cancelled_and_the_supervisor_asked_to_end(lab):
    d = lab.job("train", COUNT.replace("n < 40", "n < 4000"))
    lab.until(lambda: (d / "ckpt").exists())
    lab.q.request("cancel_train")
    lab.until(lab.is_in("train", "stopped"))
    lab.job("last", "import time; time.sleep(0.2); " + OK)
    lab.job("never", OK, priority=1)
    lab.until(lambda: lab.s.job)
    lab.q.request("stop_after_current")
    lab.until(lambda: lab.s.quit)
    assert lab.q.state_of("last") == "done" and lab.q.state_of("never") == "pending"


@windows
def test_the_page(lab):
    assert "not been started" in core.html_fragment(lab.root)
    lab.job("train", "import time; print('<b>step 3</b>', flush=True); time.sleep(600)", note="tiny & new")
    lab.until(lambda: "step 3" in (lab.s.progress() if lab.s.job else ""))
    lab.status()
    page = core.html_fragment(lab.root, lab.pc.now())
    assert "&lt;b&gt;step 3" in page and "tiny &amp; new" in page and "Working" in page
    assert "Not running since" in core.html_fragment(lab.root, lab.pc.now() + timedelta(hours=1))
    assert json.loads((lab.root / "heartbeat.json").read_text())["state"] == "running"


def test_status_survives_characters_a_windows_pipe_cannot_show(tmp_path):
    core.write_json(tmp_path / "status.json", {
        "updated": "2026-12-23T06:00:00", "state": "running", "message": "", "supervisor_pid": 1, "gpu": None, "next_stop": None,
        "gpu_freed": None, "queue": [], "recent": [],
        "job": {"name": "bar", "attempt": 1, "resumed": False, "minutes": 1, "max_minutes": 9, "progress": "\u2588\u258f 50%", "log": "x", "shared_mib": None}})
    r = subprocess.run([sys.executable, gpuq.__file__, "--root", str(tmp_path), "status"], capture_output=True,
                       env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
    assert b"50%" in r.stdout and b"codec" not in r.stdout + r.stderr, r.stdout
