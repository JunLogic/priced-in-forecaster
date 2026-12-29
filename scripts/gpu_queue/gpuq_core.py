"""The GPU queue: job files, the supervisor loop, the status page fragment. See docs/model/GPU_QUEUE.md.

    <root>\\pending\\NAME.json -> running\\ -> done\\ | failed\\ | stopped\\      a job's state is the folder its file is in
    <root>\\logs\\NAME.log, supervisor.log, heartbeat.log       <root>\\control\\      requests from the command line
    <root>\\status.json (everything the status page shows), heartbeat.json, supervisor.json (pid and start time)
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import gpuq_pilot as pilot
from gpuq_job import STOPPED

HERE = Path(__file__).resolve().parent
ROOT = Path(r"E:\priced-in-pc\gpu_queue")
STATES = ("pending", "running", "done", "failed", "stopped")
PAUSE_NAMES = ("GPU_PAUSE.txt", "GPU_PAUSE.txt.txt", "GPU_PAUSE")   # Explorer hides ".txt", so the second one is easily made
TICK_S, BEAT_S, GATE_S = 5, 30, 30
GRACE_S = 90                    # a job that was asked to stop has this long to save; then its processes are ended
RETRY_WAIT_S = 60
MAX_INTERRUPTIONS = 10          # times a job may be cut off with its supervisor, or stop by itself, before it counts as failed
DISK_START_GB, DISK_STOP_GB = 185, 175
ERRORS_BEFORE_STOP = 12         # a supervisor that fails this often in a row ends the job rather than run it unwatched
DEFAULTS = {"env": {}, "priority": 50, "max_minutes": 120, "min_free_mib": 8500, "resume_argv": None, "depends_on": [], "max_retries": 2,
            "stall_minutes": 30, "max_shared_mib": None, "note": ""}
REQUIRED = ("name", "argv", "cwd", "expected_output")
JOB_ENV = {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HOME": r"E:\priced-in-pc\hf-cache", "HF_HUB_OFFLINE": "1"}


class BadJob(ValueError):
    pass


def check_job(d: dict) -> dict:
    """A complete job, or BadJob with the reason in plain words."""
    if not isinstance(d, dict):
        raise BadJob("a job is one JSON object")
    for k in REQUIRED:
        if not d.get(k):
            raise BadJob(f"'{k}' is missing")
    unknown = set(d) - set(REQUIRED) - set(DEFAULTS) - {"run", "added"}
    if unknown:
        raise BadJob("unknown fields: " + ", ".join(sorted(unknown)))
    job = {**DEFAULTS, **d}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", str(job["name"])):
        raise BadJob("a name has only letters, digits, dot, dash and underscore")
    for k in ("argv", "resume_argv"):
        if job[k] is not None and not (isinstance(job[k], list) and job[k] and all(isinstance(a, str) for a in job[k])):
            raise BadJob(f"'{k}' is a list of texts, the program first")
    if not isinstance(job["env"], dict) or not all(isinstance(x, str) for kv in job["env"].items() for x in kv):
        raise BadJob("'env' maps texts to texts")
    if not isinstance(job["depends_on"], list) or job["name"] in job["depends_on"]:
        raise BadJob("'depends_on' is a list of other jobs' names")
    for k in ("priority", "max_minutes", "min_free_mib", "max_retries", "stall_minutes"):
        if isinstance(job[k], bool) or not isinstance(job[k], (int, float)) or job[k] < 0:
            raise BadJob(f"'{k}' is a number, 0 or more")
    if not Path(job["cwd"]).is_dir():
        raise BadJob(f"the folder {job['cwd']} does not exist")
    if "priced-in-launch74" in json.dumps([job[k] for k in ("argv", "resume_argv", "cwd", "env", "expected_output")]).lower():
        raise BadJob("jobs may not touch priced-in-launch74 (the live experiment)")
    return job


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    _replace(tmp, path)


def _replace(src: Path, dst: Path) -> None:
    for i in range(40):                     # Windows refuses while somebody reads the file
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == 39:
                raise
            time.sleep(0.05)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


class Queue:
    """The files. Used by the supervisor and by the command line."""

    def __init__(self, root=ROOT):
        self.root = Path(root)
        for d in (*STATES, "logs", "control"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def path(self, state, name) -> Path:
        return self.root / state / f"{name}.json"

    def names(self, state) -> list[str]:
        return sorted(p.stem for p in (self.root / state).glob("*.json"))

    def state_of(self, name) -> str | None:
        return next((s for s in STATES if self.path(s, name).exists()), None)

    def load(self, state, name) -> dict | None:
        return read_json(self.path(state, name))

    def add(self, d: dict, now: datetime) -> dict:
        job = check_job(d)
        if self.state_of(job["name"]):
            raise BadJob(f"there is already a job {job['name']} ({self.state_of(job['name'])}); use another name, or 'retry'")
        missing = [n for n in job["depends_on"] if not self.state_of(n)]
        if missing:
            raise BadJob("add these first, they are in depends_on: " + ", ".join(missing))
        if out_path(job).exists():
            raise BadJob(f"the expected output {out_path(job)} is already there, so it could not prove anything")
        job["added"], job["run"] = now.isoformat(timespec="seconds"), {}
        write_json(self.path("pending", job["name"]), job)
        return job

    def move(self, job, old, new) -> None:
        write_json(self.path(old, job["name"]), job)
        _replace(self.path(old, job["name"]), self.path(new, job["name"]))

    def retry(self, name) -> str:
        state = self.state_of(name)
        if state not in ("failed", "stopped"):
            raise BadJob(f"{name} is {state or 'unknown'}; only a failed or stopped job can be tried again")
        job = self.load(state, name)
        old = job.get("run") or {}
        job["run"] = {**{k: old[k] for k in ("first_started", "t0", "attempt") if k in old}, "history": old.get("history", [])}
        check_job(job)
        self.move(job, state, "pending")
        return state

    def request(self, what, value="") -> None:
        write_json(self.root / "control" / what, {"at": datetime.now().isoformat(timespec="seconds"), "value": value})

    def requested(self, what) -> bool:
        return (self.root / "control" / what).exists()

    def clear(self, what) -> None:
        (self.root / "control" / what).unlink(missing_ok=True)

    def released(self) -> set[date]:
        return {date.fromisoformat(p.name[8:18]) for p in (self.root / "control").glob("release_????-??-??.json")}

    def pause_file(self) -> Path | None:
        return next((p for p in (self.root.parent / n for n in PAUSE_NAMES) if p.exists()), None)


def out_path(job) -> Path:
    p = Path(job["expected_output"])
    return p if p.is_absolute() else Path(job["cwd"]) / p


def alive(root, started) -> dict | None:
    """The running supervisor's record, or None. ``started`` = the function that gives a process's start time."""
    d = read_json(Path(root) / "supervisor.json")
    return d if d and d.get("pid") and started(d["pid"]) == d.get("started") else None


class Lock:
    """One supervisor only. Windows frees the lock when its owner dies, so an old lock never blocks; pid + start time say who."""

    def __init__(self, root, started):
        self.root, self.started, self.f = Path(root), started, None

    def take(self) -> bool:
        import msvcrt
        f = open(self.root / "supervisor.lock", "a+b")
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            f.close()
            return False
        other = alive(self.root, self.started)
        if other and other["pid"] != os.getpid():
            f.close()
            return False
        self.f = f
        write_json(self.root / "supervisor.json", {"pid": os.getpid(), "started": self.started(os.getpid()), "code": str(HERE),
                                                   "since": datetime.now().isoformat(timespec="seconds")})
        return True

    def free(self):
        if self.f:
            self.f.close()
            self.f = None


class Supervisor:
    def __init__(self, root, machine):
        self.q, self.m = Queue(root), machine
        self.job = self.proc = self.stop = None
        self.gate, self.gate_at, self.tasks = pilot.Verdict(no_start="starting up"), None, {}
        self.waits: dict = {}
        self.last_tick = self.beat_at = self.shared_at = self.unload_at = self.procs_at = None
        self.pilot_procs: list | None = None
        self.shared = None
        self.freed = None                   # when the GPU was last checked to be free after a stop
        self.check_free = None
        self.errors = 0
        self.message = ""
        self.quit = False
        self.seen = {date.fromisoformat(k): v for k, v in (read_json(self.q.root / "pilot_days_seen.json") or {}).items()}

    # ---------------------------------------------------------------- small things
    def log(self, text) -> None:
        path = self.q.root / "logs" / "supervisor.log"
        try:
            if path.exists() and path.stat().st_size > 5_000_000:
                path.replace(path.with_name(f"supervisor_{self.m.now():%Y%m%d_%H%M%S}.log"))
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{self.m.now():%Y-%m-%d %H:%M:%S} {text}\n")
        except OSError:
            pass

    def _due(self, attr, seconds) -> bool:
        now, last = self.m.now(), getattr(self, attr)
        if last is None or not 0 <= (now - last).total_seconds() < seconds:
            setattr(self, attr, now)
            return True
        return False

    def _file(self, kind) -> Path:
        return self.q.root / "control" / f"{kind}_{self.job['name']}"

    # ---------------------------------------------------------------- start-up
    def recover(self) -> None:
        """Jobs left in running\\ by a supervisor that died. Windows ended their processes with it; make sure, then queue them again."""
        for name in self.q.names("running"):
            job = self.q.load("running", name) or {}
            run = job.get("run") or {}
            if run.get("pid") and self.m.started(run["pid"]) == run.get("pid_started"):
                self.log(f"{name}: its process {run['pid']} outlived the last supervisor; ending it")
                self.m.end_tree(run["pid"])
            if not job:
                _replace(self.q.path("running", name), self.q.path("failed", name))
                self.log(f"{name}: failed: its job file cannot be read")
                continue
            self.job = job
            self._close("interrupted", "the supervisor ended while the job ran", count=True)

    # ---------------------------------------------------------------- one round
    def tick(self) -> None:
        now = self.m.now()
        dt = (now - self.last_tick).total_seconds() if self.last_tick else 0
        self.last_tick = now
        if self._due("gate_at", GATE_S):
            self.read_gate(now)
        if self.job:
            if dt > 120:                    # the PC slept: the job did not hang
                self.job["run"]["last_output"] = now.isoformat()
            self.job["run"]["minutes"] = self.job["run"].get("minutes", 0) + min(max(dt, 0), 60) / 60
            self.watch(now)
        self.verify_free(now)
        if not self.job:
            self.quit = self.q.requested("stop_after_current") or self.q.requested("stop_now")
            self.message = self.hold(now) or ""
            if not self.message and not self.quit:
                self.start_next(now)
        if self._due("beat_at", BEAT_S):
            self.beat(now)

    def read_gate(self, now) -> None:
        try:
            self.tasks = self.m.tasks()
        except Exception as e:              # noqa: BLE001  unsure = nothing starts
            self.tasks = {}
            self.log(f"the scheduled tasks could not be read: {type(e).__name__}: {e}")
        for kind in pilot.planned_today(self.tasks, now.date()):
            if now.date() not in self.seen and now.date() >= pilot.FIRST_DAY:
                self.seen[now.date()] = kind
                write_json(self.q.root / "pilot_days_seen.json", {str(k): v for k, v in self.seen.items()})
        self.gate = pilot.verdict(now, self.tasks, self.m.day_log_text(), self.q.released(), self.seen)

    def hold(self, now) -> str | None:
        """Why nothing may start now."""
        p = self.q.pause_file()
        if p:
            return f"paused: {p} exists (move it away to go on)"
        if self.q.requested("pause"):
            return "paused from the command line (gpuq.py resume)"
        if self.gate.next_stop and now >= self.gate.next_stop - pilot.LAST_START and not self.gate.no_start:
            self.gate_at = None
            return "waiting for the live experiment's stop"
        if self.gate.no_start:
            return "held for the live experiment: " + self.gate.no_start
        free = self.m.disk_free_gb()
        if free < DISK_START_GB:
            return f"paused: drive E: has {free:.0f} GB free, and nothing starts under {DISK_START_GB} GB"
        return None

    # ---------------------------------------------------------------- choosing and starting
    def start_next(self, now) -> None:
        self.waits, jobs = {}, []
        for name in self.q.names("pending"):
            path = self.q.path("pending", name)
            d = read_json(path)
            try:
                job = check_job(d)
                if job["name"] != name:
                    raise BadJob(f"the file is called {name}.json but the job {job['name']}")
                job.setdefault("run", {})
                jobs.append(job)
            except BadJob as e:
                if d is None and time.time() - path.stat().st_mtime < 30:
                    continue                # somebody is still writing it
                if d is None or not isinstance(d, dict):
                    _replace(path, self.q.path("failed", name))
                else:
                    write_json(path, {**d, "run": {**(d.get("run") or {}), "result": f"not a valid job: {e}"}})
                    _replace(path, self.q.path("failed", name))
                self.log(f"{name}: failed: not a valid job: {e}")
        ready = []
        for job in sorted(jobs, key=lambda j: (-j["priority"], j.get("added") or "", j["name"])):
            why = self.waiting_for(job, now)
            if why:
                self.waits[job["name"]] = why
            else:
                ready.append(job)
        if not ready:
            return
        if self._due("procs_at", 60):
            self.pilot_procs = self.m.pilot_processes()
        if self.pilot_procs is None or self.pilot_procs:
            self.message = ("held for the live experiment: a program from its folder is running" if self.pilot_procs
                            else "held: the list of running programs could not be read")
            return
        gpu = self.m.gpu()
        if not gpu:
            self.message = "waiting: nvidia-smi gives no answer"
            return
        for job in ready:
            if gpu["free_mib"] < job["min_free_mib"] and self._due("unload_at", 60):
                gpu = self.unload_ollama() or gpu
            if gpu["free_mib"] < job["min_free_mib"]:
                self.waits[job["name"]] = f"needs {job['min_free_mib']:.0f} MiB of free GPU memory, there are {gpu['free_mib']:.0f}"
                continue
            return self.start(job, now, gpu)

    def waiting_for(self, job, now) -> str | None:
        for dep in job["depends_on"]:
            state = self.q.state_of(dep)
            if state in ("failed", "stopped", None):
                return f"blocked: {dep} " + (f"has {state}" if state == "failed" else "was stopped" if state else "does not exist")
            if state != "done":
                bad = self.waits.get(dep, "")
                return f"blocked: {dep} is itself blocked" if bad.startswith("blocked") else f"waits for {dep}"
        later = job["run"].get("not_before")
        if later and now < datetime.fromisoformat(later):
            return f"tries again at {later[11:16]}"
        return None

    def unload_ollama(self) -> dict | None:
        """Only reached when nothing is held: no pilot task runs and no program of the pilot is alive."""
        models = self.m.ollama_loaded()
        for name in models:
            self.log(f"asking ollama to unload {name} (normal API call, keep_alive 0)")
            try:
                self.m.ollama_unload(name)
            except Exception as e:          # noqa: BLE001
                self.log(f"ollama did not unload {name}: {type(e).__name__}: {e}")
        if models:
            self.m.sleep(3)
        return self.m.gpu() if models else None

    def start(self, job, now, gpu) -> None:
        name, run = job["name"], job["run"]
        again = bool(run.get("first_started"))
        argv = job["resume_argv"] if again and job["resume_argv"] else job["argv"]
        self.job, self.stop, self.shared = job, None, None
        for kind in ("stopflag", "progress"):
            self._file(kind).unlink(missing_ok=True)
        env = {**os.environ, **JOB_ENV, **job["env"]}
        if "CUDA_VISIBLE_DEVICES" not in job["env"]:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        env["PYTHONPATH"] = os.pathsep.join(x for x in (job["env"].get("PYTHONPATH"), str(HERE)) if x)
        env.update(GPUQ_STOP_FILE=str(self._file("stopflag")), GPUQ_PROGRESS_FILE=str(self._file("progress")), GPUQ_JOB=name)
        if self.gate.next_stop:
            env["GPUQ_STOP_AT"] = str(self.gate.next_stop.timestamp())
        run.update(attempt=run.get("attempt", 0) + 1, first_started=run.get("first_started") or now.isoformat(timespec="seconds"),
                   started=now.isoformat(timespec="seconds"), last_output=now.isoformat(), resumed=again, result=None, not_before=None)
        run.setdefault("t0", time.time())
        self.q.move(job, "pending", "running")
        log = self.q.root / "logs" / f"{name}.log"
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n===== {now:%Y-%m-%d %H:%M:%S} attempt {run['attempt']}{' (resume)' if again else ''}: {json.dumps(argv)}\n")
        try:
            self.proc = self.m.spawn(argv, job["cwd"], env, str(log))
        except OSError as e:
            return self._close("failed", f"it could not be started: {e}")
        self.log_size = log.stat().st_size
        run.update(pid=self.proc.pid, pid_started=self.proc.started)
        write_json(self.q.path("running", name), job)
        self.m.keep_awake(True)
        self.beat_at = None
        self.log(f"{name}: started, attempt {run['attempt']}{' (resume)' if again else ''}, process {self.proc.pid}, "
                 f"{gpu['free_mib']:.0f} MiB of GPU memory free")

    # ---------------------------------------------------------------- watching and stopping
    def watch(self, now) -> None:
        job, run = self.job, self.job["run"]
        code = self.proc.poll()
        if code is not None:
            return self.finished(code)
        size = (self.q.root / "logs" / f"{job['name']}.log").stat().st_size
        prog = self._file("progress")
        mark = (size, prog.stat().st_mtime if prog.exists() else 0)
        if mark != run.get("_mark"):
            run["_mark"], run["last_output"] = mark, now.isoformat()
        if not self.stop:
            why = self.reason_to_stop(now)
            if why:
                self.stop = {"kind": why[0], "why": why[1], "at": now}
                self._file("stopflag").write_text(why[1], encoding="utf-8")
                self.log(f"{job['name']}: asked to stop: {why[1]}")
                self.beat_at = None
        elif (now - self.stop["at"]).total_seconds() >= GRACE_S:
            gone = self.proc.end()
            self.log(f"{job['name']}: it had not stopped after {GRACE_S} s, so its processes were ended"
                     + ("" if gone else " BUT SOMETHING IS LEFT: " + str(self.proc.pids())))
            if gone:
                self.finished(None)

    def reason_to_stop(self, now):
        """(kind, words) or None. The live experiment first, then the owner of the PC."""
        run, job = self.job["run"], self.job
        if self.gate.next_stop and now >= self.gate.next_stop:      # do not wait for the next reading of the tasks
            return "wait", f"the stop at {self.gate.next_stop:%H:%M} for the live experiment"
        if self.gate.stop:
            return "wait", "live experiment: " + self.gate.stop
        if self.q.pause_file():
            return "wait", "GPU_PAUSE.txt exists"
        if self.q.requested("pause"):
            return "wait", "paused from the command line"
        if self.q.requested("stop_now"):
            return "wait", "the supervisor was asked to stop"
        if self.q.requested(f"cancel_{job['name']}"):
            return "cancel", "cancelled from the command line"
        if run.get("minutes", 0) >= job["max_minutes"]:
            return "limit", f"it used its {job['max_minutes']:g} minutes"
        if job["stall_minutes"] and (now - datetime.fromisoformat(run["last_output"])).total_seconds() >= job["stall_minutes"] * 60:
            return "hang", f"no output for {job['stall_minutes']:g} minutes"
        free = self.m.disk_free_gb()
        if free < DISK_STOP_GB:
            return "wait", f"drive E: has only {free:.0f} GB free"
        if self._due("shared_at", 60):
            self.shared = self.m.shared_mib(self.proc.pids())
            if self.shared is not None:
                run["peak_shared_mib"] = round(max(self.shared, run.get("peak_shared_mib", 0)))
                if job["max_shared_mib"] is not None and self.shared > job["max_shared_mib"]:
                    return "limit", f"{self.shared:.0f} MiB of its GPU memory spilled into normal memory (limit {job['max_shared_mib']:g})"
        return None

    def finished(self, code) -> None:
        """The main process has ended. ``code`` None: the queue ended it."""
        job, run, stop = self.job, self.job["run"], self.stop
        if self.proc.pids():
            self.m.sleep(1)
            if self.proc.pids():            # helpers it left behind would keep the GPU
                self.proc.end()
        self.proc.close()
        self.proc = None
        run["exit_code"] = code
        out, ok = out_path(job), False
        try:
            ok = code == 0 and out.stat().st_mtime >= run["t0"] - 2
        except OSError:
            pass
        if stop:
            self.check_free = {"since": self.m.now(), "job": job["name"]}
        if ok:
            return self._close("done", "finished, and the expected output is there")
        if stop and stop["kind"] == "wait":
            return self._close("interrupted", stop["why"] + ("" if code == STOPPED else f" (exit code {code})"))
        if stop and stop["kind"] == "cancel":
            self.q.clear(f"cancel_{job['name']}")
            return self._close("stopped", stop["why"])
        if stop and stop["kind"] == "limit":
            return self._close("failed", stop["why"], final=True)
        if code == STOPPED:
            return self._close("interrupted", "it stopped by itself and asked to be started again", count=True)
        if stop:
            return self._close("failed", stop["why"])
        self._close("failed", f"exit code {code}" + (f", but the expected output {out} is missing or old" if code == 0 else ""))

    def _close(self, how, why, final=False, count=False) -> None:
        """Move the job's file to where it belongs now."""
        job, run, now = self.job, self.job["run"], self.m.now()
        for k in ("_mark", "pid", "pid_started"):
            run.pop(k, None)
        if how == "interrupted":
            new = "pending"
            if count:
                run["cut_off"] = run.get("cut_off", 0) + 1
                run["not_before"] = (now + timedelta(seconds=RETRY_WAIT_S)).isoformat(timespec="seconds")
                if run["cut_off"] >= MAX_INTERRUPTIONS:
                    new, why = "failed", f"{why} ({run['cut_off']} times)"
        elif how == "failed":
            run["failures"] = run.get("failures", 0) + 1
            new = "failed"
            if not final and run["failures"] <= job["max_retries"]:
                new = "pending"
                run["not_before"] = (now + timedelta(seconds=RETRY_WAIT_S * run["failures"])).isoformat(timespec="seconds")
                why += f"; failure {run['failures']} of {job['max_retries'] + 1}, it will be tried again"
        else:
            new = how
        run["result"], run["ended"] = why, now.isoformat(timespec="seconds")
        run.setdefault("history", []).append({"attempt": run.get("attempt"), "started": run.get("started"), "ended": run["ended"],
                                              "to": new, "why": why, "exit_code": run.get("exit_code")})
        self.q.move(job, "running", new)
        self.log(f"{job['name']}: {new}: {why}")
        self.job = self.stop = self.proc = None
        self.m.keep_awake(False)
        self.beat_at = None

    def verify_free(self, now) -> None:
        """After a stop: look whether the GPU memory really came back, and write it down."""
        if not self.check_free or self.job:
            self.check_free = None if self.job else self.check_free
            return
        gpu = self.m.gpu()
        late = (now - self.check_free["since"]).total_seconds() > 60
        if gpu and gpu["used_mib"] < 2500 or late:
            free = bool(gpu and gpu["used_mib"] < 2500)
            self.freed = {"at": now.isoformat(timespec="seconds"), "after": self.check_free["job"], "free": free,
                          "used_mib": gpu and gpu["used_mib"], "ollama": [] if free else self.m.ollama_loaded()}
            self.log(f"GPU after {self.freed['after']}: " + (f"free, {gpu['used_mib']:.0f} MiB used by the desktop" if free else
                     f"no process of the queue is left, but {gpu and gpu['used_mib']} MiB are used by others (ollama: {self.freed['ollama'] or 'nothing'})"))
            self.check_free = self.beat_at = None

    # ---------------------------------------------------------------- telling
    def progress(self) -> str:
        try:
            if self._file("progress").exists():
                return self._file("progress").read_text(encoding="utf-8", errors="replace")[:300]
            with open(self.q.root / "logs" / f"{self.job['name']}.log", "rb") as f:
                f.seek(max(0, f.seek(0, 2) - 4000))
                lines = [x.strip() for x in re.split(r"[\r\n]+", f.read().decode("utf-8", "replace")) if x.strip()]
            return "" if not lines or lines[-1].startswith("=====") else lines[-1][:300]
        except OSError:
            return ""

    def beat(self, now) -> None:
        gpu, job = self.m.gpu(), self.job
        state = ("stopping" if self.stop else "running") if job else "waiting" if self.message or self.waits else "idle"
        recent = []
        for s in ("done", "failed", "stopped"):
            for n in self.q.names(s):
                r = ((self.q.load(s, n) or {}).get("run")) or {}
                recent.append({"name": n, "state": s, "ended": r.get("ended"), "why": r.get("result"), "minutes": round(r.get("minutes", 0), 1)})
        recent.sort(key=lambda r: r["ended"] or "", reverse=True)
        queue = []
        for n in self.q.names("pending"):
            d = self.q.load("pending", n)
            if isinstance(d, dict):
                r = d.get("run") or {}
                queue.append({"name": n, "priority": d.get("priority", 50), "added": d.get("added") or "", "started_before": bool(r.get("first_started")),
                              "waiting": self.waits.get(n) or "", "last": r.get("result") or "", "note": d.get("note", "")})
        queue.sort(key=lambda j: (-j["priority"], j["added"]))
        s = {"updated": now.isoformat(timespec="seconds"), "state": state, "message": (self.stop or {}).get("why") or self.message,
             "supervisor_pid": os.getpid(), "job": None, "gpu": gpu, "disk_free_gb": round(self.m.disk_free_gb(), 1), "queue": queue,
             "recent": recent[:8], "counts": {x: len(self.q.names(x)) for x in STATES}, "gpu_freed": self.freed,
             "next_stop": self.gate.next_stop and self.gate.next_stop.isoformat(timespec="minutes")}
        if job:
            r = job["run"]
            s["job"] = {"name": job["name"], "note": job["note"], "attempt": r["attempt"], "resumed": r["resumed"], "started": r["started"],
                        "minutes": round(r.get("minutes", 0), 1), "max_minutes": job["max_minutes"], "progress": self.progress(),
                        "shared_mib": None if self.shared is None else round(self.shared), "log": str(self.q.root / "logs" / f"{job['name']}.log")}
        write_json(self.q.root / "status.json", s)
        write_json(self.q.root / "heartbeat.json", {"at": s["updated"], "pid": os.getpid(), "state": state})
        with open(self.q.root / "logs" / "heartbeat.log", "a", encoding="utf-8") as f:
            f.write(f"{now:%Y-%m-%d %H:%M:%S} {state} job={job['name'] if job else '-'} "
                    + (f"gpu={gpu['used_mib']:.0f}MiB {gpu['temp_c']:.0f}C " if gpu else "gpu=? ")
                    + (s["job"]["progress"][:120] if job else s["message"][:120]) + "\n")

    # ---------------------------------------------------------------- for ever
    def run(self) -> None:
        self.log(f"supervisor started, process {os.getpid()}, code in {HERE}")
        for what in ("stop_after_current", "stop_now"):
            self.q.clear(what)
        self.recover()
        while not self.quit:
            try:
                self.tick()
                self.errors = 0
            except Exception:               # noqa: BLE001  one bad round must not end the queue
                self.errors += 1
                self.log("error in the supervisor:\n" + traceback.format_exc())
                if self.errors >= ERRORS_BEFORE_STOP and self.proc:
                    self.proc.end()
                    self.log("too many errors in a row: the job was ended, because nobody watched it")
            if not self.quit:
                self.m.sleep(TICK_S)
        self.message = "the supervisor was asked to stop"
        self.beat(self.m.now())
        self.log("supervisor ended, as asked")


# -------------------------------------------------------------------- the page
def html_fragment(root=ROOT, now: datetime | None = None) -> str:
    """The queue's state as a piece of HTML for GOOD_MORNING.html (no scripts, own styles only, everything escaped)."""
    e, now, s = lambda x: html.escape(str(x)), now or datetime.now(), read_json(Path(root) / "status.json")
    if not s:
        return '<section class="gpuq"><h3>The graphics card</h3><p>The GPU queue has not been started yet.</p></section>'
    old = (now - datetime.fromisoformat(s["updated"])).total_seconds()
    colour = {"running": "#1a7f4b", "stopping": "#a15c00", "waiting": "#a15c00", "idle": "#5b6472"}[s["state"]]
    head = {"running": "Working", "stopping": "Saving and stopping", "waiting": "Waiting", "idle": "Nothing to do"}[s["state"]]
    if old > 180:
        colour, head = "#b3261e", f"Not running since {s['updated'][:16].replace('T', ' ')}"
    p = ['<section class="gpuq" style="border:1px solid #d9dde3;border-radius:12px;padding:16px 20px;font-family:inherit">',
         f'<h3 style="margin:0 0 6px">The graphics card: <span style="color:{colour}">{e(head)}</span></h3>']
    j = s["job"]
    if j and old <= 180:
        pct = min(100, 100 * j["minutes"] / j["max_minutes"]) if j["max_minutes"] else 0
        p.append(f'<p style="margin:4px 0"><b>{e(j["name"])}</b>{": " + e(j["note"]) if j["note"] else ""}<br>{e(j["progress"] or "no message yet")}</p>'
                 f'<div style="background:#e8ebef;border-radius:6px;height:8px"><div style="background:{colour};height:8px;border-radius:6px;width:{pct:.0f}%"></div></div>'
                 f'<p style="margin:4px 0;font-size:.85em">{j["minutes"]:.0f} of at most {j["max_minutes"]:g} minutes</p>')
    if s["message"]:
        p.append(f'<p style="margin:4px 0">{e(s["message"][:1].upper() + s["message"][1:])}.</p>')
    if s["queue"]:
        p.append("<p style='margin:10px 0 2px'><b>Next</b></p><ol style='margin:0;padding-left:20px'>" + "".join(
            f"<li>{e(q['name'])}" + (f" <small>({e(q['waiting'])})</small>" if q["waiting"] else " <small>(will go on where it stopped)</small>" if q["started_before"] else "")
            + "</li>" for q in s["queue"]) + "</ol>")
    if s["recent"]:
        mark = {"done": "finished", "failed": "failed", "stopped": "stopped"}
        p.append("<p style='margin:10px 0 2px'><b>Last results</b></p><ul style='margin:0;padding-left:20px'>" + "".join(
            f"<li>{e(r['name'])}: {mark[r['state']]}, {r['minutes']:.0f} min" + (f" <small>({e(r['why'])})</small>" if r["state"] != "done" else "") + "</li>"
            for r in s["recent"][:5]) + "</ul>")
    g = s["gpu"]
    p.append("<p style='margin:10px 0 0;font-size:.85em;color:#5b6472'>" + (f"{g['used_mib'] / 1024:.1f} of {g['total_mib'] / 1024:.0f} GB of GPU memory used, {g['temp_c']:.0f} °C. " if g else "")
             + f"{s['disk_free_gb']:.0f} GB free on E:. " + (f"Next stop for the live experiment: {s['next_stop'].replace('T', ' ')}. " if s["next_stop"] else "")
             + f"State of {s['updated'][:16].replace('T', ' ')}.</p></section>")
    return "\n".join(p)
