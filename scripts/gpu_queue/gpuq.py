"""The GPU queue on the command line. Every command is one line; docs/model/GPU_QUEUE.md explains them.

    python gpuq.py start                      start the supervisor if it is not running (safe to repeat; needed after a reboot)
    python gpuq.py status                     what runs, what waits and why, the last results
    python gpuq.py list                       every job and its state
    python gpuq.py add JOB.json               or: add --name N --cwd DIR --output FILE [options] -- PROGRAM ARGS...
    python gpuq.py pause | resume             no jobs until 'resume' (a running job saves and stops). GPU_PAUSE.txt does the same.
    python gpuq.py stop-after-current | stop  end the supervisor after the current job | now, after the job has saved
    python gpuq.py cancel NAME | retry NAME   take a job off | put a failed or stopped job back
    python gpuq.py release-day 2026-12-24 --reason "..."   only a person: "that day's live run is over, although its log does not say so"
    python gpuq.py html                       the piece of HTML for GOOD_MORNING.html
    python gpuq.py install                    copy this code to its fixed place (from a clean, committed checkout)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpuq_core as core                                         # noqa: E402
import gpuq_pilot as pilot                                       # noqa: E402

FILES = ("gpuq.py", "gpuq_core.py", "gpuq_pilot.py", "gpuq_win.py", "gpuq_job.py", "gpuq_smoke.py")


def machine():
    import gpuq_win
    return gpuq_win.Machine()


def alive(root):
    import gpuq_win
    return core.alive(root, gpuq_win.pid_started)


def cmd_supervise(a) -> int:
    m = machine()
    lock = core.Lock(a.root, m.started)
    if not lock.take():
        print("a supervisor is already running")
        return 3
    try:
        core.Supervisor(a.root, m).run()
    finally:
        lock.free()
    return 0


def changed_files() -> list[str]:
    """Files of the installed copy that differ from what was installed."""
    v = core.read_json(core.HERE / "VERSION.json")
    return [] if not v else [n for n, h in v["sha256"].items() if hashlib.sha256((core.HERE / n).read_bytes()).hexdigest() != h]


def cmd_start(a) -> int:
    d = alive(a.root)
    if d:
        print(f"already running: process {d['pid']} since {d['since']}")
        return 0
    if changed_files():
        print("NOT started: these files of the installed copy were changed: " + ", ".join(changed_files()) + ". Install it again.")
        return 2
    core.Queue(a.root)
    # The base Python (a venv's python.exe is only a starter), and Windows' own service as the parent (WMI): then no terminal
    # and no Claude session is above the supervisor, so none can take it down.
    exe = Path(getattr(sys, "_base_executable", sys.executable)).with_name("pythonw.exe")
    line = subprocess.list2cmdline([str(exe), "-E", "-s", "-B", str(core.HERE / "gpuq.py"), "--root", str(a.root), "supervise"])
    ps = ("$s = New-CimInstance -ClientOnly -ClassName Win32_ProcessStartup -Property @{ShowWindow=[uint16]0}; "
          "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:GPUQ_LINE; "
          "CurrentDirectory=$env:GPUQ_DIR; ProcessStartupInformation=$s}; \"$($r.ReturnValue) $($r.ProcessId)\"")
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True, timeout=90,
                       env={**os.environ, "GPUQ_LINE": line, "GPUQ_DIR": str(a.root)})
    for _ in range(60):
        d = alive(a.root)
        beat = core.read_json(Path(a.root) / "heartbeat.json") or {}
        if d and beat.get("pid") == d["pid"]:
            print(f"started: process {d['pid']}, state {beat['state']}")
            return 0
        time.sleep(0.5)
    print(f"NOT started. Windows said: {p.stdout.strip()} {p.stderr.strip()[:500]}\nLook at {Path(a.root) / 'logs' / 'supervisor.log'}")
    return 1


def cmd_status(a) -> int:
    d, s = alive(a.root), core.read_json(Path(a.root) / "status.json")
    if not d:
        print(f"SUPERVISOR NOT RUNNING. Start it: python {core.HERE / 'gpuq.py'} start")
    if not s:
        return 1
    if a.json:
        print(json.dumps({**s, "supervisor_alive": bool(d)}, indent=1, ensure_ascii=False))
        return 0 if d else 1
    age = (datetime.now() - datetime.fromisoformat(s["updated"])).total_seconds()
    print(f"{'' if d else 'last known state, now over: '}{s['state'].upper()}  (process {s['supervisor_pid']}, heartbeat {age:.0f} s ago)" + (f"  {s['message']}" if s["message"] else ""))
    if d and age > 180:
        print("  The heartbeat is old: the supervisor may hang. See logs\\supervisor.log")
    j, g = s["job"], s["gpu"]
    if j:
        print(f"  job {j['name']}: attempt {j['attempt']}{' (resumed)' if j['resumed'] else ''}, {j['minutes']} of {j['max_minutes']} min\n"
              f"  {j['progress']}\n  log {j['log']}" + (f"\n  shared GPU memory {j['shared_mib']} MiB" if j["shared_mib"] is not None else ""))
    if g:
        print(f"  GPU {g['used_mib']:.0f} of {g['total_mib']:.0f} MiB used, {g['temp_c']:.0f} C, {g['util_pct']:.0f}% busy; E: {s['disk_free_gb']} GB free")
    if s["next_stop"]:
        print(f"  next stop for the live experiment: {s['next_stop']}")
    if s["gpu_freed"]:
        f = s["gpu_freed"]
        print(f"  GPU checked after {f['after']} at {f['at']}: {'free' if f['free'] else 'NOT free'} ({f['used_mib']} MiB used)")
    for q in s["queue"]:
        print(f"  waiting  {q['name']} (priority {q['priority']})" + (f": {q['waiting']}" if q["waiting"] else "") + (f"  [last: {q['last']}]" if q["last"] else ""))
    for r in s["recent"]:
        print(f"  {r['state']:8} {r['name']}, {r['minutes']} min: {r['why']}")
    return 0 if d else 1


def cmd_list(a) -> int:
    q = core.Queue(a.root)
    for state in core.STATES:
        for n in q.names(state):
            d = q.load(state, n) or {}
            print(f"{state:8} {n}  {(d.get('run') or {}).get('result') or ''}".rstrip())
    return 0


def cmd_add(a) -> int:
    if a.file:
        d = json.loads(Path(a.file).read_text(encoding="utf-8-sig"))
    else:
        d = {"name": a.name, "argv": a.program, "cwd": a.cwd, "expected_output": a.output}
        for k in ("priority", "max_minutes", "min_free_mib", "max_retries", "stall_minutes", "max_shared_mib", "note"):
            if getattr(a, k) is not None:
                d[k] = getattr(a, k)
        if a.after:
            d["depends_on"] = a.after.split(",")
        if a.env:
            d["env"] = dict(x.split("=", 1) for x in a.env)
    job = core.Queue(a.root).add(d, datetime.now())
    print(f"added {job['name']}" + ("" if alive(a.root) else ". The supervisor is NOT running: gpuq.py start"))
    return 0


def cmd_pause(a) -> int:
    core.Queue(a.root).request("pause")
    print("paused: a running job saves and stops within about two minutes. 'resume' goes on.")
    return 0


def cmd_resume(a) -> int:
    q = core.Queue(a.root)
    q.clear("pause")
    print(f"resumed, but {q.pause_file()} still exists; that file is Arjun's, so the queue waits until it is gone" if q.pause_file() else "resumed")
    return 0


def cmd_stop_after_current(a) -> int:
    core.Queue(a.root).request("stop_after_current")
    print("the supervisor ends after the current job")
    return 0


def cmd_stop(a) -> int:
    core.Queue(a.root).request("stop_now")
    print("the job saves and stops, then the supervisor ends (within about two minutes)")
    return 0


def cmd_cancel(a) -> int:
    q = core.Queue(a.root)
    state = q.state_of(a.name)
    if state == "running":
        q.request(f"cancel_{a.name}")
    elif state == "pending":
        job = q.load(state, a.name)
        job["run"] = {**(job.get("run") or {}), "result": "cancelled from the command line", "ended": datetime.now().isoformat(timespec="seconds")}
        q.move(job, state, "stopped")
    else:
        print(f"{a.name} is {state or 'unknown'}")
        return 1
    print(f"{a.name}: " + ("asked to stop" if state == "running" else "stopped"))
    return 0


def cmd_retry(a) -> int:
    print(f"{a.name}: {core.Queue(a.root).retry(a.name)} -> pending")
    return 0


def cmd_release_day(a) -> int:
    day = date.fromisoformat(a.day)
    why = pilot.may_release(datetime.now(), day, machine().tasks())
    if why:
        print(f"NOT released: {why}")
        return 1
    core.Queue(a.root).request(f"release_{day}.json", a.reason)
    print(f"{day}: released. The queue still stops whenever a pilot task runs.")
    return 0


def cmd_html(a) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print(core.html_fragment(a.root))
    return 0


def cmd_install(a) -> int:
    if alive(a.root):
        print("NOT installed: the supervisor runs. First: gpuq.py stop")
        return 1
    git = lambda *x: subprocess.run(["git", "-C", str(core.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    if git("status", "--porcelain", "--", "."):
        print("NOT installed: this folder has changes that are not committed")
        return 1
    dst = Path(a.root) / "app"
    old = core.read_json(dst / "VERSION.json")
    if old:
        dst.rename(dst.with_name(f"app_old_{old['commit'][:9]}_{datetime.now():%Y%m%d_%H%M%S}"))
    dst.mkdir(parents=True)
    for n in FILES:
        shutil.copyfile(core.HERE / n, dst / n)
    sha = {n: hashlib.sha256((dst / n).read_bytes()).hexdigest() for n in FILES}
    core.write_json(dst / "VERSION.json", {"commit": git("rev-parse", "HEAD"), "installed": datetime.now().isoformat(timespec="seconds"), "sha256": sha})
    for n in (*FILES, "VERSION.json"):
        os.chmod(dst / n, stat.S_IREAD)
    print(f"installed {git('rev-parse', '--short', 'HEAD')} in {dst} (read-only files)")
    return 0


def main(argv=None) -> int:
    for out in (sys.stdout, sys.stderr):       # a job's progress line can hold characters a Windows pipe cannot show
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    program = []
    if "--" in argv:
        i = argv.index("--")
        argv, program = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="gpuq.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=core.ROOT, help="the queue's folder (tests use another one)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("supervise", "start", "list", "pause", "resume", "stop-after-current", "stop", "html", "install"):
        sub.add_parser(name)
    sub.add_parser("status").add_argument("--json", action="store_true")
    for name in ("cancel", "retry"):
        sub.add_parser(name).add_argument("name")
    r = sub.add_parser("release-day")
    r.add_argument("day")
    r.add_argument("--reason", required=True)
    s = sub.add_parser("add")
    s.add_argument("file", nargs="?")
    for o in ("--name", "--cwd", "--output", "--after", "--note"):
        s.add_argument(o)
    s.add_argument("--env", action="append", metavar="KEY=VALUE")
    for o, t in (("--priority", int), ("--max-minutes", float), ("--min-free-mib", float), ("--max-retries", int), ("--stall-minutes", float),
                 ("--max-shared-mib", float)):
        s.add_argument(o, type=t)
    a = p.parse_args(argv)
    a.program = program
    try:
        return globals()["cmd_" + a.cmd.replace("-", "_")](a)
    except (core.BadJob, OSError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
