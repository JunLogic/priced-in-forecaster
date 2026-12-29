"""What the GPU queue asks of this Windows PC. Everything here only reads, except: start and end the queue's OWN jobs, ask ollama
to unload a model through its normal API, and keep the PC awake while a job runs. Tests replace the class ``Machine``."""

from __future__ import annotations

import csv
import ctypes
import io
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import gpuq_pilot as pilot

NO_WINDOW, SUSPENDED, NEW_GROUP, BELOW_NORMAL = 0x08000000, 0x4, 0x200, 0x4000
OLLAMA = "http://127.0.0.1:11434"
PILOT_HOME = "priced-in-launch74"


def _k32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = k.CreateJobObjectW.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    return k


def pid_started(pid: int) -> int | None:
    """The start time of a living process (Windows' own number), or None if there is no such process. Pid + start time is unique."""
    k = _k32()
    h = k.OpenProcess(0x1000 | 0x100000, False, int(pid))      # query limited information, synchronize
    if not h:
        return None
    try:
        t = [ctypes.c_uint64() for _ in range(4)]
        if k.WaitForSingleObject(h, 0) == 0 or not k.GetProcessTimes(h, *map(ctypes.byref, t)):
            return None
        return t[0].value
    finally:
        k.CloseHandle(h)


class _Limits(ctypes.Structure):                                # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("ws", ctypes.c_size_t * 2), ("active", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("sched", wintypes.DWORD), ("io", ctypes.c_uint64 * 6),
                ("mem", ctypes.c_size_t * 4)]


class _Pids(ctypes.Structure):                                  # JOBOBJECT_BASIC_PROCESS_ID_LIST
    _fields_ = [("assigned", wintypes.DWORD), ("listed", wintypes.DWORD), ("pids", ctypes.c_size_t * 512)]


class Proc:
    """A job process in its own Windows job object. If the supervisor dies in any way, Windows ends everything the job started:
    a job without a supervisor would not hear about the stop for the live experiment."""

    def __init__(self, argv, cwd, env, log_path):
        self.k = _k32()
        self.job = self.k.CreateJobObjectW(None, None)
        lim = _Limits(flags=0x2000)                             # kill on job close
        if not self.job or not self.k.SetInformationJobObject(self.job, 9, ctypes.byref(lim), ctypes.sizeof(lim)):
            raise OSError(f"no Windows job object (error {ctypes.get_last_error()})")
        with open(log_path, "ab") as log:
            self.p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                      creationflags=NO_WINDOW | SUSPENDED | NEW_GROUP | BELOW_NORMAL)
        handle = int(self.p._handle)
        if not self.k.AssignProcessToJobObject(self.job, handle):   # still suspended: no child can escape
            self.p.kill()
            raise OSError(f"the job could not be put in its job object (error {ctypes.get_last_error()})")
        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        resume.argtypes = [wintypes.HANDLE]
        resume(handle)
        self.pid, self.started = self.p.pid, pid_started(self.p.pid)

    def poll(self):
        return self.p.poll()

    def pids(self) -> list[int]:
        if not self.job:
            return []
        x = _Pids()
        self.k.QueryInformationJobObject(self.job, 3, ctypes.byref(x), ctypes.sizeof(x), None)
        return list(x.pids[: min(x.listed, 512)])

    def end(self) -> bool:
        """End the whole tree. True when nothing of it is left."""
        self.k.TerminateJobObject(self.job, 1)
        for _ in range(100):
            if not self.pids() and self.p.poll() is not None:
                return True
            time.sleep(0.1)
        return False

    def close(self):
        if self.job:
            self.k.CloseHandle(self.job)
            self.job = None


class Machine:
    day_log = Path(r"E:\priced-in-pc\pilot_logs\day.log")
    drive = "E:\\"
    _xml: dict = {}
    _xml_at = 0.0

    def now(self) -> datetime:
        return datetime.now()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def _run(self, argv, timeout=20) -> str | None:
        try:
            p = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            return None
        raw = p.stdout
        return None if p.returncode else raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", "replace")

    def gpu(self) -> dict | None:
        out = self._run(["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.used,memory.total,temperature.gpu,utilization.gpu",
                         "--format=csv,noheader,nounits"])
        try:
            free, used, total, temp, util = (float(x) for x in out.split(","))
        except (AttributeError, ValueError):
            return None
        return {"free_mib": free, "used_mib": used, "total_mib": total, "temp_c": temp, "util_pct": util}

    def shared_mib(self, pids) -> float | None:
        """GPU memory that Windows quietly moved to normal memory (the 10 GB card is full and the job becomes very slow)."""
        out = self._run(["typeperf", "-sc", "1", r"\GPU Process Memory(*)\Shared Usage"])
        rows = [r for r in csv.reader(io.StringIO(out or "")) if len(r) > 1]
        if len(rows) < 2 or len(rows[0]) != len(rows[1]):
            return None
        total = 0.0
        for name, value in zip(rows[0][1:], rows[1][1:]):
            m = re.search(r"\(pid_(\d+)_", name)
            if m and int(m[1]) in pids:
                try:
                    total += float(value)
                except ValueError:
                    pass
        return total / 2**20

    def disk_free_gb(self) -> float:
        return shutil.disk_usage(self.drive).free / 2**30       # GB as Windows Explorer shows them

    def tasks(self) -> dict:
        """The live experiment's scheduled tasks, read-only."""
        names = (*pilot.PILOT_TASKS, *pilot.OTHER_TASKS)
        if time.monotonic() - self._xml_at > 300 or not self._xml:
            self._xml, self._xml_at = {n: self._run(["schtasks", "/Query", "/TN", n, "/XML"]) for n in names}, time.monotonic()
        out = {}
        for n in names:
            row = next(csv.reader(io.StringIO((self._run(["schtasks", "/Query", "/TN", n, "/FO", "CSV", "/NH"]) or "").strip())), [])
            if len(row) == 3 and self._xml.get(n):
                try:
                    out[n] = pilot.parse_task_xml(self._xml[n], row[2])
                except (ValueError, SyntaxError):
                    out[n] = pilot.Task("")
        return out

    def day_log_text(self) -> str:
        try:
            with open(self.day_log, "rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 4_000_000))
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def pilot_processes(self) -> list[str] | None:
        """Programs that run from the live checkout (somebody may start the run by hand, without its task). None: could not look."""
        out = self._run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                         "Get-CimInstance Win32_Process -Filter \"Name like 'python%' or Name = 'powershell.exe'\" | Where-Object "
                         "{ $_.ProcessId -ne $PID } | ForEach-Object { '{0} {1}' -f $_.ProcessId, $_.CommandLine }; 'END'"], timeout=60)
        if not out or not out.rstrip().endswith("END"):
            return None
        return [ln[:200] for ln in out.splitlines() if PILOT_HOME in ln]

    def _ollama(self, path, body=None):
        req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())

    def ollama_loaded(self) -> list[str]:
        try:
            return [m["name"] for m in self._ollama("/api/ps").get("models", [])]
        except (OSError, ValueError, KeyError):
            return []                                           # not running: nothing to unload

    def ollama_unload(self, model: str) -> None:
        self._ollama("/api/generate", {"model": model, "keep_alive": 0})

    def keep_awake(self, on: bool) -> None:
        _k32().SetThreadExecutionState(0x80000000 | (0x1 if on else 0))

    def spawn(self, argv, cwd, env, log_path) -> Proc:
        return Proc(argv, cwd, env, log_path)

    def started(self, pid: int) -> int | None:
        return pid_started(pid)

    def end_tree(self, pid: int) -> None:
        self._run(["taskkill", "/PID", str(pid), "/T", "/F"])
