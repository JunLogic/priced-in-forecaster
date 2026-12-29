r"""Run one pilot script with no window, so that nobody can close it by accident.

    pythonw.exe run_hidden.py LOG SCRIPT.ps1 [its arguments...]      (SCRIPT: a file name in this folder)

Why (20 Dec 2026): a scheduled ``cmd /c powershell ... >> day.log`` opens a console window that stays empty for hours. Closing it
kills the run at once (measured; clicking or selecting text in it does not pause a run whose output goes to a file).

* No console window: ``pythonw`` has none and PowerShell starts with CREATE_NO_WINDOW. Everything goes to LOG (appended).
* LOG says when the step started and ended, with its exit code (also this program's exit code), and every 10 minutes that it runs.
* Normal CPU, disk and memory priority. Task Scheduler gives its tasks a lower one (priority 7); cold reads then took 1.5 times as long.
* The PC does not go to sleep by itself while the step runs (the screen may turn off; a shutdown or restart still ends the run).
* To stop a step: end its task (``schtasks /End /TN <name>``). Everything it started ends with it (a Windows job object).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEAT_S = 600
CREATE_NO_WINDOW, NORMAL_PRIORITY_CLASS = 0x08000000, 0x20
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x1
IO_PRIORITY, PAGE_PRIORITY = 33, 39      # PROCESSINFOCLASS; the normal values are 2 and 5, children inherit them
KILL_ON_JOB_CLOSE, EXTENDED_LIMITS = 0x2000, 9


class _Limits(ctypes.Structure):         # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t), ("max_ws", ctypes.c_size_t),
                ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("sched", wintypes.DWORD),
                ("io", ctypes.c_uint64 * 6), ("mem", ctypes.c_size_t * 4)]


def _kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    return k


def prepare() -> tuple[int, list[str]]:
    """Job object, normal priorities, no automatic sleep, all for this process and what it starts. (job handle, what failed)."""
    k, failed = _kernel(), []
    me = k.GetCurrentProcess()
    job = k.CreateJobObjectW(None, None)
    lim = _Limits(flags=KILL_ON_JOB_CLOSE)
    if not (job and k.SetInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(lim), ctypes.sizeof(lim))
            and k.AssignProcessToJobObject(job, me)):
        failed.append(f"job object (error {ctypes.get_last_error()})")
    if not k.SetPriorityClass(me, NORMAL_PRIORITY_CLASS):
        failed.append("CPU priority")
    for cls, value, name in ((IO_PRIORITY, 2, "disk priority"), (PAGE_PRIORITY, 5, "memory priority")):
        x = wintypes.ULONG(value)
        if ctypes.WinDLL("ntdll").NtSetInformationProcess(wintypes.HANDLE(me), cls, ctypes.byref(x), 4):
            failed.append(name)
    if not k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        failed.append("keep awake")
    return job, failed


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    log, name, args = Path(argv[0]), argv[1], argv[2:]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab", buffering=0) as f:   # the step writes through this same handle, so no line overwrites another
        def say(text: str) -> None:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\r\n".encode("utf-8", "replace"))
        script = HERE / name
        if Path(name).name != name or script.suffix != ".ps1" or not script.is_file():
            say(f"run_hidden: refused, {name!r} is not a script in {HERE}")
            return 2
        job, failed = prepare()               # ``job`` stays open until this process ends; then Windows ends the rest
        say(f"run_hidden: {name} {' '.join(args)} started (process {os.getpid()})" + (f"; not set: {', '.join(failed)}" if failed else ""))
        t0 = time.time()
        p = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
                             stdin=subprocess.DEVNULL, stdout=f, stderr=f, creationflags=CREATE_NO_WINDOW)
        while True:
            try:
                code = p.wait(BEAT_S)
                break
            except subprocess.TimeoutExpired:
                say(f"run_hidden: {name} still runs ({(time.time() - t0) / 60:.0f} min)")
        say(f"run_hidden: {name} ended with exit code {code} after {(time.time() - t0) / 60:.1f} min")
        return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
