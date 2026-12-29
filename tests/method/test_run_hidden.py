"""scripts/method/run_hidden.py: no window, one log, normal priority, and nothing left behind when it is ended."""

import ctypes
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows Task Scheduler launcher")
SRC = Path(__file__).resolve().parents[2] / "scripts" / "method" / "run_hidden.py"
PROBE = """import ctypes
from ctypes import wintypes as w
k, nt = ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll"); k.GetCurrentProcess.restype = k.GetConsoleWindow.restype = w.HANDLE
def q(c):
    x = w.ULONG(99); nt.NtQueryInformationProcess(w.HANDLE(k.GetCurrentProcess()), c, ctypes.byref(x), 4, None); return x.value
hwnd = k.GetConsoleWindow()
print("visible window", bool(hwnd and ctypes.WinDLL("user32").IsWindowVisible(w.HANDLE(hwnd))), "io", q(33), "page", q(39))
"""


@pytest.fixture
def here(tmp_path):
    d = tmp_path / "with space"
    d.mkdir()
    shutil.copy(SRC, d / "run_hidden.py")
    (d / "probe.py").write_text(PROBE, encoding="utf-8")
    return d


def start(d, *args, beat=None, flags=0):
    code = (f"import sys; sys.path.insert(0, {str(d)!r}); import run_hidden as r; r.BEAT_S = {beat or 600}; "
            f"sys.exit(r.main({[str(d / 'day.log'), *args]!r}))")
    return subprocess.Popen([sys.executable, "-c", code], creationflags=flags)


def log(d):
    return (d / "day.log").read_text(encoding="utf-8", errors="replace")


def test_output_arguments_and_exit_code(here):
    (here / "day.log").write_text("earlier line\n", encoding="utf-8")
    (here / "s.ps1").write_text(f"param([string]$PlanFile, [double]$Cap)\nWrite-Output \"plan $PlanFile cap $Cap\"\n"
                                f"& '{sys.executable}' -c \"import sys; print('child out'); print('child err', file=sys.stderr)\"\n"
                                "Start-Sleep 2\nWrite-Output 'last line'\nexit 7\n", encoding="utf-8")
    assert start(here, "s.ps1", "-PlanFile", "auto", "-Cap", "20", beat=0.5).wait(60) == 7
    text = log(here)
    for part in ("earlier line", "plan auto cap 20", "child out", "child err", "last line", "s.ps1 -PlanFile auto -Cap 20 started",
                 "s.ps1 still runs", "ended with exit code 7"):
        assert part in text, text
    assert "not set:" not in text
    lines = text.splitlines()
    assert lines[0] == "earlier line" and "ended with exit code 7" in lines[-1]   # nothing is written over


def test_no_window_and_normal_priority_even_from_a_low_priority_parent(here):
    (here / "s.ps1").write_text(f"& '{sys.executable}' '{here / 'probe.py'}'\n", encoding="utf-8")
    me, nt = ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll")
    me.GetCurrentProcess.restype = wintypes.HANDLE
    h = wintypes.HANDLE(me.GetCurrentProcess())

    def prio(io, page):
        for c, v in ((33, io), (39, page)):
            x = wintypes.ULONG(v)
            assert nt.NtSetInformationProcess(h, c, ctypes.byref(x), 4) == 0
    prio(1, 2)
    try:
        low = subprocess.run([sys.executable, str(here / "probe.py")], capture_output=True, text=True).stdout
        p = start(here, "s.ps1", flags=0x4000)       # below normal, as Task Scheduler starts it
    finally:
        prio(2, 5)
    assert p.wait(60) == 0
    assert "io 1 page 2" in low                      # children do inherit the low one without the launcher
    assert "visible window False io 2 page 5" in log(here), log(here)


def test_ending_the_launcher_ends_what_it_started(here):
    mark = here / "alive.txt"
    (here / "s.ps1").write_text(f"& '{sys.executable}' -c \"import time,pathlib\nfor i in range(600): pathlib.Path(r'{mark}').write_text(str(i)); "
                                "time.sleep(0.1)\"\n", encoding="utf-8")
    p = start(here, "s.ps1")
    t0 = time.time()
    while not mark.exists():
        assert time.time() - t0 < 40, log(here)
        time.sleep(0.1)
    p.kill()
    p.wait(20)
    time.sleep(1)
    a = mark.read_text()
    time.sleep(1)
    assert mark.read_text() == a


@pytest.mark.parametrize("name", ["..\\evil.ps1", "missing.ps1", "run_hidden.py"])
def test_only_a_script_of_this_folder(here, name):
    (here.parent / "evil.ps1").write_text("Write-Output evil\n", encoding="utf-8")
    assert start(here, name).wait(30) == 2
    assert "refused" in log(here) and "evil\n" not in log(here)
