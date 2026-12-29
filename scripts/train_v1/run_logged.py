"""Run train-v1 stages as child processes with UTF-8 log files and real exit codes.

The step 2 smoke used PowerShell 5.1 ``& python ... 2>&1 | Tee-Object`` wrappers. PowerShell 5.1 wraps each
native stderr line (progress bars, warnings) in a ``NativeCommandError`` record, sets ``$?`` to false and
writes UTF-16 logs, so the outer shell returned status 1 although every Python stage exited 0. This
launcher avoids the shell: each stage's stdout and stderr go to ``<log>`` (UTF-8), the child's exit code is
written to ``<log>.exit`` and returned, and the snapshot hash and Ollama state are checked before and after.

    python scripts/train_v1/run_logged.py --log runs/x/stage.log [--db pm.db] -- python -B script.py ...
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_common import check_db, ollama_loaded  # noqa: E402


def run(cmd: list[str], log: str, db: str | None = None, require_free_gpu: bool = True) -> int:
    if db:
        check_db(db)
    if require_free_gpu and ollama_loaded():
        raise SystemExit(f"Ollama holds {ollama_loaded()}; stop it before a GPU stage")
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    exe = shutil.which(cmd[0]) or (os.path.abspath(cmd[0]) if os.path.exists(cmd[0]) else None)
    if exe is None:
        raise SystemExit(f"executable not found: {cmd[0]}")
    cmd = [exe, *cmd[1:]]  # CreateProcess does not resolve relative paths with forward slashes
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    start = time.time()
    with open(log, "x", encoding="utf-8", newline="\n") as out:
        out.write(f"# cmd: {subprocess.list2cmdline(cmd)}\n# start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        out.flush()
        code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
        out.write(f"\n# exit: {code} after {time.time() - start:.1f} s\n")
    with open(log + ".exit", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{code}\n")
    if db:
        check_db(db)
    return code


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--db", default=None, help="verify this snapshot's SHA-256 before and after")
    ap.add_argument("--allow-ollama", action="store_true", help="for Ollama-only stages (traces)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no command given")
    sys.exit(run(cmd, args.log, args.db, require_free_gpu=not args.allow_ollama))


if __name__ == "__main__":
    main()
