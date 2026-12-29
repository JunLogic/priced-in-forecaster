"""Run a module from this worktree under ``python -I``.

Isolated mode ignores PYTHONPATH and the venv's editable install points at another worktree, so
this launcher puts the signal worktree's ``src`` and root first on ``sys.path`` and then runs the
named module as ``__main__``. Example::

    python.exe -I scripts\\signal_test\\pv4_launch.py scripts.signal_test.prompt_v4 --smoke
    python.exe -I scripts\\signal_test\\pv4_launch.py pytest -q tests\\test_prompt_v4.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    if len(sys.argv) < 2:
        raise SystemExit("usage: pv4_launch.py <module> [args...]")
    module = sys.argv[1]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
