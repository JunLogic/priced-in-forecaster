"""Where the forecast tool keeps files that are not in git (skill_data, DEMO, skill_index).

A folder of that name next to the checkout, or next to a folder that holds it, is used if there is one: several checkouts then share it,
also a worktree deep inside another checkout (``.claude/worktrees/<name>``; the daily jobs run from one). Otherwise the files go to
``runs/<name>`` inside the checkout, which git ignores, so a fresh clone works on any computer. The ``IMPLIED_*`` variables win.
"""

from __future__ import annotations

from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[4]


def project_path(name: str, checkout: Path = CHECKOUT) -> Path:
    shared = (up / name for up in checkout.parents)
    return next((p for p in shared if p.is_dir()), checkout / "runs" / name)
