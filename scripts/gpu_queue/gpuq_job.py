"""For job scripts that run in the GPU queue. Plain Python, no other files needed; it also works outside the queue.

    from gpuq_job import should_stop, progress, STOPPED
    for step in range(start, total):
        ...
        if step % 50 == 0:
            progress(f"step {step}/{total} loss {loss:.3f}")
        if should_stop():              # every step or so: it is cheap (it looks at most twice a second)
            save_checkpoint(...)       # within 90 seconds of the request
            sys.exit(STOPPED)          # "I saved my work, start me again later"

The queue puts this folder on PYTHONPATH.
"""

from __future__ import annotations

import os
import sys
import time

STOPPED = 75
_last = [0.0, False]


def should_stop() -> bool:
    """True when the queue asked this job to stop, or when its stop time has passed (a second line of defence)."""
    now = time.monotonic()
    if _last[1] or now - _last[0] < 0.5:
        return _last[1]
    flag, deadline = os.environ.get("GPUQ_STOP_FILE"), os.environ.get("GPUQ_STOP_AT")
    _last[:] = [now, bool(flag and os.path.exists(flag)) or bool(deadline and time.time() >= float(deadline))]
    return _last[1]


def progress(text: str) -> None:
    """One line for the status page and the log."""
    text = " ".join(str(text).split())
    print(f"[progress] {text}", flush=True)
    path = os.environ.get("GPUQ_PROGRESS_FILE")
    if path:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError as e:
            print(f"progress file: {e}", file=sys.stderr)
