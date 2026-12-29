"""Put the ladder into the GPU queue (docs/model/GPU_QUEUE.md on branch gpu-queue; docs/model/RUN_SCHEDULE.md here).

    queue_ladder.py --data <snapshot> --configs rung3,T1,T2            add these, in this order
    queue_ladder.py --data <headline snapshot> --main <snapshot> --configs HU,HT
    ... --dry                                                          only show what would be added

The jobs run a fixed copy of the committed code (``model_data\\code\\<commit>``), so editing this worktree cannot change a
run in the queue. A job waits for the jobs whose results it needs; every other order comes from the priority. The first
priority is 19: jobs of a few minutes with the queue's normal 50 (or 20) go in between.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from implied.outcome_model.data import version_of  # noqa: E402

BASE = Path(r"E:\priced-in-pc")
QUEUE = BASE / "gpu_queue" / "app" / "gpuq.py"
PYTHON = BASE / "priced-in" / ".venv" / "Scripts" / "python.exe"
FIRST_FOUR = ("T1", "T2", "T3", "T4")
# the jobs whose results a job needs, and its time limit in minutes
NEEDS = {"rung3": ("U2", "U3", "U4", "U5"), "TX": ("T1", "T2"), "best-s1": (*FIRST_FOUR, "TX", "rung3"), "best-s2": ("best-s1",),
         "T5": ("T3", "T4"), "T6": ("T3", "T4", "T5"), "G1": ("U3",), "U7": ("G1",), "G2": ("U7",), "G2-s1": ("G2",), "G2-s2": ("G2",),
         "HU": FIRST_FOUR, "HT": FIRST_FOUR, "HT-s1": ("HT",), "HT-s2": ("HT-s1",), "A": ("rung3", *FIRST_FOUR)}
MINUTES = {"U1": 60, "U2": 90, "U4": 60, "U3": 240, "U5": 300, "U7": 120, "HU": 90, "rung3": 20, "A": 20, "T1": 180, "T2": 180, "TX": 180}
CPU = ("rung3", "A")


def frozen_code() -> Path:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout  # noqa: E731
    parts = ("src", "scripts/outcome_model", "eval/signal_confirm/excluded_from_training.json")
    if git("status", "--porcelain", "--", *parts).strip():
        raise SystemExit("commit the code first: the queue runs a copy of a commit")
    commit = git("rev-parse", "HEAD").decode().strip()
    out = BASE / "model_data" / "code" / commit[:8]
    if not (out / "COMMIT").exists():
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit, *parts))) as t:
            t.extractall(out, filter="data")
        (out / "COMMIT").write_text(commit, encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--main", default="")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--priority", type=int, default=19, help="of the first; each next one is one lower")
    ap.add_argument("--tag", default="", help="end of the job names, when a job is added again with newer code")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    v = version_of(a.main or a.data)
    code = Path("<code>") if a.dry else frozen_code()
    known = {p.stem for d in ("pending", "running", "done") for p in (BASE / "gpu_queue" / d).glob("*.json")}
    names: set = set()
    for i, c in enumerate(a.configs.split(",")):
        name = f"om-{v[:4]}-{c}{a.tag}"
        needs = [[n for n in (f"om-{v[:4]}-{x}{a.tag}", f"om-{v[:4]}-{x}") if n in known | names][:1] for x in NEEDS.get(c, ())]
        after = sorted({n for ns in needs for n in ns})
        cmd = [sys.executable, str(QUEUE), "add", "--name", name, "--note", f"outcome model, {c} on dataset {v}", "--cwd", str(code),
               "--output", str(BASE / "model_data" / "runs" / v / c / "done.json"), "--max-minutes", str(MINUTES.get(c, 420)),
               "--priority", str(a.priority - i), "--stall-minutes", "45", "--min-free-mib", "0" if c in CPU else "8500",
               "--env", f"PYTHONPATH={code}\\src"]
        if c in CPU:
            cmd += ["--env", "CUDA_VISIBLE_DEVICES=-1"]
        if after:
            cmd += ["--after", ",".join(after)]
        cmd += ["--", str(PYTHON), "scripts/outcome_model/run.py", "job", "--data", str(Path(a.data).resolve()), "--config", c]
        cmd += (["--main", str(Path(a.main).resolve())] if a.main else []) + (["--device", "cpu"] if c in CPU else [])
        names.add(name)
        if a.dry:
            print(" ".join(cmd))
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        print((r.stdout + r.stderr).strip())
        if r.returncode:
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
