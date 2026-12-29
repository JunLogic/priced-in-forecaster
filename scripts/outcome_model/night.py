"""Amendment 6: forecasts for the test questions (no answers) and the study inside the training months.

    night.py test --data <snapshot> --group core [--news <headline build>]     one queue job (testset.GROUPS)
    night.py study --data <snapshot> --name M17 --seed 0                       one queue job (study.RUNS)
    night.py check --data <snapshot>                                           the sums of calibrations, stack and average, against tuning
    night.py freeze --data <snapshot> --locked <folder>                        after all test groups: write docs/model/TEST_FREEZE.json
    night.py report --data <snapshot>                                          the study so far
    night.py queue --data <snapshot> --news <headline build> [--dry]           put all of it into the GPU queue
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from implied.outcome_model import study, testset  # noqa: E402
from implied.outcome_model.data import version_of  # noqa: E402

RUNS = Path(r"E:\priced-in-pc\model_data\runs")
# minutes allowed, and the jobs that must be done first. All have the queue's lowest priority, 0, so they run in the order they were added
TEST = {"cpu": (15, ()), "core": (240, ("G2-s1b", "G2-s2b")), "direct": (60, ()), "headlines": (20, ()), "ollama": (90, ()), "small": (90, ())}
STUDY = ("M17", "M4", "M17x2", "M17x4", "M17x8", "N17", "N17x2", "N17x4", "N17x8", "M17e1", "M17lr")


def queue(a) -> int:
    from queue_ladder import PYTHON, QUEUE, frozen_code

    v = version_of(a.data)
    code = Path("<code>") if a.dry else frozen_code()
    me, jobs = "scripts/outcome_model/night.py", []
    for g, (minutes, after) in TEST.items():
        jobs.append((f"te-{v[:4]}-{g}", RUNS / v / "TEST" / f"done-{g}.json", minutes, [f"om-{v[:4]}-{x}" for x in after],
                     ["test", "--data", a.data, "--group", g] + (["--news", a.news] if g == "headlines" else []), g == "cpu"))
    for name, seed in ((n, s) for n in STUDY for s in study.SEEDS):
        jobs.append((f"st-{v[:4]}-{name}-s{seed}", RUNS / v / "STUDY" / f"{name}-s{seed}" / "done.json", 120 if name == "M4" else 60, [],
                     ["study", "--data", a.data, "--name", name, "--seed", str(seed)], False))
    for name, output, minutes, after, args, cpu in jobs:
        cmd = [sys.executable, str(QUEUE), "add", "--name", name, "--note", "outcome model, amendment 6", "--cwd", str(code), "--output", str(output),
               "--max-minutes", str(minutes), "--priority", "0", "--stall-minutes", "45", "--min-free-mib", "0" if cpu else "8500",
               "--env", f"PYTHONPATH={code}\\src"] + (["--env", "CUDA_VISIBLE_DEVICES=-1"] if cpu else [])
        cmd += (["--after", ",".join(after)] if after else []) + ["--", str(PYTHON), me, *args]
        if a.dry:
            print(" ".join(cmd))
            continue
        time.sleep(1.1)  # the order of equal priorities is the second in which a job was added
        r = subprocess.run(cmd, capture_output=True, text=True)
        print((r.stdout + r.stderr).strip())
        if r.returncode:
            return r.returncode
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("test", "study", "check", "freeze", "report", "queue"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--news", default="")
    ap.add_argument("--group", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--locked", default="")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    out = RUNS / version_of(a.data) / "STUDY"
    if a.what == "test":
        d = testset.make(a.data, a.group, news=a.news or None)
    elif a.what == "study":
        d = study.run(a.data, a.name, a.seed, out)
    elif a.what == "check":
        d = testset.check_on_tuning(a.data)
    elif a.what == "freeze":
        testset.derive(a.data)
        d = testset.freeze(a.data, a.locked, testset.head_commit(ROOT), ROOT / "docs" / "model" / "TEST_FREEZE.json")
    elif a.what == "report":
        d = study.report(a.data, out)
    else:
        return queue(a)
    print(json.dumps(d, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
