"""Wait for the GRPO prompt filter, audit its survivors, then launch the GRPO supervisor (train-v1 step 6, Phase E).

    python scripts/train_v1/after_filter.py --model-path <Qwen3-1.7B snapshot>

1. Wait until ``runs/g1g2/filter.log.exit`` exists and reads 0.
2. Require at least 100 survivors (pre-registration section 6).
3. Run the recording-View leakage audit on ``kept_tasks.jsonl`` (``audit_leakage.py --prompts``, k = 20, no dev
   metadata) and require zero issues.
4. Start ``g1g2.py supervise`` (resume-on-crash) for 200 GRPO steps from the registered SFT adapter.

Every step's outcome is appended to ``runs/g1g2/after_filter.log``. To resume a crashed GRPO run by hand, rerun
step 4: ``python scripts/train_v1/g1g2.py supervise --model-path <snapshot> --adapter runs/g1g2/sft
--tasks runs/g1g2/filter/kept_tasks.jsonl --out runs/g1g2/grpo`` (it resumes from the latest checkpoint).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_logged import run  # noqa: E402

MIN_SURVIVORS = 100


def log(msg: str) -> None:
    with open("runs/g1g2/after_filter.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--db", default="pm.db")
    args = ap.parse_args()
    exit_file = "runs/g1g2/filter.log.exit"
    log("waiting for the filter")
    while not os.path.exists(exit_file):
        time.sleep(60)
    code = open(exit_file, encoding="utf-8").read().strip()
    if code != "0":
        log(f"filter exited {code}; not launching GRPO")
        return
    rep = json.load(open("runs/g1g2/filter/filter_report.json", encoding="utf-8"))
    log(f"filter: {rep['prompts']} prompts, {rep['kept']} kept")
    if rep["kept"] < MIN_SURVIVORS:
        log(f"fewer than {MIN_SURVIVORS} survivors; GRPO not launched (pre-registration section 6)")
        return
    audit_out = "runs/audit/leakage_grpo_prompts_k20.json"
    code = run([sys.executable, "-B", os.path.join(HERE, "audit_leakage.py"), "--db", args.db, "--k", "20",
                "--prompts", "runs/g1g2/filter/kept_tasks.jsonl", "--out", audit_out],
               "runs/audit/leakage_grpo_prompts_k20.log", db=args.db)
    audit = json.load(open(audit_out, encoding="utf-8"))["prompts"]["kept_tasks.jsonl"]
    log(f"audit exit {code}: {json.dumps(audit['counts'])} issues {json.dumps(audit['issues'])}")
    if code != 0 or audit["issues"] or audit["counts"].get("prompts") != rep["kept"]:
        log("audit failed; GRPO not launched")
        return
    log("launching the GRPO supervisor")
    cmd = [sys.executable, "-B", os.path.join(HERE, "g1g2.py"), "supervise", "--db", args.db, "--model-path",
           args.model_path, "--adapter", "runs/g1g2/sft", "--tasks", "runs/g1g2/filter/kept_tasks.jsonl",
           "--out", "runs/g1g2/grpo"]
    with open("runs/g1g2/grpo_supervisor.log", "x", encoding="utf-8", newline="\n") as out:
        rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT).returncode
    log(f"supervisor exited {rc}")


if __name__ == "__main__":
    main()
