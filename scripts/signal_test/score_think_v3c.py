"""Score the verified completed v3c cohort independently of other runs."""

from __future__ import annotations

import csv
import json

from . import run_think_v3c as worker
from .baselines import OUT, ROOT, check_db, sha256
from .relaunch_score import done_record, markdown, report_for
from .think_common import SCOPE, cohort_jobs

RESULT = OUT / "run_qwen3_8b_think_v3c.json"
PER_TASK = OUT / "per_task_qwen3_8b_think_v3c.csv"
DOC = ROOT / "docs" / "build" / "SIGNAL_THINK_V3C_RESULT.md"


def main():
    print(SCOPE, flush=True)
    done = done_record(worker, worker.CHECK, "cap_check_sha256")
    for path in (RESULT, PER_TASK, DOC):
        if path.exists():
            raise FileExistsError(path)
    before = check_db("before v3c scoring")
    try:
        jobs = cohort_jobs()
        ledger = worker.replay(jobs, done["config"])
        if (ledger.paired != len(jobs) or ledger.paired != done["tasks"] or ledger.counts != done["counts"]
                or any(t.pending is not None for t in ledger.tasks.values())):
            raise ValueError("v3c attempt log differs from its done marker")
        entries = {(key, r["arm"]): r for key, task in ledger.tasks.items() for r in task.terminal}
        quality = {a: {"tasks": ledger.counts[a]["terminal"], **{
            k: ledger.counts[a][k] for k in ("valid", "fallback", "length", "requests")
        }} for a in worker.ARMS}
        rows, report = report_for(jobs, entries, quality, done, cloud=False)
    finally:
        after = check_db("after v3c scoring")
    report.update(intersection=None, scoring_pm_db_sha256={"before": before, "after": after})
    document = markdown(report, cloud=False).replace(
        "# Qwen thinking v3b clue test", "# Qwen thinking v3c clue test"
    ).replace("## Descriptive Qwen versus Haiku intersection\n\nThe comparison requires two completed workers.\n\n", "")
    with PER_TASK.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report.update(per_task_file=PER_TASK.name, per_task_sha256=sha256(PER_TASK))
    with RESULT.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with DOC.open("x", encoding="utf-8", newline="\n") as out:
        out.write(document)
    print(report["reading"], flush=True)


if __name__ == "__main__":
    main()
