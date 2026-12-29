"""Score the frozen Haiku cohort under the strict and amended reply rules."""

from __future__ import annotations

import csv
import json
import re

from . import run_haiku
from .audit_haiku_parse import AUDIT, inspect_journal
from .baselines import OUT, check_db, sha256
from .relaunch_common import frozen, write_new_json
from .relaunch_score import load_haiku, report_for
from .think_common import SCOPE

AMENDMENT = "docs/build/SIGNAL_HAIKU_PARSE_AMENDMENT.md"
RESULTS = OUT / "run_haiku_amended.json"
PER_TASK = OUT / "per_task_haiku_amended.csv"


def main():
    print(SCOPE, flush=True)
    if not run_haiku.DONE.is_file():
        raise SystemExit(f"Waiting for {run_haiku.DONE}")
    signed = frozen(AMENDMENT)
    for path in (RESULTS, PER_TASK):
        if path.exists():
            raise FileExistsError(path)
    audit, selected = inspect_journal()
    if audit != json.loads(AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the count-only audit differs from the frozen journal")
    before = check_db("before amended Haiku scoring")
    try:
        jobs, strict_entries, strict_quality, done = load_haiku()
        jobs_by_id = {j.row["task_id"]: j for j in jobs}
        strict_rows, strict = report_for(jobs, strict_entries, strict_quality, done, cloud=True)
        amended_entries = {}
        for (task_id, arm), entry in strict_entries.items():
            pick = selected.get((task_id, arm))
            base = float(jobs_by_id[task_id].row["p_base"])
            amended_entries[task_id, arm] = {**entry, "p": pick[0] if pick else base, "fallback": pick is None,
                                             "thinking": pick[2] if pick else None}
        quality = {arm: {"tasks": c["tasks"], "valid": c["tasks"] - c["amended_fallback"],
                         "fallback": c["amended_fallback"]} for arm, c in audit["task_validity"].items()}
        rows, amended = report_for(jobs, amended_entries, quality, done, cloud=True)
    finally:
        after = check_db("after amended Haiku scoring")
    result_rows = []
    for strict_row, row in zip(strict_rows, rows):
        task_id = row["task_id"]
        result = {re.sub(r"_(P0|P)$", lambda match: "_H" + match[1], key): value for key, value in row.items()}
        for normal, public in zip(("P", "P0"), run_haiku.ARMS):
            pick = selected.get((task_id, public))
            result[f"validation_attempt_{public}"] = pick[1] if pick else None
            for label in ("p", "kl", "fallback"):
                result[f"{label}_{public}_strict"] = strict_row[f"{label}_{normal}"]
        result_rows.append(result)
    with PER_TASK.open("x", encoding="utf-8", newline="\n") as out:
        writer = csv.DictWriter(out, fieldnames=list(result_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result_rows)
    write_new_json(RESULTS, {
        "scope": SCOPE, "amendment_commit": signed, "audit_sha256": sha256(AUDIT),
        "strict": strict, "amended": amended, "scoring_pm_db_sha256": {"before": before, "after": after},
        "per_task_file": PER_TASK.name, "per_task_sha256": sha256(PER_TASK),
    })
    print(f"Strict Haiku reading: {strict['reading']}. Amended Haiku reading: {amended['reading']}.", flush=True)


if __name__ == "__main__":
    main()
