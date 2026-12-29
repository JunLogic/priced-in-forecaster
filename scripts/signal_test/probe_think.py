"""Time ten local P calls on the pre-cohort train pool, without scoring."""

from __future__ import annotations

import http.client
import json
import math
import time

from .baselines import SEED, check_db, sha256
from .full_run import TASKS, verify_model
from .think_common import (
    SCOPE, TIMING, TOKENIZER, checked_probability, messages, probe_jobs, request, response_fields, thinking_counter,
)

PROBE_CAP = 1024


def main():
    print(SCOPE, flush=True)
    before = check_db("before thinking timing probe")
    try:
        digest = verify_model()
        count_thinking = thinking_counter()
        jobs = probe_jobs()
        # Reserve the timing file exclusively before any call can be sent.
        with TIMING.open("x", encoding="utf-8", newline="\n") as dest:
            rows = []
            for index, job in enumerate(jobs, start=1):
                start = time.perf_counter()
                row = {"task_id": job.row["task_id"], "as_of": job.row["as_of"]}
                try:
                    reply = request(messages(job, "P"), PROBE_CAP)
                    fields = response_fields(reply, count_thinking)
                    row.update({k: fields[k] for k in ("thinking_tokens", "eval_count", "eval_seconds", "done_reason")})
                    checked_probability(reply, fields)
                    row["valid_final"] = True
                except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
                    row.update(valid_final=False, error=str(exc))
                row["seconds"] = time.perf_counter() - start
                rows.append(row)
                print(f"Timing call {index}/10 completed in {row['seconds']:.2f}s.", flush=True)
            verify_model()
            after = check_db("after thinking timing probe")
            generated = sorted(r["eval_count"] for r in rows if r.get("eval_count"))
            if len(generated) != len(jobs):
                raise ValueError("every timing call must report generated-token counts")
            p90 = generated[math.ceil(0.9 * len(generated)) - 1]
            cap = math.ceil((p90 + 96) / 128) * 128
            projected = []
            for row in rows:
                n = row["eval_count"]
                overhead = max(0.0, row["seconds"] - row["eval_seconds"])
                length = min(cap, n) if row["valid_final"] else cap
                projected.append(overhead + row["eval_seconds"] * length / n)
            mean = math.fsum(projected) / len(projected)
            hours3 = 3 * TASKS * mean / 3600
            arms = ["P", "P0"] if hours3 > 10 else ["P", "P0", "T"]
            report = {
                "scope": SCOPE, "digest": digest, "seed": SEED, "probe_cap": PROBE_CAP, "probe_calls": rows,
                "token_count_method": "Retokenized separate thinking text using the cached Qwen3-family tokenizer.",
                "tokenizer_sha256": sha256(TOKENIZER), "p90_generated_tokens": p90, "token_cap": cap,
                "projection_method": "P90 total tokens plus 96 rounded up to 128; measured generation rates and "
                                     "request overhead, projecting unvalidated replies to the selected cap.",
                "projected_seconds_per_call": mean, "projected_three_arm_hours": hours3, "arms": arms,
                "projected_selected_hours": mean * len(arms) * TASKS / 3600,
                "pm_db_sha256": {"before": before, "after": after},
            }
            dest.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    except BaseException:
        check_db("after interrupted thinking timing probe")
        raise


if __name__ == "__main__":
    main()
