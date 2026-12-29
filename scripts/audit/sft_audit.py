"""Q2 (part 1): execute each SFT target spec on its train task (through View) and record its prediction.

Reads the final SFT file by full path, read-only (SHA-256 checked: starts 6a182663, ends c379). Every row's task must
be a registered TRAIN task; rows whose task is not in train are counted and skipped (never loaded from val/dev).
Writes runs/audit/sft_exec.jsonl (git-ignored) and eval/audit/sft_audit_build.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import EVAL, RUNS, SFT_PATH, SFT_SHA256_PREFIX, SFT_SHA256_SUFFIX, check_db, load_train, open_world, out_json, sha256_file  # noqa: E402

from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.policies import parse_completion  # noqa: E402
from implied.forecaster.spec import spec_inputs  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402
from implied.forecaster.world import LeakError  # noqa: E402


def top_family(spec):
    return spec["family"] if spec else None


def main() -> None:
    before = check_db()
    h = sha256_file(SFT_PATH)
    if not (h.startswith(SFT_SHA256_PREFIX) and h.endswith(SFT_SHA256_SUFFIX)):
        raise SystemExit(f"SFT file hash {h} does not match {SFT_SHA256_PREFIX}…{SFT_SHA256_SUFFIX}")
    t0 = time.perf_counter()
    w = open_world()
    by_id = {t.task_id: t for t in load_train()}
    ex = Executor(w)
    rows = [json.loads(x) for x in open(SFT_PATH, encoding="utf-8")]
    RUNS.mkdir(parents=True, exist_ok=True)
    out, not_train, bad = [], 0, 0
    for r in rows:
        t = by_id.get(r["task_id"])
        if t is None:
            not_train += 1
            continue
        ctx = build_context(w, t, k=20)
        text = r["completion"][0]["content"]
        prop = parse_completion(text, ctx)
        if prop.spec is None:
            bad += 1
            out.append({"task_id": r["task_id"], "stratum": r["stratum"], "source": r["source"], "valid": False, "err": prop.error})
            continue
        spec = prop.spec
        try:
            p = float(ex.predict(spec, t))
        except LeakError:
            raise
        except Exception as e:  # noqa: BLE001
            out.append({"task_id": r["task_id"], "stratum": r["stratum"], "source": r["source"], "valid": False, "err": str(e)[:100]})
            bad += 1
            continue
        ins = list(dict.fromkeys(spec_inputs(spec)))
        out.append({"task_id": r["task_id"], "stratum": r["stratum"], "source": r["source"], "family_row": r["family"],
                    "family": spec["family"], "n_inputs": len(ins), "inputs_same_event": None, "p": p, "valid": True,
                    "inputs": ins, "ens_components": [c["family"] for c in spec.get("components", [])] if spec["family"] == "ensemble" else None,
                    "y": float(t.truth)})
    with open(RUNS / "sft_exec.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    after = check_db()
    summ = {"sft_sha256": h, "rows": len(rows), "rows_task_not_in_train": not_train, "rows_invalid_or_failed": bad,
            "rows_scored": sum(o["valid"] for o in out), "wall_seconds": round(time.perf_counter() - t0, 1),
            "pm_db_sha256_before": before, "pm_db_sha256_after": after}
    out_json(EVAL / "sft_audit_build.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
