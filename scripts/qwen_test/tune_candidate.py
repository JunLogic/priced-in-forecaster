"""Helper of ``tune_candidate.ps1`` (Prompt 58): the CPU side of the TUNE predict, freeze and single look of one
finished candidate C2..C5 (``implied.distill.candidate``). Prints one JSON object. Reads no truth.

    python tune_candidate.py plan        --id C2      # paths and the train.py argument list of every step
    python tune_candidate.py precheck    --id C2      # done.json x4, registered config, data/adapter hashes, TUNE rows =
                                                      # C1's, OOF provenance
    python tune_candidate.py look-state  --id C2 --cleared <40-hex sha>   # "truth" | "evaluate", or REFUSED
    python tune_candidate.py record-not-run --id C4   # copy the queue's not_run.json to eval/qwen_select/C4_not_run.json

Exit 0 = OK, 2 = refused (the reason is printed as {"refused": ...}).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from implied.distill import candidate as CD  # noqa: E402
from implied.distill.manifest import sha256_file  # noqa: E402


def record_not_run(p: dict) -> dict:
    src, dst = Path(p["not_run_src"]), ROOT / p["not_run"]
    if not src.exists():
        raise CD.CandidateRefused(f"{src}: the queue recorded no not_run for {p['id']}")
    if (Path(p["runs"]["main"]) / "done.json").exists() and all((Path(d) / "done.json").exists() for d in p["runs"].values()):
        raise CD.CandidateRefused(f"{p['id']}: all four runs finished, yet a not_run.json exists; needs a decision")
    body = json.loads(src.read_text(encoding="utf-8-sig"))
    rec = {"id": p["id"], "status": "not_run", "reason": body.get("reason"), "queue_record": body,
           "queue_record_file": str(src), "queue_record_sha256": sha256_file(src),
           "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "precheck", "look-state", "record-not-run"))
    ap.add_argument("--id", required=True, choices=CD.IDS)
    ap.add_argument("--runs-root", default=CD.RUNS_ROOT)
    ap.add_argument("--contexts", default=CD.CONTEXTS_TUNE)
    ap.add_argument("--c1-root", default=CD.C1_ROOT, help="where the paths in C1's committed freeze point")
    ap.add_argument("--cleared", default="", help="full SHA of the commit an independent review cleared")
    a = ap.parse_args(argv)
    try:
        p = CD.paths(a.id, a.runs_root, a.contexts)
        if a.cmd == "plan":
            data = None
            if Path(p["main_manifest"]).exists():
                data = json.loads(Path(p["main_manifest"]).read_text(encoding="utf-8"))["config"]["data"]
            out = dict(p, data=data, args=CD.train_args(p, data) if data else None)
        elif a.cmd == "precheck":
            out = CD.precheck(p, c1_root=a.c1_root)
        elif a.cmd == "look-state":
            guard = CD.check_guard_state()  # fetches origin first: the review may be on origin/main
            CD.check_cleared(a.cleared)
            out = dict(guard, id=a.id, state=CD.look_state(p), cleared=a.cleared)
        else:
            out = record_not_run(p)
    except (CD.CandidateRefused, ValueError, FileExistsError, RuntimeError) as e:
        print(json.dumps({"refused": f"{type(e).__name__}: {e}"}))
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
