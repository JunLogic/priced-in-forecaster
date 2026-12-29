"""Token-length distribution of the TRAIN rows per stratum, with and without the D-71 caps (Prompt 30, step 3).

    python -I scripts/distill/token_stats.py --data runs/distill_data/dataset.jsonl \
        --contexts-train runs/distill_data/contexts_train.json --out runs/distill_data/token_stats.json

CPU only (tokenizer, no model). "capped" is the prompt in the dataset; "uncapped" is the same context through the frozen
HP message without ``cap_context``. A row is touched by the caps when it has more than MAX_CLUES clues, a clue question
longer than QUESTION_CHARS (after whitespace folding) or a target question longer than TARGET_CHARS.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from implied.confirm import frozen  # noqa: E402
from implied.distill import build, data as D, trainer  # noqa: E402
from train import resolve_model  # noqa: E402


def pct(n) -> dict:
    q = np.percentile(n, [0, 50, 90, 99, 100])
    return {"rows": len(n), "min": int(q[0]), "p50": float(q[1]), "p90": float(q[2]), "p99": float(q[3]),
            "max": int(q[4]), "over_3072": int(sum(x > 3072 for x in n)), "over_4096": int(sum(x > 4096 for x in n))}


def touched(ctx: dict) -> dict:
    fold = lambda s: len(" ".join(str(s).split()))  # noqa: E731
    return {"clues": len(ctx["clues"]) > D.MAX_CLUES,
            "clue_question": any(fold(c["question"]) > D.QUESTION_CHARS for c in ctx["clues"]),
            "target_question": fold(ctx["question"]) > D.TARGET_CHARS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--contexts-train", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(resolve_model(args.model), local_files_only=True)
    rows = [r for r in D.load_rows(args.data, require_targets=False) if r["split"] == "train"]
    ctx = build.load_context_rows(args.contexts_train)
    enc = lambda r: len(trainer.encode_row(tok, r, "soft", with_answer=False)["ids"])  # noqa: E731
    cap, unc, hit = {}, {}, {}
    for r in rows:
        c = ctx[r["task_id"]]
        cap[r["task_id"]] = enc(r)
        unc[r["task_id"]] = enc(dict(r, prompt=frozen.task_message("HP", c, r["b"])))
        hit[r["task_id"]] = touched(c)
    out = {"train_rows": len(rows), "capped": pct(list(cap.values())), "uncapped": pct(list(unc.values())),
           "rows_touched_by_caps": sum(any(h.values()) for h in hit.values()),
           "touched_by": {k: sum(h[k] for h in hit.values()) for k in ("clues", "clue_question", "target_question")},
           "rows_whose_token_count_changes": sum(cap[t] != unc[t] for t in cap),
           "by_stratum": {}}
    for s in D.STRATA:
        ids = [r["task_id"] for r in rows if r["stratum"] == s]
        out["by_stratum"][s] = {"capped": pct([cap[t] for t in ids]), "uncapped": pct([unc[t] for t in ids]),
                                "touched": sum(any(hit[t].values()) for t in ids)}
    worst = sorted(cap, key=lambda t: -cap[t])[:5]
    out["longest_capped"] = [[t, cap[t], unc[t], len(ctx[t]["clues"])] for t in worst]
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
