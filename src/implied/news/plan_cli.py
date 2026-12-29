from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from . import config as C
from .plan import asof_grid, build_plan, plan_hash, plan_text


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.news plan")
    ap.add_argument("--write", action="store_true", help="write eval/news_corpus/plan.txt and plan_summary.json")
    a = ap.parse_args(argv)
    plan = build_plan()
    summary = {"n_as_of": len(asof_grid()), "first_as_of": asof_grid()[0].date().isoformat(),
               "last_as_of": asof_grid()[-1].date().isoformat(), "window_days": C.WINDOW_DAYS, "stride": C.STRIDE,
               "n_files": len(plan), "plan_sha256": plan_hash(plan),
               "est_gb_at_4p7_mb": round(len(plan) * 4.7e6 / 1e9, 1), "cap_gb": C.CAP_BYTES / 1e9}
    print(json.dumps(summary, indent=1))
    if a.write:
        C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
        (C.EVAL_DIR / "plan.txt").write_text(plan_text(plan), encoding="utf-8")
        (C.EVAL_DIR / "plan_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return 0
