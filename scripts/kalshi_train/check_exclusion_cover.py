"""Check that excluded_from_training.json covers the cohort's K3 neighbours and situation clusters (Prompt 21).

    python -I scripts/kalshi_train/check_exclusion_cover.py [--events-cache runs/kalshi_train/events.pkl]

Re-runs the cohort builder's own exclusion rule (``build_cohort.exclusion_list``: the selected cohort events, their
situation clusters, K3 neighbours on both venues, Polymarket twins and their clusters, the hand list) for the 300
selected events (reason ``cohort`` in the file) and compares the result with the committed list. Then counts the
TRAIN and TUNE events of ``eval/kalshi_train`` that the recomputed rule would exclude (must be 0).

Titles, rules, dates and price timestamps only (as the cohort builder); no outcome, no price. Read-only on both
databases (hashes checked before and after). Writes ``eval/kalshi_train/exclusion_cover_check.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "kalshi_confirm"), str(ROOT / "src")]

import build_cohort as bc  # noqa: E402

from implied.data.kalshi_twins import tfidf  # noqa: E402
from implied.data.kalshi_world import load_kalshi_events  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402

OUT = ROOT / "eval" / "kalshi_train"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-cache")
    args = ap.parse_args()
    dbs = {"pm.db": bc.PM_DB, "kalshi.db": bc.KALSHI_DB}
    bc.check_dbs(dbs, "before")
    if args.events_cache and os.path.exists(args.events_cache):
        with open(args.events_cache, "rb") as f:
            kalshi, _ = pickle.load(f)
    else:
        kalshi, _ = load_kalshi_events(bc.KALSHI_DB)
    pm = bc.pm_events(bc.PM_DB)
    k_events = [bc.kalshi_event(e) for e in kalshi]
    slugs = sorted(pm)
    X = tfidf([e.text for e in k_events + [bc.pm_event(s, pm[s], with_close=False) for s in slugs]])
    bc.log("tf-idf", X.shape)

    filed = json.loads(exclusions.EXCLUSION_FILE.read_text(encoding="utf-8"))
    selected = sorted(e for e, v in filed["kalshi_events"].items() if "cohort" in v["reasons"])
    again = bc.exclusion_list(selected, kalshi, k_events, pm, X)
    k_now, k_file = set(again["kalshi_events"]), set(filed["kalshi_events"])
    p_now, p_file = set(again["polymarket_events"]), set(filed["polymarket_events"])

    mine = {}
    for name in ("tasks_train.json", "tasks_tune.json"):
        entry = json.loads((OUT / "build_summary.json").read_text(encoding="utf-8"))["files"][name]
        body = json.loads((ROOT / entry["path"]).read_text(encoding="utf-8"))
        mine[name] = {t["meta"]["event"] for t in body["tasks"]}
    result = {
        "selected_cohort_events": len(selected),
        "recomputed": {"kalshi_events": len(k_now), "polymarket_events": len(p_now)},
        "file": {"kalshi_events": len(k_file), "polymarket_events": len(p_file)},
        "identical": k_now == k_file and p_now == p_file,
        "kalshi_only_recomputed": sorted(k_now - k_file)[:50], "kalshi_only_file": sorted(k_file - k_now)[:50],
        "polymarket_only_recomputed": sorted(p_now - p_file)[:50],
        "polymarket_only_file": sorted(p_file - p_now)[:50],
        "reasons_in_file": sorted({r for v in filed["kalshi_events"].values() for r in v["reasons"]}),
        "training_events_the_recomputed_rule_excludes": {n: sorted(v & k_now) for n, v in mine.items()},
        "training_events_on_the_file": {n: sorted(v & k_file) for n, v in mine.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exclusion_cover_check.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    bc.check_dbs(dbs, "after")
    print(json.dumps(result, indent=1))
    bad = any(result["training_events_the_recomputed_rule_excludes"].values()) or any(
        result["training_events_on_the_file"].values())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
