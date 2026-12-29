"""Score the live log: KL vs B and V12, Brier, calibration; only forecasts whose horizon has passed.

    python scripts/live/score.py [--db live.db] [--out runs/live/score.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

import implied  # noqa: E402
from implied.live import LIVE_DB, db, score  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=LIVE_DB)
    ap.add_argument("--out", default=str(ROOT / "runs" / "live" / "score.json"))
    args = ap.parse_args(argv)
    assert Path(implied.__file__).resolve().is_relative_to(ROOT), implied.__file__
    con = db.connect_readonly(args.db)
    chain = db.verify_chain(con)
    if not chain["ok"]:
        print(f"STOP: the hash chain does not verify: {chain}")
        return 1
    now = int(time.time())
    excluded = score.excluded_summary(con, now)  # the 6 Dec smoke snapshot is never scored (score.EXCLUDED_SNAPSHOT_IDS)
    rep = score.report(score.load(con, now), excluded=excluded)
    rep["chain"] = chain
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(f"excluded from scoring: {excluded['snapshot_ids']} -> {excluded['n_matured_rows_excluded']} matured rows "
          f"({excluded['n_forecast_rows_in_log']} rows in the log)")
    print(json.dumps(rep, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
