"""Fetch t+7 prices and final outcomes of logged markets whose horizon has passed (writes ``resolutions`` only).

    python scripts/live/resolve.py [--db live.db]

Public reads, polite rate, no model. Run it at any time: markets not yet due are left alone; a market is resolved once.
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
from implied.data.sources.kalshi import KALSHI_URL  # noqa: E402
from implied.data.sources.polymarket import CLOB_URL, GAMMA_URL  # noqa: E402
from implied.live import LIVE_DB, LIVE_RAW, collect, db, resolve  # noqa: E402


class _Venue:
    """Kalshi serves everything from one host; Polymarket's prices come from the CLOB host and markets from Gamma."""

    def __init__(self, gamma: collect.Fetcher, clob: collect.Fetcher):
        self.gamma, self.clob = gamma, clob

    def get(self, path, params=None):
        return (self.clob if path.startswith("prices-history") else self.gamma).get(path, params)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=LIVE_DB)
    ap.add_argument("--raw-root", default=LIVE_RAW)
    args = ap.parse_args(argv)
    assert Path(implied.__file__).resolve().is_relative_to(ROOT), implied.__file__
    con = db.connect(args.db)
    fetchers = {"kalshi": collect.Fetcher(KALSHI_URL, 0.2),
                "polymarket": _Venue(collect.Fetcher(GAMMA_URL, 0.4), collect.Fetcher(CLOB_URL, 0.4))}
    print(json.dumps(resolve.resolve_once(con, fetchers, int(time.time()), args.raw_root), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
