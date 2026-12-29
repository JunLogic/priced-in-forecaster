"""Resolve the Kalshi-only weekly live log using the existing resolver."""

import json
import time
from contextlib import closing

from implied.data.sources.kalshi import KALSHI_URL
from implied.live import LIVE_DB, LIVE_RAW, collect, db, resolve


def main() -> int:
    fetchers = {'kalshi': collect.Fetcher(KALSHI_URL, 0.2)}
    with closing(db.connect(LIVE_DB)) as conn:
        counts = resolve.resolve_once(conn, fetchers, int(time.time()), LIVE_RAW)
    print(json.dumps(counts, indent=1))
    return int(counts['errors'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
