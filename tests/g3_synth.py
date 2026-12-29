"""Synthetic snapshots for the G3 stage-2 tests. Nothing here reads real data: every store is generated and lives in
a pytest temp directory (never pm.db, never a file named pm-2027-01.db)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from implied.data import MarketStore
from implied.forecaster.synthetic import make_event_universe

CRYPTO_TAGS = ["crypto", "bitcoin"]
CULTURE_TAGS = ["music", "awards"]


def make_snapshot(path: Path, *, start: str = "2026-11-20", days: int = 50, n_ladders: int = 30, n_thresholds: int = 15,
                  n_partitions: int = 20, n_isolated: int = 100, seed: int = 0, tag: bool = True) -> Path:
    """A synthetic December-shaped snapshot: prices 20 Nov - 8 Jan, so as-of 8-24 Dec is fully eligible.

    With ``tag`` some isolated markets are sports (category), some ladder / isolated ones crypto or culture."""
    src = make_event_universe(n_ladders=n_ladders, n_thresholds=n_thresholds, n_partitions=n_partitions,
                              n_isolated=n_isolated, days=days, seed=seed, start=start)
    markets = src.all_markets()
    prices = [p for m in markets for p in src.price_series(m.id)]
    src.close()
    out = []
    for m in markets:
        raw, cat = dict(m.raw or {}), m.category
        if tag:
            if m.id.startswith("syn:I"):
                k = int(m.id.split("I")[1])
                if k % 10 == 0:
                    cat = "sports"  # excluded by splits.is_sports
                elif k % 10 == 1:
                    raw["tags"] = [CRYPTO_TAGS[k % 2]]
                elif k % 10 == 2:
                    raw["tags"] = [CULTURE_TAGS[k % 2]]
                elif k % 10 == 3:
                    raw["tags"] = [CRYPTO_TAGS[0], CULTURE_TAGS[0]]  # both flags
            elif m.id.startswith("syn:L") and int(m.id.split("L")[1].split("-")[0]) % 4 == 0:
                raw["tags"] = [CRYPTO_TAGS[0]]
        out.append(replace(m, raw=raw, category=cat))
    store = MarketStore(path)
    store.upsert_markets(out)
    store.insert_prices(prices)
    store.close()
    return Path(path)
