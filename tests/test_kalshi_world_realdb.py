"""Acceptance checks on the real kalshi.db (read-only, no network). Set IMPLIED_KALSHI_DB to run them."""

import json
import os
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from implied.data.kalshi_scorer import KalshiScorer
from implied.data.kalshi_world import SEAL_TS, load_kalshi_world
from implied.data.models import from_ts, to_ts
from implied.forecaster.tasks import TaskBuilder
from implied.forecaster.world import DAY

DB = os.environ.get("IMPLIED_KALSHI_DB", "")
ROOT = Path(__file__).resolve().parents[1]
WINDOW = ("2026-10-01", "2026-10-31")
SEED, SAMPLE = 20261205, 200


def world_date(t):
    return from_ts(t)[:10]

pytestmark = pytest.mark.skipif(not os.path.isfile(DB), reason="set IMPLIED_KALSHI_DB to the kalshi.db path")


def test_one_month_loads_under_4_gib():
    pytest.importorskip("psutil")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out = subprocess.run([sys.executable, str(ROOT / "scripts/kalshi_confirm/measure_world.py"), "--db", DB,
                          "--window", *WINDOW], env=env, capture_output=True, text=True, check=True).stdout
    r = json.loads(out)
    print(out)
    assert r["load_report"]["markets"] > 10_000
    assert max(v for k, v in r["after_load"].items() if k.endswith("gib")) < 4.0


def test_price_cache_equals_prices_price_for_200_window_markets():
    world = load_kalshi_world(DB, window=WINDOW)
    assert all(m.close_time is None and m.outcome is None and m.volume is None for m in world.markets.values())
    assert max(s[0][-1] for s in world.cache.series.values()) < SEAL_TS
    src = sqlite3.connect(Path(DB).resolve().as_uri() + "?mode=ro", uri=True)
    compared = recomputed_differs = 0
    for mid in random.Random(SEED).sample(sorted(world.markets), SAMPLE):
        rows = src.execute("SELECT ts, price, bid, ask FROM prices WHERE market_id = ? AND ts < ? ORDER BY ts",
                           (mid, SEAL_TS)).fetchall()
        ts, vs = world.cache.series[mid]
        assert ts.tolist() == [r[0] for r in rows]
        assert vs.tolist() == [r[1] for r in rows]  # exact, no tolerance
        for t, price, bid, ask in rows:
            assert world.cache.at(mid, t, max_age=0) == price == world.store.price_at(mid, t).price
            recomputed_differs += bid is not None and ask is not None and 0.5 * (bid + ask) != price
        compared += len(rows)
    src.close()
    print(f"markets={SAMPLE} rows={compared} rows where 0.5*(bid+ask) != price: {recomputed_differs}")
    assert compared > 0


def test_closed_markets_are_not_open_and_tasks_stop_before_the_deadline():
    world = load_kalshi_world(DB, window=WINDOW)
    scorer = KalshiScorer(DB)
    dates = [to_ts(d) for d in ("2026-10-01", "2026-10-08", "2026-10-15", "2026-10-22", "2026-10-31")]
    closes = {i: r.close_time for i, r in scorer.records(world.markets).items()}
    for t in dates:
        mask = world.index.open_mask(t)
        listed = {m.id for m, o in zip(world.index.markets, mask) if o}
        priced = {m.id for m in world.index.markets if world.cache.at(m.id, t) is not None}
        assert listed == {i for i in priced if closes[i] > t}  # exactly the closed ones are gone
        print(f"{world_date(t)}: priced {len(priced)}, closed by then {len(priced - listed)}")
    tasks = TaskBuilder(world, seed=SEED).build(500, allow_excluded=True, start=dates[0], end=dates[-1] + 7 * DAY, whole_days=True,
                                                min_cum_volume=5000)  # measurement only
    assert len(tasks) == 500
    for task in tasks:
        left = to_ts(world.deadline(task.target_id, task.as_of).date) - task.as_of
        assert left >= 10 * DAY and closes[task.target_id] > task.as_of
        assert world.cumulative_volume(task.target_id, task.as_of) >= 5000
    scorer.close()
