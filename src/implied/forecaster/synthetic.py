"""Synthetic event universes with sibling structure and known dynamics.

Event types:

* **date ladders**: a latent hazard rate follows a log random walk. Market k
  ("Will <event> happen by <date k>?") has fair price 1 - exp(-lambda (T_k - t)).
* **threshold ladders**: a latent level follows a random walk. Market k ("Will
  <index> close above <x_k> on <date>?") has a Gaussian fair price.
* **partitions**: K candidates with latent scores and softmax shares.
* **isolated** markets: unrelated logit random walks.

Traded prices add logit noise. A fraction of markets are **stale**: they update
only every few days, so their siblings carry information about where they will
move next. This is the inefficiency a forecast-mode model can learn to exploit.
Test suites use the universe to check that ladder models beat nearest-market
copying when masked, and that sibling-aware forecasts beat no-change on stale
markets.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.stats import norm

from ..data.models import Market, PricePoint
from ..data.store import MarketStore

__all__ = ["make_event_universe"]

_NAMES = ["Arcadia", "Borealis", "Calder", "Dravia", "Elmont", "Fenwick", "Galtia", "Harrow", "Istra", "Jorvik",
          "Kestrel", "Lumen", "Marrow", "Norland", "Ostrava", "Pellucid", "Quarry", "Rendell", "Sorrel", "Tamsin"]
_EVENTS = ["sign a ceasefire", "hold a snap election", "reopen the strait", "default on its bonds",
           "impose export controls", "join the alliance", "devalue its currency", "launch the satellite"]
_INDEX = ["Zephyr index", "Quill crude", "Basalt gold", "Cobalt rate"]
_SUFFIX = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa"]
_DAY = 86400


def _fmt(dt: datetime) -> str:
    # Same output as strftime("%B %-d, %Y"); "%-d" is glibc/BSD-only and raises on Windows.
    return f"{dt:%B} {dt.day}, {dt.year}"


def make_event_universe(n_ladders: int = 12, n_thresholds: int = 8, n_partitions: int = 6, n_isolated: int = 20,
                        days: int = 120, rungs: int = 4, seed: int = 0, stale_frac: float = 0.4,
                        noise: float = 0.05, start: str = "2026-03-01", path: str = ":memory:",
                        hazard_vol: float = 0.06, level_vol: float = 1.2, score_vol: float = 0.08) -> MarketStore:
    rng = np.random.default_rng(seed)
    t0 = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    T = int(t0.timestamp())
    store = MarketStore(path)
    markets, prices = [], []

    def emit(mid, title, cat, series, fair, close_ts, outcome=None):
        stale = rng.random() < stale_frac
        every = int(rng.integers(3, 8)) if stale else 1
        last = None
        markets.append(Market(mid, "synthetic", title, rules=f"Synthetic market: {title}", category=cat, open_time=T,
                              close_time=close_ts, outcome=outcome, series=series, volume=50_000.0,
                              raw={"event_title": series, "stale_every": every}))
        for d in range(days):
            if d % every == 0 or last is None:
                f = float(np.clip(fair[d], 1e-3, 1 - 1e-3))
                last = 1 / (1 + math.exp(-(math.log(f / (1 - f)) + noise * rng.standard_normal())))
            prices.append(PricePoint(mid, T + d * _DAY, price=float(np.clip(last, 0.002, 0.998))))

    n = 0
    for e in range(n_ladders):
        who, what = _NAMES[e % len(_NAMES)], _EVENTS[int(rng.integers(len(_EVENTS)))]
        series = f"ladder-{e}"
        loglam = np.log(rng.uniform(0.1, 1.5) / 365) + np.cumsum(rng.normal(0, hazard_vol, days))
        lam = np.exp(loglam)  # per-day hazard
        for k in range(rungs):
            dl = t0 + timedelta(days=days + 30 * (k + 1))
            dl_ts = int(dl.timestamp())
            fair = np.array([1 - math.exp(-lam[d] * (dl_ts - (T + d * _DAY)) / _DAY) for d in range(days)])
            emit(f"syn:L{e}-{k}", f"Will {who} {what} by {_fmt(dl)}?", "geopolitics", series, fair, dl_ts + _DAY)
            n += 1
    for e in range(n_thresholds):
        idx = _INDEX[e % len(_INDEX)]
        series = f"thresh-{e}"
        level = 100 + np.cumsum(rng.normal(0, level_vol, days))
        settle = t0 + timedelta(days=days + 20)
        sigma_day = level_vol
        for k, x in enumerate(np.linspace(90, 110, rungs + 1)):
            fair = np.array([1 - norm.cdf((x - level[d]) / (sigma_day * math.sqrt(days + 20 - d))) for d in range(days)])
            emit(f"syn:T{e}-{k}", f"Will the {idx} {_SUFFIX[e % len(_SUFFIX)]} close above {x:.0f} on {_fmt(settle)}?", "markets", series, fair,
                 int(settle.timestamp()))
    for e in range(n_partitions):
        series = f"part-{e}"
        K = int(rng.integers(3, 6))
        scores = np.cumsum(rng.normal(0, score_vol, (days, K)), axis=0) + rng.normal(0, 1, K)
        shares = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
        close = int((t0 + timedelta(days=days + 10)).timestamp())
        for k in range(K):
            emit(f"syn:P{e}-{k}", f"Will {_NAMES[(e * 3 + k) % len(_NAMES)]} win the {_SUFFIX[e % len(_SUFFIX)]} party leadership race?",
                 "politics", series, shares[:, k], close)
    for i in range(n_isolated):
        z = rng.normal(0, 1) + np.cumsum(rng.normal(0, 0.08, days))
        emit(f"syn:I{i}", f"Will the {_NAMES[i % len(_NAMES)]} {['bridge', 'harbour', 'treaty', 'census'][i % 4]} project {_SUFFIX[i % len(_SUFFIX)]} finish early?",
             "other", "", 1 / (1 + np.exp(-z)), int((t0 + timedelta(days=days + 40)).timestamp()))
    store.upsert_markets(markets)
    store.insert_prices(prices)
    return store
