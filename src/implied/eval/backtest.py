"""E2/E3: outcome backtests with as-of discipline.

``outcome_backtest`` scores any predictor ``f(market_id, as_of) -> probability``
on resolved markets at a fixed lead time before close, alongside baselines:

* ``base_rate``: the YES frequency among *other* markets resolved before as-of;
* ``own_price``: the target's own price at as-of (a ceiling: it uses the very
  market we pretend is unpriced);
* ``nearest_market``: price of the most text-similar *other* market.

The predictor never sees outcomes: it only gets the store and an as-of time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from ..data.store import MarketStore
from ..nl.retrieval import TfidfRetriever
from .metrics import brier, ece, log_score, paired_bootstrap

__all__ = ["outcome_backtest", "nearest_market_predictor", "own_price_predictor"]

Predictor = Callable[[str, int], Optional[float]]


def own_price_predictor(store: MarketStore) -> Predictor:
    def f(mid: str, as_of: int) -> Optional[float]:
        pp = store.price_at(mid, as_of)
        return pp.mid() if pp else None
    return f


def nearest_market_predictor(store: MarketStore) -> Predictor:
    def f(mid: str, as_of: int) -> Optional[float]:
        target = store.get_market(mid)
        pool = [m for m in store.markets_open_at(as_of) if m.id != mid]
        if not pool or target is None:
            return None
        hits = TfidfRetriever().fit(pool).search(target.title, k=1)
        pp = store.price_at(hits[0].market.id, as_of)
        return pp.mid() if pp else None
    return f


def outcome_backtest(store: MarketStore, predictors: dict, lead_days: float = 30.0,
                     targets: Optional[Sequence[str]] = None, resolved_after: Optional[int] = None,
                     baseline: str = "nearest_market") -> dict:
    markets = store.resolved_markets(resolved_after=resolved_after)
    if targets is not None:
        keep = set(targets)
        markets = [m for m in markets if m.id in keep]
    preds = {"own_price": own_price_predictor(store), "nearest_market": nearest_market_predictor(store), **predictors}
    rows: dict[str, list] = {k: [] for k in preds}
    ys = []
    for m in markets:
        if m.close_time is None:
            continue
        as_of = int(m.close_time - lead_days * 86400)
        out = {k: f(m.id, as_of) for k, f in preds.items()}
        if any(v is None for v in out.values()):
            continue
        for k, v in out.items():
            rows[k].append(float(v))
        ys.append(int(m.outcome))
    ys_arr = np.array(ys)
    res = {"n": len(ys), "lead_days": lead_days, "base_rate": float(ys_arr.mean()) if len(ys) else None, "scores": {}}
    for k, v in rows.items():
        if not v:
            continue
        res["scores"][k] = {"brier": brier(v, ys), "log": log_score(v, ys), "ece": ece(v, ys)}
    if baseline in rows and rows[baseline]:
        b_loss = (np.array(rows[baseline]) - ys_arr) ** 2
        res["brier_diff_vs_" + baseline] = {
            k: str(paired_bootstrap((np.array(v) - ys_arr) ** 2, b_loss)) for k, v in rows.items() if k != baseline and v
        }
    return res
