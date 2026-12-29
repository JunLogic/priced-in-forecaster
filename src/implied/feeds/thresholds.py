"""F1 step 4: how far the current level is from each threshold of a ladder. Not wired into any prompt.

Also holds the rule for when a readable value is recent enough to be *usable* (``F1_SCOPE.md`` section 6).

Everything is read through a :class:`~implied.feeds.store.FeedView`, so nothing after the view's ``as_of`` can enter
the level or the volatility.

* ``log_ratio`` = ln(threshold / level), when both are positive.
* ``sigma_daily``: zero-mean realised volatility per calendar day over the observations dated in the trailing
  ``window_days``: sqrt(sum of squared log returns / sum of the calendar-day gaps they span). Dividing by the gaps
  lets weekends and holidays count as time, to match a horizon in calendar days.
* ``sigma_units`` = log_ratio / (sigma_daily * sqrt(days to deadline)). Defined only for series flagged
  ``price_like`` in the mapping, with at least ``min_returns`` returns and a positive volatility.

Signs are plain: positive means the threshold is above the level. Whether that is the Yes or the No side depends on
the contract's direction, which the caller knows. These are distances of the latest level; they do not say whether
a "hit" threshold was already touched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Optional

from .classify import Underlying, load_mapping
from .store import FeedRow, FeedView

__all__ = ["Distance", "series_entry", "max_age_days", "usable", "realised_vol", "threshold_distances",
           "ladder_distances", "WINDOW_DAYS", "MIN_RETURNS", "USABLE_AGE_DAYS"]

WINDOW_DAYS = 30
MIN_RETURNS = 10
USABLE_AGE_DAYS = {"daily": 7, "weekly": 14, "monthly": 100, "quarterly": 220, "annual": 750}


@dataclass(frozen=True)
class Distance:
    series_id: str
    threshold: float  # as given, in threshold units
    level: float  # latest readable value, in threshold units
    level_obs_date: str
    level_age_days: int
    difference: float  # threshold - level
    log_ratio: Optional[float]
    days_to_deadline: int
    sigma_daily: Optional[float]
    n_returns: int
    sigma_units: Optional[float]


def series_entry(series_id: str, mapping: Optional[dict] = None) -> dict:
    """The registry entry of a series, or of the series it is derived from."""
    registry = (mapping or load_mapping())["series"]
    return registry.get(series_id) or registry[series_id.rpartition(":")[0]]


def max_age_days(series_id: str, mapping: Optional[dict] = None) -> int:
    entry = series_entry(series_id, mapping)
    return USABLE_AGE_DAYS[entry.get("freq") or ("monthly" if entry["kind"] == "release" else "daily")]


def usable(view: FeedView, series_id: str, mapping: Optional[dict] = None) -> Optional[FeedRow]:
    """The latest readable value if it is recent enough for the series' frequency, else ``None``."""
    row = view.latest(series_id)
    if row is None or view.age_days(row) > max_age_days(series_id, mapping):
        return None
    return row


def realised_vol(rows: Sequence[FeedRow], min_returns: int = MIN_RETURNS) -> tuple[Optional[float], int]:
    """(volatility per sqrt calendar day, number of returns). Rows ascend by observation date."""
    total, days, n = 0.0, 0, 0
    for a, b in zip(rows, rows[1:]):
        if a.value <= 0 or b.value <= 0:
            continue
        gap = (date.fromisoformat(b.obs_date) - date.fromisoformat(a.obs_date)).days
        total += math.log(b.value / a.value) ** 2
        days += gap
        n += 1
    if n < min_returns or days <= 0:
        return None, n
    return math.sqrt(total / days), n


def threshold_distances(view: FeedView, series_id: str, thresholds: Sequence[float], deadline: str, *,
                        scale: float = 1.0, price_like: bool = True, max_age_days: Optional[int] = 7,
                        window_days: int = WINDOW_DAYS, min_returns: int = MIN_RETURNS) -> Optional[list[Distance]]:
    """One :class:`Distance` per threshold, or ``None`` without a fresh enough level or with a passed deadline.

    ``deadline`` is the stated deadline date (as in context v4: days = deadline - as-of date, at least 1).
    ``scale`` is threshold units per series unit (payrolls thresholds count persons, the series thousands).
    """
    row = view.latest(series_id)
    if row is None:
        return None
    age = view.age_days(row)
    if max_age_days is not None and age > max_age_days:
        return None
    days = (date.fromisoformat(deadline) - datetime.fromtimestamp(view.as_of, timezone.utc).date()).days
    if days < 0:
        return None
    days = max(days, 1)
    sigma, n = (realised_vol(view.history(series_id, window_days), min_returns) if price_like else (None, 0))
    level = row.value * scale
    out = []
    for k in thresholds:
        ratio = math.log(k / level) if k > 0 and level > 0 else None
        units = ratio / (sigma * math.sqrt(days)) if ratio is not None and sigma else None
        out.append(Distance(series_id, float(k), level, row.obs_date, age, k - level, ratio, days, sigma, n, units))
    return out


def ladder_distances(view: FeedView, underlying: Underlying, thresholds: Sequence[float], deadline: str,
                     mapping: Optional[dict] = None) -> Optional[list[Distance]]:
    """Distances for a classified target: series, unit scale and freshness limit come from the mapping."""
    series = underlying.ladder_series
    if series is None:
        return None
    mapping = mapping or load_mapping()
    # derived series (changes and year-on-year rates) have no log-return volatility
    price_like = series in mapping["series"] and mapping["series"][series]["price_like"]
    return threshold_distances(view, series, thresholds, deadline, scale=underlying.ladder_scale,
                               price_like=price_like, max_age_days=max_age_days(series, mapping))
