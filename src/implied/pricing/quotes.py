"""From quotes to probability intervals.

A market price is not a probability. This module turns a quote into an
interval [lo, hi] that honestly reflects four separate frictions:

1. **Spread and fees**: the bid–ask band (plus taker fees) is a no-trade zone.
2. **Carry / cost of capital**: holding a contract ties up collateral until
   resolution, so long-dated prices can sit away from the true probability
   without anyone being able to profit (see :func:`carry_band`).
3. **Thin liquidity and staleness**: wider intervals for low-volume or stale
   quotes.
4. **Calibration**: systematic biases (favourite–longshot, domain/horizon
   effects) handled separately in :mod:`implied.pricing.calibration`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

__all__ = ["Quote", "ProbInterval", "carry_band", "quote_to_interval"]


@dataclass
class Quote:
    """Top-of-book for the YES side of a binary contract, prices in [0, 1]."""

    bid: Optional[float] = None
    ask: Optional[float] = None
    last: Optional[float] = None
    volume: Optional[float] = None  # contracts or USD; used only relatively
    age_hours: float = 0.0  # time since last update/trade

    def mid(self) -> Optional[float]:
        if self.bid is not None and self.ask is not None and self.ask >= self.bid:
            return 0.5 * (self.bid + self.ask)
        return self.last


@dataclass
class ProbInterval:
    lo: float
    mid: float
    hi: float
    notes: tuple = ()

    def __post_init__(self) -> None:
        self.lo = min(max(self.lo, 0.0), 1.0)
        self.hi = min(max(self.hi, 0.0), 1.0)
        self.mid = min(max(self.mid, self.lo), self.hi)

    @property
    def width(self) -> float:
        return self.hi - self.lo


def carry_band(bid: float, ask: float, r: float, T: float, fee: float = 0.0) -> tuple[float, float]:
    """Range of true probabilities consistent with a quote once capital costs are included.

    A trader who buys YES at the ask ``a`` (plus fee ``f``) receives 1 at time T
    if the event happens. With an annual opportunity cost ``r`` (continuous), buying
    is worthwhile only if P / (a + f) > e^{rT}. So an informed trader would have
    pushed the ask up unless P <= (a + f) e^{rT}. Symmetrically, buying NO at
    (1 - b) + f requires (1 - P) / (1 - b + f) > e^{rT}, so P >= 1 - (1 - b + f) e^{rT}.

    Returns (lower, upper), clipped to [0, 1].

    Example: a 2c longshot two years out with r = 4%: the band is roughly [0, 2.2%],
    so the market cannot distinguish "impossible" from "2%".
    """
    if T < 0 or r < -0.5:
        raise ValueError("T must be >= 0 and r sensible")
    g = math.exp(r * T)
    upper = (ask + fee) * g
    lower = 1.0 - (1.0 - bid + fee) * g
    return max(0.0, lower), min(1.0, upper)


def quote_to_interval(
    q: Quote,
    r: float = 0.0,
    T: float = 0.0,
    fee: float = 0.0,
    min_halfwidth: float = 0.005,
    reference_volume: float = 10_000.0,
    stale_halflife_hours: float = 72.0,
) -> ProbInterval:
    """Convert a quote into a probability interval.

    * Base band: [bid, ask] widened by fees and the carry band.
    * Liquidity: the half-width is inflated by sqrt(reference_volume / volume)
      (capped at 4x) when volume is below the reference.
    * Staleness: inflated by 2^(age / halflife).
    * Missing book: falls back to last trade with a 5c half-width.
    """
    notes = []
    mid = q.mid()
    if mid is None:
        raise ValueError("Quote has neither a two-sided book nor a last price")
    if q.bid is None or q.ask is None or q.ask < q.bid:
        bid, ask = max(0.0, mid - 0.05), min(1.0, mid + 0.05)
        notes.append("no two-sided book; ±5c around last")
    else:
        bid, ask = q.bid, q.ask
    lo, hi = carry_band(bid, ask, r, T, fee)
    lo, hi = min(lo, bid), max(hi, ask)
    half = max(min_halfwidth, 0.5 * (hi - lo))
    centre = 0.5 * (lo + hi)
    infl = 1.0
    if q.volume is not None and q.volume < reference_volume:
        infl *= min(4.0, math.sqrt(reference_volume / max(q.volume, 1.0)))
        notes.append(f"thin volume (x{infl:.2f})")
    if q.age_hours > 0:
        s = 2 ** (q.age_hours / stale_halflife_hours)
        infl *= min(4.0, s)
        if s > 1.05:
            notes.append(f"stale {q.age_hours:.0f}h")
    half *= infl
    if r * T > 0 and (hi - lo) > (ask - bid) + 1e-12:
        notes.append(f"carry band r={r:.3f}, T={T:.2f}y")
    return ProbInterval(centre - half, mid, centre + half, tuple(notes))
