"""Policy-rate move probabilities from 30-day Fed Funds futures (CME FedWatch method).

Steps (CME Group, "Understanding the CME Group FedWatch Tool Methodology"):

1. Implied average EFFR for contract month T:  avg_T = 100 - futures_price_T.
2. In a month without a meeting the average equals the start and end rate,
   which anchors adjacent meeting months.
3. In a meeting month with N days before and M days after the decision,
   avg = (N/(N+M)) * start + (M/(N+M)) * end, solved for whichever of start
   or end is unknown.
4. The expected change (end - start) in 25bp units is split between the two
   adjacent integer moves: P(k steps) = 1 - f, P(k+1 steps) = f.
5. Multi-meeting paths are combined by convolving per-meeting distributions.

These are *risk-neutral, model-based* probabilities: they assume moves in 25bp
multiples and ignore term premia and the EFFR–target spread, so treat them as
an input interval, not ground truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

__all__ = ["implied_rate", "MeetingDistribution", "meeting_distribution", "convolve_meetings"]


def implied_rate(futures_price: float) -> float:
    return 100.0 - futures_price


@dataclass
class MeetingDistribution:
    start_rate: float
    end_rate: float
    expected_change: float  # percentage points
    probs: dict  # move in basis points -> probability

    def p_hike(self) -> float:
        return sum(p for bp, p in self.probs.items() if bp > 0)

    def p_cut(self) -> float:
        return sum(p for bp, p in self.probs.items() if bp < 0)

    def p_hold(self) -> float:
        return self.probs.get(0, 0.0)


def meeting_distribution(
    avg_rate: float,
    days_before: int,
    days_after: int,
    start_rate: Optional[float] = None,
    end_rate: Optional[float] = None,
    step: float = 0.25,
) -> MeetingDistribution:
    """Move distribution for one meeting. Supply exactly one of start_rate / end_rate."""
    if (start_rate is None) == (end_rate is None):
        raise ValueError("Supply exactly one of start_rate or end_rate")
    n, m = days_before, days_after
    tot = n + m
    if n <= 0 or m <= 0:
        raise ValueError("days_before and days_after must be positive")
    if start_rate is None:
        start_rate = (avg_rate - (m / tot) * end_rate) / (n / tot)
    else:
        end_rate = (avg_rate - (n / tot) * start_rate) / (m / tot)
    change = end_rate - start_rate
    steps = change / step
    k = math.floor(steps + 1e-12)
    f = steps - k
    if f < 1e-9:
        probs = {int(round(k * step * 100)): 1.0}
    else:
        probs = {int(round(k * step * 100)): 1.0 - f, int(round((k + 1) * step * 100)): f}
    return MeetingDistribution(start_rate, end_rate, change, probs)


def convolve_meetings(meetings: Sequence[MeetingDistribution]) -> dict:
    """Distribution of the cumulative move (bp) across meetings."""
    dist = {0: 1.0}
    for mt in meetings:
        new: dict = {}
        for a, pa in dist.items():
            for b, pb in mt.probs.items():
                new[a + b] = new.get(a + b, 0.0) + pa * pb
        dist = new
    return dict(sorted(dist.items()))
