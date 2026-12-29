"""Risk-neutral distributions from option prices (Breeden–Litzenberger).

For European calls C(K) on a forward F with discount factor D = e^{-rT}:

    Q(S_T > K) = -(1/D) dC/dK          (digital = call spread limit)
    q(K)       =  (1/D) d²C/dK²        (density)

Raw option quotes are noisy and sparse, so we never differentiate them
directly. We fit a smooth implied-volatility smile in log-moneyness
(quadratic by default, which is arbitrage-free for modest skew), reprice
calls on a dense grid with Black-76, and differentiate the smooth curve.

Output is the *risk-neutral* (Q) distribution. Real-world (P) tail
probabilities are typically lower for crash states because investors pay a
premium for downside protection. The engine therefore reports Q-derived
numbers as an input interval and records the measure explicitly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = ["black76_call", "black76_put", "implied_vol", "RiskNeutralDistribution", "fit_risk_neutral"]


def black76_call(F: float, K, T: float, r: float, sigma) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    D = math.exp(-r * T)
    sT = sigma * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sT**2) / sT
    d2 = d1 - sT
    return D * (F * norm.cdf(d1) - K * norm.cdf(d2))


def black76_put(F: float, K, T: float, r: float, sigma) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    return black76_call(F, K, T, r, sigma) - math.exp(-r * T) * (F - K)


def implied_vol(price: float, F: float, K: float, T: float, r: float, call: bool = True) -> float:
    f = black76_call if call else black76_put
    intrinsic = math.exp(-r * T) * max(0.0, (F - K) if call else (K - F))
    if price <= intrinsic + 1e-12:
        raise ValueError("Price at or below intrinsic value")
    return brentq(lambda s: float(f(F, K, T, r, s)) - price, 1e-4, 5.0, xtol=1e-10)


@dataclass
class RiskNeutralDistribution:
    grid: np.ndarray
    cdf_values: np.ndarray
    pdf_values: np.ndarray
    forward: float
    T: float
    smile: Callable[[np.ndarray], np.ndarray]

    def cdf(self, x) -> np.ndarray:
        return np.interp(x, self.grid, self.cdf_values, left=0.0, right=1.0)

    def prob_below(self, x: float) -> float:
        return float(self.cdf(x))

    def prob_above(self, x: float) -> float:
        return 1.0 - float(self.cdf(x))

    def quantile(self, u: float) -> float:
        return float(np.interp(u, self.cdf_values, self.grid))

    def expectation(self, g: Callable[[np.ndarray], np.ndarray]) -> float:
        w = np.diff(self.cdf_values)
        mids = 0.5 * (self.grid[1:] + self.grid[:-1])
        return float(np.sum(w * g(mids)) / max(np.sum(w), 1e-12))

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return np.interp(rng.uniform(size=n), self.cdf_values, self.grid)


def fit_risk_neutral(
    F: float,
    T: float,
    r: float,
    strikes: Sequence[float],
    vols: Optional[Sequence[float]] = None,
    call_prices: Optional[Sequence[float]] = None,
    degree: int = 2,
    grid_size: int = 4001,
    grid_width: float = 6.0,
) -> RiskNeutralDistribution:
    """Fit a smile and return the implied risk-neutral distribution of S_T."""
    K = np.asarray(strikes, dtype=float)
    if vols is None:
        if call_prices is None:
            raise ValueError("Provide vols or call_prices")
        vols = [implied_vol(c, F, k, T, r) for c, k in zip(call_prices, K)]
    v = np.asarray(vols, dtype=float)
    x = np.log(K / F)
    deg = min(degree, len(K) - 1)
    coef = np.polyfit(x, v, deg)
    vmin = max(0.01, float(v.min()) * 0.5)

    def smile(k):
        xx = np.log(np.asarray(k, dtype=float) / F)
        xx = np.clip(xx, x.min() - 0.5, x.max() + 0.5)  # flat-ish extrapolation
        return np.maximum(np.polyval(coef, xx), vmin)

    s_atm = float(smile(F))
    sT = s_atm * math.sqrt(T)
    lo, hi = F * math.exp(-grid_width * sT), F * math.exp(grid_width * sT)
    grid = np.linspace(lo, hi, grid_size)
    C = black76_call(F, grid, T, r, smile(grid))
    D = math.exp(-r * T)
    dC = np.gradient(C, grid)
    cdf = np.clip(1.0 + dC / D, 0.0, 1.0)
    cdf = np.maximum.accumulate(cdf)  # enforce monotone CDF
    pdf = np.gradient(cdf, grid)
    return RiskNeutralDistribution(grid, cdf, np.maximum(pdf, 0.0), F, T, smile)
