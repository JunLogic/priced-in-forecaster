"""Strata: liquid (the crowd price is a good label) and thin (where the method might add something).

Thresholds were set from one live pull of every open Kalshi market (12 Dec 2026 05:23 AEDT, D-48 core categories,
binary, with a D-49 price: 42,528 markets in 10,246 events). Observed: 62% of those markets have never traded;
volume quantiles p50 0, p75 224, p90 4,295, p95 15,788, p99 173,446 contracts; open interest p75 172, p90 1,967,
p95 6,276, p99 75,139; spread (both sides quoted) p10 1c, p25 4c, p50 5c, p75 9c. The smoke pull at 05:44 matched
(table in ``docs/method/BANK.md``); every ``method sample`` run writes the distribution of its own pull into its manifest.

* **liquid**: volume >= ``LIQUID_MIN_VOLUME`` (~p97), open interest >= ``LIQUID_MIN_OI`` (~p94), both sides quoted
  and spread <= ``LIQUID_MAX_SPREAD``. A 3c spread pins the mid to +-1.5c, far below the KL differences we score;
  open interest means money is at stake now, not only in the past. Hidden-price and stale-anchor labels come from
  this stratum.
* **thin**: traded at least ``THIN_MIN_VOLUME`` contracts (~p80; below that the "price" is a market maker's quote,
  not a crowd's) and thin on at least one measure: volume < ``THIN_MAX_VOLUME`` (~p95), open interest <
  ``THIN_MAX_OI``, spread > ``THIN_MIN_SPREAD`` or one side empty. Forecast mode (the design's target: thin markets)
  samples here.
* **middle** (neither) and **untraded** (volume < ``THIN_MIN_VOLUME``) are not sampled.

Every sampled market also needs a D-49 price in ``PRICE_BAND`` (as in the live log's target selection).
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

__all__ = ["LIQUID", "THIN", "MIDDLE", "UNTRADED", "NO_PRICE", "STRATA", "LIQUID_MIN_VOLUME", "LIQUID_MIN_OI",
           "LIQUID_MAX_SPREAD", "THIN_MIN_VOLUME", "THIN_MAX_VOLUME", "THIN_MAX_OI", "THIN_MIN_SPREAD", "PRICE_BAND",
           "QUANTILES", "thresholds", "stratum_of", "in_band", "distribution"]

LIQUID, THIN, MIDDLE, UNTRADED, NO_PRICE = "liquid", "thin", "middle", "untraded", "no_price"
STRATA = (LIQUID, THIN, MIDDLE, UNTRADED, NO_PRICE)

LIQUID_MIN_VOLUME = 50_000  # contracts traded since listing (Kalshi volume_fp)
LIQUID_MIN_OI = 5_000  # open interest, contracts (open_interest_fp)
LIQUID_MAX_SPREAD = 0.03  # yes ask - yes bid, dollars; both sides must be quoted
THIN_MIN_VOLUME = 1_000
THIN_MAX_VOLUME = 20_000
THIN_MAX_OI = 2_000
THIN_MIN_SPREAD = 0.05  # a spread strictly above this is thin
PRICE_BAND = (0.03, 0.97)
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def thresholds() -> dict:
    return {"LIQUID_MIN_VOLUME": LIQUID_MIN_VOLUME, "LIQUID_MIN_OI": LIQUID_MIN_OI,
            "LIQUID_MAX_SPREAD": LIQUID_MAX_SPREAD, "THIN_MIN_VOLUME": THIN_MIN_VOLUME,
            "THIN_MAX_VOLUME": THIN_MAX_VOLUME, "THIN_MAX_OI": THIN_MAX_OI, "THIN_MIN_SPREAD": THIN_MIN_SPREAD,
            "PRICE_BAND": list(PRICE_BAND)}


def _spread(row: dict) -> Optional[float]:
    s = row.get("spread")
    if s is not None:
        return float(s)
    bid, ask = row.get("bid"), row.get("ask")
    return None if bid is None or ask is None else round(float(ask) - float(bid), 6)


def stratum_of(row: dict) -> str:
    """One of ``STRATA`` for a market row (``price``, ``volume``, ``open_interest``, ``bid``/``ask`` or ``spread``)."""
    if row.get("price") is None:
        return NO_PRICE
    vol, oi, spread = float(row.get("volume") or 0), float(row.get("open_interest") or 0), _spread(row)
    if vol >= LIQUID_MIN_VOLUME and oi >= LIQUID_MIN_OI and spread is not None and spread <= LIQUID_MAX_SPREAD + 1e-9:
        return LIQUID
    if vol < THIN_MIN_VOLUME:
        return UNTRADED
    if vol < THIN_MAX_VOLUME or oi < THIN_MAX_OI or spread is None or spread > THIN_MIN_SPREAD + 1e-9:
        return THIN
    return MIDDLE


def in_band(row: dict) -> bool:
    p = row.get("price")
    return p is not None and PRICE_BAND[0] <= float(p) <= PRICE_BAND[1]


def _q(values: list) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "zero_frac": round(float((a == 0).mean()), 4),
            **{f"p{int(q * 100)}": round(float(np.quantile(a, q)), 4) for q in QUANTILES}}


def distribution(rows: Iterable[dict]) -> dict:
    """Quantiles of volume, open interest, 24 h volume and spread, and stratum counts (markets and events)."""
    rows = list(rows)
    spreads = [s for s in (_spread(r) for r in rows) if s is not None]
    counts: dict = {s: {"markets": 0, "events": set()} for s in STRATA}
    for r in rows:
        c = counts[stratum_of(r)]
        c["markets"] += 1
        c["events"].add(r.get("event_ticker"))
    return {"n_markets": len(rows), "n_events": len({r.get("event_ticker") for r in rows}),
            "volume": _q([float(r.get("volume") or 0) for r in rows]),
            "open_interest": _q([float(r.get("open_interest") or 0) for r in rows]),
            "volume_24h": _q([float(r.get("volume_24h") or 0) for r in rows]),
            "spread": {**_q(spreads), "both_sides_frac": round(len(spreads) / len(rows), 4) if rows else None},
            "strata": {s: {"markets": c["markets"], "events": len(c["events"])} for s, c in counts.items()},
            "thresholds": thresholds()}
