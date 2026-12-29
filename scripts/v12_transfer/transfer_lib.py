"""Pure helpers of the v1.2-vs-v1.1 Kalshi transfer feasibility check (Prompt 33). No I/O, no database, no truth.

* ``spec_family`` / ``spec_report``: what a heuristic spec is (v1.1 spec, or the v1.2 ``ensemble`` wrapper around it).
* ``tally``: counts of spec families by stratum and by Kalshi structure class.
* ``round_robin``: the G3 builder's event-balanced draw (visit events in a seeded order, one unused market-day per
  event per round), on counts of market-days instead of the days themselves.
* ``allocation``: equal strata, q = min(800, smallest stratum supply) as in G3_PREREG section 4.2.
* ``threshold`` / ``power_rows``: the G3 power method (1.13 x MDE, ``g3_min_n.py``): half-width =
  1.96 SD / sqrt(N) sqrt(1 + (m_eff - 1) rho), MDE = 2.8016 SE, x 1.13 for the percentile bootstrap.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from statistics import NormalDist

import numpy as np

BOOT_FACTOR = 1.13
ALPHA = 0.05  # one arm: lower bound of the 95% CI > 0 at 80% power
Z = NormalDist().inv_cdf
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
V12_LAMBDA = {"ladder": 0.85, "siblings": 0.50, "isolated": 0.15, "hidden-event": 0.15}
V12_B = {"ladder": 0.254768, "siblings": 0.249139, "isolated": 0.163064, "hidden-event": 0.254601}


# ------------------------------------------------------------------ specs
def spec_family(spec: dict | None) -> str:
    """The v1.1 family of ``spec``. A v1.2 spec is ``ensemble([v1.1 spec, prior b_s], [lambda, 1 - lambda])``."""
    if not spec:
        return "none"
    if spec.get("family") == "ensemble":
        first = (spec.get("components") or [{}])[0]
        return first.get("family", "none")
    return spec.get("family", "none")


def is_v12_wrapper(spec: dict | None, stratum: str) -> bool:
    """True if ``spec`` is exactly the frozen wrapper for ``stratum`` (two components, the second a prior b_s, weights
    lambda_s and 1 - lambda_s)."""
    if not spec or spec.get("family") != "ensemble":
        return False
    comps, w = spec.get("components") or [], spec.get("weights") or []
    if len(comps) != 2 or len(w) != 2 or comps[1].get("family") != "prior":
        return False
    lam, b = V12_LAMBDA[stratum], V12_B[stratum]
    total = float(w[0]) + float(w[1])
    return abs(float(w[0]) / total - lam) < 1e-9 and abs(float(comps[1].get("p")) - b) < 1e-6


def tally(rows: list[dict]) -> dict:
    """``rows``: dicts with stratum, structure_class, v11_family, v12_family, v11_fallback, v12_fallback. Counts of
    each cell and the shares the feasibility reading needs."""
    out: dict = {"n": len(rows)}
    for arm in ("v11", "v12"):
        out[f"{arm}_fallback"] = sum(bool(r[f"{arm}_fallback"]) for r in rows)
        out[f"{arm}_family"] = dict(sorted(Counter(r[f"{arm}_family"] for r in rows).items()))
    out["by_stratum"] = {}
    for s in STRATA:
        sub = [r for r in rows if r["stratum"] == s]
        out["by_stratum"][s] = {
            "n": len(sub),
            "v11_family": dict(sorted(Counter(r["v11_family"] for r in sub).items())),
            "v11_fallback": sum(bool(r["v11_fallback"]) for r in sub),
            "v12_fallback": sum(bool(r["v12_fallback"]) for r in sub)}
    classes = sorted({r["structure_class"] for r in rows})
    out["by_structure_class"] = {
        c: {"n": sum(r["structure_class"] == c for r in rows),
            "v11_family": dict(sorted(Counter(r["v11_family"] for r in rows if r["structure_class"] == c).items()))}
        for c in classes}
    out["stratum_x_structure_family"] = {
        f"{s}|{c}": dict(sorted(Counter(r["v11_family"] for r in rows
                                        if r["stratum"] == s and r["structure_class"] == c).items()))
        for s in STRATA for c in classes if any(r["stratum"] == s and r["structure_class"] == c for r in rows)}
    return out


# ------------------------------------------------------------------ the G3 draw, on counts
def round_robin(days_by_event: dict, quota: int, seed: int, tag: str = "") -> dict:
    """{event: tasks drawn}. Events are visited in a seeded random order; each round takes one unused market-day from
    every event that still has one, until ``quota`` tasks or no supply (G3_PREREG section 4.3, item 2). Only the
    counts matter for sizes, so days are not identified."""
    left = {e: int(n) for e, n in days_by_event.items() if n > 0}
    order = sorted(left)
    random.Random(f"{seed}|{tag}").shuffle(order)
    got: dict = defaultdict(int)
    total = 0
    while total < quota and any(left[e] > 0 for e in order):
        for e in order:
            if left[e] > 0 and total < quota:
                left[e] -= 1
                got[e] += 1
                total += 1
    return dict(got)


def allocation(supply: dict, seed: int, cap: int = 800) -> dict:
    """``supply``: {stratum: {event: market-days}}. Equal strata, q = min(cap, smallest stratum supply), N = 4 q
    (G3_PREREG 4.2). Returns {"q", "N", "E", "sizes": {stratum: [tasks per event]}, "event_sizes": [all events]}."""
    totals = {s: sum(supply.get(s, {}).values()) for s in STRATA}
    q = min(cap, min(totals.values()))
    per: dict = {s: round_robin(supply.get(s, {}), q, seed, s) for s in STRATA}
    events: Counter = Counter()
    for s in STRATA:
        events.update(per[s])
    return {"q": q, "N": sum(sum(v.values()) for v in per.values()), "E": len(events),
            "stratum_supply": totals, "sizes": {s: sorted(per[s].values(), reverse=True) for s in STRATA},
            "event_sizes": sorted(events.values(), reverse=True)}


# ------------------------------------------------------------------ power (the g3_min_n.py method)
def analytic_hw(sd: float, rho: float, sizes) -> float:
    s = np.asarray(sizes, float)
    n = s.sum()
    m_eff = (s ** 2).sum() / n
    return float(1.96 * sd / np.sqrt(n) * np.sqrt(max(0.0, 1 + (m_eff - 1) * rho)))


def mde(hw: float, alpha: float = ALPHA) -> float:
    return (Z(1 - alpha / 2) + Z(0.8)) * hw / 1.96


def threshold(sd: float, rho: float, sizes) -> float:
    """1.13 x MDE: the smallest true gain H1 detects with 80% power through the percentile bootstrap."""
    return BOOT_FACTOR * mde(analytic_hw(sd, rho, sizes))


def power_at(gain: float, sd: float, rho: float, sizes) -> float:
    """P(lower 95% bound > 0) for a true mean ``gain``, normal approximation, bootstrap widening 1.13 applied to
    the half-width."""
    se = BOOT_FACTOR * analytic_hw(sd, rho, sizes) / 1.96
    return float(NormalDist().cdf(gain / se - Z(1 - ALPHA / 2))) if se > 0 else 1.0


def sizes_of_tasks(tasks: list[dict]) -> list[int]:
    return sorted(Counter(t["meta"]["event"] for t in tasks).values(), reverse=True)


def power_rows(scenarios: dict, dispersions: dict, gains=(0.026, 0.05, 0.079)) -> dict:
    """{scenario: {dispersion: {"threshold": 1.13 x MDE, "power": {gain: P}}}}.

    ``scenarios``: name -> list of tasks per event. ``dispersions``: name -> (SD of d, rho_boot)."""
    out: dict = {}
    for sname, sizes in scenarios.items():
        out[sname] = {"N": int(sum(sizes)), "E": len(sizes),
                      "m_eff": float((np.asarray(sizes, float) ** 2).sum() / max(sum(sizes), 1))}
        for dname, (sd, rho) in dispersions.items():
            out[sname][dname] = {"threshold": threshold(sd, rho, sizes),
                                 "power": {str(g): power_at(g, sd, rho, sizes) for g in gains}}
    return out


def min_n_events(sd: float, rho: float, e: int, target: float = 0.07, step: int = 4, n_max: int = 20000):
    """Smallest N (multiple of 4) with 1.13 x MDE < target, N spread equally over e events (``g3_min_n.min_n``)."""
    for n in range(step, n_max + 1, step):
        k = min(e, n)
        sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
        if threshold(sd, rho, sizes) < target:
            return n
    return None
