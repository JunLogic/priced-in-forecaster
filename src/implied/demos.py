"""The worked examples from the specification, computed by the library.

Run:  implied demo   (or python examples/worked_examples.py [--json out.json])

All market quotes below are ILLUSTRATIVE placeholders chosen to demonstrate the
mathematics. They are not live prices. The FedWatch example reproduces CME's
own published worked example so the implementation can be checked against it.
"""

from __future__ import annotations

import math

from .inference import Dependence, Driver, StructuralModel, structural_estimate
from .logic import (
    PricedEvent,
    WorldSpace,
    check_coherence,
    exact_decomposition,
    maxent_estimate,
    probability_bounds,
)
from .pricing import (
    MeetingDistribution,
    Quote,
    carry_band,
    convolve_meetings,
    fit_risk_neutral,
    meeting_distribution,
    quote_to_interval,
)


SAMPLES: dict = {}  # filled by the structural examples; used for figures


def example_wilson() -> dict:
    """Exact decomposition, and why it only bounds the question actually asked."""
    # W: Coalition forms government after the 2026 Victorian election
    # P: Jess Wilson becomes Premier after that election
    # L: Wilson ceases to be Liberal leader before polling day
    # R: Wilson resigns (voluntarily) before the result is known
    constraints = ["P -> W", "L -> ~P", "R -> L"]
    space = WorldSpace(["W", "P", "L", "R"], constraints)
    qW = quote_to_interval(Quote(bid=0.38, ask=0.40, volume=50_000))
    qP = quote_to_interval(Quote(bid=0.34, ask=0.36, volume=20_000))
    qL = quote_to_interval(Quote(bid=0.05, ask=0.07, volume=5_000))
    ev = [
        PricedEvent("W", qW.lo, qW.hi, qW.mid, "W"),
        PricedEvent("P", qP.lo, qP.hi, qP.mid, "P"),
        PricedEvent("L", qL.lo, qL.hi, qL.mid, "L"),
    ]
    out = {"intervals": {e.name: (round(e.lo, 4), round(e.mid, 4), round(e.hi, 4)) for e in ev}}
    proxy = "W & ~P"
    dec = exact_decomposition(space, ev, proxy)
    out["proxy_decomposition"] = str(dec)
    out["proxy_point"] = round(dec.value({e.name: e.mid for e in ev}), 4)
    out["proxy_interval_linear"] = tuple(round(x, 4) for x in dec.interval(ev))
    b = probability_bounds(space, ev, proxy)
    out["proxy_bounds_lp"] = (round(b.lower, 4), round(b.upper, 4))
    target = "R & W"
    out["target_decomposition"] = str(exact_decomposition(space, ev, target))
    bt = probability_bounds(space, ev, target)
    out["target_bounds"] = (round(bt.lower, 4), round(bt.upper, 4))
    out["target_maxent"] = round(maxent_estimate(space, ev, target)[0], 4)
    return out


def example_fed() -> dict:
    """CME FedWatch published worked example (September 2022 meeting)."""
    sept = meeting_distribution(avg_rate=100 - 97.4475, days_before=21, days_after=9, end_rate=100 - 96.94)
    # The CME article's November node is 50bp: 0.8143, 75bp: 0.1857; reproduce the tree with it.
    nov = MeetingDistribution(sept.end_rate, sept.end_rate + 0.5464, 0.5464, {50: 0.8143, 75: 0.1857})
    tree = convolve_meetings([sept, nov])
    return {
        "start_rate": round(sept.start_rate, 4),
        "expected_change_pp": round(sept.expected_change, 4),
        "sept_probs": {k: round(v, 4) for k, v in sept.probs.items()},
        "cumulative": {k: round(v, 4) for k, v in tree.items()},
    }


def example_aramco(n_samples: int = 600) -> dict:
    """Options-implied oil distribution + an event market + a structural mapping."""
    F, T, r = 70.0, 0.45, 0.04  # illustrative Brent forward, years to quarter end, rate
    strikes = [45, 55, 65, 70, 75, 85, 95]
    vols = [0.46, 0.40, 0.345, 0.33, 0.32, 0.315, 0.32]  # illustrative skewed smile
    rn = fit_risk_neutral(F, T, r, strikes, vols=vols)
    breakeven = 35.0  # ILLUSTRATIVE placeholder, to be calibrated from filings
    q_low = rn.prob_below(breakeven)
    # Q-measure downside probabilities usually exceed real-world ones: use [q/3, q] as the interval.
    o_lo, o_hi = q_low / 3, q_low
    space = WorldSpace(["O", "H", "L"])
    ev = [
        PricedEvent("O", o_lo, o_hi, math.sqrt(o_lo * o_hi), "O: Brent < breakeven (options)"),
        PricedEvent("H", 0.02, 0.05, 0.03, "H: Hormuz closure (event market)"),
    ]
    model = StructuralModel(
        target="L",
        baseline=math.log(0.002 / 0.998),  # loss with neither shock: accounting/impairment risk
        baseline_sd=0.8,
        drivers=[Driver("O", effect=6.0, effect_sd=1.0), Driver("H", effect=3.5, effect_sd=1.0)],
        dependence=[Dependence("O", "H", -0.3)],  # a closure makes low oil prices less likely
    )
    res = structural_estimate(space, ev, model, n_samples=n_samples, seed=1)
    SAMPLES["aramco"] = res
    return {
        "q_prob_below_breakeven": round(q_low, 5),
        "q_median_brent": round(rn.quantile(0.5), 2),
        "result": res.summary(),
        "quantiles": {str(k): round(v, 5) for k, v in res.quantiles.items()},
        "variance_share": {k: round(v, 3) for k, v in res.variance_share.items()},
        "sensitivities": {k: round(v, 3) for k, v in res.sensitivities.items()},
    }


def example_taiwan(n_samples: int = 600) -> dict:
    """Operationalised target with logical and structural parts; overrides."""
    # T: by 2030, no PRC invasion or blockade AND Taiwan sustains >=3% GDP defence spending
    #    AND no US combat deployment was needed (a resolvable proxy for 'deters on its own').
    # I: PRC invasion before 2030;  B: PRC blockade before 2030;
    # S: Taiwan defence budget >= 3% GDP in 2027;  U: US combat deployment to defend Taiwan before 2030.
    space = WorldSpace(["T", "I", "B", "S", "U"], ["T -> (~I & ~B & ~U)"])
    ev = [
        PricedEvent("I", 0.05, 0.10, 0.07, "I"),
        PricedEvent("B", 0.08, 0.15, 0.11, "B"),
        PricedEvent("S", 0.40, 0.65, 0.52, "S"),
        PricedEvent("U", 0.04, 0.10, 0.06, "U"),
    ]
    model = StructuralModel(
        target="T",
        baseline=math.log(0.25 / 0.75),
        baseline_sd=0.7,
        drivers=[Driver("S", 1.6, 0.6), Driver("I", -6, 1), Driver("B", -6, 1), Driver("U", -6, 1)],
        dependence=[Dependence("I", "B", 0.6), Dependence("I", "U", 0.7), Dependence("B", "U", 0.5)],
    )
    res = structural_estimate(space, ev, model, n_samples=n_samples, seed=2)
    res_override = structural_estimate(space, ev, model, n_samples=n_samples, seed=2, overrides={"B": 0.25})
    SAMPLES["taiwan"], SAMPLES["taiwan_override"] = res, res_override
    return {
        "bounds": (round(res.bounds.lower, 4), round(res.bounds.upper, 4)),
        "result": res.summary(),
        "quantiles": {str(k): round(v, 4) for k, v in res.quantiles.items()},
        "variance_share": {k: round(v, 3) for k, v in res.variance_share.items()},
        "sensitivities": {k: round(v, 3) for k, v in res.sensitivities.items()},
        "override_B_0.25": res_override.summary(),
    }


def example_coherence() -> dict:
    """An incoherent multi-candidate market: detection and minimal repair."""
    names = ["A", "B", "C", "D"]
    space = WorldSpace(names, ["exactly_one(A, B, C, D)"])
    asks = {"A": 0.47, "B": 0.33, "C": 0.12, "D": 0.04}
    bids = {"A": 0.45, "B": 0.31, "C": 0.10, "D": 0.02}
    ev_ask = [PricedEvent.point(n, asks[n]) for n in names]
    ev_bid = [PricedEvent.point(n, bids[n]) for n in names]
    ev_band = [PricedEvent(n, bids[n], asks[n], name=n) for n in names]
    return {
        "sum_asks": round(sum(asks.values()), 3),
        "sum_bids": round(sum(bids.values()), 3),
        "violation_at_asks": round(check_coherence(space, ev_ask).violation, 4),
        "violation_at_bids": round(check_coherence(space, ev_bid).violation, 4),
        "violation_band": round(check_coherence(space, ev_band).violation, 4),
        "bounds_A_or_B": tuple(round(x, 4) for x in (probability_bounds(space, ev_band, "A | B").lower,
                                                     probability_bounds(space, ev_band, "A | B").upper)),
    }


def example_carry() -> dict:
    return {
        "2c, 2y, r=4%": tuple(round(x, 4) for x in carry_band(0.02, 0.02, 0.04, 2.0)),
        "50c, 2y, r=4%": tuple(round(x, 4) for x in carry_band(0.50, 0.50, 0.04, 2.0)),
        "95c, 1y, r=4%": tuple(round(x, 4) for x in carry_band(0.95, 0.95, 0.04, 1.0)),
        "2c, 1w, r=4%": tuple(round(x, 4) for x in carry_band(0.02, 0.02, 0.04, 7 / 365)),
    }


def run_all(samples: int = 600) -> dict:
    return {
        "wilson": example_wilson(),
        "fed": example_fed(),
        "aramco": example_aramco(samples),
        "taiwan": example_taiwan(samples),
        "coherence": example_coherence(),
        "carry": example_carry(),
    }


def print_results(results: dict) -> None:
    for k, v in results.items():
        print(f"\n=== {k} ===")
        for kk, vv in v.items():
            print(f"  {kk}: {vv}")
