import math

import numpy as np
import pytest
from scipy.stats import norm

from implied.pricing import (
    LogitRecalibrator, MeetingDistribution, Quote, black76_call, carry_band, convolve_meetings,
    fit_risk_neutral, horizon_bucket, implied_vol, meeting_distribution, quote_to_interval, sigmoid,
)


def test_carry_band_values():
    lo, hi = carry_band(0.02, 0.02, 0.04, 2.0)
    assert lo == 0.0 and hi == pytest.approx(0.02 * math.exp(0.08))
    lo, hi = carry_band(0.5, 0.5, 0.0, 5.0)
    assert (lo, hi) == pytest.approx((0.5, 0.5))
    lo, hi = carry_band(0.95, 0.95, 0.04, 1.0)
    assert lo == pytest.approx(1 - 0.05 * math.exp(0.04))
    assert hi == pytest.approx(0.95 * math.exp(0.04))


def test_quote_to_interval_contains_book_and_widens_for_thin_markets():
    thick = quote_to_interval(Quote(bid=0.40, ask=0.42, volume=1e6))
    thin = quote_to_interval(Quote(bid=0.40, ask=0.42, volume=100))
    assert thick.lo <= 0.40 and thick.hi >= 0.42
    assert thin.width > thick.width
    last_only = quote_to_interval(Quote(last=0.3))
    assert last_only.lo == pytest.approx(0.25) and last_only.hi == pytest.approx(0.35)
    with pytest.raises(ValueError):
        quote_to_interval(Quote())


def test_recalibration_recovers_parameters():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.03, 0.97, size=20000)
    a_true, b_true = -0.2, 1.4
    y = rng.uniform(size=p.size) < sigmoid(a_true + b_true * np.log(p / (1 - p)))
    rc = LogitRecalibrator().fit(p, y.astype(int))
    a, b = rc.global_params
    assert a == pytest.approx(a_true, abs=0.08) and b == pytest.approx(b_true, abs=0.08)
    assert not rc.is_identity()
    assert LogitRecalibrator().is_identity()


def test_grouped_recalibration_shrinks_small_groups():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, size=4000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    groups = ["big"] * 3900 + ["small"] * 100
    rc = LogitRecalibrator(shrinkage_k=200).fit(p, y, groups, min_group=30)
    assert "small" in rc.group_params
    a_s, b_s = rc.params("small")
    a_raw, b_raw = rc.group_params["small"]
    ga, gb = rc.global_params
    assert abs(b_s - gb) <= abs(b_raw - gb) + 1e-12


def test_horizon_bucket():
    assert horizon_bucket(0.01) == "<1h" and horizon_bucket(3) == "<1w" and horizon_bucket(400) == ">=6m"


def test_fedwatch_matches_cme_example():
    d = meeting_distribution(avg_rate=100 - 97.4475, days_before=21, days_after=9, end_rate=100 - 96.94)
    assert d.start_rate == pytest.approx(2.335, abs=1e-9)
    assert d.expected_change == pytest.approx(0.725, abs=1e-9)
    assert d.probs[50] == pytest.approx(0.10, abs=1e-9) and d.probs[75] == pytest.approx(0.90, abs=1e-9)
    nov = MeetingDistribution(0, 0, 0, {50: 0.8143, 75: 0.1857})
    tree = convolve_meetings([d, nov])
    assert tree[100] == pytest.approx(0.0814, abs=1e-4)
    assert tree[125] == pytest.approx(0.7514, abs=1e-4)
    assert tree[150] == pytest.approx(0.1671, abs=1e-4)
    assert sum(tree.values()) == pytest.approx(1.0)


def test_fedwatch_start_rate_branch_and_cuts():
    d = meeting_distribution(avg_rate=4.20, days_before=15, days_after=15, start_rate=4.33)
    assert d.p_cut() == pytest.approx(1.0) and d.end_rate < 4.33
    with pytest.raises(ValueError):
        meeting_distribution(4.0, 10, 20)


def test_breeden_litzenberger_recovers_lognormal():
    F, T, r, s = 70.0, 0.4, 0.04, 0.32
    rn = fit_risk_neutral(F, T, r, [50, 60, 70, 80, 90], vols=[s] * 5)
    sT = s * math.sqrt(T)
    for K in (35, 55, 70, 90):
        d2 = (math.log(F / K) - 0.5 * sT ** 2) / sT
        assert rn.prob_below(K) == pytest.approx(norm.cdf(-d2), abs=2e-4)
    assert rn.expectation(lambda x: x) == pytest.approx(F, rel=2e-3)


def test_implied_vol_roundtrip_and_skew_monotone_cdf():
    c = float(black76_call(100, 90, 0.5, 0.03, 0.25))
    assert implied_vol(c, 100, 90, 0.5, 0.03) == pytest.approx(0.25, abs=1e-8)
    rn = fit_risk_neutral(100, 0.5, 0.03, [70, 85, 100, 115, 130], vols=[0.42, 0.33, 0.27, 0.25, 0.26])
    assert np.all(np.diff(rn.cdf_values) >= -1e-12)
    flat = fit_risk_neutral(100, 0.5, 0.03, [70, 85, 100, 115, 130], vols=[0.27] * 5)
    assert rn.prob_below(70) > flat.prob_below(70)  # put skew fattens the left tail
