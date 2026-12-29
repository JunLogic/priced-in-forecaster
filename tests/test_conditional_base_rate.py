import math

import numpy as np
import pytest

from implied.forecaster.world import DAY
from implied.priors.conditional_base_rate import (
    FOLD_SEED, LAMBDA_GRID, N_FOLDS, ClassFeatures, CloseTimeObservation, blend_probability,
    class_table, conditional_predictions, cross_fitted_blend, event_folds, fit_lambda, market_features, market_type,
)
from scripts.signal_test.rescore_priors import fit_conditional


def test_blend_formula_and_complete_lambda_grid():
    p, prior = 0.6, 0.2
    lam = 1.25
    odds = (p / (1 - p))**lam * (prior / (1 - prior))**(1 - lam)
    assert blend_probability(p, prior, lam) == pytest.approx(odds / (1 + odds))
    assert blend_probability(p, prior, 0) == prior
    assert blend_probability(p, prior, 1) == p
    assert blend_probability(prior, prior, 1.5) == prior
    np.testing.assert_array_equal(LAMBDA_GRID, [i / 100 for i in range(151)])
    answer = np.array([0.6, 0.7])
    baseline = np.array([0.2, 0.1])
    target = blend_probability(answer, baseline, 1.43)
    assert fit_lambda(target, answer, baseline) == 1.43


def test_folds_are_seeded_and_indivisible_by_event():
    events = [f"event{i // 3}" for i in range(60)]
    folds = event_folds(events, k=N_FOLDS, seed=FOLD_SEED)
    assert set(folds) == set(range(N_FOLDS))
    for event in set(events):
        assert len({fold for name, fold in zip(events, folds) if name == event}) == 1
    assert list(event_folds(events[::-1], k=N_FOLDS, seed=FOLD_SEED)) == list(folds[::-1])


@pytest.mark.parametrize(("title", "expected"), [
    ("Will Gold (GC) hit (HIGH) $5,300 by end of June?", "HIT"),
    ("Will BTC trade above $140,000 by July 31?", "HIT"),
    ("Will Ethereum dip to $1,500 in August?", "HIT"),
    ("Will NVIDIA be the largest company in the world by market cap on July 31?", "ON_DATE"),
    ("Will Meta have the best AI model at the end of December 2026?", "ON_DATE"),
    ("Will Trump and Putin meet next in China?", "WINNER"),
    ("Will John Thune be the next Senate Majority Leader?", "WINNER"),
    ("Predict.fun FDV above $300M one day after launch?", "LAUNCH_FDV"),
    ("Will Acme launch a token by December?", "LAUNCH_FDV"),
    ("Will Tim Walz resign by December 31, 2026?", "BY_DATE"),
    ("Mitch McConnell steps down from Senate before his term ends?", "BY_DATE"),
    ("Will Elon Musk post 800-839 tweets in May 2026?", "OTHER"),
])
def test_market_types(title, expected):
    assert market_type(title) == expected


def test_rule_can_disambiguate_an_unspecified_title():
    assert market_type("Will Acme do it?", "This market resolves Yes if Acme files by July 1.") == "BY_DATE"


def test_future_close_time_edit_stays_out_of_asof_features():
    as_of = 100 * DAY
    original = CloseTimeObservation(as_of - DAY, as_of + 7 * DAY)
    future_edit = CloseTimeObservation(as_of + DAY, as_of + 211 * DAY)

    def features(history, time=as_of):
        return market_features("  Economics ", "Will the bill pass by July 1?", "", time, history)

    assert features([original]) == features([future_edit, original]) == ClassFeatures("economics", "<=7", "BY_DATE")
    assert features([original, future_edit], time=as_of + DAY).days == ">180"
    assert features([future_edit]).days == features([]).days == "unknown"


@pytest.mark.parametrize(("days", "band"), [(8, "8–30"), (30, "8–30"), (31, "31–90"), (90, "31–90"),
                                            (91, "91–180"), (180, "91–180"), (181, ">180")])
def test_days_bands(days, band):
    assert market_features("", "", "", 0, [CloseTimeObservation(0, days * DAY)]).days == band


def test_backoff_counts_distinct_events_and_shrinks_toward_each_task_base():
    fit = ClassFeatures("economics", "<=7", "BY_DATE")
    other = ClassFeatures("politics", "<=7", "BY_DATE")
    features = [fit, fit, fit, other]
    events = ["a", "a", "b", "c"]
    table = class_table(features, events, np.full(4, 0.8), np.arange(4))
    assert table[fit.cells()[0]].n_events == 2
    base = np.array([0.2, 0.5, 0.4])
    predicted, levels = conditional_predictions([fit, fit, ClassFeatures("sports", "<=7", "HIT")], base, table, k=2)
    np.testing.assert_array_equal(levels, [1, 1, 3])
    np.testing.assert_allclose(predicted, [0.56, 0.68, 0.4])


def test_base_rate_and_blend_do_not_use_own_event_truth():
    events = np.array([f"event{i // 2}" for i in range(40)])
    folds = event_folds(events, k=N_FOLDS, seed=FOLD_SEED)
    features = [ClassFeatures("economics", "<=7", "BY_DATE")] * len(events)
    p = {arm: np.full(len(events), value) for arm, value in (("B", 0.3), ("P", 0.4), ("HP", 0.6))}
    truth = np.linspace(0.2, 0.8, len(events))
    target_event = events == "event0"
    target_fold = int(folds[target_event][0])
    changed = truth.copy()
    changed[target_event] = 1

    def fitted(y):
        first_stage = {f"{arm}→B": cross_fitted_blend(y, p[arm], p["B"], folds)[0] for arm in ("P", "HP")}
        return fit_conditional(features, events, y, p | first_stage, folds)

    original, _, original_fits, tables = fitted(truth)
    modified, _, modified_fits, _ = fitted(changed)
    for arm in original:
        np.testing.assert_array_equal(original[arm][target_event], modified[arm][target_event])
    assert [r for r in original_fits if r["fold"] == target_fold] == [r for r in modified_fits if r["fold"] == target_fold]
    cell = tables[target_fold][features[0].cells()[0]]
    assert not any(target_event[i] for i in cell.task_indices)
    assert math.isclose(cell.rate, truth[folds != target_fold].mean())
