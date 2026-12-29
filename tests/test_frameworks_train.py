"""The pooling, composite, cut and binning rules of the frameworks-on-train measurement. Synthetic inputs only."""

from types import SimpleNamespace

import numpy as np

from scripts.signal_test.frameworks_train import (
    FAMILIES, calibration_bins, composite, cut_masks, direction, has_tag, pool, tag_lists,
)

NAN = float("nan")


def _families(**given):
    return {name: np.array(given.get(name.removeprefix("F-").replace("-", "_"), [NAN, NAN, NAN])) for name in FAMILIES}


def test_pool_takes_the_first_covering_family_in_the_given_order():
    values = _families(DEADLINE_ON=[0.2, NAN, NAN], COMBINED=[0.7, 0.6, NAN])
    first, name = pool(values)
    np.testing.assert_allclose(first, [0.2, 0.6, NAN])
    assert list(name) == ["F-DEADLINE-ON", "F-COMBINED", ""]
    reversed_first, _ = pool(values, FAMILIES[::-1])
    np.testing.assert_allclose(reversed_first, [0.7, 0.6, NAN])


def test_composite_falls_back_only_where_no_family_covers():
    np.testing.assert_allclose(composite(np.array([0.2, NAN]), np.array([0.5, 0.4])), [0.2, 0.4])


def test_cuts_remove_listed_and_crypto_tasks():
    cuts = cut_masks(np.array([True, False, False]), np.array([False, True, False]))
    assert {name: list(np.flatnonzero(mask)) for name, mask in cuts.items()} == {
        "all": [0, 1, 2], "no_listed": [1, 2], "no_crypto": [0, 2], "no_listed_no_crypto": [2], "crypto": [1]}


def test_tag_lists_are_read_from_the_registered_text_and_match_whole_labels():
    text = 'x\nCRYPTO  = {"bitcoin", "crypto",\n           "xrp"}\nCULTURE = {"tv"}\n'
    tags = tag_lists(text)
    assert tags == {"CRYPTO": {"bitcoin", "crypto", "xrp"}, "CULTURE": {"tv"}}
    assert has_tag(SimpleNamespace(raw={"tags": ["XRP"]}, category=None), tags["CRYPTO"])
    assert has_tag(SimpleNamespace(raw=None, category="Crypto"), tags["CRYPTO"])
    assert not has_tag(SimpleNamespace(raw={"tags": ["crypto-adjacent"]}, category="tech"), tags["CRYPTO"])


def test_direction_counts_moves_of_two_points_towards_the_truth():
    p = np.array([0.30, 0.20, 0.21, NAN])
    moved, right, rate = direction(p, np.full(4, 0.2), np.array([0.4, 0.4, 0.4, 0.4]), np.ones(4, bool))
    assert (moved, right, rate) == (1, 1, 1.0)


def test_calibration_bins_are_half_open_and_the_last_includes_one():
    p = np.array([0.0, 0.1, 0.99, 1.0, NAN])
    rows = list(calibration_bins(p, np.array([0.1, 0.2, 0.8, 1.0, 0.5]), np.array(list("aabcd")), np.ones(5, bool)))
    assert [r["tasks"] for r in rows] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert rows[9]["events"] == 2 and abs(rows[9]["mean_truth"] - 0.9) < 1e-12
