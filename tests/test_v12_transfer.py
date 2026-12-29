"""Prompt 33 (v12_transfer): feasibility helpers for the v1.2-vs-v1.1 Kalshi transfer test. Synthetic data only, except
the output checks, which skip when the (uncommitted) run files are not on this machine.

(a) the v1.2 constants copied into the helper equal the frozen ones; (b) the wrapper test accepts exactly the frozen
spec; (c) the round-robin draw is balanced, seeded and bounded by supply; (d) the allocation is equal strata with
q = min(800, smallest supply); (e) the power helpers reproduce the numbers G3_PREREG section 4.1 prints; (f) the
price cut leaves no price after the as-of; (g) the outputs pass the D-54 guard and carry no truth.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "v12_transfer"), str(ROOT / "scripts" / "kalshi_confirm"), str(ROOT / "src")]

import transfer_lib as tl  # noqa: E402

from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster.shrinkage import SHRINK_CONFIGS  # noqa: E402
from implied.forecaster.world import PriceCache  # noqa: E402


def wrapper(stratum, spec=None):
    return {"family": "ensemble", "components": [spec or {"family": "copy", "input": "x"},
                                                  {"family": "prior", "p": tl.V12_B[stratum]}],
            "weights": [tl.V12_LAMBDA[stratum], 1.0 - tl.V12_LAMBDA[stratum]]}


# (a)
def test_constants_equal_the_frozen_v12():
    cfg = SHRINK_CONFIGS["v1.2"]
    assert dict(cfg.params) == tl.V12_LAMBDA
    assert dict(cfg.base_rates) == tl.V12_B


# (b)
def test_spec_family_and_wrapper():
    assert tl.spec_family({"family": "ladder"}) == "ladder"
    assert tl.spec_family(wrapper("siblings", {"family": "partition"})) == "partition"
    assert tl.spec_family(None) == "none"
    for s in tl.STRATA:
        assert tl.is_v12_wrapper(wrapper(s), s)
    assert not tl.is_v12_wrapper(wrapper("ladder"), "isolated")  # wrong constants for the stratum
    assert not tl.is_v12_wrapper({"family": "copy", "input": "x"}, "ladder")
    bad = wrapper("ladder")
    bad["weights"] = [0.5, 0.5]
    assert not tl.is_v12_wrapper(bad, "ladder")


def test_tally_counts_cells():
    rows = [dict(stratum="ladder", structure_class="THRESHOLD_LADDER", v11_family="ladder", v12_family="ladder",
                 v11_fallback=False, v12_fallback=False),
            dict(stratum="ladder", structure_class="THRESHOLD_LADDER", v11_family="copy", v12_family="copy",
                 v11_fallback=True, v12_fallback=True),
            dict(stratum="isolated", structure_class="NONE", v11_family="copy", v12_family="copy",
                 v11_fallback=False, v12_fallback=False)]
    t = tl.tally(rows)
    assert t["n"] == 3 and t["v11_fallback"] == 1 and t["v12_fallback"] == 1
    assert t["by_stratum"]["ladder"]["v11_family"] == {"copy": 1, "ladder": 1}
    assert t["by_stratum"]["siblings"]["n"] == 0
    assert t["stratum_x_structure_family"]["ladder|THRESHOLD_LADDER"] == {"copy": 1, "ladder": 1}


# (c)
def test_round_robin_is_balanced_seeded_and_bounded():
    days = {"a": 10, "b": 3, "c": 1, "d": 0}
    got = tl.round_robin(days, 9, seed=1)
    assert sum(got.values()) == 9 and set(got) == {"a", "b", "c"}
    assert got == {"a": 5, "b": 3, "c": 1}  # c and b exhaust, a takes the rest
    assert tl.round_robin(days, 9, seed=1) == got
    assert tl.round_robin(days, 100, seed=1) == {"a": 10, "b": 3, "c": 1}  # bounded by supply
    even = tl.round_robin({e: 50 for e in "abcdef"}, 12, seed=7)
    assert sorted(even.values()) == [2] * 6
    odd = tl.round_robin({e: 50 for e in "abcdef"}, 13, seed=7)
    assert sorted(odd.values()) == [2, 2, 2, 2, 2, 3]


# (d)
def test_allocation_equal_strata():
    supply = {"ladder": {"e1": 500, "e2": 500}, "siblings": {"e3": 40, "e4": 40}, "isolated": {"e5": 900},
              "hidden-event": {"e6": 70, "e1": 30}}
    a = tl.allocation(supply, seed=3)
    assert a["q"] == 80  # the smallest stratum supply (siblings), below the cap of 800
    assert a["N"] == 4 * 80
    assert all(sum(a["sizes"][s]) == 80 for s in tl.STRATA)
    assert a["E"] == 6 and sum(a["event_sizes"]) == a["N"]
    big = {s: {f"{s}{i}": 400 for i in range(5)} for s in tl.STRATA}
    assert tl.allocation(big, seed=3)["q"] == 800
    empty = {**big, "siblings": {}}
    assert tl.allocation(empty, seed=3)["q"] == 0


# (e)
def test_power_helpers_reproduce_the_g3_numbers():
    sd, rho = 0.332, 0.071  # train OOF dispersion, G3_PREREG section 4.1
    assert tl.min_n_events(sd, rho, 237) == 228
    assert tl.threshold(sd, rho, [1] * 228) < 0.07 < tl.threshold(sd, rho, [1] * 224)
    sizes = tl.sizes_of_tasks([{"meta": {"event": e}} for e in "aabbbc"])
    assert sizes == [3, 2, 1]
    rows = tl.power_rows({"x": [4] * 50}, {"train": (sd, rho)})
    assert rows["x"]["N"] == 200 and rows["x"]["E"] == 50
    p = rows["x"]["train"]["power"]
    assert p["0.026"] < p["0.05"] < p["0.079"] <= 1.0
    # the threshold is the gain at which power is 80% (normal approximation, no bootstrap factor in the 80% point)
    thr = tl.threshold(sd, rho, [4] * 50)
    assert tl.power_at(thr, sd, rho, [4] * 50) == pytest.approx(0.8, abs=0.005)


# (f)
def test_cut_prices_leaves_nothing_after_the_asof():
    import feasibility as fz

    class Cache(PriceCache):
        def __init__(self):
            self.series = {"a": (np.array([10, 20, 30, 40]), np.array([.1, .2, .3, .4])),
                           "b": (np.array([50, 60]), np.array([.5, .6])),  # opens after the cut
                           "c": (np.array([1, 2]), np.array([.7, .8]))}

    c = Cache()
    fz.cut_prices(c, 25)
    assert list(c.series["a"][0]) == [10, 20] and list(c.series["a"][1]) == [.1, .2]
    assert c.at("b", 25) is None and c.first_ts("b") == 50  # one row kept; nothing readable at 25
    assert list(c.series["c"][0]) == [1, 2]
    fz.cut_prices(c, 15)
    assert list(c.series["a"][0]) == [10]


# (g)
def test_outputs_pass_the_d54_guard_and_carry_no_truth():
    out = ROOT / "eval" / "v12_transfer" / "feasibility.json"
    rows = ROOT / "runs" / "v12_transfer" / "parse_rows.jsonl"
    if not out.exists():
        pytest.skip("feasibility.json not built")
    exclusions.check_rows([out.read_text(encoding="utf-8")], "v12_transfer feasibility.json")
    d = json.loads(out.read_text(encoding="utf-8"))
    assert "no truth" in d["label"]
    if rows.exists():
        lines = rows.read_text(encoding="utf-8").splitlines()
        exclusions.check_rows(lines, "v12_transfer parse rows")
        exclusions.check_rows([json.loads(x) for x in lines], "v12_transfer parse rows (fields)")
    tune = ROOT / "runs" / "v12_transfer" / "tasks_tune.json"
    if tune.exists():
        assert all(t["truth"] is None for t in json.loads(tune.read_text(encoding="utf-8"))["tasks"])
