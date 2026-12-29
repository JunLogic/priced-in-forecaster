"""Post-hoc failure buckets and router threshold (scripts/posthoc/): pure functions only, no records needed."""

import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTHOC = os.path.join(ROOT, "scripts", "posthoc")


def _load(name):
    path = os.path.join(POSTHOC, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"posthoc_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, POSTHOC)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(POSTHOC)
    return mod


fb = _load("failure_buckets")
rf = _load("router_feasibility")

H = {"family": "partition", "inputs": ["a", "b"], "complete": True, "residual_share": 0.5}


def _b(m, valid=True):
    from implied.forecaster.spec import spec_inputs
    return fb.bucket(m, valid, sorted(spec_inputs(m)) if m else [], H, sorted(spec_inputs(H)))


def test_buckets():
    assert _b(None, valid=False) == "x"
    assert _b({"family": "copy", "input": "a", "complement": False}) == "a"
    assert _b({**H, "inputs": ["a", "b", "c"]}) == "b"
    assert _b({**H, "complete": False}) == "c"
    assert _b({**H, "residual_share": 0.3}) == "d"
    assert _b(dict(H)) == "e"
    assert _b({**H, "inputs": ["b", "a"]}) == "e"  # input order is not a difference
    assert _b({**H, "shrink": 0.1}) == "d"  # shrink defaults to 0 in both
    lin = {"family": "linear", "inputs": ["a", "b"], "weights": [1.0, 0.0], "intercept": 0.0}
    swapped = {"family": "linear", "inputs": ["a", "b"], "weights": [0.0, 1.0], "intercept": 0.0}
    assert fb.bucket(swapped, True, ["a", "b"], lin, ["a", "b"]) == "d"
    reordered = {"family": "linear", "inputs": ["b", "a"], "weights": [0.0, 1.0], "intercept": 0.0}
    assert fb.bucket(reordered, True, ["a", "b"], lin, ["a", "b"]) == "e"


def test_threshold_never_routes_without_gain():
    prob = np.array([0.9, 0.8, 0.1])
    assert rf.choose_threshold(prob, np.array([-1.0, -0.5, 0.2]))["threshold"] == float("inf")
    best = rf.choose_threshold(prob, np.array([0.3, -0.1, -0.2]))
    assert best["threshold"] == 0.9 and abs(best["val_oof_gain"] - 0.1) < 1e-12
