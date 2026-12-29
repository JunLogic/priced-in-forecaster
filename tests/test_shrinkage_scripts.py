"""Shrinkage CV and freeze-guard helpers (scripts/shrinkage/): pure functions on synthetic tables, no data needed."""

import importlib.util
import math
import os
import sys

import numpy as np
import pytest

from implied.forecaster.reward import kl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts", "shrinkage")


def _load(name):
    path = os.path.join(SCRIPTS, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"shrinkage_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, SCRIPTS)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(SCRIPTS)
    return mod


cv = _load("cv")
freeze = _load("freeze")


def _table(n=400, seed=0, informative=False):
    rng = np.random.default_rng(seed)
    strata = np.array(["ladder", "siblings", "isolated", "hidden-event"])[rng.integers(0, 4, n)]
    y = rng.beta(1, 4, n)
    q = np.clip(y + rng.normal(0, 0.02, n), 0.01, 0.99) if informative else rng.beta(1, 4, n) ** 3
    kind = np.where(np.isin(strata, ["isolated", "hidden-event"]), "copy_cross", "ladder")
    rows = [{"task_id": f"masked:x:{i}:2026-0{1 + i % 9}-01:h7", "event": f"e{i % 40}"} for i in range(n)]
    return {"rows": rows, "y": y, "q": q, "stratum": strata, "kind": kind, "event": [r["event"] for r in rows],
            "fallback": np.zeros(n, bool), "sib": np.full(n, 0.5)}


def test_klv_matches_reward_kl():
    for y, p in ((0.0, 0.3), (1.0, 0.7), (0.25, 1e-6), (0.6, 0.6), (0.1, 0.9)):
        assert math.isclose(float(cv.klv(y, p)), kl(y, p), rel_tol=1e-12, abs_tol=1e-15)


def test_folds_group_events_and_balance():
    ev = [f"e{i % 37}" for i in range(500)]
    f = cv.folds(ev)
    for e in set(ev):
        assert len({int(f[i]) for i, x in enumerate(ev) if x == e}) == 1
    sizes = np.bincount(f, minlength=5)
    assert sizes.max() - sizes.min() <= 14 and (cv.folds(ev) == f).all()  # deterministic


def test_fit_shrinks_uninformative_and_keeps_informative():
    T = _table()
    idx = np.arange(len(T["y"]))
    fitted = cv.fit(T, idx, "logit", "base_rate", "per_stratum")
    assert all(v <= 0.3 for v in fitted["params"].values())  # q carries no information: mostly the base rate
    T2 = _table(informative=True)
    fitted2 = cv.fit(T2, idx, "logit", "half", "all")
    assert fitted2["params"]["all"] >= 0.9  # near-exact q: (almost) unchanged


def test_scope_keys_and_fallback_untouched():
    T = _table(n=40)
    T["fallback"][0] = True
    k = cv.scope_keys(T, "cross_event")
    assert k[0] == "" and all((k[i] == "copy_cross") == (T["kind"][i] == "copy_cross") for i in range(1, 40))
    fitted = {"params": {"all": 0.0}, "base_rates": None}
    p = cv.predict(T, np.arange(40), "logit", "half", "all", fitted)
    assert p[0] == T["q"][0] and np.allclose(p[1:], 0.5)


def test_complexity_order():
    assert cv.complexity("logit", "half", "all") < cv.complexity("linear", "half", "all")
    assert cv.complexity("linear", "half", "all") < cv.complexity("logit", "half", "cross_event")
    assert (cv.n_fitted("half", "all"), cv.n_fitted("base_rate", "cross_event"),
            cv.n_fitted("half", "per_stratum"), cv.n_fitted("base_rate", "per_stratum")) == (1, 5, 4, 8)
    assert cv.complexity("logit", "base_rate", "per_stratum") < cv.complexity("linear", "base_rate", "per_stratum")


def test_freeze_guard_refuses_without_line(tmp_path, monkeypatch):
    doc = tmp_path / "SHRINKAGE.md"
    doc.write_text("no freeze here\n", encoding="utf-8")
    monkeypatch.setattr(freeze, "DOC", doc)
    with pytest.raises(SystemExit):
        freeze.freeze_commit()
    doc.write_text("FREEZE_COMMIT: `" + "0" * 40 + "`\n", encoding="utf-8")
    assert freeze.freeze_commit() == "0" * 40
    with pytest.raises(SystemExit):
        freeze.assert_frozen()  # not an ancestor of HEAD
