"""TUNE evaluation hook on synthetic data: lambda fit on out-of-fold TRAIN, KL vs B and vs v1.2, clustered bootstrap."""

import numpy as np
import pytest

from implied.distill import evalhook as E
from implied.forecaster.shrinkage import shrink_prob


def synth(n=400, signal=0.6, seed=0):
    rng = np.random.default_rng(seed)
    b = np.full(n, 0.25)
    z = rng.normal(size=n)
    y = 1 / (1 + np.exp(-(np.log(1 / 3) + signal * z)))  # truth moves with the clue signal z
    p = 1 / (1 + np.exp(-(np.log(1 / 3) + 2.0 * signal * z + rng.normal(scale=0.3, size=n))))  # overconfident reader
    return y, p, b


def test_shrink_endpoints_and_formula():
    p, b = np.array([0.6, 0.1]), np.array([0.25, 0.25])
    assert E.shrink(p, b, 1.0) == pytest.approx(p, abs=1e-9)
    assert E.shrink(p, b, 0.0) == pytest.approx(b, abs=1e-9)
    assert E.shrink(p, b, 0.5)[0] == pytest.approx(shrink_prob(0.6, 0.25, 0.5, "logit"))


def test_fit_lambda_shrinks_an_overconfident_reader_and_is_deterministic():
    y, p, b = synth()
    fit = E.fit_lambda(y, p, b)
    assert 0.2 < fit["lam"] < 0.9
    assert fit["mean_kl"] < fit["mean_kl_raw"] and fit["mean_kl"] < fit["mean_kl_b"]
    assert fit == E.fit_lambda(y, p, b)
    # a reader with no information gets lambda 0 (stay at B)
    rng = np.random.default_rng(1)
    noise = 1 / (1 + np.exp(-rng.normal(size=len(y))))
    assert E.fit_lambda(y, noise, b)["lam"] < 0.2


def test_oof_must_cover_every_train_task():
    E.oof_complete(["a", "b"], {"a": 0.1, "b": 0.2, "c": 0.3})
    with pytest.raises(ValueError, match="no out-of-fold"):
        E.oof_complete(["a", "b"], {"a": 0.1})


def rows_of(n, events):
    return [{"task_id": f"t{i}", "event_id": f"e{i % events}", "b": 0.25} for i in range(n)]


def test_evaluate_reports_gain_against_b_and_v12_with_clustered_ci():
    y, p, b = synth(n=300)
    rows = rows_of(300, 60)
    rng = np.random.default_rng(3)
    for r, pv in zip(rows, np.clip(0.25 + rng.normal(scale=0.1, size=300), 0.02, 0.98)):
        r["v12_p"] = float(pv)  # a noisy heuristic around B
    truth = {r["task_id"]: float(v) for r, v in zip(rows, y)}
    preds = {r["task_id"]: float(v) for r, v in zip(rows, p)}
    res = E.evaluate(truth, rows, preds, lam=0.5, n_boot=300)
    assert res["n"] == 300 and res["events"] == 60
    assert res["vs_B"]["clusters"] == 60 and res["vs_B"]["lo"] < res["vs_B"]["mean"] < res["vs_B"]["hi"]
    assert res["vs_B"]["mean"] > 0  # the reader carries signal and lambda tames it
    assert res["vs_v1.2"]["mean"] > 0
    assert res["mean_kl"]["q"] < res["mean_kl"]["B"]
    # lambda 0 reproduces B exactly: zero gain
    zero = E.evaluate(truth, rows, preds, lam=0.0, n_boot=100)
    assert zero["vs_B"]["mean"] == pytest.approx(0.0, abs=1e-9)
    # no v1.2 on the rows: that arm is simply absent
    assert "vs_v1.2" not in E.evaluate(truth, [{k: v for k, v in r.items() if k != "v12_p"} for r in rows], preds, 0.5, n_boot=50)


def test_evaluate_refuses_missing_predictions_or_truth():
    rows = rows_of(5, 5)
    with pytest.raises(ValueError, match="lack a prediction or a truth"):
        E.evaluate({"t0": 0.2}, rows, {"t0": 0.3}, 0.5, n_boot=10)


def test_bootstrap_is_the_gates_bootstrap():
    from implied.forecaster.gates import cluster_bootstrap
    y, p, b = synth(n=120)
    rows = rows_of(120, 30)
    truth = {r["task_id"]: float(v) for r, v in zip(rows, y)}
    preds = {r["task_id"]: float(v) for r, v in zip(rows, p)}
    res = E.evaluate(truth, rows, preds, 0.6, n_boot=200)
    q = E.shrink(p, b, 0.6)
    from implied.forecaster.reward import kl
    diff = [kl(float(a), 0.25) - kl(float(a), float(c)) for a, c in zip(y, q)]
    assert res["vs_B"] == cluster_bootstrap(diff, [r["event_id"] for r in rows], 200, 0)
