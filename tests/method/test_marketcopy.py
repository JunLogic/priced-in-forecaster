"""implied.method.marketcopy: the deviation coefficient with clustered SEs, on synthetic agents and a hand-computed example."""

import json
from datetime import datetime, timezone
from fractions import Fraction

import numpy as np
import pytest

from implied.method import marketcopy as mc
from implied.method.scoring import TargetIndex

from m4_helpers import rec, tgt

NOW = datetime(2027, 3, 1, tzinfo=timezone.utc)


def test_cr1_matches_a_hand_computed_example():
    # simple regression with an intercept, 3 clusters of 2: slope variance by hand
    #   Var(b1) = G/(G-1) * (n-1)/(n-k) * sum_g (sum_{i in g} (x_i - xbar) u_i)^2 / Sxx^2
    x = [Fraction(v) for v in (1, 2, 3, 4, 5, 6)]
    y = [Fraction(v) for v in (1, 3, 2, 5, 4, 7)]
    cl = ["a", "a", "b", "b", "c", "c"]
    n, G, k = 6, 3, 2
    xbar, ybar = sum(x) / n, sum(y) / n
    sxx = sum((xi - xbar) ** 2 for xi in x)
    b1 = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(x, y)) / sxx
    b0 = ybar - b1 * xbar
    u = [yi - b0 - b1 * xi for xi, yi in zip(x, y)]
    score = {g: sum((xi - xbar) * ui for xi, ui, c in zip(x, u, cl) if c == g) for g in set(cl)}
    var = Fraction(G, G - 1) * Fraction(n - 1, n - k) * sum(s * s for s in score.values()) / sxx ** 2
    # the same numbers, worked out once by hand: b1 = 36/35, b0 = 1/15, cluster scores -113/105, 69/70, 19/210
    assert (b1, b0) == (Fraction(36, 35), Fraction(1, 15)) and var == Fraction(47143, 3601500)
    f = mc.cr1_ols(np.column_stack([np.ones(6), [float(v) for v in x]]), [float(v) for v in y], cl)
    assert f["beta"][1] == pytest.approx(float(b1)) and f["beta"][0] == pytest.approx(float(b0))
    assert f["se"][1] ** 2 == pytest.approx(float(var), rel=1e-9)
    assert f["se"][1] == pytest.approx(0.114410767, abs=1e-8)
    assert f["n"] == 6 and f["n_clusters"] == 3


def test_cr1_one_cluster_and_singular_design_are_refused():
    X = np.column_stack([np.ones(4), [1, 2, 3, 4]])
    with pytest.raises(ValueError):
        mc.cr1_ols(X, [1, 2, 3, 4], ["a"] * 4)
    with pytest.raises(ValueError):
        mc.cr1_ols(np.column_stack([np.ones(4), np.ones(4)]), [1, 2, 3, 4], list("abcd"))


def world(agent, n=400, seed=7):
    """n forecast tasks, two per event. true probability t = p + noise; outcome ~ Bernoulli(t); q from `agent(p, t, rng)`.
    Returns (records, TargetIndex, resolutions): t+7 prices are t + a little noise."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.15, 0.85, n)
    t = np.clip(p + rng.normal(0, 0.12, n), 0.03, 0.97)
    y = (rng.uniform(size=n) < t).astype(float)
    p7 = np.clip(t + rng.normal(0, 0.02, n), 0.01, 0.99)
    q = np.clip(agent(p, t, rng), 0.02, 0.98)
    targets, records, res = [], [], {}
    for i in range(n):
        tid = f"T{i}"
        targets.append(tgt(tid, round(float(p[i]), 4), f"E{i // 2}", "forecast", "thin"))
        records.append(rec(tid, round(float(q[i]), 4), "forecast"))
        res[(tid, "outcome")] = {"value": float(y[i]), "resolved_at": None}
        res[(tid, "price_t_plus_7")] = {"value": float(p7[i]), "resolved_at": None}
    return records, TargetIndex(targets), res


def test_pure_copier_is_flagged_not_fitted():
    recs, ix, res = world(lambda p, t, rng: p)
    arm = mc.market_copy(recs, ix, res, NOW)["arms"]["frontier-sonnet"]
    for kind in ("outcome", "price_t_plus_7"):
        r = arm[kind]
        assert r["status"] == "copier" and r["note"] == "deviation undefined: agent copies the market"
        assert "coef_d" not in r and r["n_records"] == 400 and r["n_clusters"] == 200


def test_informed_agent_has_a_positive_significant_deviation_coefficient():
    recs, ix, res = world(lambda p, t, rng: t + rng.normal(0, 0.01, len(p)), n=3000)  # a 0/1 outcome needs many records
    arm = mc.market_copy(recs, ix, res, NOW)["arms"]["frontier-sonnet"]
    for kind, lo in (("outcome", 0.5), ("price_t_plus_7", 0.8)):
        r = arm[kind]
        assert r["status"] == "ok" and r["significant_d"] and r["ci95_d"][0] > 0 and r["coef_d"] > lo
        assert r["coef_p"] == pytest.approx(1.0, abs=0.35)


def test_noisy_agent_is_insignificant():
    recs, ix, res = world(lambda p, t, rng: p + rng.normal(0, 0.10, len(p)))
    arm = mc.market_copy(recs, ix, res, NOW)["arms"]["frontier-sonnet"]
    for kind in ("outcome", "price_t_plus_7"):
        r = arm[kind]
        assert r["status"] == "ok" and not r["significant_d"] and r["ci95_d"][0] < 0 < r["ci95_d"][1]
        assert r["se_d"] > 0


def test_unresolved_records_and_few_clusters():
    recs, ix, res = world(lambda p, t, rng: t, n=10)
    arm = mc.market_copy(recs, ix, {}, NOW)["arms"]["frontier-sonnet"]
    assert arm["outcome"]["status"] == "nothing to fit" and arm["outcome"]["pending"] == 10
    r = mc.market_copy(recs, ix, res, NOW)["arms"]["frontier-sonnet"]["outcome"]
    assert r["status"] == "smoke" and r["note"].startswith("SMOKE") and r["n_clusters"] == 5


def test_command_end_to_end(tmp_path, monkeypatch):
    recs, ix, res = world(lambda p, t, rng: t + rng.normal(0, 0.01, len(p)), n=60)
    rf, tf, resf = tmp_path / "records.jsonl", tmp_path / "targets.jsonl", tmp_path / "res.jsonl"
    rf.write_text("".join(r.model_dump_json() + "\n" for r in recs))
    tf.write_text("".join(json.dumps(t) + "\n" for t in ix.by_id.values()))
    resf.write_text("".join(json.dumps({"task_id": k[0], "kind": k[1], "value": v["value"]}) + "\n" for k, v in res.items()))
    from implied.method.commands import COMMANDS
    monkeypatch.setattr(TargetIndex, "load", classmethod(lambda cls, paths: ix))  # the bank check needs a whole bank folder
    assert COMMANDS["market-copy"] == "implied.method.marketcopy:main"
    assert mc.main(["--records", str(rf), "--targets", str(tf), "--resolutions", str(resf), "--now", "2027-03-01T00:00:00Z",
                    "--out", str(tmp_path / "o.json"), "--md", str(tmp_path / "o.md")]) == 0
    out = json.loads((tmp_path / "o.json").read_text())
    assert out["arms"]["frontier-sonnet"]["outcome"]["n_records"] == 60 and "deviation" in (tmp_path / "o.md").read_text()
