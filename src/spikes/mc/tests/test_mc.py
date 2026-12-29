"""Tests for the MC spike (src/spikes/mc). Run: .venv/Scripts/python -m pytest src/spikes/mc/tests -q"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mc_common as mc  # noqa: E402
import panel as pn  # noqa: E402

from implied.forecaster.gates import cluster_bootstrap  # noqa: E402
from implied.forecaster.reward import kl  # noqa: E402
from implied.forecaster.synthetic import make_event_universe  # noqa: E402
from implied.forecaster.tasks import TaskBuilder  # noqa: E402
from implied.forecaster.world import DAY, LeakError, View, World  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return World(make_event_universe(n_ladders=3, n_thresholds=2, n_partitions=2, n_isolated=6, days=90,
                                     stale_frac=0.0, seed=3))


@pytest.fixture(scope="module")
def tasks(world):
    return TaskBuilder(world, seed=1).build(24, horizon_days=7.0, min_history_days=20, hide_event_frac=0.3,
                                            whole_days=True)


# ----------------------------------------------------------------------------------------------------------- maths
def test_kl_vec_matches_reward_kl():
    rng = np.random.default_rng(0)
    y = np.r_[rng.random(200), 0.0, 1.0, 0.5]
    p = np.r_[rng.random(200), 0.0, 1.0, 1e-9]
    assert np.allclose(mc.kl_vec(y, p), [kl(a, b) for a, b in zip(y, p)], atol=1e-12)


def test_shrink_formula_and_frozen_constants():
    st = list(mc.STRATA)
    q = np.array([0.01, 0.3, 0.9, 0.5])
    out = mc.shrink(q, st, mc.V12_LAMBDA, mc.V12_BASE)
    for qi, s, o in zip(q, st, out):
        lam, b = mc.V12_LAMBDA[s], mc.V12_BASE[s]
        x = lam * math.log(qi / (1 - qi)) + (1 - lam) * math.log(b / (1 - b))
        assert o == pytest.approx(1 / (1 + math.exp(-x)), abs=1e-12)
    assert mc.V12_LAMBDA == {"ladder": 0.85, "siblings": 0.50, "isolated": 0.15, "hidden-event": 0.15}
    assert mc.V12_BASE == {"ladder": 0.255, "siblings": 0.249, "isolated": 0.163, "hidden-event": 0.255}
    assert np.allclose(mc.shrink(q, st, {s: 1.0 for s in st}, mc.V12_BASE), q)
    assert np.allclose(mc.shrink(q, st, {s: 0.0 for s in st}, mc.V12_BASE), [mc.V12_BASE[s] for s in st])


def test_fit_lambda_prefers_unchanged_on_ties_and_shrinks_noise():
    rng = np.random.default_rng(1)
    n = 400
    st = np.array(["isolated"] * n)
    y = np.full(n, 0.2)
    noisy = rng.choice([0.01, 0.6], n)  # uninformative and overconfident: shrink hard
    assert mc.fit_lambda(y, noisy, st, mc.V12_BASE)["isolated"] <= 0.1
    perfect = y.copy()
    lam = mc.fit_lambda(y, perfect, st, {s: 0.2 for s in mc.STRATA})  # every lambda gives the same loss
    assert lam["isolated"] == 1.0


def test_cluster_draws_is_the_gates_bootstrap():
    rng = np.random.default_rng(2)
    d = rng.normal(0.02, 0.3, 300)
    cl = rng.integers(0, 40, 300).tolist()
    g = cluster_bootstrap(list(d), cl, 2000, 0)
    dr = mc.cluster_draws(d, cl, 2000, 0)
    assert np.quantile(dr, 0.025) == pytest.approx(g["lo"]) and np.quantile(dr, 0.975) == pytest.approx(g["hi"])


def test_holm_step_down():
    rng = np.random.default_rng(3)
    cl = np.repeat(np.arange(60), 5).tolist()
    comps = {"strong": (rng.normal(0.5, 0.2, 300), cl)}
    for i in range(5):
        comps[f"null{i}"] = (rng.normal(0.0, 0.3, 300), cl)
    h = mc.holm(comps)
    assert h["strong"]["lb_above_0_after_holm"] and h["strong"]["rank"] == 1
    assert h["strong"]["level"] == pytest.approx(0.05 / 6)
    assert not any(h[f"null{i}"]["lb_above_0_after_holm"] for i in range(5))
    ps = [h[k]["p_holm"] for k in sorted(h, key=lambda k: h[k]["rank"])]
    assert ps == sorted(ps)


def test_holm_is_directional_negative_gain_does_not_block():
    rng = np.random.default_rng(6)
    cl = np.repeat(np.arange(60), 5).tolist()
    comps = {"neg": (rng.normal(-0.5, 0.2, 300), cl), "pos": (rng.normal(0.5, 0.2, 300), cl)}
    h = mc.holm(comps)
    assert h["pos"]["rank"] == 1 and h["pos"]["lb_above_0_after_holm"]
    assert h["neg"]["p_boot"] == 1.0 and not h["neg"]["lb_above_0_after_holm"]


def test_event_folds_group_events_and_are_seeded():
    ev = [f"e{i % 37}" for i in range(500)]
    f1, f2 = mc.event_folds(ev), mc.event_folds(ev)
    assert (f1 == f2).all() and set(f1) == set(range(5))
    for e in set(ev):
        assert len({f for f, x in zip(f1, ev) if x == e}) == 1


def test_mde_multiplier_matches_power_doc():
    r = mc.analytic_mde(sd=0.3, rho=0.1, n=3200, m_eff=13.5)
    assert r["multiplier"] == pytest.approx(2.8016, abs=1e-3)
    hw = 1.96 * 0.3 / math.sqrt(3200) * math.sqrt(1 + 12.5 * 0.1)
    assert r["halfwidth"] == pytest.approx(hw) and r["mde_x1.13"] == pytest.approx(1.13 * r["multiplier"] * hw / 1.96)
    assert mc.balanced_m_eff(3200, 237) == pytest.approx((14 ** 2 * 119 + 13 ** 2 * 118) / 3200)


# ----------------------------------------------------------------------------------------------------- panel / leak
def test_date_panel_never_contains_target_or_hidden(world, tasks):
    by = {}
    for t in tasks:
        by.setdefault(t.as_of, []).append(t)
    for t_asof, group in by.items():
        union = frozenset().union(*({t.target_id, *t.hidden} for t in group))
        p = pn.build_date_panel(world, t_asof, union)
        assert not (set(p.ids) & union)
        for t in group:
            x_ids, _ = pn.extra_rows(world, t, p)
            ids = set(p.ids) | set(x_ids)
            assert t.target_id not in ids and not (set(t.hidden) & ids)
            with pytest.raises(LeakError):  # masked mode: the target's price is refused at every date
                t.view(world).price(t.target_id, t.as_of - 10 * DAY)


def test_read_row_never_reads_after_as_of(world):
    t0 = min(world.cache.first_ts(m) for m in world.markets) + 40 * DAY
    v = View(world.cache, t0)
    mid = next(iter(world.markets))
    row = pn.read_row(v, mid, t0)
    assert len(row) == pn.W_MAX
    with pytest.raises(AssertionError):
        pn.read_row(v, mid, t0 + DAY)  # columns would end after the View's as-of


def test_soft_impute_recovers_low_rank_and_fold_in():
    rng = np.random.default_rng(4)
    A, B = rng.normal(size=(120, 2)), rng.normal(size=(20, 2))
    X = A @ B.T + 0.5
    P = 1 / (1 + np.exp(-X))
    P_obs = P.copy()
    P_obs[rng.random(P.shape) < 0.2] = np.nan
    c, U, d, V = pn.soft_impute(pn._plogit(P_obs), kappa=0.01)
    Z = c + (U * d)[:, :2] @ V[:, :2].T
    assert np.abs(Z - pn._plogit(P)).mean() < 0.15
    z = pn.fold_in(P_obs[0], c, V[:, :2])
    assert np.abs((c + z @ V[:, :2].T) - pn._plogit(P[0])).mean() < 0.2


def test_m4_ridge_matches_direct_solution():
    rng = np.random.default_rng(5)
    n, d = 80, 6
    F, f_t = rng.normal(size=(n, d)), rng.normal(size=d)
    Zr, V, c = rng.normal(size=(n, pn.R_MAX)), rng.normal(size=(14, pn.R_MAX)), rng.normal(size=14)
    out = pn.m4_predict(pn.ridge_eig(F), f_t, {(14, 0.05): (c, Zr, V)}, n)
    a, r = 3.0, 4
    Fc, Zc = F - F.mean(0), Zr - Zr.mean(0)
    beta = np.linalg.solve(Fc.T @ Fc + a * np.eye(d), Fc.T @ Zc)
    z_t = Zr.mean(0) + (f_t - F.mean(0)) @ beta
    expect = 1 / (1 + math.exp(-(c[-1] + z_t[:r] @ V[-1, :r])))
    assert out[pn.cfg_key((14, 0.05, r, a))] == pytest.approx(expect, rel=1e-9)


def test_m3_k1_copies_most_similar():
    sims = np.array([0.1, 0.9, 0.5])
    p = np.array([0.2, 0.7, 0.4])
    out = pn.m3_predict(sims, p)
    assert out["1|uniform|prob"] == pytest.approx(0.7) and out["1|softmax|logit"] == pytest.approx(0.7)
    assert out["3|uniform|prob"] == pytest.approx(p.mean())


def test_struct_features_flags_and_ladder_offsets(world, tasks):
    lad = next(t for t in tasks if t.stratum == "ladder")
    ids = [m for m in world.index.siblings(lad.target_id, lad.as_of)] + \
          [m for m in world.markets if world.markets[m].series != world.markets[lad.target_id].series][:3]
    F, f_t = pn.struct_features(world, lad.target_id, ids, pn.sibling_counts(world, ids))
    nsib = len(world.index.siblings(lad.target_id, lad.as_of))
    assert F[:nsib, 0].all() and not F[nsib:, 0].any()
    assert f_t[0] == 1 and f_t[1] == 1 and f_t[4] == pytest.approx(math.log1p(nsib))
    assert np.abs(F[:nsib, 2:4]).sum() > 0  # some ladder offset is parsed


# ------------------------------------------------------------------------------------------------------ freeze guard
def test_assert_frozen_refuses_without_freeze(tmp_path, monkeypatch):
    doc = tmp_path / "MC_SPIKE.md"
    doc.write_text("no freeze yet\n", encoding="utf-8")
    monkeypatch.setattr(mc, "DOC", doc)
    with pytest.raises(SystemExit, match="FREEZE_COMMIT"):
        mc.assert_frozen()


def test_claim_look_is_once_and_dev_after_val(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "EVAL", tmp_path)
    monkeypatch.setattr(mc, "_git", lambda *a: "0" * 40)
    with pytest.raises(SystemExit, match="after val"):
        mc.claim_look("dev", "evaluate")
    mc.claim_look("val", "evaluate")
    with pytest.raises(SystemExit, match="one look"):
        mc.claim_look("val", "evaluate")
    mc.claim_look("dev", "evaluate")
