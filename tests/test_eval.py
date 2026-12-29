import numpy as np
import pytest

from implied.eval import (
    brier, compare_selectors, ece, interval_coverage, log_score, make_universe, outcome_backtest,
    paired_bootstrap, pricepath_score, reliability, selectors_for,
)


def test_scores():
    assert brier([1, 0], [1, 0]) == 0 and brier([0.5], [1]) == 0.25
    assert log_score([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    rng = np.random.default_rng(0)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p).astype(int)
    assert ece(p, y) < 0.03
    assert len(reliability(p, y, 10)) == 10
    cov = interval_coverage([0, 0.2], [0.5, 0.3], [0.4, 0.9])
    assert cov["coverage"] == 0.5


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(1)
    a = rng.normal(1.0, 1, 300)
    b = a - 0.5 + rng.normal(0, 0.1, 300)
    r = paired_bootstrap(a, b)
    assert r.significant and r.ci_low > 0.4


def test_pricepath_perfect_and_useless_inputs():
    rng = np.random.default_rng(2)
    z = np.cumsum(rng.normal(0, 0.1, 200))
    y = 1 / (1 + np.exp(-z))
    X_good = np.column_stack([1 / (1 + np.exp(-(0.8 * z + 0.3)))])
    X_bad = np.column_stack([1 / (1 + np.exp(-np.cumsum(rng.normal(0, 0.1, 200))))])
    good, bad = pricepath_score(y, X_good), pricepath_score(y, X_bad)
    assert good.r2_oos > 0.95 and bad.r2_oos < 0.2


def test_synthetic_harness_has_power():
    u = make_universe(n_markets=120, n_factors=10, seed=3)
    sel = selectors_for(u, seed=4)
    end = lambda t: u.start + int(u.days * 0.8) * 86400
    r = compare_selectors(u.store, u.ids[:60], sel, k=8, end=end)
    med = r["median_r2"]
    assert med["oracle"] > med["random"] + 0.1
    assert r["vs_random"]["oracle"].significant
    assert r["vs_random"]["lexical tf-idf"].ci_low > 0


def test_outcome_backtest_own_price_beats_nearest():
    u = make_universe(n_markets=80, n_factors=6, seed=5)
    res = outcome_backtest(u.store, {}, lead_days=20)
    assert res["n"] > 50
    assert res["scores"]["own_price"]["brier"] < res["scores"]["nearest_market"]["brier"]


def test_llm_selector_with_scripted_model_and_topup():
    import json
    from implied.eval.llm_selector import make_llm_selector
    from implied.nl import ScriptedLLM
    u = make_universe(n_markets=40, n_factors=4, seed=6)
    t = u.ids[0]
    pick = [u.ids[1], "synth:9999"]  # one valid, one hallucinated id
    llm = ScriptedLLM([json.dumps({"selected": pick})])
    sel = make_llm_selector(llm, u.store, lambda _: u.start + 10 * 86400, n_candidates=39)
    out = sel(t, 3)
    assert len(out) == 3 and out[0] == u.ids[1] and "synth:9999" not in out and t not in out
    assert "TARGET:" in llm.calls[0][1]


def test_cli_e1_on_synthetic_db(tmp_path, capsys):
    from implied.cli import main
    db = str(tmp_path / "s.db")
    make_universe(n_markets=60, n_factors=6, seed=7, path=db).store.close()
    main(["eval", "e1", "--db", db, "--targets", "20", "--k", "3"])
    out = capsys.readouterr().out
    assert '"n_targets"' in out and "lexical tf-idf" in out
