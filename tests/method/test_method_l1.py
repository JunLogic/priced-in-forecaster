"""L1 checker: every check passing and failing, family coherence across a batch, the summary."""

import copy
import json
from pathlib import Path

import pytest

from implied.method.arithmetic import combine, recompute
from implied.method.l1 import (ALL_CHECKS, EXHAUSTIVE_SUM_TOL, check_file, check_records,
                               registrable_domain)

FIX = Path(__file__).resolve().parent / "fixtures"
EXPECTED = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
GOOD = sorted(n for n in EXPECTED if n.startswith("fx"))


def load(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def fresh(d):
    """Re-derive updates/calibration/q from the inputs so only the thing under test can fail."""
    if d.get("decomposition"):
        x = d["decomposition"]
        x["combined_p"] = combine(x["formula"], {s["id"]: s["p"] for s in x["sub_questions"]},
                                  x.get("expression"))
    r = recompute(d)
    d["updates"].update({k: r[k] for k in ("prior", "logit_prior", "sum_log_lr", "logit_q_raw", "q_raw")})
    d["calibration"]["q"] = r["q"]
    d["q"] = r["q"]
    return d


def one(d):
    return check_records([d])["records"][0]


def checks(d):
    return one(d)["checks"]


def failed(d):
    return sorted(k for k, v in checks(d).items() if not v["ok"])


def mutated(name, fn, refresh=True):
    d = copy.deepcopy(load(name))
    fn(d)
    return fresh(d) if refresh else d


# --------------------------------------------------------------------------- fixtures

@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_fixture_alone_matches_expected(name):
    rep = one(load(name))
    assert rep["pass"] is EXPECTED[name]["pass"]
    assert sorted(k for k, v in rep["checks"].items() if not v["ok"]) == EXPECTED[name]["failed_checks"]
    assert rep["record_id"] == name and rep["method_version"] == "method-v0.7"


def test_bad01_fails_the_documented_checks():
    assert EXPECTED["bad01_violations"]["failed_checks"] == [
        "arithmetic", "base_rate", "calibration", "evidence_direction", "large_update_sources",
        "source_dates"]


def test_all_good_fixtures_as_one_batch_pass_with_family_checks():
    rep = check_records([load(n) for n in GOOD])
    assert rep["summary"]["n_pass"] == len(GOOD)
    by = {r["record_id"]: r["checks"] for r in rep["records"]}
    assert by["fx07_ladder_t3"]["coh_ladder"]["ok"] and by["fx08_ladder_t4"]["coh_ladder"]["ok"]
    assert by["fx09_exclusive_a"]["coh_exclusive"]["ok"] and by["fx10_exclusive_b"]["coh_exclusive"]["ok"]
    assert by["fx11_event_a"]["coh_conjunction"]["ok"] and by["fx12_a_and_b"]["coh_conjunction"]["ok"]
    assert not any(k.startswith("coh_") for k in by["fx01_forecast_base_rate"])
    # alone, family members get no family checks (nothing to compare with)
    assert not any(k.startswith("coh_") for k in checks(load("fx07_ladder_t3")))


# --------------------------------------------------------------------------- per-record checks

def test_schema_failure_stops_other_checks():
    d = load("fx01_forecast_base_rate")
    d["q"] = 3.0
    rep = check_records([d, ValueError("Expecting value"), {"no": "record"}])["records"]
    assert list(rep[0]["checks"]) == ["schema"] and not rep[0]["pass"]
    assert "q" in rep[0]["checks"]["schema"]["detail"]
    assert rep[1]["checks"]["schema"]["detail"].startswith("not JSON") and rep[1]["record_id"] == "line-2"
    assert rep[2]["record_id"] == "line-3" and not rep[2]["pass"]


def test_arithmetic_tolerance_is_1e6():
    d = copy.deepcopy(load("fx01_forecast_base_rate"))
    d["updates"]["q_raw"] += 5e-7
    d["calibration"]["q"] = d["q"] = d["updates"]["q_raw"]
    assert checks(d)["arithmetic"]["ok"]
    d["updates"]["q_raw"] += 2e-6
    d["calibration"]["q"] = d["q"] = d["updates"]["q_raw"]
    c = checks(d)
    assert not c["arithmetic"]["ok"] and "q_raw" in c["arithmetic"]["detail"]
    assert c["calibration"]["ok"]


@pytest.mark.parametrize("field", ["prior", "logit_prior", "sum_log_lr", "logit_q_raw"])
def test_arithmetic_checks_every_intermediate(field):
    d = copy.deepcopy(load("fx02_hidden_price_decomposition"))
    d["updates"][field] += 0.01
    c = checks(d)["arithmetic"]
    assert not c["ok"] and field in c["detail"]


def test_arithmetic_uses_enabled_evidence_only():
    d = mutated("fx03_large_update_disabled", lambda d: None)
    d["evidence"][2]["enabled"] = True     # recorded sums now stale
    assert "arithmetic" in failed(d)


def test_decomposition_check():
    assert checks(load("fx02_hidden_price_decomposition"))["decomposition"]["ok"]
    assert "decomposition" not in checks(load("fx01_forecast_base_rate"))
    d = copy.deepcopy(load("fx06_custom_expression"))   # prior from base rate: only decomposition fails
    d["decomposition"]["combined_p"] = 0.5
    assert failed(d) == ["decomposition"]
    d = copy.deepcopy(load("fx02_hidden_price_decomposition"))   # prior from it: both fail
    d["decomposition"]["combined_p"] = 0.5
    d["updates"]["prior"] = 0.5
    assert failed(d) == ["arithmetic", "decomposition"]
    d = copy.deepcopy(load("fx06_custom_expression"))
    d["decomposition"]["expression"] = "__import__('os').getcwd()"
    c = checks(d)
    assert not c["decomposition"]["ok"] and "disallowed" in c["decomposition"]["detail"]
    assert not c["arithmetic"]["ok"]
    d = copy.deepcopy(load("fx05_noisy_or_no_market"))
    d["decomposition"]["formula"] = "sum_exclusive"
    d["decomposition"]["sub_questions"][0]["p"] = 0.9
    assert not checks(d)["decomposition"]["ok"]


def test_calibration_check():
    d = copy.deepcopy(load("fx01_forecast_base_rate"))
    d["q"] = 0.5
    c = checks(d)["calibration"]
    assert not c["ok"] and "calibration.q" in c["detail"]
    d = copy.deepcopy(load("fx04_stale_anchor_h1"))
    assert checks(d)["calibration"]["ok"]
    d["calibration"]["q"] = d["q"] = d["updates"]["q_raw"]   # forgot to apply H1
    assert not checks(d)["calibration"]["ok"]
    d = copy.deepcopy(load("fx04_stale_anchor_h1"))
    del d["calibration"]["params"]["w"]
    c = checks(d)["calibration"]
    assert not c["ok"] and "missing" in c["detail"]


def test_source_dates_check():
    assert checks(load("fx04_stale_anchor_h1"))["source_dates"]["ok"]
    late = mutated("fx01_forecast_base_rate",
                   lambda d: d["evidence"][0].update(published_at="2026-11-20T00:00:01Z"))
    assert failed(late) == ["source_dates"]
    exact = mutated("fx01_forecast_base_rate",
                    lambda d: d["evidence"][0].update(published_at="2026-11-20T00:00:00Z"))
    assert failed(exact) == []
    same_day = mutated("fx01_forecast_base_rate", lambda d: d["evidence"][0].update(published_at="2026-11-20"))
    assert failed(same_day) == ["source_dates"]            # date-only on the as_of day is too late
    prev_day = mutated("fx01_forecast_base_rate", lambda d: d["evidence"][0].update(published_at="2026-11-19"))
    assert failed(prev_day) == []
    missing = mutated("fx01_forecast_base_rate", lambda d: d["evidence"][1].update(published_at=None))
    c = checks(missing)["source_dates"]
    assert not c["ok"] and "e2: no published_at" in c["detail"]
    disabled = mutated("fx03_large_update_disabled", lambda d: d["evidence"][2].update(published_at="2026-12-01"))
    assert failed(disabled) == ["source_dates"]            # disabled items are still dated
    base = mutated("fx01_forecast_base_rate",
                   lambda d: d["base_rate"].update(source_published_at="2026-11-25"))
    assert "base_rate" in checks(base)["source_dates"]["detail"] and failed(base) == ["source_dates"]


@pytest.mark.parametrize("change,needle", [
    ({"n": None}, "n missing"), ({"n": 0}, "n missing"), ({"source": None}, "no source"),
    ({"source": "  "}, "no source"), ({"computation": ""}, "no computation"),
    ({"p0": 0.0}, "strictly"), ({"p0": 1.0}, "strictly"),
])
def test_base_rate_check(change, needle):
    d = mutated("fx01_forecast_base_rate", lambda d: d["base_rate"].update(change))
    c = checks(d)["base_rate"]
    assert not c["ok"] and needle in c["detail"]
    assert failed(d) == ["base_rate"]


def test_registrable_domain():
    cases = {
        "https://www.example.com/a": "example.com", "https://a.b.news.example.com:8080/x": "example.com",
        "https://wire.example.co.uk/f": "example.co.uk", "https://example.co.uk": "example.co.uk",
        "https://www.abc.net.au/news": "abc.net.au", "https://EXAMPLE.ORG./x": "example.org",
        "https://alice.substack.com/p/1": "alice.substack.com", "https://bob.github.io/": "bob.github.io",
        "http://192.168.0.1/x": "192.168.0.1", "https://example.io/x": "example.io",
        "news.example.com": "example.com", "": "",
    }
    for url, want in cases.items():
        assert registrable_domain(url) == want, url
    assert registrable_domain("https://alice.substack.com") != registrable_domain("https://bob.substack.com")


def test_large_update_source_rule():
    def ev(d, specs):
        d["evidence"] = [dict(d["evidence"][0], id=f"e{i}", source_url=u, log_lr=v,
                              direction="up" if v > 0 else "down") for i, (u, v) in enumerate(specs, 1)]
    one_domain = mutated("fx01_forecast_base_rate", lambda d: ev(d, [
        ("https://www.example.com/a", 0.7), ("https://news.example.com/b", 0.5)]))
    c = checks(one_domain)["large_update_sources"]
    assert not c["ok"] and "1 registrable domain" in c["detail"] and failed(one_domain) == ["large_update_sources"]
    opposite = mutated("fx01_forecast_base_rate", lambda d: ev(d, [
        ("https://www.example.com/a", 0.9), ("https://news.example.com/b", 0.5), ("https://example.org/c", -0.1)]))
    assert not checks(opposite)["large_update_sources"]["ok"]   # the counter-item does not count
    two = mutated("fx01_forecast_base_rate", lambda d: ev(d, [
        ("https://example.com/a", -0.7), ("https://example.org/b", -0.5)]))
    assert checks(two)["large_update_sources"]["ok"]            # negative large update, 2 domains
    exactly_one = mutated("fx01_forecast_base_rate", lambda d: ev(d, [("https://example.com/a", 1.0)]))
    assert "not a large update" in checks(exactly_one)["large_update_sources"]["detail"]
    disabled_big = mutated("fx03_large_update_disabled", lambda d: d["evidence"][1].update(enabled=False))
    assert checks(disabled_big)["large_update_sources"]["ok"]   # enabled sum 0.6: not large


def test_evidence_direction_check():
    d = copy.deepcopy(load("fx01_forecast_base_rate"))
    d["evidence"][0]["direction"] = "down"
    assert failed(d) == ["evidence_direction"]
    d = copy.deepcopy(load("fx05_noisy_or_no_market"))
    assert checks(d)["evidence_direction"]["ok"]                # a neutral item with log_lr 0
    d["evidence"][0]["direction"] = "up"
    assert failed(d) == ["evidence_direction"]
    nothing = mutated("fx01_forecast_base_rate", lambda d: d.update(evidence=[]))
    assert "evidence_direction" not in checks(nothing) and failed(nothing) == []


def test_mode_consistency_check():
    hp = copy.deepcopy(load("fx02_hidden_price_decomposition"))
    hp["log"]["market_price_seen"] = 0.6
    assert failed(hp) == ["mode_consistency"]
    hp["log"]["market_price_seen"] = None
    hp["log"]["anchor_price"] = 0.6
    assert failed(hp) == ["mode_consistency"]
    sa = copy.deepcopy(load("fx04_stale_anchor_h1"))
    sa["log"]["anchor_price"] = None
    assert failed(sa) == ["mode_consistency"]
    sa = copy.deepcopy(load("fx04_stale_anchor_h1"))
    sa["log"]["anchor_as_of"] = "2026-11-21T00:00:00Z"
    assert "after as_of" in checks(sa)["mode_consistency"]["detail"]
    nm = copy.deepcopy(load("fx05_noisy_or_no_market"))
    nm["question"]["market_ticker"] = "SYN-X"
    assert failed(nm) == ["mode_consistency"]
    assert checks(load("fx01_forecast_base_rate"))["mode_consistency"]["ok"]


def test_coherence_declared_check():
    d = copy.deepcopy(load("fx12_a_and_b"))
    assert checks(d)["coherence_declared"]["ok"]
    d["coherence"][0]["ok"] = False
    assert failed(d) == ["coherence_declared"]
    d = copy.deepcopy(load("fx12_a_and_b"))
    d["coherence"][0]["values"]["self"] = 0.9
    assert "values.self" in checks(d)["coherence_declared"]["detail"]
    assert "coherence_declared" not in checks(load("fx01_forecast_base_rate"))


# --------------------------------------------------------------------------- family checks

def with_p0(name, p0, **q_updates):
    d = copy.deepcopy(load(name))
    d["base_rate"]["p0"] = p0
    for k, v in q_updates.items():
        d["question"][k] = v
    return fresh(d)


def batch(*ds):
    return {r["record_id"]: r for r in check_records(list(ds))["records"]}


def test_ladder_violation_flags_both_rungs():
    rep = batch(with_p0("fx07_ladder_t3", 0.3), with_p0("fx08_ladder_t4", 0.5))
    for rid in ("fx07_ladder_t3", "fx08_ladder_t4"):
        assert not rep[rid]["pass"]
        assert [k for k, v in rep[rid]["checks"].items() if not v["ok"]] == ["coh_ladder"]
        assert "breaks nonincreasing" in rep[rid]["checks"]["coh_ladder"]["detail"]


def test_ladder_nondecreasing_and_middle_rung():
    def rung(name, key, p0, rid):
        d = with_p0(name, p0)
        d["record_id"] = rid
        d["question"]["question_id"] = rid
        d["question"]["family_relation"]["ladder"].update(order_key=key, monotone="nondecreasing")
        return d
    ok = batch(rung("fx07_ladder_t3", 1, 0.2, "r1"), rung("fx07_ladder_t3", 2, 0.4, "r2"),
               rung("fx07_ladder_t3", 3, 0.6, "r3"))
    assert all(r["checks"]["coh_ladder"]["ok"] for r in ok.values())
    bad = batch(rung("fx07_ladder_t3", 1, 0.2, "r1"), rung("fx07_ladder_t3", 2, 0.7, "r2"),
                rung("fx07_ladder_t3", 3, 0.6, "r3"))
    assert bad["r1"]["checks"]["coh_ladder"]["ok"]
    assert not bad["r2"]["checks"]["coh_ladder"]["ok"] and not bad["r3"]["checks"]["coh_ladder"]["ok"]


def test_ladder_mixed_declarations_fail():
    a, b = load("fx07_ladder_t3"), load("fx08_ladder_t4")
    b["question"]["family_relation"]["ladder"]["monotone"] = "nondecreasing"
    rep = batch(a, b)
    assert "mixed monotone" in rep["fx07_ladder_t3"]["checks"]["coh_ladder"]["detail"]
    assert not rep["fx08_ladder_t4"]["pass"]


def test_exclusive_groups():
    assert all(r["pass"] for r in batch(load("fx09_exclusive_a"), load("fx10_exclusive_b")).values())
    over = batch(with_p0("fx09_exclusive_a", 0.75), with_p0("fx10_exclusive_b", 0.3))   # 1.05 > 1.02
    assert not over["fx09_exclusive_a"]["checks"]["coh_exclusive"]["ok"]
    near = batch(with_p0("fx09_exclusive_a", 0.71), with_p0("fx10_exclusive_b", 0.3))   # 1.01: within tol
    assert near["fx10_exclusive_b"]["checks"]["coh_exclusive"]["ok"] and EXHAUSTIVE_SUM_TOL == 0.02
    under = batch(with_p0("fx09_exclusive_a", 0.5), with_p0("fx10_exclusive_b", 0.3))   # 0.8, exhaustive
    assert not under["fx09_exclusive_a"]["checks"]["coh_exclusive"]["ok"]


def _excl(d, **facet):
    d["question"]["family_relation"]["exclusive"].update(facet)
    return d


def test_exclusive_non_exhaustive_and_incomplete():
    a = _excl(with_p0("fx09_exclusive_a", 0.5), exhaustive=False, n_outcomes=None)
    b = _excl(with_p0("fx10_exclusive_b", 0.3), exhaustive=False, n_outcomes=None)
    assert batch(a, b)["fx09_exclusive_a"]["checks"]["coh_exclusive"]["ok"]      # 0.8 <= 1
    a2 = _excl(with_p0("fx09_exclusive_a", 0.8), exhaustive=False, n_outcomes=None)
    assert not batch(a2, b)["fx09_exclusive_a"]["checks"]["coh_exclusive"]["ok"]  # 1.1 > 1
    c = _excl(with_p0("fx09_exclusive_a", 0.5), n_outcomes=3)
    d = _excl(with_p0("fx10_exclusive_b", 0.3), n_outcomes=3)
    r = batch(c, d)["fx09_exclusive_a"]["checks"]["coh_exclusive"]
    assert r["ok"] and "<= 1 only" in r["detail"]                                # incomplete group
    e = _excl(with_p0("fx09_exclusive_a", 0.5), exhaustive=False)
    assert "mixed exhaustive" in batch(e, load("fx10_exclusive_b"))["fx09_exclusive_a"]["checks"]["coh_exclusive"]["detail"]
    f = _excl(with_p0("fx09_exclusive_a", 0.5), n_outcomes=1)
    g = _excl(with_p0("fx10_exclusive_b", 0.3), n_outcomes=1)
    assert "more members" in batch(f, g)["fx10_exclusive_b"]["checks"]["coh_exclusive"]["detail"]


@pytest.mark.parametrize("kind,check", [("conjunction", "coh_conjunction"),
                                        ("primary_general", "coh_primary_general"),
                                        ("subset", "coh_subset")])
def test_implication_kinds(kind, check):
    a = load("fx11_event_a")
    ab = copy.deepcopy(load("fx12_a_and_b"))
    ab["question"]["family_relation"]["implies"][0]["kind"] = kind
    assert batch(a, ab)["fx12_a_and_b"]["checks"][check]["ok"]
    ab = with_p0("fx12_a_and_b", 0.6)
    ab["question"]["family_relation"]["implies"][0]["kind"] = kind
    ab["coherence"] = []
    rep = batch(a, ab)
    for rid in ("fx11_event_a", "fx12_a_and_b"):
        assert not rep[rid]["checks"][check]["ok"], rid
        assert ">" in rep[rid]["checks"][check]["detail"]


def test_grouping_by_runner_and_day_and_missing_targets():
    other_runner = copy.deepcopy(load("fx08_ladder_t4"))
    other_runner["log"]["runner_id"] = "another-runner"
    rep = batch(with_p0("fx07_ladder_t3", 0.3), fresh(other_runner))
    assert not any(k.startswith("coh_") for r in rep.values() for k in r["checks"])
    other_day = copy.deepcopy(load("fx08_ladder_t4"))
    other_day["as_of"] = "2026-11-21T00:00:00Z"
    rep = batch(load("fx07_ladder_t3"), other_day)
    assert not any(k.startswith("coh_") for r in rep.values() for k in r["checks"])
    rep = batch(load("fx12_a_and_b"))      # target A not in the batch
    assert not any(k.startswith("coh_") for k in rep["fx12_a_and_b"]["checks"])


def test_latest_duplicate_per_question_is_used():
    early = with_p0("fx08_ladder_t4", 0.9)                  # would violate the ladder
    early["record_id"] = "fx08_early"
    late = copy.deepcopy(load("fx08_ladder_t4"))
    late["as_of"] = "2026-11-20T06:00:00Z"
    late["record_id"] = "fx08_late"
    rep = batch(load("fx07_ladder_t3"), early, late)
    assert rep["fx07_ladder_t3"]["checks"]["coh_ladder"]["ok"]
    assert rep["fx08_late"]["checks"]["coh_ladder"]["ok"]
    assert "coh_ladder" not in rep["fx08_early"]["checks"]


# --------------------------------------------------------------------------- summary and files

def test_summary_counts():
    rep = check_records([load(n) for n in GOOD] + [load("bad01_violations"), {"bad": 1}])
    s = rep["summary"]
    assert s["n_records"] == len(GOOD) + 2 and s["n_pass"] == len(GOOD)
    assert s["pass_rate"] == pytest.approx(len(GOOD) / (len(GOOD) + 2))
    assert s["n_schema_fail"] == 1
    assert s["checks"]["schema"] == {"n": len(GOOD) + 2, "n_ok": len(GOOD) + 1,
                                     "pass_rate": pytest.approx((len(GOOD) + 1) / (len(GOOD) + 2))}
    assert s["checks"]["arithmetic"]["n"] == len(GOOD) + 1 and s["checks"]["arithmetic"]["n_ok"] == len(GOOD)
    assert s["checks"]["coh_ladder"]["n"] == 2
    assert set(s["checks"]) <= set(ALL_CHECKS)
    assert s["checker_method_version"] == "method-v0.7"
    for r in rep["records"]:
        assert set(r) - {"snippet_only", "n_enabled_evidence"} == {"record_id", "line", "question_id", "method_version", "pass",
                                                                   "checks", "warnings"}
        for c in r["checks"].values():
            assert set(c) == {"ok", "detail"} and isinstance(c["ok"], bool)
    assert check_records([])["summary"]["pass_rate"] is None


def test_check_file_reports_line_numbers(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(load("fx01_forecast_base_rate")) + "\n\n{oops\n"
                 + json.dumps(load("bad01_violations")) + "\n", encoding="utf-8")
    rep = check_file(p)
    assert [r["line"] for r in rep["records"]] == [1, 3, 4]
    assert [r["pass"] for r in rep["records"]] == [True, False, False]
    assert rep["records"][1]["record_id"] == "line-3"
