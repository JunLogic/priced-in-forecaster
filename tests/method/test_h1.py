"""The H1 calibrator: the date split, the identity fallback, determinism, and what the fit recovers."""

import json
import random

import pytest

from implied.method import h1
from implied.method.arithmetic import expit, logit
from implied.method.h1 import H1Error, Pair, apply, fit, fit_platt
from implied.method.l1 import check_record
from implied.method.schema import load_records, record_to_dict

from m4_helpers import AS_OF, DUE, loose_targets, rec, tgt  # noqa: F401

CUT = "2026-12-20T00:00:00Z"


def pairs(n=60, seed=1, a=0.3, b=0.5, per=2, day="2026-12-10"):
    """Over-confident forecasts: the truth is expit(a + b * logit(q_raw))."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        x = rng.gauss(0, 1.5)
        out.append(Pair(f"r{i:03d}", f"c{i // per}", f"{day}T00:00:00Z", expit(x), expit(a + b * x), f"{day}T00:00:00Z"))
    return out


def test_platt_recovers_the_map_and_stays_at_the_identity_without_data():
    ps = pairs(400)
    a, b = fit_platt([logit(p.q_raw) for p in ps], [p.y for p in ps], ridge=1e-6)
    assert (a, b) == (pytest.approx(0.3, abs=1e-3), pytest.approx(0.5, abs=1e-3))
    assert fit_platt([], []) == (0.0, 1.0)
    xs = [-2.0, -1.0, 1.0, 2.0] * 20
    assert fit_platt(xs, [0.9, 0.7, 0.3, 0.1] * 20)[1] == 0.0                 # never a reversed map


def test_fit_improves_over_confident_forecasts():
    out = fit(pairs(), CUT)
    ce = out["fit"]["cross_entropy"]
    assert out["method"] == "H1" and 0 <= out["params"]["w"] <= 1 and out["params"]["b"] < 1
    assert ce["platt_and_shrink_out_of_fold"] <= ce["platt_out_of_fold"] + 1e-12 < ce["identity"]
    assert out["fit"]["n"] == 60 and out["fit"]["n_clusters"] == 30 and out["fit"]["last_as_of"] == "2026-12-10T00:00:00Z"


def test_useless_forecasts_shrink_to_the_base_rate():
    rng = random.Random(3)
    ps = [Pair(f"r{i}", f"c{i}", AS_OF, expit(rng.gauss(0, 3)), 0.2 if i % 2 else 0.3, AS_OF) for i in range(80)]
    out = fit(ps, CUT)
    for q_raw in (0.02, 0.5, 0.98):
        assert h1.apply_h1(q_raw, out["params"]) == pytest.approx(0.25, abs=0.06)


def test_a_record_after_the_cutoff_never_influences_the_fit():
    early = pairs()
    late = Pair("late", "cx", CUT, 0.9, 0.1, CUT)                              # exactly on the cutoff: too late
    with pytest.raises(H1Error, match="late: as_of"):
        fit([*early, late], CUT)
    unknown = Pair("t7", "cx", "2026-12-15T00:00:00Z", 0.9, 0.1, "2026-12-22T00:00:00Z")
    with pytest.raises(H1Error, match="its label was known only at"):
        fit([*early, unknown], CUT)                                            # forecast before, label after
    with pytest.raises(H1Error, match="no label"):
        fit([*early, Pair("n", "cx", AS_OF, 0.5, None, None)], CUT)


def test_identity_when_the_sample_is_small():
    for ps in (pairs(29), pairs(60, per=10)):                                  # 29 records; 6 clusters
        out = fit(ps, CUT)
        assert out["method"] == "identity" and out["params"] == {} and out["why"].startswith("identity:")
    assert fit([], CUT)["method"] == "identity"
    assert fit(pairs(30), CUT)["method"] == "H1"


def test_deterministic_and_independent_of_order():
    ps = pairs()
    shuffled = random.Random(9).sample(ps, len(ps))
    assert json.dumps(fit(ps, CUT)) == json.dumps(fit(shuffled, CUT))


def test_folds_keep_clusters_whole_and_are_all_used():
    f = h1.folds_of([f"c{i}" for i in range(10)] * 2)
    assert sorted(f.values()) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_apply_gives_a_record_that_passes_l1():
    out = fit(pairs(), CUT, arm="frontier-sonnet")
    late = rec("A1", 0.8, as_of="2026-12-21T00:00:00Z")
    new = apply(late, out)
    assert new.q == new.calibration.q == h1.apply_h1(late.updates.q_raw, out["params"]) != late.q
    checks = check_record(new)
    checks = checks.get("checks", checks)
    assert checks["arithmetic"]["ok"] and checks["calibration"]["ok"]
    assert record_to_dict(new)["evidence"] == record_to_dict(late)["evidence"]
    with pytest.raises(H1Error, match="before the fit's cutoff"):
        apply(rec("A1", 0.8), out)
    with pytest.raises(H1Error, match="arm"):
        apply(rec("A1", 0.8, runner="local", model="m", as_of="2026-12-21T00:00:00Z"), out)
    same = apply(late, fit(pairs(5), CUT))
    assert same.q == late.updates.q_raw and same.calibration.method == "identity"


def write(tmp_path, n=40, mode="forecast", t7=0.35):
    recs = [rec(f"T{i}", 0.2 + 0.01 * i, mode) for i in range(n)]
    tgts = [tgt(f"T{i}", 0.3, f"E{i}", mode, t7=t7) for i in range(n)]
    r, t = tmp_path / "r.jsonl", tmp_path / "t.jsonl"
    r.write_text("\n".join(json.dumps(record_to_dict(x)) for x in recs), encoding="utf-8")
    t.write_text("\n".join(json.dumps(x) for x in tgts), encoding="utf-8")
    return r, t


def test_command_fit_and_apply(tmp_path, capsys):
    r, t = write(tmp_path)
    p = tmp_path / "params.json"
    base = ["fit", "--records", str(r), "--targets", str(t), "--mode", "forecast", "--now", "2026-12-25T00:00:00Z", "--out", str(p)]
    assert h1.main([*base, "--cutoff", "2026-12-18T00:00:00Z"]) == 1          # forecasts before, t+7 prices after
    assert "refused" in capsys.readouterr().err and not p.exists()
    assert h1.main([*base, "--cutoff", "2026-12-18T00:00:00Z", "--drop-unusable"]) == 0
    assert json.loads(p.read_text())["fit"]["n_dropped_unusable"] == 40 and json.loads(p.read_text())["method"] == "identity"
    assert h1.main([*base, "--cutoff", DUE]) == 0
    fitted = json.loads(p.read_text())
    assert fitted["method"] == "H1" and fitted["fit"]["n"] == 40 and fitted["fit"]["target_kind"] == "price_t_plus_7"
    assert "D-49" in capsys.readouterr().err
    later = tmp_path / "later.jsonl"
    later.write_text(json.dumps(record_to_dict(rec("Z", 0.7, "forecast", as_of="2026-12-19T00:00:00Z"))), encoding="utf-8")
    assert h1.main(["apply", "--records", str(later), "--params", str(p), "--out", str(tmp_path / "o.jsonl")]) == 0
    assert load_records(tmp_path / "o.jsonl")[0].calibration.method == "H1"
    assert h1.main(["apply", "--records", str(r), "--params", str(p), "--out", str(tmp_path / "x.jsonl")]) == 1


def test_command_leaves_flagged_records_out(tmp_path, capsys):
    r, t = write(tmp_path, mode="hidden_price")
    p = tmp_path / "params.json"
    base = ["fit", "--records", str(r), "--targets", str(t), "--mode", "hidden_price", "--cutoff", CUT, "--out", str(p)]
    assert h1.main(base) == 1                                                  # no leak report
    lk = tmp_path / "leaks.json"
    lk.write_text(json.dumps({"records": [{"record_id": f"T{i}|frontier-sonnet", "flag": i < 5, "reasons": [], "scanned": True,
                                           "policy": "denied", "near_target_checked": True} for i in range(38)]}), encoding="utf-8")
    assert h1.main([*base, "--leaks", str(lk)]) == 0
    f = json.loads(p.read_text())["fit"]
    assert (f["n"], f["n_left_out_by_leak_scan"]) == (33, 7)                   # 5 flagged, 2 not scanned
    capsys.readouterr()
