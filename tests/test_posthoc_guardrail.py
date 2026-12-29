"""Post-hoc cross-event guardrail over saved scorer records (scripts/train_v1/posthoc_guardrail.py)."""

import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    path = os.path.join(ROOT, "scripts", "train_v1", "posthoc_guardrail.py")
    spec = importlib.util.spec_from_file_location("train_v1_posthoc_guardrail", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.dirname(path))
    return mod


pg = _load()

EVENTS = {"v:T": "E", "v:S1": "E", "v:S2": "E", "v:X": "F", "v:N": "G"}


def rec(spec, *, valid=True, copy_nearest=False, stratum="siblings", event="E", task="masked:v:T:2026-09-10:h7",
        kl_model=0.5, kl_nearest=0.2, kl_heuristic=0.3, cohort="continuing"):
    return {"task_id": task, "event": event, "stratum": stratum, "cohort": cohort, "valid": valid,
            "family": spec["family"] if valid else None, "copy_nearest": copy_nearest, "p_model": 0.9,
            "p_nearest": 0.4, "p_heuristic": 0.5, "kl_model": kl_model, "kl_nearest": kl_nearest,
            "kl_heuristic": kl_heuristic, "text": json.dumps(spec)}


def test_target_id_handles_colons_in_market_ids():
    assert pg.target_id("masked:polymarket:2668006:2026-10-13:h7") == "polymarket:2668006"
    assert pg.target_id("masked:a:b:c:2026-10-13:h7") == "a:b:c"
    with pytest.raises(ValueError):
        pg.target_id("nonsense")


def test_within_event_partition_is_untouched():
    r = rec({"family": "partition", "inputs": ["v:S1", "v:S2"]})
    g = pg.guard_record(r, EVENTS)
    assert not g["guard_fired"] and not g["guard_changed"] and g["guard_cross"] == []
    assert g["kl_model"] == 0.5 and g["family"] == "partition"


def test_cross_event_partition_becomes_copy_nearest_at_nearest_loss():
    r = rec({"family": "partition", "inputs": ["v:S1", "v:X"]})
    g = pg.guard_record(r, EVENTS)
    assert g["guard_fired"] and g["guard_changed"] and g["guard_cross"] == ["v:X"]
    assert g["kl_model"] == r["kl_nearest"] and g["p_model"] == r["p_nearest"]
    assert g["family"] == "copy" and g["copy_nearest"]
    assert r["kl_model"] == 0.5 and r["family"] == "partition"  # pure: input not modified


def test_cross_event_copy_nearest_fires_but_does_not_change():
    r = rec({"family": "copy", "input": "v:N"}, copy_nearest=True, kl_model=0.2)
    g = pg.guard_record(r, EVENTS)
    assert g["guard_fired"] and not g["guard_changed"] and g["kl_model"] == 0.2


def test_cross_event_ladder_and_copy_are_replaced():
    for spec in ({"family": "ladder", "inputs": ["v:S1", "v:N"], "dimension": "threshold"},
                 {"family": "copy", "input": "v:X", "complement": True}):
        g = pg.guard_record(rec(spec), EVENTS)
        assert g["guard_changed"] and g["kl_model"] == 0.2


def test_invalid_and_prior_records_are_untouched():
    bad = rec({"family": "partition", "inputs": ["v:X"]}, valid=False, kl_model=0.2)
    assert not pg.guard_record(bad, EVENTS)["guard_fired"]
    prior = rec({"family": "prior", "p": 0.3})
    assert not pg.guard_record(prior, EVENTS)["guard_fired"]


def test_think_block_and_prose_are_stripped():
    r = rec({"family": "copy", "input": "v:X"})
    r["text"] = '<think>{"family": "copy", "input": "v:S1"}</think>\nHere: ' + r["text"]
    assert pg.guard_record(r, EVENTS)["guard_cross"] == ["v:X"]


def test_errors_are_loud():
    with pytest.raises(KeyError):  # unknown input id is never assumed same-event
        pg.guard_record(rec({"family": "copy", "input": "v:??"}), EVENTS)
    with pytest.raises(ValueError):  # record event must match the target's series
        pg.guard_record(rec({"family": "copy", "input": "v:X"}, event="F"), EVENTS)
    r = rec({"family": "copy", "input": "v:X"})
    r["family"] = "ladder"
    with pytest.raises(ValueError):
        pg.guard_record(r, EVENTS)


def test_analyse_counts_and_effect_sign():
    recs = [rec({"family": "partition", "inputs": ["v:S1", "v:X"]}, task=f"masked:v:T:2026-09-1{i}:h7")
            for i in range(3)]
    recs.append(rec({"family": "partition", "inputs": ["v:S1", "v:S2"]}, task="masked:v:T:2026-09-19:h7",
                    kl_model=0.1))
    a = pg.analyse(recs, EVENTS)["groups"]["overall"]
    assert a["n"] == 4 and a["changed"] == 0.75 and a["fired"] == 0.75
    assert a["partitions"] == {"n": 4, "partitions": 4, "cross_event": 3, "within_event": 1, "partition_rate": 1.0,
                               "cross_event_partition_rate": 0.75, "cross_event_share_of_partitions": 0.75}
    # unguarded mean kl 0.4, guarded (0.2*3 + 0.1)/4 = 0.175: the guardrail helps by 0.225
    assert a["guard_effect"]["mean"] == pytest.approx(0.225)
    assert a["guarded"]["vs_nearest"]["mean"] == pytest.approx((0.2 - 0.1) / 4)
    assert a["unguarded"]["beats"] == 0.25 and a["unguarded"]["loses"] == 0.75  # heuristic kl 0.3
    assert a["guarded"]["beats"] == 1.0 and a["guarded"]["loses"] == 0.0


def test_beats_ties_loses_tie_tolerance():
    rs = [{"kl_heuristic": 0.3, "kl_model": 0.3 + 1e-12}, {"kl_heuristic": 0.3, "kl_model": 0.1},
          {"kl_heuristic": 0.1, "kl_model": 0.3}]
    b = pg.beats_ties_loses(rs)
    assert (b["beats"], b["ties"], b["loses"]) == pytest.approx((1 / 3, 1 / 3, 1 / 3))


def test_partition_only_rule_leaves_other_cross_event_families():
    only = pg.RULES["partition"]
    part = pg.guard_record(rec({"family": "partition", "inputs": ["v:S1", "v:X"]}), EVENTS, only)
    assert part["guard_fired"] and part["guard_changed"] and part["kl_model"] == 0.2
    for spec in ({"family": "ladder", "inputs": ["v:S1", "v:N"], "dimension": "threshold"},
                 {"family": "copy", "input": "v:X"}):
        g = pg.guard_record(rec(spec), EVENTS, only)
        assert not g["guard_fired"] and g["kl_model"] == 0.5 and g["family"] == spec["family"]
        assert g["guard_cross"]  # still recorded, so non-partition cross-event specs can be analysed
    assert pg.RULES["any"] is None


def test_cross_event_non_partition_subsets():
    recs = [rec({"family": "copy", "input": "v:X"}, task="masked:v:T:2026-09-11:h7", kl_model=0.1),
            rec({"family": "copy", "input": "v:N"}, copy_nearest=True, task="masked:v:T:2026-09-12:h7",
                kl_model=0.2),
            rec({"family": "partition", "inputs": ["v:X"]}, task="masked:v:T:2026-09-13:h7"),
            rec({"family": "copy", "input": "v:S1"}, task="masked:v:T:2026-09-14:h7")]
    guarded = pg.apply_guardrail(recs, EVENTS, pg.RULES["partition"])
    out = pg.cross_event_non_partition(recs, guarded)
    assert out["all"]["n"] == 2 and out["not_copy_nearest"]["n"] == 1
    assert out["not_copy_nearest"]["vs_heuristic"]["mean"] == pytest.approx(0.3 - 0.1)
    assert out["not_copy_nearest"]["vs_nearest"]["mean"] == pytest.approx(0.2 - 0.1)
    assert out["family:copy"]["n"] == 1 and out["stratum:siblings"]["n"] == 1
