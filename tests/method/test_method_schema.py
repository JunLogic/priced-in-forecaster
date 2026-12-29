"""ForecastRecord schema: round trips, what it enforces, what it leaves to L1. Synthetic only."""

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import implied.method as method
from implied.method.schema import (ForecastRecord, dump_records, iter_jsonl, load_records,
                                   parse_utc, parse_when, record_from_dict, record_json_schema,
                                   record_to_dict)
from implied.method.version import METHOD_VERSION

FIX = Path(__file__).resolve().parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


def load(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def fixture_names():
    return sorted(p.stem for p in FIX.glob("*.json") if p.stem != "expected")


def test_at_least_six_fixtures_and_expected_covers_them():
    names = fixture_names()
    assert len([n for n in names if n.startswith("fx")]) >= 6
    expected = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
    assert sorted(expected) == names


@pytest.mark.parametrize("name", fixture_names())
def test_fixture_round_trips_exactly(name):
    d = load(name)
    rec = record_from_dict(d)
    assert record_to_dict(rec) == d
    assert record_to_dict(ForecastRecord.model_validate_json(json.dumps(d))) == d


def test_jsonl_round_trip_and_bom(tmp_path):
    recs = [record_from_dict(load(n)) for n in fixture_names()]
    p = tmp_path / "r.jsonl"
    assert dump_records(recs, p) == len(recs)
    back = load_records(p)
    assert [record_to_dict(r) for r in back] == [record_to_dict(r) for r in recs]
    # PowerShell writes a BOM and blank lines happen
    q = tmp_path / "bom.jsonl"
    q.write_bytes(b"\xef\xbb\xbf" + p.read_bytes() + b"\n\n")
    assert len(load_records(q)) == len(recs)


def test_load_records_names_the_bad_line(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(load("fx01_forecast_base_rate")) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":2: not JSON"):
        load_records(p)
    items = list(iter_jsonl(p))
    assert items[0][0] == 1 and isinstance(items[0][1], dict)
    assert items[1][0] == 2 and isinstance(items[1][1], Exception)


def bad(mutate, name="fx01_forecast_base_rate"):
    d = copy.deepcopy(load(name))
    mutate(d)
    with pytest.raises(ValidationError):
        record_from_dict(d)


def test_extra_fields_forbidden_except_in_tool_log():
    bad(lambda d: d.update(logLR=1))
    bad(lambda d: d["evidence"][0].update(confidence=0.9))
    d = copy.deepcopy(load("fx01_forecast_base_rate"))
    d["log"]["tool_calls"][0]["duration_s"] = 3.2
    d["log"]["retrieval_log"].append({"url": "https://example.com/x", "status": 200})
    rec = record_from_dict(d)
    assert record_to_dict(rec)["log"]["tool_calls"][0]["duration_s"] == 3.2


@pytest.mark.parametrize("path,value", [
    (("q",), 1.2), (("q",), -0.1), (("base_rate", "p0"), 1.5), (("updates", "q_raw"), float("nan")),
    (("calibration", "q"), 2.0), (("log", "market_price_seen"), 1.01),
])
def test_probabilities_must_be_in_unit_interval(path, value):
    def m(d):
        tgt = d
        for k in path[:-1]:
            tgt = tgt[k]
        tgt[path[-1]] = value
    bad(m)


def test_log_lr_must_be_finite():
    bad(lambda d: d["evidence"][0].update(log_lr=float("inf")))
    bad(lambda d: d["updates"].update(logit_prior=float("nan")))


@pytest.mark.parametrize("value", ["2026-11-20T00:00:00", "2026-11-20", "yesterday", ""])
def test_as_of_must_be_tz_aware_timestamp(value):
    bad(lambda d: d.update(as_of=value))


def test_timestamp_forms_accepted():
    for v in ("2026-11-20T00:00:00Z", "2026-11-20T11:00:00+11:00", "2026-11-20T00:00:00.123456+00:00"):
        d = copy.deepcopy(load("fx01_forecast_base_rate"))
        d["as_of"] = v
        assert record_from_dict(d).as_of == v
    assert parse_utc("2026-11-20T11:00:00+11:00") == datetime(2026, 11, 20, tzinfo=timezone.utc)


def test_parse_when_date_only_is_end_of_day():
    end = parse_when("2026-11-20")
    assert end.tzinfo is not None and end.date().isoformat() == "2026-11-20"
    assert end > parse_utc("2026-11-20T23:59:59Z")
    assert end < parse_utc("2026-11-21T00:00:00Z")
    with pytest.raises(ValueError):
        parse_utc("2026-11-20")
    with pytest.raises(ValueError):
        parse_when("2026-11-20T10:00:00")  # naive


def test_source_url_must_be_http():
    bad(lambda d: d["evidence"][0].update(source_url="ftp://example.com/a"))
    bad(lambda d: d["evidence"][0].update(source_url="example.com/a"))
    bad(lambda d: d["evidence"][0].update(source_url="https://"))


def test_ids_unique_and_identifiers():
    bad(lambda d: d["evidence"][1].update(id="e1"))
    bad(lambda d: d["decomposition"]["sub_questions"][1].update(id="s1"), "fx02_hidden_price_decomposition")
    for sid in ("min", "1a", "s-1", ""):
        bad(lambda d, s=sid: d["decomposition"]["sub_questions"][0].update(id=s), "fx02_hidden_price_decomposition")


def test_cross_field_rules():
    bad(lambda d: d["decomposition"].update(expression=None), "fx06_custom_expression")
    bad(lambda d: d.update(decomposition=None), "fx02_hidden_price_decomposition")
    bad(lambda d: d["question"].update(family_id=None), "fx07_ladder_t3")
    bad(lambda d: d.update(mode="guess"))
    bad(lambda d: d["evidence"][0].update(direction="sideways"))
    bad(lambda d: d["updates"].update(prior_source="vibes"))
    bad(lambda d: d["calibration"].update(method="isotonic"))
    bad(lambda d: d["question"]["family_relation"]["ladder"].update(monotone="up"), "fx07_ladder_t3")


def test_l1_matters_still_parse():
    """Missing n/source, missing published_at and arithmetic errors parse: L1 reports them."""
    d = copy.deepcopy(load("fx01_forecast_base_rate"))
    d["base_rate"]["n"] = None
    d["base_rate"]["source"] = None
    d["evidence"][0]["published_at"] = None
    d["updates"]["q_raw"] = 0.9
    record_from_dict(d)


def test_chain_defaults_to_nulls():
    d = copy.deepcopy(load("fx01_forecast_base_rate"))
    del d["chain"]
    rec = record_from_dict(d)
    assert rec.chain.prev_hash is None and rec.chain.hash is None


def test_json_schema_export():
    s = record_json_schema()
    for k in ("record_id", "mode", "as_of", "question", "base_rate", "decomposition", "evidence",
              "updates", "calibration", "q", "coherence", "log", "chain", "change_log"):
        assert k in s["properties"]


def test_method_version_exported_and_matches_skill():
    assert method.METHOD_VERSION == METHOD_VERSION
    assert re.fullmatch(r"method-v\d+\.\d+", METHOD_VERSION)
    skill = (ROOT / ".claude" / "skills" / "bayes-forecast" / "SKILL.md").read_text(encoding="utf-8")
    assert skill.startswith("---\nname: bayes-forecast\n")
    assert set(re.findall(r"method-v\d+\.\d+", skill)) == {METHOD_VERSION}
    for name in fixture_names():
        assert load(name)["log"]["method_version"] == METHOD_VERSION


def test_package_init_is_lazy():
    import os
    import subprocess
    import sys
    code = ("import sys, implied.method; "
            "print(sorted(m for m in sys.modules if m.startswith('implied.method')))")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=env)
    assert out.stdout.strip() == "['implied.method', 'implied.method.version']"


def test_skill_template_uses_exactly_the_schema_fields():
    """The record template in SKILL.md must not drift from the schema (any change bumps the version)."""
    import textwrap
    from implied.method import schema as S
    skill = (ROOT / ".claude" / "skills" / "bayes-forecast" / "SKILL.md").read_text(encoding="utf-8")
    block = skill.split("## Record template", 1)[1].split("A decomposition block", 1)[0]
    body = textwrap.dedent("\n".join(l for l in block.splitlines()[1:] if l.startswith("    ")))
    tpl = json.loads(body)
    assert set(tpl) == set(S.ForecastRecord.model_fields)
    for key, model in (("question", S.Question), ("base_rate", S.BaseRate), ("updates", S.Updates),
                       ("calibration", S.Calibration), ("log", S.RunLog), ("chain", S.Chain)):
        assert set(tpl[key]) == set(model.model_fields), key
    assert set(tpl["evidence"][0]) == set(S.Evidence.model_fields)
    assert set(tpl["mode"].replace(" ", "").split("|")) == set(S.MODES)
    decomp = json.loads(skill.split("A decomposition block looks like:\n`", 1)[1].split("`.", 1)[0])
    assert set(decomp) == set(S.Decomposition.model_fields)
    assert set(decomp["sub_questions"][0]) == set(S.SubQuestion.model_fields)
    fam = json.loads(skill.split("`family_relation` (copied from the task, never invented) looks like:\n`", 1)[1]
                     .split("`.", 1)[0])
    assert set(fam) == set(S.FamilyRelation.model_fields)
    assert set(fam["ladder"]) == set(S.LadderFacet.model_fields)
    assert set(fam["implies"][0]) == set(S.Implication.model_fields)


def test_the_two_records_called_v06_are_told_apart():
    """The number method-v0.6 was given on two branches: the pilot's ordinary records and the forecaster's records in parts."""
    from implied.method.schema import ForecastRecord, PartsRecord, record_class
    log = {"method_version": "method-v0.6"}
    assert record_class({"log": log, "updates": {"prior_source": "base_rate"}}) is ForecastRecord
    assert record_class({"log": log, "updates": {"prior_source": "parts"}}) is PartsRecord
    assert record_class({"log": {"method_version": METHOD_VERSION}, "updates": {"prior_source": "parts"}}) is ForecastRecord
