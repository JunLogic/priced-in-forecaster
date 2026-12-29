"""D-85.3: the base-rate service refuses pilot targets and their twins (candidate files only, no prices)."""

import json
from pathlib import Path

import pytest

from implied.method.signals import base_rate as br
from implied.method.signals import pilot_refusal as pr
from tests.method.test_base_rate import OTHER, POL, day, make, singles

CAND = {"as_of": 1, "pull": 1, "pull_id": "20261212T000000Z", "base_rate_refuse_events": ["KXTWIN-26", "KXPILOT-27JAN"],
        "candidates": [{"ticker": "KXPILOT-27JAN-T5", "event_ticker": "KXPILOT-27JAN", "market_id": "kalshi:KXPILOT-27JAN-T5",
                        "twin_events": ["KXTWIN-26"], "cluster_links": ["event:KXPILOT-27JAN", "who:somebody"],
                        "cluster_id": "cluster:KXPILOT-27JAN"}]}


@pytest.fixture
def pilot_dir(tmp_path):
    (tmp_path / "pilot_pull_1_20261212T000000Z.json").write_text(json.dumps(CAND), encoding="utf-8")
    return tmp_path


def table(with_twin=True):
    ev = singles(30, 3)  # 30 unrelated one-market events, 3 YES
    if with_twin:  # the settled twin of the pilot target: six YES markets that would push the rate up
        ev.append(("kalshi", "KXTWIN-26", POL, None, [[OTHER, 2, 3, day("2026-03-10"), 6, 6]]))
    return br.Table(make(ev))


def ask(tbl, pdir, **kw):
    kw = {"question": "Will the thing happen?", "category": "politics", "horizon_days": 45, **kw}
    return br.query(table=tbl, pilot_dir=pdir, **kw)


def test_set_is_built_from_candidate_files_only(pilot_dir):
    s = pr.load_refusal(pilot_dir)
    assert {"KXPILOT-27JAN-T5", "KXPILOT-27JAN", "KXTWIN-26"} <= s.names and not any("SOMEBODY" in n for n in s.names)
    assert s.hits("kalshi:KXPILOT-27JAN-T9") == "KXPILOT-27JAN"  # another strike of the same event
    assert s.hits("KXUNRELATED-26") is None and s.hits(None) is None


def test_missing_folder_is_an_empty_set(tmp_path):
    assert pr.load_refusal(tmp_path / "nope").names == frozenset()


def test_refusal_refreshes_when_a_live_candidate_packet_arrives(tmp_path):
    assert not pr.load_refusal(tmp_path).names
    live = tmp_path / 'live'
    live.mkdir()
    (live / 'pilot_pull_1_X.json').write_text(json.dumps(CAND), encoding='utf-8')
    refusal = pr.load_refusal(tmp_path)
    assert refusal.hits('KXTWIN-26') == 'KXTWIN-26'
    assert refusal.files == ('live/pilot_pull_1_X.json',)


@pytest.mark.parametrize("name", ["KXPILOT-27JAN-T5", "KXPILOT-27JAN", "kalshi:KXPILOT-27JAN", "KXTWIN-26"])
def test_series_naming_target_event_or_twin_is_refused(pilot_dir, name):
    with pytest.raises(br.BaseRateError) as e:
        ask(table(), pilot_dir, series=name)
    assert e.value.code == "pilot_target"


def test_twin_in_the_table_is_removed_from_every_class(pilot_dir):
    with_twin, without = ask(table(), pilot_dir), ask(table(False), pilot_dir)
    assert with_twin["n"] == without["n"] == 30 and with_twin["n_yes"] == 3
    assert with_twin["pilot_refusal"]["events_removed_from_classes"] == 1
    # without a refusal folder the twin does count
    assert ask(table(), pilot_dir / "nope")["n"] == 36


def test_own_event_exclusion_still_works_with_a_pilot_target(pilot_dir):
    r = ask(table(), pilot_dir, exclude_events=["KXPILOT-27JAN"])
    assert r["n"] == 30 and r["excluded_events"][0]["in_table"] is False


def test_unrelated_market_is_answered(pilot_dir):
    r = ask(table(), pilot_dir, series="KXS3")
    assert r["n"] == 1 or "fallback_chain" in r  # answered (no pilot_target error)
    assert r["pilot_refusal"]["candidate_files"] == ["pilot_pull_1_20261212T000000Z.json"]


def test_committed_candidate_files_refuse_a_real_target():
    s = pr.load_refusal()
    assert s.files and len(s.names) > 100
    first = json.loads(sorted(Path(pr.PILOT_DIR).glob("pilot_pull_1_*.json"))[0].read_text(encoding="utf-8"))
    tick = first["candidates"][0]["ticker"]
    with pytest.raises(br.BaseRateError) as e:
        br.query("q?", category="politics", horizon_days=30, series=tick, table=table())
    assert e.value.code == "pilot_target"
