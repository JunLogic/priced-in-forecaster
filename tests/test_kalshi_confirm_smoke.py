"""D-67b: the smoke set of the Kalshi confirmation. The overlap check refuses any task, event, target or clue of the
cohort or of the exclusion list; the committed smoke.json passes it. No model call, no database, no truth."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from implied.confirm import frozen

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = ROOT / "eval" / "signal_confirm"
spec = importlib.util.spec_from_file_location("_kc_smoke", ROOT / "scripts" / "kalshi_confirm" / "smoke.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)

COHORT = {"events": [{"event": "KXA-26", "tasks": ["masked:kalshi:KXA-26-X:2026-10-01:h7"]}]}
EXCLUDED = {"kalshi_events": {"KXB-26": {"market_ids": ["kalshi:KXB-26-Y"]}},
            "dropped_from_cohort_still_excluded_d59": ["KXD-26"]}


def row(tid="masked:kalshi:KXC-26-Z:2026-05-01:h7", event="KXC-26", target="kalshi:KXC-26-Z", date="2026-05-01",
        clues=("kalshi:KXC-26-W",), stratum="ladder"):
    return {"task_id": tid, "event": event, "target_id": target, "as_of_date": date, "stratum": stratum,
            "question": "Q?", "clues": [{"id": c, "question": "C?", "price": 0.4, "strength": 0.25} for c in clues]}


def test_cohort_names_parse_task_ids():
    names = smoke.cohort_names(COHORT)
    assert names["markets"] == {"kalshi:KXA-26-X"} and names["events"] == {"KXA-26"}


@pytest.mark.parametrize("kw,key", [
    ({"tid": "masked:kalshi:KXA-26-X:2026-10-01:h7"}, "task_in_cohort"),
    ({"event": "KXA-26"}, "event_in_cohort"),
    ({"target": "kalshi:KXA-26-X"}, "target_in_cohort"),
    ({"event": "KXB-26"}, "event_excluded"),
    ({"event": "KXD-26"}, "event_excluded"),
    ({"target": "kalshi:KXB-26-Y"}, "target_excluded"),
    ({"clues": ("kalshi:KXA-26-X",)}, "clue_in_cohort"),
    ({"clues": ("kalshi:KXB-26-Y",)}, "clue_excluded"),
    ({"date": "2026-09-01"}, "as_of_not_before_cutoff"),
])
def test_every_kind_of_overlap_is_refused(kw, key):
    r = row(**kw)
    found = smoke.overlap({r["task_id"]: r}, COHORT, EXCLUDED)
    assert found[key]
    with pytest.raises(SystemExit, match="overlap"):
        smoke.refuse_overlap({r["task_id"]: r}, COHORT, EXCLUDED)


def test_a_clean_row_passes():
    r = row()
    assert set(smoke.refuse_overlap({r["task_id"]: r}, COHORT, EXCLUDED).values()) == {0}


def test_batches_are_one_per_arm_with_the_same_tasks():
    rows = {f"t{i:02}": row(tid=f"t{i:02}") for i in range(20)}
    b = smoke.batches(rows)
    assert set(b) == {"HP", "HP0"} and b["HP"] == b["HP0"] and sorted(b["HP"]) == sorted(rows)
    assert b == smoke.batches(rows)  # seeded


def test_smoke_run_refuses_before_the_freeze(monkeypatch):
    monkeypatch.setattr(smoke, "git", lambda *a: "")
    with pytest.raises(SystemExit, match="committed on its own"):
        smoke.require_freeze()


# ------------------------------------------------------------------ the committed smoke.json
def test_committed_smoke_set_has_no_overlap_and_matches_its_prompts():
    body = json.loads((CONFIRM / "smoke.json").read_text(encoding="utf-8"))
    cohort = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    excluded = json.loads((CONFIRM / "excluded_from_training.json").read_text(encoding="utf-8"))
    rows = body["rows"]
    assert len(rows) == 20 and len({r["event"] for r in rows.values()}) == 20
    assert set(smoke.refuse_overlap(rows, cohort, excluded).values()) == {0}
    assert all(r["as_of_date"] < "2026-09-01" for r in rows.values())
    assert all(c["strength"] == smoke.PLACEHOLDER_STRENGTH for r in rows.values() for c in r["clues"])
    fit = json.loads((CONFIRM / "b_fit.json").read_text(encoding="utf-8"))
    assert body["b"] == fit["b"]
    ps = smoke.prompts(body)
    assert {a: hashlib.sha256(p.encode("utf-8")).hexdigest() for a, p in ps.items()} == body["prompt_sha256"]
    assert ps["HP"].startswith(frozen.INTRO) and "kalshi:" not in ps["HP"] + ps["HP0"]
    assert '"clues"' in ps["HP"] and '"clues"' not in ps["HP0"]
    assert ps["HP"].count("\nk") == ps["HP0"].count("\nk") == 20
