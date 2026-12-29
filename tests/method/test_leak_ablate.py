"""The ablation helper: what the rerun is told, that it never learns the leaked number, and the direction maths."""

import json

import pytest

from implied.method import ablate, leak
from implied.method.ablate import AblationError, build_spec, compare, do_not_use
from implied.method.leak import find_numbers
from implied.method.schema import record_to_dict

from m4_helpers import AS_OF, loose_targets, rec, tgt  # noqa: F401

TASK = {"task_id": "A1", "mode": "hidden_price", "ticker": "A1", "as_of": AS_OF, "instructions": "Estimate the probability."}


@pytest.mark.parametrize("q_new,moved,change", [([0.5], "away", 0.1), ([0.62], "towards", -0.02), ([0.6], "not", 0.0),
                                                ([0.66], "not", 0.0), ([0.4, 0.6, 0.5], "away", 0.1)])
def test_direction(q_new, moved, change):
    """Leaked 0.63, old forecast 0.60 (distance 0.03)."""
    out = compare({"record_id": "r", "leaked": 0.63, "q_old": 0.60}, q_new)
    assert out["moved"] == moved and out["distance_old"] == pytest.approx(0.03)
    assert out["distance_change"] == pytest.approx(change)
    assert ("one example" in out["reading"]) == (len(q_new) < 3)


def test_compare_is_invalid_when_the_document_was_used_again():
    out = compare({"record_id": "r", "leaked": 0.63, "q_old": 0.60}, [0.5], ["https://n.example.com/a"])
    assert out["valid"] is False and out["reading"].startswith("invalid")
    with pytest.raises(AblationError):
        compare({"record_id": "r", "leaked": 0.63, "q_old": 0.6}, [])


def test_the_rerun_never_sees_the_leaked_number():
    text = do_not_use(["https://n.example.com/rubio-63-percent", "https://n.example.com/story", "a.example.org"],
                      ["Rubio odds 63%", "Rubio vice president"], 0.63)
    assert "63" not in text and not find_numbers(text)
    assert "any page of n.example.com" in text and "https://n.example.com/story" in text and '"Rubio vice president"' in text
    with pytest.raises(AblationError):
        do_not_use([], ["odds 64%"], 0.63)


def test_spec_keeps_the_task_and_names_the_command():
    spec, new = build_spec(TASK, "A1|r", 0.6, 0.63, ["https://n.example.com/a"], out_dir="D")
    assert {k: v for k, v in new.items() if k != "instructions"} == {k: v for k, v in TASK.items() if k != "instructions"}
    assert new["instructions"].startswith(TASK["instructions"]) and "https://n.example.com/a" in new["instructions"]
    assert spec["command"].startswith("python -m implied.method run --batch ablate-A1 --tasks") and "0.63" not in json.dumps(new)
    with pytest.raises(AblationError):
        build_spec(TASK, "A1|r", 0.6, 63.0, ["https://n.example.com/a"])


def run_folder(d, q, url, text):
    d.mkdir(parents=True)
    r = record_to_dict(rec("A1", q))
    r["question"]["text"] = "Will Marco Rubio be the Republican nominee?"
    (d / "record.json").write_text(json.dumps(r), encoding="utf-8")
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "u", "name": "WebFetch", "input": {"url": url}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "u", "content": text}]}}]), encoding="utf-8")


def test_commands_end_to_end(tmp_path, capsys):
    bad = "https://n.example.com/a"
    run_folder(tmp_path / "b1" / "A1", 0.6, bad, "Traders give Marco Rubio a 63% chance of being the Republican nominee")
    (tmp_path / "t.jsonl").write_text(json.dumps(tgt("A1", 0.62, "EA")), encoding="utf-8")
    (tmp_path / "tasks.jsonl").write_text(json.dumps(TASK), encoding="utf-8")
    lk, out = tmp_path / "l.json", tmp_path / "ab"
    assert leak.main([str(tmp_path / "b1"), "--targets", str(tmp_path / "t.jsonl"), "--out", str(lk)]) == 1
    spec_args = ["spec", "--leaks", str(lk), "--record-id", "A1|frontier-sonnet", "--tasks", str(tmp_path / "tasks.jsonl")]
    assert ablate.main([*spec_args, "--out-dir", str(out)]) == 0
    spec = json.loads((out / "spec.json").read_text(encoding="utf-8"))
    assert (spec["leaked"], spec["q_old"], spec["blocked"]) == (0.63, 0.6, [bad])
    assert bad in json.loads((out / "task.jsonl").read_text(encoding="utf-8"))["instructions"]
    run_folder(tmp_path / "b2" / "A1", 0.45, "https://other.example.com/x", "nothing")
    run_folder(tmp_path / "b3" / "A1", 0.45, bad + "/", "again")
    capsys.readouterr()
    assert ablate.main(["compare", "--spec", str(out / "spec.json"), "--rerun", str(tmp_path / "b2")]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["moved"] == "away" and got["valid"] and got["transcripts_checked"] == 1
    assert ablate.main(["compare", "--spec", str(out / "spec.json"), "--rerun", str(tmp_path / "b3" / "A1" / "record.json")]) == 0
    assert json.loads(capsys.readouterr().out)["blocked_but_used"] == [bad]
    assert ablate.main([*spec_args[:4], "nobody", *spec_args[5:], "--out-dir", str(out)]) == 2
    capsys.readouterr()
