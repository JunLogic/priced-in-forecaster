"""Review S2 of docs/reviews/REVIEW_qwen_select_fix.md: the final selection runs once and its code is gated.
Synthetic fixtures only (the helpers of test_look_guards*.py); no real data, no truth."""
from __future__ import annotations

import json

import pytest

from implied.distill import candidate as CD, tunetruth as TT
from implied.qwen_test import select as S
from test_c2c5_tune_tooling import SF, _git, _sel_setup  # noqa: F401
from test_look_guards import GAINS, registered  # noqa: F401
from test_look_guards_cli import box, commit, real_data  # noqa: F401


def test_S2_a_removed_selection_json_does_not_allow_a_second_selection(registered, tmp_path):  # noqa: F811
    kw = _sel_setup(tmp_path, registered, GAINS)
    first = SF.run(**kw)
    assert kw["out"].exists() and "selection_written" in [e["event"] for e in TT.log_read(kw["log"])]
    kw["out"].unlink()  # removed, and (in a repo) that removal committed
    with pytest.raises(S.SelectionRefused, match="already holds selection_written"):
        SF.run(**kw)
    with pytest.raises(S.SelectionRefused, match="already holds selection_written"):
        SF.run(**dict(kw, dry_run=True))
    assert not kw["out"].exists()
    assert [e["event"] for e in TT.log_read(kw["log"])].count("selection_written") == 1
    assert first["status"] == "SELECTED"


def test_S2_main_asks_for_cleared_and_calls_check_cleared(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(CD, "check_guard_state", lambda **k: calls.append("guard"))
    monkeypatch.setattr(SF, "run", lambda **k: calls.append("run") or {
        x: None for x in ("status", "selected", "tied_with_leader", "leader_metric", "not_run", "futility (D-73.4)",
                          "sensitivity (D-74)")})
    assert SF.main(["--dry-run"]) == 2 and "full 40-character SHA" in capsys.readouterr().out
    assert "run" not in calls
    sha = "a" * 40

    def refuse(c, repo=None):
        calls.append(("cleared", c))
        raise CD.CandidateRefused("code changed since the cleared commit")
    monkeypatch.setattr(CD, "check_cleared", refuse)
    assert SF.main(["--cleared", sha]) == 2 and "code changed" in capsys.readouterr().out
    assert ("cleared", sha) in calls and "run" not in calls
    monkeypatch.setattr(CD, "check_cleared", lambda c, repo=None: calls.append(("cleared", c)))
    assert SF.main(["--cleared", sha, "--dry-run"]) == 0 and calls[-1] == "run"


def test_S2_edited_rule_after_the_review_is_refused_by_the_command(box):  # noqa: F811
    b = box
    b.clear()
    rule = b.wt / "src/implied/qwen_test/select.py"
    rule.write_text(rule.read_text(encoding="utf-8") + "\n# edited after the five results were known\n", encoding="utf-8")
    r = b.py("scripts/qwen_test/select_final.py", "--dry-run", "--c1-root", str(b.c1_root), "--cleared", b.code)
    assert r.returncode == 2 and "code changed since the cleared commit" in r.stdout
    r = b.py("scripts/qwen_test/select_final.py", "--dry-run", "--c1-root", str(b.c1_root))
    assert r.returncode == 2 and "full 40-character SHA" in r.stdout
