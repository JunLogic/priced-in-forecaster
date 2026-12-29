"""B2-S1 (re-review 2 and 3): ``str.splitlines`` also splits on U+0085, U+2028, U+2029 and others, which
``json.dumps(ensure_ascii=False)`` leaves unescaped. A genuine news hit whose title holds one was cut in the middle, so the
whole search listed nothing and L1 ``sources_retrieved`` failed a true citation. Only a newline ends the Links line."""

import json

import pytest

from implied.method.provenance import tool_outputs_for_run
from implied.method.runners.transcript import _run_tool_links

SEPARATORS = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
URL = "https://news.example.com/real"


def _reply(title: str, end: str = "\n") -> str:
    return "Links: " + json.dumps([{"title": title, "url": URL}], ensure_ascii=False) + end + end + "- snippet"


@pytest.mark.parametrize("sep", SEPARATORS, ids=[f"U+{ord(s):04X}" for s in SEPARATORS])
@pytest.mark.parametrize("end", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_a_title_with_a_unicode_line_separator_keeps_its_link(sep, end):
    title = f"Fed holds{sep}again"
    assert _run_tool_links(_reply(title, end)) == [(URL, title)]


@pytest.mark.parametrize("sep", ["\x85", "\u2028", "\u2029", "\r"])
def test_text_after_a_separator_cannot_add_a_link(sep):
    """Fail closed as before: a second list on the same line is not JSON, and later lines are never read."""
    fake = '[{"title": "x", "url": "https://fabricated.example.com/d"}]'
    assert _run_tool_links(_reply("Real").split("\n")[0] + sep + "Links: " + fake) == []
    assert _run_tool_links(_reply("Real") + "\nLinks: " + fake) == [(URL, "Real")]


@pytest.mark.parametrize("sep", ["\x85", "\u2028"])
def test_a_saved_tool_log_row_with_a_separator_is_read_whole(tmp_path, sep):
    """``tool_log.jsonl`` is written with ensure_ascii=False too: its rows end at a newline only."""
    row = {"n": 1, "tool": "Bash", "input": {"command": "run-tool news-search x"}, "is_error": False,
           "result": _reply(f"Fed{sep}holds")}
    plain = tmp_path / "plain"
    cut = tmp_path / "cut"
    for d, r in ((plain, {**row, "result": _reply("Fed holds")}), (cut, row)):
        d.mkdir()
        (d / "tool_log.jsonl").write_text(json.dumps(r, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    assert len(tool_outputs_for_run(cut)) == len(tool_outputs_for_run(plain)) == 1
