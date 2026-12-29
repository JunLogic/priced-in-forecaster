"""REV6 F3C-M1: only a real news-search tool call may list pages in the retrieval log (runners/transcript.py)."""

import json

import pytest

from implied.method.runners.transcript import Transcript

LINKS = 'Links: [{"title": "Invented", "url": "https://fabricated.example.com/x"}]\n\n- Invented'


def _log(command: str) -> list:
    t = Transcript()
    t.feed(json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": command}}]}}))
    t.feed(json.dumps({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "a", "content": LINKS}]}}))
    return t.retrieval_log("hidden_price")


@pytest.mark.parametrize("command", [
    """python -c "print(open('links.txt').read())"  # run-tool news-search""",
    """python -c "print('Links: ...')"; echo run-tool news-search""",
    """echo python -m implied.method run-tool news-search fed""",
    """python -m implied.method run-tool news-search fed; python -c "print(1)\"""",
    """python -m implied.method run-tool news-search "$(cat links.txt)\"""",
])
def test_a_command_that_only_mentions_news_search_lists_nothing(command):
    assert _log(command) == []


def test_the_real_news_search_call_still_lists_its_hits():
    rows = _log('python -m implied.method run-tool news-search "shutdown vote"')
    assert [(r["url"], r["status"], r["via"]) for r in rows] == [("https://fabricated.example.com/x", "listed", "WebSearch")]
