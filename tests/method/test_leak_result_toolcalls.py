"""Claude Code 2.1.35x adds ``"tool_calls": {"refused": {...}, "not_refused": {...}}`` (counts) to its final
``result`` event. ``leak.read_transcript`` iterated it as a list of calls and crashed on every frontier transcript of
the equal-tools smoke (Prompt 76). Counts are not calls: they are skipped; real calls are still read."""

import json

from implied.method.leak import read_transcript


def test_result_event_tool_call_counts_are_not_calls(tmp_path):
    p = tmp_path / "transcript.jsonl"
    rows = [
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "news-search x"}}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "Links: []"}]}},
        {"type": "result", "subtype": "success", "num_turns": 2,
         "tool_calls": {"refused": {"read_only": 0, "sent": 0, "may_change": 1},
                        "not_refused": {"read_only": 0, "sent": 0, "may_change": 12}}},
        {"message": {"role": "assistant", "tool_calls": ["not-a-call", {"id": "c2", "function": {
            "name": "news_search", "arguments": "{\"q\": \"y\"}"}}]}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    calls = read_transcript(p)
    assert [c.tool for c in calls] == ["Bash", "news_search"]
    assert calls[0].answered and "Links" in calls[0].text


def test_the_count_check_starts_again_at_each_invocation(tmp_path):
    """An invocation that died has no result event; the next one's counts are about its own calls (re-review 6)."""
    use = lambda i: {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": "Bash", "input": {"command": "x"}}]}}  # noqa: E731
    start, end = {"type": "runner", "event": "invocation"}, {"type": "result", "tool_calls": {"refused": {}, "not_refused": {"read_only": 1}}}
    for rows, n in (([start, use("a"), start, use("b"), end], 0), ([start, use("a"), use("b"), end], 1)):
        p, problems = tmp_path / "t.jsonl", []
        p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        read_transcript(p, problems=problems)
        assert len(problems) == n, problems
