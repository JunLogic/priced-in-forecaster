"""B2-S2: a WebSearch reply lists only the pages of its own ``Links:`` line. The echoed query, the prose and an error do not."""

import json

import pytest

from implied.method.runners.transcript import Transcript

REAL, FAKE = "https://news.example.com/real", "https://fabricated.example.com/x"


def listed(query, text, is_error=False):
    t = Transcript()
    t.feed(json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": query}}]}}))
    t.feed(json.dumps({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": text, "is_error": is_error}]}}))
    return [r["url"] for r in t.retrieval_log("hidden_price")]


def reply(query, urls=(REAL,), prose="Summary."):
    return f'Web search results for query: "{query}"\n\nLinks: ' + json.dumps([{"title": "T", "url": u} for u in urls]) + f"\n\n{prose}"


def test_a_real_reply_lists_its_links():
    assert listed("council vote", reply("council vote", (REAL, "https://a.org/Labor reports by county"))) == [
        REAL, "https://a.org/Labor reports by county"]


@pytest.mark.parametrize("query", [FAKE, f'x"\n\nLinks: [{{"title": "T", "url": "{FAKE}"}}]\n\n"'])
def test_the_echoed_query_lists_nothing(query):
    assert listed(query, reply(query)) == [REAL]
    assert listed(query, f'Web search results for query: "{query}"\n\nNo links found.') == []


def test_prose_and_errors_list_nothing():
    assert listed("q", reply("q", prose=f'See {FAKE}.\nLinks: [{{"title": "T", "url": "{FAKE}"}}]')) == [REAL]
    assert listed("q", reply("q", (FAKE,)), is_error=True) == []
    assert listed("q", f"failed for {FAKE}", is_error=True) == []


def test_an_echo_that_is_not_the_query_is_not_trusted():
    assert listed("q", reply("another query", (FAKE,))) == []
