"""Trace-viewer integrity checks, with a real-journal check when locally available."""

import json
import re
from collections import Counter
from html.parser import HTMLParser

import pytest

from scripts.signal_test import build_trace_viewer as viewer
from scripts.signal_test.full_run import Job, prompt_hash
from scripts.signal_test.run_think import records
from scripts.signal_test.think_common import messages


class Markup(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.visible = []
        self.inert = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag in ("script", "style"):
            self.inert.append(tag)

    def handle_endtag(self, tag):
        if self.inert and self.inert[-1] == tag:
            self.inert.pop()

    def handle_data(self, data):
        if not self.inert:
            self.visible.append(data)


def test_prompt_rebuild_requires_the_exact_logged_hash():
    job = Job({"task_id": "trace-test", "as_of": "2026-06-01", "p_base": "0.255"},
              'Question with "quotes"', 0.41, [{"question": "Clue", "price": 0.42, "strength": 0.5}])
    expected = messages(job, "P")
    assert viewer.verify_prompt(job, {"prompt_sha256": prompt_hash(expected)}) == (expected, prompt_hash(expected))
    with pytest.raises(ValueError, match="rebuilt P prompt hash mismatch on trace-test"):
        viewer.verify_prompt(job, {"prompt_sha256": prompt_hash(messages(job, "P0"))})


def fixture_html():
    return viewer.render_html([{
        "task_id": "trace-test", "truth_price_7d": 0.711293485,
        "group_name": "HIDDEN_FIXTURE_GROUP", "question": "</script><img src='https://example.invalid/x'>",
    }])


def test_page_has_no_network_requests_or_dependency_urls():
    html = fixture_html()
    markup = Markup(html)
    csp = next(a["content"] for tag, a in markup.tags if tag == "meta" and a.get("http-equiv") == "Content-Security-Policy")
    assert "default-src 'none'" in csp and "connect-src 'none'" in csp and "form-action 'none'" in csp
    attrs = {"src", "srcset", "href", "action", "poster", "ping", "data", "formaction"}
    assert all(not attrs.intersection(a) for _, a in markup.tags)
    assert not re.search(r"\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts)\s*\(", html)
    assert not re.search(r"@import|url\s*\(", html)
    assert not any(tag == "img" for tag, _ in markup.tags)


def test_before_reveal_truth_and_group_are_inert_and_outcome_starts_empty():
    html = fixture_html()
    markup = Markup(html)
    assert "0.711293485" in html and "HIDDEN_FIXTURE_GROUP" in html
    assert all("0.711293485" not in text and "HIDDEN_FIXTURE_GROUP" not in text for text in markup.visible)
    assert re.search(r'<div id="outcome"[^>]*\bhidden[^>]*></div>', html)
    data = re.search(r'<script type="application/json" id="trace-data">(.*?)</script>', html, flags=re.S)[1]
    assert json.loads(data)["cards"][0]["truth_price_7d"] == 0.711293485


def test_actual_deck_has_forty_matched_p_prompts():
    required = (viewer.run.DONE, viewer.run.ATTEMPTS, viewer.PER_TASK, viewer.RESULT,
                viewer.LABEL_DIR / "labels_haiku.jsonl", viewer.LABEL_DIR / "labels_terra.jsonl")
    if not all(path.is_file() for path in required):
        pytest.skip("local v3c journal and label snapshots are required")
    viewer.check_db("before trace viewer test")
    try:
        cards, selection = viewer.build()
    finally:
        viewer.check_db("after trace viewer test")
    assert len(cards) == len({card["task_id"] for card in cards}) == 40
    assert selection["unique_events"] == 40
    assert Counter(card["group"] for card in cards) == {key: n for key, (_, n) in viewer.GROUPS.items()}
    chosen = {card["task_id"] for card in cards}
    logged = {}
    for entry in records(viewer.run.ATTEMPTS):
        if entry.get("kind") == "result" and entry["arm"] == "P" and entry["task_id"] in chosen:
            logged[entry["task_id"]] = entry["prompt_sha256"]
    for card in cards:
        assert prompt_hash(card["prompt"]) == card["prompt_sha256"] == logged[card["task_id"]]
        prompted = json.loads(card["prompt"][1]["content"].split("\n\n", 1)[1])
        assert prompted["clues"] == [{k: clue[k] for k in ("question", "price", "strength")} for clue in card["clues"]]
