"""Re-review 5, RR5-S1 and RR5-S2 (leak.py): the leak scan reads B's news-search answers like G0's, and a transcript it cannot
read in full is never reported as scanned."""

import json

import pytest

from implied.method import leak

PY = "E:/py/.venv/Scripts/python.exe"
CMD = f'{PY} -m implied.method run-tool news-search "zorblatt vote"'
HEAD = "Kalshi traders give Zorblatt 63% chance of winning the mayoral vote"
ANSWER = "Links: " + json.dumps([{"title": HEAD, "url": "https://news.example.com/a"}]) + f"\n\n- {HEAD}"
REC = {"record_id": "r", "mode": "hidden_price", "question": {"text": "Will Zorblatt win the mayoral vote?"}, "evidence": []}


def _rows(tool, inp, answer=ANSWER, is_error=False):
    return [{"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": tool, "input": inp}]}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": answer, "is_error": is_error}]}}]


def _run(tmp_path, rows, rec=REC):
    d = tmp_path / "task"
    d.mkdir(exist_ok=True)
    (d / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    (d / "transcript.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return leak.scan_batch(tmp_path)["records"][0]


SHAPES = {
    "g0": ("WebSearch", {"query": "zorblatt vote"}),
    "tool": ("mcp__method__news_search", {"query": "zorblatt vote"}),
    "plain": ("Bash", {"command": CMD}),
    "chained": ("Bash", {"command": f"cd . ; for q in a b; do echo \"== $q\"; {PY} -m implied.method run-tool news-search \"$q\" | "
                                    "sed -n '/^- /p'; done"}),
    "variable": ("Bash", {"command": f'PY={PY}; $PY -m implied.method run-tool news-search "zorblatt"; echo ---'}),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_headline_with_odds_is_flagged_in_every_shape_of_the_news_search(tmp_path, shape):
    r = _run(tmp_path, _rows(*SHAPES[shape]))
    assert r["flag"] and r["reasons"] == ["odds_pattern"] and r["n_results_scanned"] == 1


@pytest.mark.parametrize("shape", SHAPES)
def test_a_clean_answer_is_scanned_and_a_denied_host_is_counted(tmp_path, shape):
    clean = 'Links: [{"title": "Council meets", "url": "https://kalshi.com/x"}]\n\n- Council meets'
    r = _run(tmp_path, _rows(*SHAPES[shape], answer=clean))
    assert not r["flag"] and r["scanned"] and r["n_results_scanned"] == 1
    assert r["listed_domains"] == {"kalshi.com": 1}      # listed, not fetched: no "domain" flag, as for G0


def test_the_news_saved_to_a_file_is_scanned_when_it_is_read_back(tmp_path):
    rows = _rows("Bash", {"command": CMD + " > news.txt"}, answer="")
    rows += [json.loads(json.dumps(r).replace('"t1"', '"t2"')) for r in _rows("Bash", {"command": f"{PY} -c \"print(open('news.txt').read())\""})]
    assert _run(tmp_path, rows)["flag"]


def test_the_base_rate_answer_is_not_scanned_for_numbers(tmp_path):
    text = json.dumps({"p0": 0.63, "query": {"question": "chance Zorblatt wins the mayoral vote"}})
    for name, inp in (("mcp__method__base_rate", {"question": "x"}), ("base_rate", {"question": "x"}),
                      ("Bash", {"command": f"{PY} -m implied.method run-tool base-rate x --horizon-days 3"})):
        r = _run(tmp_path, _rows(name, inp, answer=text))
        assert r["n_results_scanned"] == 0 and not r["flag"]


# ------------------------------------------------------------------ RR5-S2
COUNTS = {"refused": {"read_only": 0, "sent": 0, "may_change": 0}, "not_refused": {"read_only": 1, "sent": 0, "may_change": 0}}
CALL = {"id": "c1", "function": {"name": "fetch_url", "arguments": "{\"url\": \"https://kalshi.com/markets/x\"}"}}


def test_the_counts_of_a_result_event_are_fine_when_they_match(tmp_path):
    r = _run(tmp_path, _rows(*SHAPES["tool"]) + [{"type": "result", "tool_calls": COUNTS}])
    assert r["scanned"]


@pytest.mark.parametrize("shape", [CALL, {"c1": CALL}, json.dumps([CALL]), [[CALL]], ["fetch_url"], 3],
                         ids=["one-dict", "by-id", "string", "nested", "names", "number"])
def test_an_unknown_tool_calls_shape_is_not_scanned(tmp_path, shape):
    rows = [{"message": {"role": "assistant", "tool_calls": shape}}, {"role": "tool", "tool_call_id": "c1", "content": "a page"}]
    r = _run(tmp_path, rows)
    assert r["scanned"] is False


@pytest.mark.parametrize("counts", [{"not_refused": {"read_only": 13}}, {"refused": "many"}, {"other": 1}, [1]])
def test_counts_that_do_not_match_the_calls_read_are_not_scanned(tmp_path, counts):
    assert _run(tmp_path, _rows(*SHAPES["tool"]) + [{"type": "result", "tool_calls": counts}])["scanned"] is False


def test_null_and_empty_tool_calls_are_fine(tmp_path):
    for empty in (None, []):
        assert _run(tmp_path, [{"message": {"role": "assistant", "tool_calls": empty, "content": "done"}}])["scanned"] is True


def test_a_function_given_as_a_string_does_not_crash(tmp_path):
    rows = [{"message": {"role": "assistant", "tool_calls": [{"id": "c1", "function": "fetch_url"}]}}]
    assert _run(tmp_path, rows)["scanned"] is False
