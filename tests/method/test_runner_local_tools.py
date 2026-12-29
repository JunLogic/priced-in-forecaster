"""G0 with B's tools through ollama's native tool API (D-87.6), against a stub /api/chat on 127.0.0.1. No GPU, no network."""

import json
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from runner_helpers import make_bank

from implied.method import schema
from implied.method.runners import local, prompts
from implied.method.runners.batch import BatchRunner, RunDir
from implied.method.runners.local import LocalBackend
from implied.method.runners.local_tools import NewsSearch, base_rate_tool, parse_tool_calls, tool_specs


class Stub:
    """``replies``: dicts ``{"content": ..., "tool_calls": [...]}`` or functions of the request body (the last one repeats)."""

    def __init__(self, replies):
        self.requests, outer = [], self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                r = replies[min(len(outer.requests), len(replies)) - 1]
                msg = {"role": "assistant", "content": "", **(r(body) if callable(r) else r)}
                self._send(json.dumps({"message": msg, "done": True, "done_reason": "stop", "prompt_eval_count": 100,
                                       "eval_count": 10}).encode(), "application/json")

            def do_GET(self):
                if self.path == "/api/tags":            # the check before a batch: the server is up and has the model
                    return self._send(b'{"models": [{"name": "tiny"}]}', "application/json")
                self._send(b"<html><body><p>The committee passed it on 1 December.</p></body></html>", "text/html; charset=utf-8")

            def _send(self, body, kind):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture()
def stub():
    made = []

    def make(replies):
        made.append(Stub(replies))
        return made[-1]
    yield make
    for s in made:
        s.server.shutdown()
        s.server.server_close()


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def tool_out(body, name):
    return next(json.loads(m["content"]) for m in body["messages"] if m.get("role") == "tool" and m.get("tool_name") == name)


def record_from_tools(url):
    """The record a careful model would send: base rate from the base_rate result, one piece of evidence from a page it opened."""
    def reply(body):
        prompt = body["messages"][0]["content"]
        line = lambda k: next(x for x in prompt.splitlines() if x.startswith(f"- {k}: ")).split(": ", 1)[1]  # noqa: E731
        br = tool_out(body, "base_rate")["base_rate"]
        u = local.forecast_arithmetic(br["p0"], [0.7])
        q = u.pop("q")
        rec = {"record_id": line("record_id"), "mode": line("mode"), "as_of": line("as_of"),
               "question": json.loads(prompt.split("into `question`)\n```json\n")[1].split("\n```")[0]),
               "base_rate": br,
               "evidence": [{"id": "e1", "claim": "passed", "source_url": url, "published_at": "2026-11-20T10:00:00Z",
                             "direction": "up", "log_lr": 0.7, "reason": "r", "enabled": True}],
               "updates": {"prior_source": "base_rate", **u}, "calibration": {"method": "identity", "params": {}, "q": q},
               "q": q, "coherence": [], "log": {"runner_id": "x", "model": "x", "method_version": "x"}}
        return {"content": json.dumps({"record": rec})}
    return reply


def run(tmp_path, backend, **kw):
    ts = prompts.load_tasks([make_bank(tmp_path / "bank") / "tasks" / "hidden_price.jsonl"])[:1]
    s = BatchRunner(backend, "g0", root=tmp_path / "runs", sleep=lambda x: None, say=lambda x: None, **kw).run(ts)
    return s, RunDir(tmp_path / "runs" / "g0", ts[0]), ts[0]


def test_native_tool_loop_with_b_tools(tmp_path, stub):
    seen = []
    s = stub([])
    url = s.url + "/page"

    def search(query, as_of=None):
        seen.append((query, as_of))
        return [{"url": url, "title": "Committee passes bill", "snippet": "first seen 2026-11-20"},
                {"url": "https://polymarket.com/event/x", "title": "Odds", "snippet": "63%"}]
    search.wants_as_of = True
    s_replies = [
        {"tool_calls": [call("base_rate", question="Will the bill pass?", horizon_days=30, category="politics",
                             as_of="2030-01-01")]},
        {"tool_calls": [call("news_search", query="bill committee"), call("kalshi_tool", argv=["market", "KXPOLX-27-AL"])]},
        {"tool_calls": [call("fetch_url", url=url)]},
        record_from_tools(url)]
    s2 = stub(s_replies)
    out, rd, task = run(tmp_path, LocalBackend("tiny", s2.url, api="ollama", tool_api="native", fmt="json", search=search, arm="live",
                                               search_name="test", allow_private=True))
    assert out["outcomes"] == {"valid": 1}
    st = rd.read_status()
    assert st["tool_counts"] == {"base_rate": 1, "WebSearch": 1, "kalshi_tool": 1, "WebFetch": 1}
    assert st["kalshi_refused"] == 1 and st["unretrieved_sources"] == []
    body = s2.requests[0]
    assert "format" not in body and {t["function"]["name"] for t in body["tools"]} == {
        "base_rate", "update_sizes", "news_search", "kalshi_tool", "fetch_url", "python_calc", "update_math"}
    br_spec = next(t for t in body["tools"] if t["function"]["name"] == "base_rate")
    assert "open_price" not in br_spec["function"]["parameters"]["properties"]  # hidden_price: no opening price
    assert seen == [("bill committee", task["as_of"])]  # the runner sets as_of, not the model
    tools = [json.loads(x) for x in rd.tool_log.read_text(encoding="utf-8").splitlines()]
    cmd = tools[0]["input"]["command"]
    assert f"--exclude-event {task['event_ticker']}" in cmd and f"--as-of {task['as_of']}" in cmd and "2030" not in cmd
    assert "polymarket" not in tools[1]["result"] and "Links:" in tools[1]["result"]  # denied hits dropped
    assert "off limits" in tools[2]["result"] or "refused" in tools[2]["result"].lower()
    pages = [json.loads(x) for x in rd.retrieval_log.read_text(encoding="utf-8").splitlines()]
    assert {(p["via"], p["url"]) for p in pages} == {("WebSearch", url), ("WebFetch", url)}
    later = s2.requests[1]["messages"]
    assert later[1]["role"] == "assistant" and later[1]["tool_calls"] and later[2]["role"] == "tool"
    rec = schema.load_records(tmp_path / "runs" / "g0" / "records.jsonl")[0]
    assert rec.log.tool_calls[0].input["local"]["tool_api"] == "native"
    assert "news_search" in rd.prompt.read_text(encoding="utf-8")


def test_native_record_before_any_tool_is_sent_back_and_loops_stop(tmp_path, stub):
    same = {"tool_calls": [call("python_calc", code="1 + 1")]}
    s = stub([{"content": '{"record": {"base_rate": {}}}'}, same])
    out, rd, _ = run(tmp_path, LocalBackend("tiny", s.url, api="ollama", tool_api="native"), repair=False)
    r = rd.read_status()["runs"][0]
    assert r["nudged"] == 1 and r["status"] == "loop" and r["loop_warnings"] == 1
    assert "called no tool" in s.requests[1]["messages"][-1]["content"]
    assert any("repeating" in m["content"] for m in s.requests[-1]["messages"] if m.get("role") == "tool")


def test_base_rate_tool_forces_own_event_and_as_of_and_refuses_open_price():
    task = {"event_ticker": "KXFED-26DEC", "as_of": "2026-11-01T00:00:00Z", "mode": "hidden_price"}
    log_in, out, bad = base_rate_tool({"question": "Will the Fed cut?", "horizon_days": 30, "category": "economics",
                                       "series": "KXFED"}, task)
    assert not bad and "--exclude-event KXFED-26DEC" in log_in["command"] and "--as-of 2026-11-01T00:00:00Z" in log_in["command"]
    d = json.loads(out)
    assert d["excluded_events"][0]["given"] == "KXFED-26DEC" and d["base_rate"]["n"] == d["n"] and d["as_of"].startswith("2026-11-01")
    _, out, bad = base_rate_tool({"question": "q", "horizon_days": 30, "open_price": 0.3}, task)
    assert bad and json.loads(out)["error"]["code"] == "refused"
    _, out, bad = base_rate_tool({"question": "q", "horizon_days": "soon"}, {**task, "mode": "forecast"})
    assert bad and json.loads(out)["error"]["code"] == "bad_arguments"


def test_news_search_subprocess_as_of_guard(tmp_path):
    pkg = tmp_path / "src" / "implied" / "news"
    pkg.mkdir(parents=True)
    (tmp_path / "src" / "implied" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(
        "import json, sys\nq, as_of = sys.argv[2], sys.argv[4]\n"
        "print(json.dumps({'hits': [{'url': 'https://a.example/x', 'title': q, 'domain': 'a.example', "
        "'first_seen': '2026-11-20T00:00:00Z'}, {'url': 'https://b.example/y', 'title': 'late', 'domain': 'b.example', "
        "'first_seen': as_of}]}))\n")
    ns = NewsSearch(tmp_path / "src", python=sys.executable, now=lambda: datetime(2026, 12, 13, tzinfo=timezone.utc))
    hits = ns("fed cut", as_of="2026-12-01T00:00:00Z")
    assert [h["url"] for h in hits] == ["https://a.example/x"] and ns.leak_drops == 1 and "first seen" in hits[0]["snippet"]
    with pytest.raises(RuntimeError, match="past as-ofs"):
        ns("fed", as_of="2027-01-01T00:00:00Z")
    with pytest.raises(RuntimeError):
        ns("fed")


def test_specs_and_parsing():
    names = lambda specs: [t["function"]["name"] for t in specs]  # noqa: E731
    assert "news_search" not in names(tool_specs("hidden_price", False, 40))
    f = next(t for t in tool_specs("forecast", True, 40) if t["function"]["name"] == "base_rate")
    assert "open_price" in f["function"]["parameters"]["properties"]
    assert parse_tool_calls({"tool_calls": [{"function": {"name": "x", "arguments": '{"a": 1}'}}]}) == [("x", {"a": 1})]
    with pytest.raises(ValueError):
        LocalBackend("tiny", "http://127.0.0.1:1", api="openai", tool_api="native")


def test_native_context_budget_counts_the_tools_list_and_measured_tokens():
    """Smoke m5-local-tools10: input + output hit num_ctx and cut the record. The tools list and the tool_calls count now,
    and the chars-per-token ratio is measured from the server's prompt_eval_count."""
    b = LocalBackend("tiny", "http://127.0.0.1:1", api="ollama", tool_api="native")
    msgs = [{"role": "user", "content": "p" * 1000}, *[{"role": "tool", "content": "x" * 9000} for _ in range(4)],
            {"role": "assistant", "content": "", "tool_calls": [call("fetch_url", url="https://a.example/" + "y" * 50)]},
            {"role": "tool", "content": "z" * 300}]
    loose = b._fit(msgs)
    tight = b._fit(msgs, extra_chars=4000, chars_per_token=2.0)
    dropped = lambda ms: sum("[dropped" in (m.get("content") or "") for m in ms)  # noqa: E731
    assert dropped(tight) > dropped(loose)
    assert sum(b._size(m) for m in tight) + 4000 <= (b.context_tokens - local.MAX_OUTPUT_TOKENS) * 2.0
    assert b._size(msgs[5]) > 50
