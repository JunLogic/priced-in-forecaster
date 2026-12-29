"""The local runner against a stub OpenAI-compatible server on 127.0.0.1 (random port). No model, no other network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from runner_helpers import make_bank

from implied.method import schema
from implied.method.runners import local, prompts
from implied.method.runners.batch import BatchRunner, RunDir, base_rate_n_seen, outcome_rates
from implied.method.runners.local import LocalBackend


class Stub:
    """``replies``: what the model says, in order (the last one repeats); a function gets the request."""

    def __init__(self, replies):
        self.requests, self.paths, outer = [], [], self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                outer.paths.append(self.path)
                r = replies[min(len(outer.requests), len(replies)) - 1]
                text = r(body) if callable(r) else r
                if isinstance(text, int):  # an HTTP error, as ollama words it
                    return self._send(b'{"error": "the input length exceeds the context length"}', "application/json", text)
                if self.path == "/api/chat":
                    return self._send(json.dumps({"message": {"role": "assistant", "content": text}, "done": True, "done_reason":
                                                  "stop" if len(text) > 3 else "length", "load_duration": 2 * 10**9,
                                                  "prompt_eval_count": 200, "eval_count": 20}).encode(), "application/json")
                out = json.dumps({"choices": [{"message": {"content": text}}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 10}}).encode()
                self._send(out, "application/json")

            def do_GET(self):
                if self.path == "/jump":
                    self.send_response(302)
                    self.send_header("Location", "https://kalshi.com/markets/x")
                    self.end_headers()
                    return
                self._send(b"<html><head><meta property='article:published_time' content='2026-12-01T10:00:00Z'><script>x()"
                           b"</script></head><body><p>The committee passed it. 8 of 40 such bills passed.</p></body></html>", "text/html; charset=utf-8")

            def _send(self, body, kind, code=200):
                self.send_response(code)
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


def record_reply(url):
    def reply(body):
        prompt = body["messages"][0]["content"]
        line = lambda k: next(x for x in prompt.splitlines() if x.startswith(f"- {k}: ")).split(": ", 1)[1]  # noqa: E731
        u = local.forecast_arithmetic(0.2, [0.7])
        q = u.pop("q")
        return json.dumps({"record": {
            "record_id": line("record_id"), "mode": line("mode"), "as_of": line("as_of"),
            "question": json.loads(prompt.split("into `question`)\n```json\n")[1].split("\n```")[0]),
            "base_rate": {"reference_class": "c", "p0": 0.2, "n": 40, "source": url, "computation": "8/40",
                          "source_published_at": "2026-11-30"},
            "evidence": [{"id": "e1", "claim": "passed", "source_url": url, "published_at": "2026-12-01T10:00:00Z",
                          "direction": "up", "log_lr": 0.7, "reason": "r", "enabled": True}],
            "updates": {"prior_source": "base_rate", **u}, "calibration": {"method": "identity", "params": {}, "q": q}, "q": q,
            "coherence": [], "log": {"runner_id": "x", "model": "x", "method_version": "x"}}})
    return reply


def run(tmp_path, backend, n=1, **kw):
    ts = prompts.load_tasks([make_bank(tmp_path / "bank") / "tasks" / "hidden_price.jsonl"])[:n]
    s = BatchRunner(backend, "loc", root=tmp_path / "runs", sleep=lambda x: None, say=lambda x: None, **kw).run(ts)
    return s, RunDir(tmp_path / "runs" / "loc", ts[0])


def test_tool_loop_to_a_valid_record(tmp_path, stub, monkeypatch):
    page = "{base}/page"
    replies = ['{"tool": "web_search", "args": {"query": "bill"}}', None,
               '{"tool": "python_calc", "args": {"code": "k = 8\\nk / 40"}}',
               '{"tool": "update_math", "args": {"prior": 0.2, "log_lrs": [0.7]}}',
               '{"tool": "kalshi_tool", "args": {"argv": ["market", "KXPOLX-27-AL"]}}',
               '{"tool": "base_rate", "args": {"question": "bill", "horizon_days": 30}}', None]
    # method-v0.4 (D-88.2): the runner fills base_rate.tool from this logged answer
    from implied.method.runners import local as local_mod
    from implied.method.signals.base_rate import query_hash

    def fake_br(args, task, table=None):  # fix3b F3-M3: the query has the task's as_of and own event, hash = hash(query)
        q = {**args, "as_of": task["as_of"], "exclude_events": [task["event_ticker"]] if task.get("event_ticker") else []}
        return args, json.dumps({"p0": 0.2, "n": 40, "n_yes": 8, "ci95": [0.1, 0.35], "query_hash": query_hash(q),
                                 "query": q}), False
    monkeypatch.setattr(local_mod, "base_rate_tool", fake_br)
    s = stub(replies)
    url = page.format(base=s.url)
    replies[1] = json.dumps({"tool": "fetch_url", "args": {"url": url}})
    replies[6] = record_reply(url)

    def search(query):
        return [{"url": url, "title": "T", "snippet": "passed"}, {"url": "https://polymarket.com/x", "title": "Odds", "snippet": "63%"}]

    out, rd = run(tmp_path, LocalBackend("tiny", s.url, search=search, allow_private=True, search_name="test", arm="live"))
    assert out["outcomes"] == {"valid": 1} and out["runs_used"] == 1
    st, rec = rd.read_status(), schema.load_records(tmp_path / "runs" / "loc" / "records.jsonl")[0]
    assert rec.log.runner_id == "local:tiny" and st["tool_counts"] == {
        "WebFetch": 1, "WebSearch": 1, "base_rate": 1, "kalshi_tool": 1, "python_calc": 1, "update_math": 1}
    assert rec.base_rate.tool.n == 40 and rec.base_rate.tool.k == 8 and st["base_rate_filled"] is True
    assert st["kalshi_refused"] == 1 and st["denied_domain_urls"] == [] and st["unretrieved_sources"] == []
    tools = [json.loads(x) for x in rd.tool_log.read_text(encoding="utf-8").splitlines()]
    assert "polymarket" not in tools[0]["result"] and "63%" not in tools[0]["result"]  # denied hits are filtered here
    assert "2026-12-01T10:00:00Z" in tools[1]["result"] and "x()" not in tools[1]["result"]
    assert tools[2]["result"] == "0.2" and "off limits" in tools[4]["result"]
    body = s.requests[0]
    assert (body["temperature"], body["top_p"], body["top_k"], body["presence_penalty"]) == (0.7, 0.8, 20, 1.5)
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["seed"] == 0


def test_ollama_native_route(tmp_path, stub):
    """Context length, sampling and seed go with every request; only /api/chat is called; the log says what was used."""
    s = stub([record_reply("https://example.org/x"), '{"', '{"tool": "update_math", "args": {"prior": 0.2, "log_lrs": [0.7]}}',
              record_reply("https://example.org/x")])
    out, rd = run(tmp_path, LocalBackend("tiny", s.url + "/v1", api="ollama", fmt="json", seed=7), repair=False)
    # D-87.5: no page was opened, so the cited URL and n = 40 fail L1 (before method-v0.3 this record passed: M3-S1)
    assert out["outcomes"] == {"l1_fail": 1} and set(s.paths) == {"/api/chat"} and len(s.requests) == 4
    assert {"sources_retrieved", "base_rate_provenance"} <= {k for k, ok in rd.read_status()["l1_checks"].items() if not ok}
    body = s.requests[0]
    assert body["options"] == {"num_ctx": 16384, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
                               "num_predict": local.MAX_OUTPUT_TOKENS, "seed": 7}
    assert (body["think"], body["stream"], body["format"], body["truncate"], body["shift"]) == (False, False, "json", False, False)
    assert "keep_alive" not in body and set(body) == {"model", "messages", "stream", "think", "truncate", "shift", "format", "options"}
    assert "called no tool" in s.requests[1]["messages"][-1]["content"]  # a record before any tool call: asked once
    assert "cut off" in s.requests[2]["messages"][-1]["content"]
    st, rec = rd.read_status(), schema.load_records(tmp_path / "runs" / "loc" / "records.jsonl")[0]
    r = st["runs"][0]
    assert r["tokens"] == {"input": 800, "output": 80} and r["done_reasons"] == {"length": 1, "stop": 3} and r["nudged"] == 1
    assert rec.log.tool_calls[0].input["local"] == {"client": "ollama-native", "format": "json", "sampling": local.SAMPLING,
                                                    "thinking": False, "context_tokens": 16384, "seed": 7, "search": "stub",
                                                    "tool_api": "json"}
    replies = [e for e in map(json.loads, rd.transcript.read_text(encoding="utf-8").splitlines()) if e.get("event") == "reply"]
    assert [e["turn"] for e in replies] == [1, 2, 3, 4] and replies[0]["load_s"] == 2.0 and replies[0]["done_reason"] == "stop"
    assert "NO web search" in rd.prompt.read_text(encoding="utf-8") and '"web_search"' not in rd.prompt.read_text(encoding="utf-8")
    rates = json.loads((tmp_path / "runs" / "loc" / "done.json").read_text(encoding="utf-8"))["rates"]
    assert rates["n"] == 1 and rates["valid_record_rate"] == 1.0 and rates["l1_pass_rate"] == rates["l1_pass_first_ask_rate"] == 0.0
    assert rates["base_rate_n_unseen_rate"] == 1.0 and rates["no_tool_call_rate"] == 0.0  # n = 40 came from nowhere


def test_ollama_error_text_reaches_the_journal(tmp_path, stub):
    out, rd = run(tmp_path, LocalBackend("tiny", stub([400]).url, api="ollama", fmt="json"), repair=False)
    assert out["outcomes"] == {"no_record": 1} and out["rates"]["error_or_timeout_rate"] == 1.0
    assert "HTTP 400" in rd.read_status()["runs"][0]["error"] and "context length" in rd.read_status()["runs"][0]["error"]
    with pytest.raises(ValueError):
        LocalBackend("tiny", "http://127.0.0.1:1", api="other")


def test_smoke_counters():
    def st(outcome, *runs, seen=None, tools=None):
        return {"outcome": outcome, "runs": [{"status": s, "wall_s": w, "num_turns": 2, "loop_warnings": lw} for s, w, lw in runs],
                "base_rate_n_in_results": seen, "tool_counts": tools or {}, "l1_checks": {"arithmetic": outcome != "l1_fail"}}

    r = outcome_rates([st("valid", ("ok", 10, 0), seen=True, tools={"x": 1}), st("valid", ("ok", 20, 1), ("ok", 5, 0), seen=False),
                       st("l1_fail", ("ok", 30, 0), ("ok", 10, 0)), st("no_record", ("step_cap", 50, 0), ("loop", 8, 1))])
    assert (r["n"], r["valid_record_rate"], r["l1_pass_rate"], r["l1_pass_first_ask_rate"]) == (4, 0.75, 0.5, 0.25)
    assert (r["loop_detected_rate"], r["loop_stopped_rate"], r["cap_rate"], r["median_wall_s"]) == (0.5, 0.25, 0.25, 32.5)
    assert r["failed_l1_checks"] == {"arithmetic": 1} and r["base_rate_n_unseen_rate"] == 0.25 and outcome_rates([]) == {"n": 0}


def test_base_rate_n_hint():
    def call(tool, result):
        return {"tool": tool, "input": {}, "result": result}

    rec = {"base_rate": {"n": 12}}
    empty = '{"as_of": "2026-12-11T18:43:58Z", "n": 0, "outcome_counts": {"yes": 0, "no": 0}}'
    assert base_rate_n_seen(rec, [call("kalshi_tool", empty), call("python_calc", "12")]) is False  # a date is not a count
    assert base_rate_n_seen(rec, [call("Bash", empty.replace('"n": 0', '"n": 12'))]) is True
    assert base_rate_n_seen(rec, [call("WebFetch", "the last 12 observations")]) is True
    assert base_rate_n_seen({"base_rate": {"n": 1}}, []) is None and base_rate_n_seen(None, []) is None


def test_step_cap_and_last_call_notice(tmp_path, stub):
    n = iter(range(99))
    s = stub([lambda b: json.dumps({"tool": "python_calc", "args": {"code": f"1 + {next(n)}"}})])
    out, rd = run(tmp_path, LocalBackend("tiny", s.url), repair=False)
    assert out["outcomes"] == {"no_record": 1} and len(s.requests) == 12
    assert rd.read_status()["runs"][0]["status"] == "step_cap"
    assert "LAST reply" in s.requests[11]["messages"][-1]["content"]


def test_loop_detector_stops_a_stuck_model(tmp_path, stub):
    s = stub(["the bill will pass because the bill is a bill that will surely pass soon " * 20])
    out, rd = run(tmp_path, LocalBackend("tiny", s.url), repair=False)
    assert rd.read_status()["runs"][0]["status"] == "loop" and len(s.requests) == 2
    s = stub(['{"tool": "python_calc", "args": {"code": "1"}}'])
    _, rd = run(tmp_path / "b", LocalBackend("tiny", s.url), repair=False)
    assert rd.read_status()["runs"][0]["status"] == "loop" and len(s.requests) == 4  # third call warned, fourth stops
    assert not local.loops(" ".join(str(i) for i in range(500)))


def test_server_down_is_an_error_not_a_crash(tmp_path, stub):
    s = stub(["x"])
    s.server.shutdown()
    s.server.server_close()
    out, rd = run(tmp_path, LocalBackend("tiny", s.url, timeout_s=5), repair=False)
    assert out["outcomes"] == {"no_record": 1} and [r["status"] for r in rd.read_status()["runs"]] == ["error", "error"]


def test_context_budget_drops_the_oldest_results():
    b = LocalBackend("tiny", "http://127.0.0.1:1", context_tokens=6000)
    msgs = [{"role": "user", "content": "p" * 5000}]
    for i in range(4):
        msgs += [{"role": "assistant", "content": f"call {i}"}, {"role": "user", "content": f"{i}" * 3000}]
    fit = b._fit(msgs)
    assert sum(len(m["content"]) for m in fit) <= (6000 - local.MAX_OUTPUT_TOKENS) * local.CHARS_PER_TOKEN
    assert fit[0] == msgs[0] and fit[-1] == msgs[-1] and "dropped" in fit[2]["content"]


def test_fetch_url_denies_domains_redirects_and_private_addresses(stub):
    s = stub(["x"])
    for url in ("https://kalshi.com/markets/x", "https://www.oddschecker.com/", "file:///etc/passwd"):
        with pytest.raises(PermissionError):
            local.fetch_url(url, "hidden_price")
    with pytest.raises(PermissionError, match="kalshi.com"):
        local.fetch_url(f"{s.url}/jump", "hidden_price", allow_private=True)
    with pytest.raises(PermissionError, match="public"):
        local.fetch_url(f"{s.url}/page", "hidden_price")


def test_python_calc_is_arithmetic_only():
    assert local.calc("p = 0.2\nx = logit(p) + sum([0.7, -0.3])\nprint(expit(x))") == pytest.approx(0.271645, abs=1e-6)
    assert local.calc("max(1, 2) ** 3") == 8
    for bad in ("__import__('os').system('x')", "open('x')", "(1).__class__", "9**9**9", "[1] * 10**9", "import os", "'a' * 5",
                "lambda: 1", "x"):
        with pytest.raises(ValueError):
            local.calc(bad)
    with pytest.raises(ArithmeticError):
        local.calc("1 / 0")


def test_cli_needs_an_explicit_endpoint(tmp_path, capsysbinary):
    bank = make_bank(tmp_path / "bank")
    assert local.main(["--batch", "x", "--tasks", str(bank), "--model", "m"]) == 2
    rc = local.main(["--batch", "x", "--tasks", str(bank), "--model", "m", "--base-url", "http://127.0.0.1:1/v1", "--dry-run", "--arm", "live",
                     "--limit", "1", "--root", str(tmp_path / "runs")])
    out = capsysbinary.readouterr().out.decode("utf-8")
    assert rc == 0 and "http://127.0.0.1:1/v1/chat/completions" in out and not (tmp_path / "runs").exists()
    rc = local.main(["--batch", "x", "--tasks", str(bank), "--model", "m", "--base-url", "http://127.0.0.1:1", "--api", "ollama",
                     "--dry-run", "--limit", "1", "--root", str(tmp_path / "runs")])
    out = capsysbinary.readouterr().out.decode("utf-8")
    assert rc == 0 and "http://127.0.0.1:1/api/chat" in out and '"num_ctx": 16384' in out and '"format": "json"' not in out
    assert '"type": "function"' in out and '"tool_api": "native"' in out  # ollama: native tool calls by default (runner-v0.5)
    rc = local.main(["--batch", "x", "--tasks", str(bank), "--model", "m", "--base-url", "http://127.0.0.1:1", "--api", "ollama",
                     "--tool-api", "json", "--arm", "live", "--dry-run", "--limit", "1", "--root", str(tmp_path / "runs")])
    out = capsysbinary.readouterr().out.decode("utf-8")
    assert rc == 0 and '"format": "json"' in out and '"type": "function"' not in out
