import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from implied.app.config import load_config
from implied.app.llm import CachedLLM, FakeLLM, LLMError, LLMUnavailable, NoLLM, OllamaLLM, make_llm


class Out(BaseModel):
    kind: str
    n: int


def test_fake_llm_validates_and_records():
    llm = FakeLLM({"parse": {"kind": "by_deadline", "n": 2}, "multi": [{"kind": "a", "n": 1}, {"kind": "b", "n": 2}]})
    assert llm.chat_json("parse", "s", "u", Out).n == 2
    assert [llm.chat_json("multi", "s", "u", Out).kind for _ in range(3)] == ["a", "b", "b"]
    assert llm.calls[0] == ("parse", "s", "u")
    with pytest.raises(LLMError):
        llm.chat_json("missing", "s", "u", Out)
    with pytest.raises(Exception):
        FakeLLM({"bad": {"kind": "x"}}).chat_json("bad", "s", "u", Out)  # schema violation surfaces


def test_nollm_and_auto_fallback_when_ollama_down():
    with pytest.raises(LLMUnavailable):
        NoLLM().chat_json("parse", "s", "u", Out)
    cfg = load_config()  # IMPLIED_OLLAMA_URL points at a dead port (conftest)
    assert isinstance(make_llm(cfg, "auto"), NoLLM)
    assert not OllamaLLM(base_url=cfg.ollama_url).available()


def test_cached_llm_roundtrip(tmp_path):
    inner = FakeLLM({"parse": {"kind": "k", "n": 1}})
    c = CachedLLM(inner, tmp_path / "c")
    assert c.chat_json("parse", "s", "u", Out).n == 1
    assert c.chat_json("parse", "s", "u", Out).n == 1
    assert (c.hits, c.misses, len(inner.calls)) == (1, 1, 1)
    only = CachedLLM(NoLLM(), tmp_path / "c", cache_only=True)
    only.name = c.name
    assert only.chat_json("parse", "s", "u", Out).n == 1
    with pytest.raises(LLMUnavailable):
        only.chat_json("parse", "s", "other", Out)


class _FakeOllama(BaseHTTPRequestHandler):
    replies: list = []
    bodies: list = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "qwen3:4b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        content = type(self).replies.pop(0)
        self._send({"message": {"content": content}, "eval_count": 10, "eval_duration": 10**8,
                    "load_duration": 0, "prompt_eval_count": 5, "prompt_eval_duration": 10**7})


@pytest.fixture
def fake_ollama():
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _FakeOllama.replies, _FakeOllama.bodies = [], []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_ollama_client_structured_output_and_retry(fake_ollama):
    _FakeOllama.replies = ["not json", '<think>x</think>{"kind": "threshold", "n": 3}']
    llm = OllamaLLM("qwen3:4b", fake_ollama, seed=7)
    assert llm.available()
    out = llm.chat_json("parse", "sys", "user", Out)
    assert out.kind == "threshold" and out.n == 3
    b = _FakeOllama.bodies[0]
    assert b["think"] is False and b["stream"] is False
    assert b["options"]["temperature"] == 0 and b["options"]["seed"] == 7
    assert b["format"]["properties"]["n"]["type"] == "integer"  # JSON schema passed as format
    assert llm.last_stats["tokens_per_s"] == 100.0


def test_ollama_client_gives_up_after_retries(fake_ollama):
    _FakeOllama.replies = ["{}", "{}", "{}"]
    with pytest.raises(LLMError):
        OllamaLLM("qwen3:4b", fake_ollama, retries=2).chat_json("parse", "s", "u", Out)
    assert len(_FakeOllama.bodies) == 3
