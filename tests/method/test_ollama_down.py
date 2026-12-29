"""G0 without ollama (20 Dec 2026: ollama was stopped for a game): stop at once, lose nothing, go on with --resume."""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from runner_helpers import make_bank
from test_runner_local_tools import call

from implied.method.runners import local
from implied.method.runners.batch import read_records


class Server:
    """ollama's three endpoints; ``dies_after`` chat replies the server closes its port."""

    def __init__(self, models=("qwen3:8b",), dies_after=None, port=0, fails=False):
        outer, self.chats = self, 0

        class H(BaseHTTPRequestHandler):
            def _send(self, d):
                body = json.dumps(d).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send({"models": [{"name": m} for m in models]} if self.path == "/api/tags" else {"version": "t"})

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                outer.chats += 1
                if fails:
                    return self.send_error(500, "out of memory")
                if dies_after is not None and outer.chats > dies_after:
                    outer.http.socket.close()           # nobody listens any more; this request gets no answer
                    self.connection.close()
                    return
                self._send({"message": {"role": "assistant", "content": "", "tool_calls": [
                    call("python_calc", code=f"{outer.chats} + 1")]}, "done_reason": "stop", "prompt_eval_count": 9, "eval_count": 9})

            def log_message(self, *a):
                pass

        class Quiet(HTTPServer):
            def handle_error(self, *a):
                pass
        self.http = Quiet(("127.0.0.1", port), H)
        self.port = self.http.server_port
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        try:
            self.http.serve_forever(poll_interval=0.05)
        except (OSError, ValueError):
            pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def g0(tmp_path, monkeypatch):
    bank = make_bank(tmp_path / "bank")

    def go(port, *extra):
        return local.main(["--batch", "g0", "--tasks", str(bank / "tasks" / "hidden_price.jsonl"), "--root", str(tmp_path / "runs"),
                           "--max-runs", "4", "--limit", "2", "--model", "qwen3:8b", "--api", "ollama", "--base-url", f"http://127.0.0.1:{port}",
                           "--no-repair", "--step-cap", "3", "--max-age-h", "0", *extra])
    go.dir = tmp_path / "runs" / "g0"
    return go


def test_not_running_is_refused_before_the_first_run(g0, capsys):
    assert g0(free_port()) == 7
    assert "ollama does not answer" in capsys.readouterr().err
    assert not (g0.dir / "attempts.jsonl").exists()      # no run counted, no task marked done


def test_a_missing_model_is_refused_too(g0, capsys):
    assert g0(Server(models=("qwen3:4b",)).port) == 7
    assert "has no model 'qwen3:8b'" in capsys.readouterr().err


def test_stopped_in_the_middle_keeps_the_task_and_the_run_cap(g0, capsys, monkeypatch):
    monkeypatch.setattr(local, "RETURN_WAIT_S", 0)
    s = Server(dies_after=4)                             # the first task uses 3 replies, the second loses its server
    assert g0(s.port) == 7
    assert "does not answer any more" in capsys.readouterr().err
    rows = read_records(g0.dir / "attempts.jsonl")
    assert [r["outcome"] for r in rows if r["kind"] == "task_done"] == ["no_record"]         # only the task that really ran
    assert json.loads((g0.dir / "counter.json").read_text())["runs_used"] == 1
    again = Server(port=s.port)                          # ollama is back: the same command with --resume
    assert g0(s.port, "--resume") == 0 and again.chats == 3
    rows = read_records(g0.dir / "attempts.jsonl")
    assert sum(r["kind"] == "task_done" for r in rows) == 2


def test_an_error_of_a_running_server_is_still_an_ordinary_error(g0, monkeypatch):
    monkeypatch.setattr("implied.method.runners.batch.ERROR_RETRIES", 0)
    assert g0(Server(fails=True).port) == 0              # the batch goes on, as before
    rows = read_records(g0.dir / "attempts.jsonl")
    assert [r["status"] for r in rows if r["kind"] == "result"] == ["error", "error"]


def test_the_check_command(capsys):
    s = Server()
    args = ["--model", "qwen3:8b", "--base-url"]
    assert local.check_main([*args, f"http://127.0.0.1:{s.port}"]) == 0 and json.loads(capsys.readouterr().out)["ok"]
    assert local.check_main([*args, f"http://127.0.0.1:{free_port()}"]) == 1 and "does not answer" in capsys.readouterr().out


def test_a_short_restart_is_waited_out(g0, monkeypatch):
    """An ollama that restarts in the middle costs one repeated run, not the day (review of 81083a5, C-S1)."""
    monkeypatch.setattr(local, "RETURN_POLL_S", 0.1)
    monkeypatch.setattr("implied.method.runners.batch.time.sleep", lambda s, real=time.sleep: real(min(s, 0.1)))
    s = Server(dies_after=4)
    threading.Timer(4, lambda: Server(port=s.port)).start()
    assert g0(s.port) == 0
    rows = read_records(g0.dir / "attempts.jsonl")
    assert sum(r["kind"] == "task_done" for r in rows) == 2
    assert [r["status"] for r in rows if r["kind"] == "result"].count("error") == 1
