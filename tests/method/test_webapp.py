"""The local web app with a stub in place of the forecast command: no model, no network, no real snapshot."""

import gzip
import http.client
import json
import re
import sys
import threading
import time

import pytest

from implied.method import webapp as W

STUB = r'''
import json, pathlib, sys, time
a = sys.argv[1:]; out = pathlib.Path(a[a.index("--out") + 1]); print("working on it", flush=True)
(out / "args.json").write_text(json.dumps(a)); (out / "transcript.jsonl").write_text("{}")
text = a[a.index("--") + 1] if "--" in a else a[a.index("--ticker") + 1]
while "SLOW" in text: time.sleep(0.05)
if "BROKEN" in text: sys.exit("no such market")
(out / "record.json").write_text(json.dumps({"question": {"text": text}, "q": 0.25, "as_of": "2026-12-21T00:00:00Z", "log": {"model": a[a.index("--model") + 1]}}))
(out / "result.json").write_text(json.dumps({"valid": True, "target": {"price": 0.3}})); (out / "report.html").write_text("<p>report of " + text + "</p>")
'''


@pytest.fixture
def web(tmp_path):
    stub, data = tmp_path / "stub.py", tmp_path / "skill_data"
    stub.write_text(STUB, encoding="utf-8")
    snap = data / "snapshots" / "20261221T000000Z"
    snap.mkdir(parents=True)
    (snap / "snapshot.json").write_text("{}")
    rows = [{"ticker": t, "event_ticker": e, "title": "CPI in March", "yes_sub_title": s, "price": 0.77}
            for t, e, s in (("KXCPI-27MAR-T0.1", "KXCPI-27MAR", "Above 0.1"), ("KXCPI-27MAR-T0.2", "KXCPI-27MAR", "Above 0.2"), ("KXONE-27-A", "KXONE-27", ""))]
    (snap / "rows.json.gz").write_bytes(gzip.compress(json.dumps(rows).encode()))
    app = W.App(tmp_path / "runs", skill_data=data, ollama="http://127.0.0.1:9", command=[sys.executable, str(stub)])
    srv = W.make_server(app, 0)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def ask(method, path, body=None, host=None, token=app.token):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=20)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Host": host or f"127.0.0.1:{srv.server_port}", "X-Token": token})
        r = c.getresponse()
        raw = r.read()
        return r, json.loads(raw) if r.getheader("Content-Type").startswith("application/json") else raw.decode()

    def finish():
        for _ in range(400):
            s = ask("GET", "/api/status")[1]
            if s["state"] != "running":
                return s
            time.sleep(0.05)
        raise AssertionError("still running")
    ask.app, ask.srv, ask.finish, ask.data = app, srv, finish, data
    yield ask
    app.stop()
    srv.shutdown()
    srv.server_close()


def start(web, text, model="claude:sonnet", **kw):
    return web("POST", "/api/start", {"text": text, "model": model}, **kw)


def test_a_question_runs_and_its_report_opens(web):
    q = '-Will "it" rain & pour; $(x) by May?'
    assert "started" in start(web, q)[1]
    s = web.finish()
    assert s["state"] == "done" and s["report"] and s["tail"] == ["working on it"]
    args = json.loads((web.app.root / s["id"] / "args.json").read_text())
    assert args[-2:] == ["--", q] and args[:2] == ["--model", "claude:sonnet"]     # one argument, no shell
    [row] = web("GET", "/api/past")[1]
    assert row["question"] == q and row["q"] == 0.25 and row["market_price"] == 0.3 and "report" not in row
    r, body = web("GET", f"/report/{row['id']}")
    assert r.status == 200 and "report of" in body
    csp = r.getheader("Content-Security-Policy")
    assert csp.startswith("sandbox allow-scripts") and "allow-same-origin" not in csp and "connect-src" not in csp


def test_an_event_link_offers_its_markets_without_prices(web):
    r, d = start(web, "https://kalshi.com/markets/kxcpi/cpi-monthly/kxcpi-27mar")
    assert [m["ticker"] for m in d["choose"]] == ["KXCPI-27MAR-T0.1", "KXCPI-27MAR-T0.2"] and "0.77" not in json.dumps(d)
    assert "started" in start(web, d["choose"][1]["ticker"])[1]
    args = json.loads((web.app.root / web.finish()["id"] / "args.json").read_text())
    assert args[-2:] == ["--ticker", "KXCPI-27MAR-T0.2"]
    start(web, "https://kalshi.com/markets/kxone/x/kxone-27")          # an event with one market: no question asked
    assert json.loads((web.app.root / web.finish()["id"] / "args.json").read_text())[-1] == "KXONE-27-A"


def test_one_at_a_time_and_stop(web):
    rid = start(web, "SLOW one")[1]["started"]
    assert "already running" in start(web, "another")[1]["error"]
    assert web("GET", "/api/status")[1]["state"] == "running"
    assert web("POST", "/api/stop", {})[1]["state"] == "stopped"
    assert web.app.proc.poll() is not None and (web.app.root / rid / "output.log").exists()   # stopped, nothing deleted
    assert "started" in start(web, "another")[1]


def test_a_failed_forecast_says_why(web):
    start(web, "BROKEN question")
    s = web.finish()
    assert s["state"] == "failed" and not s["report"] and "no such market" in s["tail"][-1]


@pytest.mark.parametrize("text, model, said", [
    ("", "claude:sonnet", "write a question"), ("x" * 1001, "claude:sonnet", "write a question"),
    ("https://example.com/a", "claude:sonnet", "only Kalshi links"), ("https://kalshi.com/about/us", "claude:sonnet", "names no market"),
    ("fine?", "claude:sonnet --x", "unknown model"), ("fine?", "ollama:qwen3:8b", "not available"), ("a\x00b", "claude:sonnet", "control")])
def test_bad_input_starts_nothing(web, text, model, said):
    r, d = start(web, text, model)
    assert r.status == 400 and said in d["error"] and web.app.proc is None


def test_other_sites_cannot_use_it(web):
    assert web.srv.server_address[0] == "127.0.0.1"
    for method, path in (("GET", "/"), ("GET", "/api/past"), ("POST", "/api/start")):
        assert web(method, path, {}, host="evil.example")[0].status == 403
    assert start(web, "fine?", token="wrong")[0].status == 403 and web.app.proc is None
    page = web("GET", "/")[1]
    assert web.app.token in page and "claude:sonnet" in page and "__" not in re.sub(r"\w__\w", "", page)


def test_the_forecast_log_is_shown_and_only_reports_open(web, tmp_path):
    good, secret = tmp_path / "old" / "report.html", tmp_path / "secret.txt"
    good.parent.mkdir()
    good.write_text("<p>old one</p>")
    secret.write_text("no")
    base = {"question": "<img src=x>", "time": "2026-12-01T00:00:00Z", "q": 0.5}
    lines = [{**base, "id": "aa1", "report": str(good)}, {**base, "id": "bb2", "report": str(secret)}, {**base, "id": "cc3", "report": str(tmp_path / "gone" / "report.html")}]
    (web.data / "forecast_log.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\nnot json\n", encoding="utf-8")
    assert [r["id"] for r in web("GET", "/api/past")[1]] == ["aa1"]
    assert "old one" in web("GET", "/report/aa1")[1]
    for bad in ("bb2", "cc3", "..%2Fsecret.txt", "../secret.txt", ""):
        assert web("GET", f"/report/{bad}")[0].status == 404


def test_command_is_registered_and_a_wrong_engine_is_refused(tmp_path, capsys):
    from implied.method.commands import COMMANDS
    assert COMMANDS["serve"] == "implied.method.webapp:main"
    assert W.main(["--engine", str(tmp_path), "--root", str(tmp_path), "--no-browser"]) == 2
    assert "not a checkout" in capsys.readouterr().err
