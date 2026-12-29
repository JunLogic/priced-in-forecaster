"""``python -m implied.method serve``: the local web app (docs/webapp_design.md). Standard library only, 127.0.0.1 only.

It starts ``python -m implied.method forecast`` as a child process, shows its progress, and serves the reports. One at a time.
``/argue/<id>`` lets a reader disagree with a finished forecast (harness/argue.py, docs/method/ARGUE.md); the forecast itself never changes.
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import urlsplit

from .harness import argue
from .harness.argue_page import argue_page
from .harness.home import project_path
from .harness.report_css import BASE, DESIGN_CSS

__all__ = ["App", "parse_input", "make_server", "main"]

HOST = "127.0.0.1"  # never another address: the page starts programs on this PC
SKILL_DATA = Path(os.environ.get("IMPLIED_SKILL_DATA") or project_path("skill_data"))
OLLAMA = (os.environ.get("IMPLIED_OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
GPU_STATUS = Path("E:/priced-in-pc/gpu_queue/status.json")  # the GPU queue says here whether the graphics card is taken
ARGUE_MODELS = ("ollama:qwen3:8b", "ollama:qwen3:30b-a3b")  # the first one that is installed is the default
OWN_CHECKOUT = Path(__file__).resolve().parents[3]
TICKER = re.compile(r"KX[A-Z0-9.]+(-[A-Z0-9.\-]+)?|[A-Z0-9.]+-[A-Z0-9.\-]+")
LOCAL_ONLY = os.environ.get("IMPLIED_LOCAL_ONLY") == "1"  # the travel kit: only models on this computer are offered
CLAUDE_MODELS = () if LOCAL_ONLY else ("claude:sonnet", "claude:opus", "claude:haiku")
LOCAL_MODEL = re.compile(r"ollama:[A-Za-z0-9._:\-]{1,60}")
MAX_QUESTION = 1000
STEPS = (("report.html", "done"), ("transcript.jsonl", "the model weighs the evidence"), ("pack.json", "the model weighs the evidence"),
         ("question.json", "collecting base rate, markets and news"), ("step_a", "writing the question precisely"))


def parse_input(text: str) -> dict:
    """{"ticker": T} for a Kalshi link or a ticker (of a market or of an event), else {"question": text}."""
    s = text.strip()
    if not s or len(s) > MAX_QUESTION:
        raise ValueError(f"write a question of 1 to {MAX_QUESTION} characters")
    if any(ord(c) < 32 and c not in "\r\n\t" for c in s):
        raise ValueError("the question has control characters")
    if re.match(r"(https?://)?([a-z0-9-]+\.)*kalshi\.com/", s, re.I):
        path = urlsplit(s if "://" in s else "https://" + s).path.rstrip("/")
        t = path.rsplit("/", 1)[-1].upper()
        if not TICKER.fullmatch(t):
            raise ValueError("this Kalshi link names no market")
        return {"ticker": t}
    if re.match(r"https?://", s, re.I):
        raise ValueError("only Kalshi links work; for anything else, write the question in words")
    if TICKER.fullmatch(s):
        return {"ticker": s}
    return {"question": " ".join(s.split())}


class App:
    def __init__(self, root: Path, engine: Path = OWN_CHECKOUT, skill_data: Path = SKILL_DATA, ollama: str = OLLAMA,
                 command: Optional[Sequence[str]] = None, arguments: Optional[Path] = None, gpu_status: Path = GPU_STATUS,
                 asker: Optional[Callable] = None):
        self.root, self.engine, self.skill_data, self.ollama = Path(root).resolve(), Path(engine).resolve(), Path(skill_data), ollama
        self.command = list(command or [sys.executable, "-m", "implied.method", "forecast"])
        self.token, self.lock, self.proc, self.job = secrets.token_urlsafe(24), threading.Lock(), None, None
        self._markets: tuple = (None, {})
        self.arguments, self.gpu_status = Path(arguments or self.skill_data / "my_arguments").resolve(), Path(gpu_status)
        self.asker = asker or (lambda model: argue.ask_model(model, self.arguments / "claude_calls", host=self.ollama))
        self.asking, self._books = threading.Lock(), {}
        if not (self.engine / "src" / "implied" / "method").is_dir():
            raise ValueError(f"{self.engine} is not a checkout of this project")

    # ---- models and markets
    def models(self) -> list[str]:
        out = list(CLAUDE_MODELS)
        if (self.engine / "src/implied/method/harness/local.py").is_file():
            try:
                with urllib.request.urlopen(self.ollama + "/api/tags", timeout=2) as r:
                    out += sorted("ollama:" + m["name"] for m in json.loads(r.read())["models"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return out

    def _by_event(self) -> dict:
        """{event: [{ticker, title}]} of the newest stored snapshot. No prices: the page must not show them before the forecast."""
        for folder in (self.skill_data / "snapshots", self.engine / "runs/harness/snapshots"):
            snaps = sorted(p for p in folder.glob("*") if (p / "snapshot.json").is_file() and (p / "rows.json.gz").is_file())
            if not snaps:
                continue
            if self._markets[0] != snaps[-1]:
                by: dict = {}
                for r in json.loads(gzip.decompress((snaps[-1] / "rows.json.gz").read_bytes())):
                    title, sub = str(r.get("title") or ""), str(r.get("yes_sub_title") or "")
                    title = title if sub in title else f"{title} - {sub}"
                    by.setdefault(r["event_ticker"], []).append({"ticker": r["ticker"], "title": title or r["ticker"]})
                self._markets = (snaps[-1], by)
            return self._markets[1]
        return {}

    def choices(self, ticker: str) -> list:
        """The markets of an event ticker; [] when it is a market, or unknown (the forecast then says so itself)."""
        return self._by_event().get(ticker, [])

    # ---- the one running forecast
    def start(self, text: str, model: str) -> dict:
        target = parse_input(text)
        if model not in CLAUDE_MODELS and not LOCAL_MODEL.fullmatch(model):
            raise ValueError("unknown model")
        if model not in self.models():
            raise ValueError(f"{model} is not available now (is ollama running?)")
        if model.startswith("ollama:") and (why := argue.gpu_taken(self.gpu_status)):
            raise RuntimeError(why + (" Try again later." if LOCAL_ONLY else " Choose a Claude model, or try again later."))
        if "ticker" in target:
            found = self.choices(target["ticker"])
            if len(found) > 1:
                return {"choose": found}
            if found:
                target = {"ticker": found[0]["ticker"]}
        with self.lock:
            if self.running():
                raise RuntimeError("a forecast is already running: wait for it or stop it")
            rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + secrets.token_hex(2)
            out = self.root / rid
            out.mkdir(parents=True)
            cmd = [*self.command, "--model", model, "--out", str(out)]
            # "--" keeps a question that begins with a dash from being read as an option
            cmd += ["--ticker", target["ticker"]] if "ticker" in target else ["--", target["question"]]
            self.job = {"id": rid, "asked": target.get("question") or target["ticker"], "model": model, "started": time.time(), "stopped": False}
            (out / "webapp.json").write_text(json.dumps(self.job), encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(self.engine / "src"), "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
            with open(out / "output.log", "wb") as log:
                self.proc = subprocess.Popen(cmd, cwd=self.engine, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {"started": rid}

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        """End the forecast this app started, with its own children (claude, the tools)."""
        with self.lock:
            if not self.running():
                return
            self.job["stopped"] = True
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.proc.terminate()
            self.proc.wait(timeout=20)

    def status(self) -> dict:
        if not self.job:
            return {"state": "idle"}
        out, run = self.root / self.job["id"], self.running()
        seen = next((label for name, label in STEPS if (out / name).exists()), "reading the question and the market snapshot")
        log = out / "output.log"
        tail = log.read_bytes()[-3000:].decode("utf-8", "replace").splitlines()[-12:] if log.exists() else []
        done = (out / "report.html").is_file()
        state = "running" if run else "stopped" if self.job["stopped"] else "done" if done else "failed"
        self.job.setdefault("ended", None)
        if not run and not self.job["ended"]:
            self.job["ended"] = time.time()
        return {"state": state, "id": self.job["id"], "asked": self.job["asked"], "model": self.job["model"], "step": seen if run else state,
                "seconds": round((self.job["ended"] or time.time()) - self.job["started"]), "tail": tail, "report": done and not run}

    # ---- past forecasts
    def past(self) -> list:
        """Newest first: {id, question, model, time, q, market_price, report}. ``report`` is a server-side path."""
        rows = {}
        for d in self.root.glob("*/record.json"):
            try:
                rec = json.loads(d.read_text(encoding="utf-8"))
                res = json.loads((d.parent / "result.json").read_text(encoding="utf-8"))
                rows[str(d.parent / "report.html").lower()] = {
                    "id": d.parent.name, "question": rec["question"]["text"], "model": rec["log"]["model"], "time": rec["as_of"], "q": rec["q"],
                    "market_price": (res.get("target") or {}).get("price"), "valid": bool(res.get("valid")), "report": d.parent / "report.html"}
            except (OSError, ValueError, KeyError, TypeError):
                continue
        log = self.skill_data / "forecast_log.jsonl"
        for line in (log.read_text(encoding="utf-8", errors="replace").split("\n") if log.is_file() else []):
            try:
                r = json.loads(line)
                path = Path(r["report"]).resolve()
                if path.name == "report.html" and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", r["id"]):
                    key = str(path).lower()
                    if rows.get(key, {}).get("own", True) and key in rows:
                        continue  # this app's own run: its record was read above
                    # a report that was made again has several lines: the last one is what the file shows now, the first id stays its address
                    rows[key] = {"id": rows[key]["id"] if key in rows else r["id"], "question": r["question"], "model": r.get("model"), "time": r["time"],
                                 "q": r["q"], "market_price": r.get("market_price"), "valid": bool(r.get("valid")), "report": path, "own": False}
            except (ValueError, KeyError, TypeError):
                continue
        return sorted((r for r in rows.values() if r["report"].is_file()), key=lambda r: str(r["time"]), reverse=True)

    def report(self, rid: str) -> Optional[bytes]:
        hit = next((r for r in self.past() if r["id"] == rid), None)
        return hit["report"].read_bytes() if hit else None

    # ---- argue with a finished forecast
    def book(self, rid: str) -> Optional[argue.Notebook]:
        """The reader's notebook for this forecast; a record that changed on disk gets a new one."""
        hit = next((r for r in self.past() if r["id"] == rid), None)
        if hit is None:
            return None
        rec = hit["report"].parent / "record.json"
        key = (str(rec), rec.stat().st_mtime_ns if rec.is_file() else None)
        with self.lock:
            if key not in self._books:
                self._books[key] = argue.Notebook(hit["report"], self.arguments)
            return self._books[key]

    def readers(self) -> dict:
        """The models that can read a sentence, the default first, and why the local one must wait (or None)."""
        have = self.models()
        local = [m for m in ARGUE_MODELS if m in have]
        return {"models": local + [m for m in CLAUDE_MODELS], "busy": argue.gpu_taken(self.gpu_status) or
                ("A forecast of this app is running on the graphics card." if self.running() and str(self.job["model"]).startswith("ollama") else None)
                if local else "No local model answers (ollama is not running)."}

    def propose(self, book: argue.Notebook, said: str, model: str) -> dict:
        """A suggestion, or {"kind": "manual", "message"}: the page then offers the list of steps. It never changes anything."""
        said = argue.clean(said, argue.MAX_SAID)
        if not said:
            raise ValueError("write a sentence first")
        if model not in (*ARGUE_MODELS, *CLAUDE_MODELS):
            raise ValueError("unknown model")
        by_hand = " Choose the step yourself below; the sums are the same."
        if model.startswith("ollama:"):
            why = self.readers()["busy"]
            if why or model not in self.models():
                return {"kind": "manual", "message": (why or "This model is not installed.") + by_hand}
        if not self.asking.acquire(blocking=False):
            return {"kind": "manual", "message": "The model is still reading another sentence." + by_hand}
        try:
            got = argue.propose(book.view, said, self.asker(model), book.words())
        except Exception as e:  # noqa: BLE001 - whatever happens to a model, the reader can go on by hand
            return {"kind": "manual", "message": f"The model did not answer ({'it took too long' if 'timed out' in str(e).lower() else type(e).__name__})." + by_hand}
        finally:
            self.asking.release()
        if got["kind"] == "failed":
            return {"kind": "manual", "message": "The model gave no answer that passed our checks." + by_hand}
        return {k: v for k, v in got.items() if k not in ("replies", "errors")} | {"model": model}

    def argue(self, rid: str, what: str, d: dict) -> Optional[dict]:
        book = self.book(rid)
        if book is None:
            return None
        text = lambda k: d[k] if isinstance(d.get(k), str) else ""  # noqa: E731
        if what == "propose":
            return self.propose(book, text("said"), text("model"))
        if what == "accept":
            m = text("model") if text("model") in (*ARGUE_MODELS, *CLAUDE_MODELS) else None
            book.add(text("target"), text("strength"), text("said"), text("source"),
                     by=f"suggested by {m}, accepted by you" if m and d.get("edited") is False else f"suggested by {m}, changed by you" if m else "chosen by you",
                     why=argue.clean(text("why"), argue.MAX_WHY))
        elif what == "undo":
            n = d.get("change")
            if n is not None and (not isinstance(n, int) or isinstance(n, bool)):
                raise ValueError("which change?")
            book.undo(n)
        elif what != "state":
            return None
        return book.state()


HOME_CSS = """
main{max-width:980px} h1{margin:26px 0 8px} .box,.note,#past .meta,#now,#choose{font-family:var(--ui)} .note{font-size:14px;line-height:1.45;color:var(--dim);max-width:44em}
.box{margin-top:26px} .box label{display:block;font-size:14px;font-weight:600;margin-bottom:5px} textarea,select{font:inherit;padding:.55em .6em;border:1px solid var(--ink);background:var(--bg);color:var(--ink);border-radius:2px} textarea{width:100%;font-size:18px;line-height:1.4}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:12px 0} .row label{margin:0} .row select{font-size:16px} button{margin:0;min-height:44px;font-size:16px;padding:.5em 1.2em} #go{background:var(--ink);color:var(--bg);font-weight:600} #go:hover{background:var(--accent)} button:disabled{opacity:.45;cursor:default}
#err{font-weight:600;font-family:var(--ui);font-size:16px} pre{font-size:13px;line-height:1.45;border:1px solid var(--rule);padding:.7em;overflow:auto;max-height:14rem;white-space:pre-wrap;margin:.6em 0} #now p{font-size:16px} [hidden]{display:none!important}
h2{font-family:var(--display);font-weight:600;font-size:clamp(27px,3.4vw,36px);line-height:1.15;border-top:3px solid var(--ink);padding-top:12px;margin:52px 0 10px}
#past li{display:grid;grid-template-columns:190px minmax(0,1fr);gap:0 34px;align-items:center;padding:20px 0;border-top:1px solid var(--rule)} #past li:first-child{border-top:0} #past .big{font-size:76px;line-height:.95;letter-spacing:-.04em;font-weight:600} #past .big.long{font-size:28px;line-height:1.1;letter-spacing:0}
#past .q{font-family:var(--display);font-size:1.24em;line-height:1.25;font-weight:600;max-width:32em} #past .meta{font-size:14px;color:var(--dim);margin-top:.5em} #past .go2{font-family:var(--ui);font-size:16px;font-weight:600;margin-top:.5em} #past .go2 a+a{margin-left:1.4em}
@media screen and (max-width:720px){#past li{grid-template-columns:1fr;gap:8px} #past .big{font-size:64px}}
"""
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark"><title>Priced In</title>
<style>""" + BASE + DESIGN_CSS["broadsheet"] + HOME_CSS + """</style><body class="broadsheet"><main><header class="top"><p class="dateline"><span>Priced In</span> <span>Only on this computer</span></p><h1>What would you like to know?</h1>
<p class="note">Demo forecasts, not scored results. Not advice.</p></header>
<div class="box"><label for="t">Your question, a Kalshi link, or a Kalshi ticker</label><textarea id="t" rows="3" maxlength="1000"></textarea>
<div class="row"><label for="m">Model</label><select id="m">__MODELS__</select><button id="go">Forecast</button><button id="stop" class="plain" hidden>Stop</button></div>
<p class="note">__ABOUT__</p></div>
<p id="err" role="alert"></p><div id="choose"></div><section id="now" hidden aria-live="polite"><h2>Now</h2><p id="what"></p><pre id="tail"></pre></section>
<section><h2>Past forecasts</h2><p class="note">“Argue with it”: say in your own words where you disagree and see your own number beside ours. Our forecast stays as it is.</p><p id="hid" hidden><button id="show" class="plain">Show our numbers</button> <span class="note">They are hidden so that you can make your own forecast first.</span></p><ol id="past"></ol></section></main>
<script>const T="__TOKEN__",$=i=>document.getElementById(i);let last="",shown=false;
const post=(u,b)=>fetch(u,{method:"POST",headers:{"Content-Type":"application/json","X-Token":T},body:JSON.stringify(b)}).then(r=>r.json());
const pct=x=>typeof x==="number"?(100*x).toFixed(1)+"%":"–";
const el=(t,s,c)=>{const e=document.createElement(t);if(s)e.textContent=s;if(c)e.className=c;return e};
const whole=x=>typeof x!=="number"?"–":x<0.005?"less than 1%":x>=0.995?"more than 99%":Math.floor(100*x+0.5)+"%";
async function past(){const rows=await(await fetch("/api/past")).json(),b=$("past");b.replaceChildren();$("hid").hidden=shown||!rows.some(r=>r.argue);
 for(const r of rows){const li=el("li"),d=el("div"),hide=r.argue&&!shown,n=hide?"?":whole(r.q),g=el("p","","go2"),a=el("a","Read the report");a.href="/report/"+encodeURIComponent(r.id);a.target="_blank";a.rel="noopener";
  if(r.argue){const x=el("a","Argue with it");x.href="/argue/"+encodeURIComponent(r.id);g.append(x)}g.append(a);
  d.append(el("p",r.question+(r.valid?"":" (failed a check)"),"q"),g,el("p",String(r.time).slice(0,16).replace("T"," ")+" UTC · "+(r.model||"model not recorded")+(typeof r.market_price==="number"&&!hide?" · market then "+pct(r.market_price):""),"meta"));
  li.append(el("span",n,"big"+(n.length>4?" long":"")),d);b.append(li)}
 if(!rows.length)b.append(el("li","None yet."))}
$("show").onclick=()=>{shown=true;past()};
async function tick(){let s;try{s=await(await fetch("/api/status")).json()}catch(e){$("err").textContent="The app has stopped. Start it again the way you started it.";return}
 const run=s.state==="running";$("go").disabled=run;$("stop").hidden=!run;$("now").hidden=s.state==="idle";
 if(s.state!=="idle"){$("what").textContent=s.asked+" · "+s.model+" · "+s.seconds+" s · "+s.step;$("tail").textContent=s.tail.join("\\n")}
 if(last==="running"&&!run)past();last=s.state}
async function go(text){$("err").textContent="";$("choose").replaceChildren();const r=await post("/api/start",{text,model:$("m").value});
 if(r.error)$("err").textContent=r.error;
 if(r.choose){const p=document.createElement("p");p.textContent="This link has several markets. Choose one:";$("choose").append(p);
  for(const m of r.choose){const b=document.createElement("button");b.className="plain";b.textContent=m.title;b.onclick=()=>go(m.ticker);const d=document.createElement("div");d.className="row";d.append(b);$("choose").append(d)}}
 tick()}
$("go").onclick=()=>go($("t").value);$("stop").onclick=()=>post("/api/stop",{}).then(tick);past();tick();setInterval(tick,2000);</script></body></html>"""

ABOUT = ("ollama models run on this computer. One forecast at a time; it can take many minutes. This copy has no news: it uses past cases and stored market "
         "prices only.") if LOCAL_ONLY else \
    "claude models use your Claude plan; ollama models use the graphics card. One forecast at a time, usually 2 to 10 minutes."
NO_MODEL = "<option value=\"\">No model found: start ollama, then reload this page</option>"
CSP_PAGE = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
CSP_REPORT = "sandbox allow-scripts allow-popups; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"


def make_server(app: App, port: int = 8765) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body, kind="application/json", csp=CSP_PAGE):
            b = body if isinstance(body, bytes) else (json.dumps(body, default=str) if kind == "application/json" else body).encode("utf-8")
            self.send_response(code)
            for k, v in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(b))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"), ("Content-Security-Policy", csp)):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def _ours(self) -> bool:
            port = self.server.server_port
            if self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}"):
                return True
            self._send(403, {"error": "this app only answers on this PC"})
            return False

        def do_GET(self):
            if not self._ours():
                return
            path = urlsplit(self.path).path
            if path == "/":
                opts = "".join(f"<option>{html.escape(m)}</option>" for m in app.models())
                return self._send(200, PAGE.replace("__MODELS__", opts or NO_MODEL).replace("__ABOUT__", ABOUT).replace("__TOKEN__", app.token), "text/html")
            if path == "/api/status":
                return self._send(200, app.status())
            if path == "/api/past":
                return self._send(200, [{**{k: v for k, v in r.items() if k not in ("report", "own")}, "argue": (r["report"].parent / "record.json").is_file()}
                                        for r in app.past()])
            if path.startswith("/argue/"):
                rid = path[len("/argue/"):]
                try:
                    book = app.book(rid)
                except (ValueError, OSError, KeyError, TypeError) as e:
                    return self._send(400, {"error": f"this forecast cannot be argued with: {e}"})
                if book is not None:
                    return self._send(200, argue_page(rid, book.state(), app.readers(), app.token), "text/html")
            if path.startswith("/report/"):
                body = app.report(path[len("/report/"):])
                if body is not None:
                    return self._send(200, body, "text/html", CSP_REPORT)
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._ours():
                return
            if not secrets.compare_digest(self.headers.get("X-Token") or "", app.token):
                return self._send(403, {"error": "reload the page"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 20_000:
                    raise ValueError("too long")
                d = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/start":
                    return self._send(200, app.start(str(d.get("text") or ""), str(d.get("model") or "")))
                if (m := re.fullmatch(r"/api/argue/([A-Za-z0-9_-]{1,64})/([a-z]+)", self.path)):
                    got = app.argue(m.group(1), m.group(2), d if isinstance(d, dict) else {})
                    return self._send(404, {"error": "not found"}) if got is None else self._send(200, got)
                if self.path == "/api/stop":
                    app.stop()
                    return self._send(200, app.status())
            except (ValueError, RuntimeError, AttributeError, OSError, KeyError, TypeError) as e:
                return self._send(400, {"error": str(e)})
            return self._send(404, {"error": "not found"})

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer((HOST, port), H)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method serve", description="The local web app, at http://127.0.0.1:<port> only.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", type=Path, default=SKILL_DATA / "webapp", help="the folder of this app's forecasts")
    ap.add_argument("--engine", type=Path, default=OWN_CHECKOUT, help="the checkout whose code makes the forecasts")
    ap.add_argument("--arguments", type=Path, default=None, help="the folder for your own changes (default: my_arguments in the data folder)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    try:
        app = App(a.root, a.engine, arguments=a.arguments)
        srv = make_server(app, a.port)
    except (OSError, ValueError) as e:
        print(f"error: {e} (is the app already running?)", file=sys.stderr)
        return 2
    url = f"http://{HOST}:{srv.server_port}"
    print(f"Priced In is at {url} (only on this PC). Close this window or press Ctrl+C to stop it.", flush=True)
    if not a.no_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
