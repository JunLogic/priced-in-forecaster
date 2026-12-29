"""Arm B, then arm C: one call a question, one second try for a technical fault or an unreadable answer, then the formula.

It refuses to call the model before Arjun's go is on file, if the code or the packets are not the frozen ones, or if the hidden prices were opened. A stopped
run goes on where it was; a finished answer is never asked again.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from . import MODEL, VERSION, digest, formula as F, packets as P, step as X

GO = Path("E:/priced-in-pc/LOCAL30B_GO.json")
ROOT = Path(__file__).resolve().parents[3]
MINUTES = 20                                                    # for one call; a second try has its own
OPTIONS = {"temperature": 0, "seed": int(digest("model")[:8], 16) % 2 ** 31, "num_ctx": 16384}
TOKENS = {1: 9000, 2: 3000}                                      # try 1 thinks first; try 2 does not, so that a runaway thought cannot happen twice
CODE = ("src/implied", "scripts/local30b", "eval/signal_confirm/excluded_from_training.json", "eval/kalshi_train/tasks_tune.json", "docs/model/election_dates.csv")
# ^ everything that the build, the run and the score import, and the lists they read


class ServerDown(RuntimeError):
    """The server does not answer, or cannot run the model. That is not the model's failure: nothing is stored, and the run goes on later."""


def _read(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()


def made_by(git: Callable = _git) -> dict:
    """For the manifest: which commit drew the questions, and whether its code was changed on disk."""
    return {"commit": git("rev-parse", "HEAD"), "code as committed": not git("status", "--porcelain", "--", *CODE)}


def _same_code(a: str, b: str, git: Callable) -> bool:
    known = all(git("rev-parse", "--verify", "--quiet", x + "^{commit}") for x in (a, b))
    return known and not git("diff", "--name-only", a, b, "--", *CODE)


def check_go(go: Path = GO, git: Callable = _git, manifest: Optional[dict] = None) -> dict:
    """Arjun's go: ``{"go": true, "said": his words, "at": when, "commit": the reviewed freeze commit, in full}``. Only a person's answer goes in there.
    ``manifest``: of the draw, which must have been made by the same code."""
    if not Path(go).is_file():
        raise SystemExit(f"NO MODEL CALL: Arjun has not said go ({go} does not exist)")
    try:
        d = _read(go)
    except ValueError:
        raise SystemExit("NO MODEL CALL: the go file cannot be read as JSON") from None
    if not isinstance(d, dict) or d.get("go") is not True or not d.get("said") or not re.fullmatch(r"[0-9a-f]{40}", str(d.get("commit"))):
        raise SystemExit("NO MODEL CALL: the go file does not hold his words and the reviewed commit (all 40 characters)")
    if not _same_code(d["commit"], "HEAD", git) or git("status", "--porcelain", "--", *CODE):
        raise SystemExit("NO MODEL CALL: the code is not the reviewed commit")
    if manifest is not None and not (manifest.get("code as committed") and _same_code(str(manifest.get("commit")), d["commit"], git)):
        raise SystemExit("NO MODEL CALL: the questions were not drawn by the reviewed code")
    return d


def check_files(folder: Path) -> dict:
    m = _read(folder / "manifest.json")
    for name, want in m["files_sha256"].items():               # the hidden file is hashed too, which does not show it to anybody
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name} is not the frozen file")
    if (folder / "HIDDEN" / "OPENED.json").exists():
        raise SystemExit("the hidden prices were opened: nothing may be asked any more")
    return m


class Ollama:
    """The model on the running server. Inference only; nothing on the server is changed."""

    def __init__(self, model: str = MODEL, host: Optional[str] = None):
        from ..method.harness.local import OLLAMA
        self.model, self.host = model, (host or OLLAMA).rstrip("/")

    def _http(self, path: str, body: Optional[dict] = None, timeout: float = 30) -> dict:
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def about(self) -> dict:
        got = [m for m in self._http("/api/tags")["models"] if m["name"] == self.model]
        if not got:
            raise SystemExit(f"{self.model} is not on this server")
        return {"model": self.model, "digest": got[0]["digest"], "server": self._http("/api/version").get("version")}

    def alive(self) -> bool:
        for wait in (0, 5, 15):
            time.sleep(wait)
            try:
                return bool(self._http("/api/version"))
            except OSError:
                pass
        return False

    def ask(self, text: str, form: dict, attempt: int) -> dict:
        r = self._http("/api/chat", {"model": self.model, "messages": [{"role": "user", "content": text}], "stream": False, "think": attempt == 1, "format": form,
                                     "options": {**OPTIONS, "num_predict": TOKENS[attempt]}}, timeout=MINUTES * 60)
        m = r.get("message") or {}
        return {"reply": m.get("content") or "", "thinking": m.get("thinking") or "", "ended": r.get("done_reason"), "tokens": r.get("eval_count"), "read": r.get("prompt_eval_count")}


class StandIn:
    """For tests and rehearsals: no model, no network. ``answer(packet_prompt, form, attempt)`` returns a reply or raises."""

    def __init__(self, answer: Callable):
        self.answer = answer

    def about(self) -> dict:
        return {"model": "STAND-IN", "digest": "none", "server": "none"}

    def alive(self) -> bool:
        return True

    def ask(self, text: str, form: dict, attempt: int) -> dict:
        return {"reply": self.answer(text, form, attempt), "thinking": "", "ended": "stop", "tokens": 0, "read": 0}


def one(p: dict, formula: float, model, clock: Callable = time.time) -> dict:
    """At most two calls. The second only after a technical fault or an answer that is not in the fixed form; a readable answer that fails a check goes
    straight to the formula."""
    if not p["items"]:
        return {**X.empty(formula), "tries": []}
    text, form, tries, reply = X.prompt(p), X.schema(p), [], None
    for attempt in (1, 2):
        t0, reply = clock(), None
        try:
            got = model.ask(text, form, attempt)
            reply = got["reply"]
            fault = None if X.read(reply) is not None else "unreadable answer" + (" (cut off)" if got.get("ended") == "length" else "")
        except Exception as e:  # noqa: BLE001 - no answer came back: a technical fault, counted and shown
            if not model.alive():
                raise ServerDown(str(e)[:200]) from e
            slow = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
            got, fault = {"gave nothing": "too slow" if slow else "error"}, f"no answer: {type(e).__name__}: {str(e)[:200]}"
        tries.append({**got, "seconds": round(clock() - t0, 1), "fault": fault})
        if fault is None:
            break
    out = X.outcome(p, reply, formula)
    if tries[-1]["fault"]:
        out["why"] = [tries[-1]["fault"], *[w for w in out["why"] if w != "the answer is not in the fixed form"]]
    return {**out, "tries": tries}


def refused(r: dict) -> bool:
    """No try brought any answer, and not only because the model was too slow: the model may not have been run at all (out of memory, for example)."""
    how = [t.get("gave nothing") for t in r["tries"]]
    return bool(how) and all(how) and "error" in how


def readable(r: dict) -> bool:
    return bool(r["tries"]) and r["tries"][-1]["fault"] is None


def answers_hash(folder: Path) -> str:
    """One hash over every stored answer, so that a later change of any of them is seen."""
    files = sorted(f for arm in P.ARMS for f in (Path(folder) / "answers" / arm).glob("*.json"))
    return P.sha({f"{f.parent.name}/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def _queue():
    """The GPU queue's stop request and progress line; outside the queue there is none."""
    try:
        from gpuq_job import progress, should_stop
        return should_stop, progress
    except ImportError:
        return (lambda: False), (lambda s: print(s, flush=True))


def run(folder: Path, model=None, go: Path = GO, arms=P.ARMS, stop: Optional[Callable] = None, say: Optional[Callable] = None) -> str:
    """"done" or "stopped". ``model``: a StandIn for tests; without one, the real model, and only with a go."""
    folder = Path(folder)
    m = check_files(folder)
    real = not isinstance(model, StandIn)
    if real:
        check_go(go, manifest=m)
        model = model or Ollama()
    asked, progress = _queue()
    stop, say = stop or asked, say or progress
    about = {**model.about(), "options": OPTIONS, "tokens": {str(k): v for k, v in TOKENS.items()}, "prompt": X.PROMPT_VERSION, "version": VERSION, "commit": _git("rev-parse", "HEAD")}
    if real:
        tried = _read(folder / "technical_result.json") if (folder / "technical_result.json").exists() else {}
        if tried.get("digest") != about["digest"] or not tried.get("readable answers"):
            raise SystemExit("the three technical questions come first, with this very model, and at least one must get a readable answer")
    mark = folder / "answers" / "model.json"
    if mark.exists():
        first = _read(mark)
        same = all(first.get(k) == about[k] for k in about if k not in ("server", "commit"))   # the server's own version may move on; it is stored with each answer
        if not same or not _same_code(str(first.get("commit")), about["commit"], _git):
            raise SystemExit("another model, setting or code made the first answers: refusing to mix them")
    mark.parent.mkdir(parents=True, exist_ok=True)
    if not mark.exists():
        mark.write_text(json.dumps(about, indent=1, sort_keys=True), encoding="utf-8")
    formula = {q["ticker"]: q["formula"] for q in _read(folder / "questions.json")}
    packets = _read(folder / "packets.json")
    done, spare = folder / "answers" / "DONE.json", _read(folder / "technical.json")
    if done.exists() and _read(done)["answers_sha256"] != answers_hash(folder):
        raise SystemExit("an answer was changed after the run had ended")
    for arm in arms:
        mine = [p for p in packets if p["arm"] == arm]
        for i, p in enumerate(mine, 1):
            f = folder / "answers" / arm / f"{p['ticker']}.json"
            if f.exists():
                continue
            if stop():
                return "stopped"
            try:
                got = one(p, formula[p["ticker"]], model)
                if refused(got) and not any(not t.get("gave nothing") for x in spare[:1] for t in one(x, 0.5, model)["tries"]):   # any answer, even an unreadable one, proves that the model runs
                    raise ServerDown("it cannot run the model: " + got["tries"][-1]["fault"][:200])
            except ServerDown as e:
                say(f"the model's server is not working ({e}): nothing stored for this question, start me again later")
                return "stopped"
            r = {"ticker": p["ticker"], "arm": arm, "server": about["server"], "packet": p["sha256"], "prompt_sha256": hashlib.sha256(X.prompt(p).encode()).hexdigest(), "formula": formula[p["ticker"]],
                 **got}
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, f)
            say(f"arm {arm}: {i} of {len(mine)}")               # never a forecast: nobody sees a partial result
    if not done.exists():
        done.write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "answers_sha256": answers_hash(folder)}), encoding="utf-8")
    return "done"


def technical(folder: Path, model=None, go: Path = GO) -> dict:
    """The thrown-away questions first: does it answer, how long does it take? They are never scored."""
    folder = Path(folder)
    m = check_files(folder)
    if not isinstance(model, StandIn):
        check_go(go, manifest=m)
        model = model or Ollama()
    rows = [one(p, 0.5, model) for p in _read(folder / "technical.json")]
    s = [sum(t["seconds"] for t in r["tries"]) for r in rows]
    out = {**model.about(), "questions": len(rows), "readable answers": sum(map(readable, rows)), "status": dict(Counter(r["status"] for r in rows)), "second tries": sum(len(r["tries"]) > 1 for r in rows), "seconds": s,
           "why": [r["why"] for r in rows if r["why"]], "hours for 200 calls": round(200 * statistics.median(s) / 3600, 1) if s else None}
    (folder / "technical_result.json").write_text(json.dumps({**out, "answers": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
