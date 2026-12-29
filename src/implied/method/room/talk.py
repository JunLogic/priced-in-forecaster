"""The conversation: what each side is asked, how an answer is read, and a runner that can stop at any moment and go on later.

Side A is Sonnet, side B the local model. Every answer is one file, ``games/<question>/<side><round>.json`` (``A0``, ``B2``) or ``c_<control>.json``, with the full
prompt and the full reply. An answer is used again only if its prompt is exactly the same. A side's prompt is made from its own half and from what was said aloud:
``prompt`` gets no other argument, so the other half cannot get in.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

from ..arithmetic import expit, logit
from ..harness.judge import parse_json
from .split import _h
from .tasks import load_tasks

__all__ = ["prompt", "read_answer", "Room", "Sonnet", "Local", "game_state", "made_up", "CONTROLS", "SCHEMA", "ANSWER"]

LO, HI = 1.0, 99.0
NEAR, STILL = 2.0, 0.5          # points
MAX_ROUNDS = 4
FAKE_SHIFT = 1.5                # log-odds between a side's first answer and the made-up number
CONTROLS = ("alone", "again1", "again2", "again3", "mute", "fake", "dice")   # again = the first question once more, word for word: a second throw of the dice
_NUM, _STR = {"type": "number"}, {"type": "string"}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["percent", "reason"], "properties": {"percent": _NUM, "reason": _STR}}
# The local model answers without thinking first, so it gets a field for short notes. Sonnet is asked for its answer only: a request for its notes is a request for its
# internal reasoning, which the API refuses (the first smoke run, 23 Dec), and the room does not need them.
SCHEMA_NOTES = {"type": "object", "additionalProperties": False, "required": ["working", "percent", "reason"], "properties": {"working": _STR, "percent": _NUM, "reason": _STR}}
_NOTES = '- "working": your notes, at most 80 words.\n'
ANSWER = """Answer with one JSON object:
{notes}- "percent": your probability that the answer is Yes, as a number from 1 to 99. Decimals are allowed.
- "reason": ONE sentence of at most 35 words, in plain English, that says why. """


def _day(iso: str) -> str:
    try:
        d = date.fromisoformat(str(iso)[:10])
        return f"{d.day} {d:%B %Y}"
    except ValueError:
        return str(iso)


def _pct(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".") + "%"


def prompt(task: dict, own: list, said: Optional[list] = None, control: Optional[str] = None, notes: bool = False) -> str:
    """``own`` = the items of this side's half. ``said`` = the rounds so far, [{"you": {"percent", "reason"}, "other": {...}}]. ``control`` = None or a name in CONTROLS.
    ``notes``: the answer has a field for short notes (the local model only)."""
    answer = ANSWER.format(notes=_NOTES if notes else "")
    partner = control not in ("dice", "alone")
    if partner:
        head = ("You are one of two forecasters working on the same question. You both start from the same number. After that, each of you has different evidence: "
                "you cannot see the other forecaster's evidence, and the other forecaster cannot see yours. You both know this.")
    else:
        head = "You are a forecaster working on a question."
    st = task["start"]
    lines = [head, "", f"QUESTION: {task['question']}", f"RULES: {task['yes_if']}", f"Last day: {_day(task['deadline'])}. Today is {_day(task['as_of'])}.", "",
             f"STARTING POINT{' (the same for both of you)' if partner else ''}: {_pct(100 * st['p'])}", *[f"- {w}" for w in st["why"]], "",
             f"YOUR EVIDENCE{' (only you can see this)' if partner else ''}:"]
    for x in own:
        src = ", ".join(y for y in (x.get("source"), _day(x["date"]) if x.get("date") else "") if y)
        lines.append(f"- {x['claim']} ({src})")
    lines += ["", "The starting point is what a careful person would say before seeing any of this evidence. Do not look anything up."]
    if not said:
        lines += ["", "Give your probability, from the starting point and your evidence.", "",
                  answer + ("The other forecaster will see your percent and this sentence, and nothing else." if partner else "")]
        return "\n".join(lines)
    you = said[-1]["you"]
    if control == "alone":
        lines += ["", f"YOUR FIRST ANSWER: {_pct(you['percent'])}. {you['reason']}", "", "Look at it again and give your probability again. You may keep your number or change it.", "", answer]
        return "\n".join(lines)
    if control == "dice":
        lines += ["", f"YOUR FIRST ANSWER: {_pct(you['percent'])}. {you['reason']}", "",
                  f"Next to it, a computer program shows the number {_pct(said[-1]['other']['percent'])}. The program drew this number at random. It knows nothing about the question.", "",
                  "Give your probability again. You may keep your number or change it.", "", answer]
        return "\n".join(lines)
    lines += ["", "WHAT WAS SAID SO FAR:"]
    for i, r in enumerate(said):
        for who, x in (("You", r["you"]), ("The other forecaster", r["other"])):
            lines.append(f"- Round {i + 1}. {who}: {_pct(x['percent'])}. {x['reason'] or '(gave no reason)'}")
    lines += ["", "Give your probability again, using everything you know now. You may keep your number or change it.", "",
              answer + "The other forecaster will see your percent and this sentence, and nothing else."]
    return "\n".join(lines)


# ------------------------------------------------------------------ reading an answer
_ABBR = {"mr", "mrs", "ms", "dr", "vs", "st", "no", "jan", "feb", "mar", "apr", "aug", "sept", "sep", "oct", "nov", "dec", "e.g", "i.e", "u.s", "u.k", "u.n", "gen", "sen", "gov", "inc", "approx"}


def first_sentence(text, words: int = 45) -> str:
    s = " ".join(str(text or "").split()).strip().strip('"')
    for m in re.finditer(r"[.!?][\"'”’)]?\s+(?=[\"“'(]?[A-Z0-9])", s):
        last = s[:m.start()].split(" ")[-1].lower().strip("(\"'“")
        if s[m.start()] == "." and (last in _ABBR or len(last) == 1):
            continue
        s = s[:m.end()].strip()
        break
    w = s.split(" ")
    return s if len(w) <= words else " ".join(w[:words]) + " …"


def read_answer(reply) -> tuple[Optional[dict], str]:
    """({"percent", "reason", "working"}, "") or (None, what is wrong)."""
    d = parse_json(reply if isinstance(reply, str) else json.dumps(reply))
    if not isinstance(d, dict):
        return None, "it was not a JSON object"
    x = d.get("percent")
    if isinstance(x, str):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%?\s*", x)
        x = float(m.group(1)) if m else None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None, '"percent" was not a number'
    if not LO <= x <= HI:
        return None, f'"percent" was {x:g}, but it must be from 1 to 99 (12 means 12%)'
    return {"percent": round(float(x), 1), "reason": first_sentence(d.get("reason")), "working": str(d.get("working") or "")[:1500]}, ""


def made_up(qid: str, own: float) -> float:
    """The controls' number: FAKE_SHIFT in log-odds from the side's own first answer, up or down by a hash, whole percent. The other way if the edge is too close."""
    sign = 1 if int(_h(qid, "made-up number"), 16) % 2 else -1
    base = logit(own / 100)
    opts = [min(HI, max(LO, round(100 * expit(base + s * FAKE_SHIFT)))) for s in (sign, -sign)]
    ok = [x for x in opts if abs(logit(x / 100) - base) >= 1.0]
    return float((ok or opts)[0])


# ------------------------------------------------------------------ the two models
class Stop(Exception):
    """The run ends here and can be started again: a cap, the account's limit, or the queue's request."""


class Sonnet:
    """Side A. Each call is written to the counter file before it is made; ``cap`` is the most lines that file may reach."""
    name = "claude-sonnet"

    def __init__(self, counter, cap: int, workers: int = 4, judge=None):
        from ..harness.judge import ClaudeJudge
        self.counter, self.cap, self.workers, self.lock = Path(counter), int(cap), int(workers), threading.Lock()
        self.judge = judge or ClaudeJudge(model="sonnet", max_turns=4, timeout_s=400)

    def used(self) -> int:
        return len([x for x in self.counter.read_text(encoding="utf-8").split("\n") if x.strip()]) if self.counter.exists() else 0

    def ask(self, text: str, tag: str, run_dir: Path) -> dict:
        with self.lock:
            if self.used() >= self.cap:
                raise Stop(f"the cap of {self.cap} Sonnet calls is reached")
            self.counter.parent.mkdir(parents=True, exist_ok=True)
            with open(self.counter, "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S} {tag}\n")
        r = self.judge.run(text, run_dir, news="none", mode="hidden_price", as_of="", schema=SCHEMA)
        if r["status"] != "ok" and "safeguards" in str(r["reply"]):  # not an unreadable answer: asking again in the same words only repeats it
            raise Stop("Sonnet's safeguards refused the prompt; a person should look at it before any further call")
        if r["status"] == "limit":
            raise Stop("the account's usage limit was reached")
        return {"reply": r["reply"], "model": r.get("model"), "status": r["status"], "wall_s": r.get("wall_s"), "usage": r.get("usage")}


def free_memory_gb() -> float:
    """What Windows can still promise to programs (RAM and page file together); endless elsewhere."""
    if os.name != "nt":
        return float("inf")
    import ctypes
    buf = (ctypes.c_ulonglong * 8)()  # MEMORYSTATUSEX: two 32-bit fields, then seven 64-bit ones
    ctypes.cast(buf, ctypes.POINTER(ctypes.c_ulong))[0] = 64
    return buf[4] / 2**30 if ctypes.windll.kernel32.GlobalMemoryStatusEx(buf) else float("inf")


class Local:
    """Side B: a model on the running ollama server, one call at a time. ``close`` unloads it with the normal API call."""
    workers = 1
    need_gb, wait_s, tries = 25.0, 20, 24  # the 30b model takes about 20 GB; other programs must keep some

    def __init__(self, model: str = "qwen3:30b-a3b", backend=None, free=free_memory_gb):
        from ..harness.local import OllamaJudge
        self.name, self.backend, self.touched = f"ollama:{model}", backend or OllamaJudge(model=model, num_ctx=4096, timeout_s=600), False
        self.free, self.loaded = free, False

    def ask(self, text: str, tag: str, run_dir: Path) -> dict:
        for k in range(self.tries):
            if self.loaded or self.free() >= self.need_gb:
                break
            time.sleep(self.wait_s)
        else:
            raise Stop(f"only {self.free():.0f} GB of memory free, and the local model needs {self.need_gb:.0f}")
        self.touched, t0 = True, time.time()
        try:
            r = self.backend.ask_json(text, SCHEMA_NOTES, think=False, num_predict=900)
        except OSError as e:
            raise Stop(f"ollama did not answer: {e}") from e
        self.loaded = True
        return {"reply": r["reply"], "model": self.name, "status": "ok", "wall_s": round(time.time() - t0, 2), "stats": r.get("stats")}

    def close(self) -> None:
        if not self.touched or not hasattr(self.backend, "host"):
            return
        body = json.dumps({"model": self.backend.model, "keep_alive": 0}).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(f"{self.backend.host}/api/generate", data=body, headers={"Content-Type": "application/json"}), timeout=60).read()
        except OSError:
            pass


# ------------------------------------------------------------------ the state of one game, from its files
def _load(p: Path) -> Optional[dict]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def rounds_of(out) -> int:
    """The most exchanges a folder's conversations could have."""
    s = _load(Path(out) / "settings.json")
    return s["max_rounds"] if s else MAX_ROUNDS


def said_by(rounds: list, side: str) -> list:
    """The conversation as this side sees it: percent and reason of each round, nothing else."""
    other = "B" if side == "A" else "A"
    pub = lambda x: {"percent": x["percent"], "reason": x["reason"]}  # noqa: E731
    return [{"you": pub(r[side]), "other": pub(r[other])} for r in rounds]


def game_state(d: Path, max_rounds: int = MAX_ROUNDS) -> dict:
    """{"rounds": [{"A", "B"}] complete rounds, "have": {side: answers in the next round}, "end": None | "agreed" | "stuck" | "time" | "void"}."""
    rounds, have = [], {}
    for r in range(max_rounds + 1):
        got = {s: _load(d / f"{s}{r}.json") for s in "AB"}
        if r == 0 and any(x is not None and x["percent"] is None for x in got.values()):
            return {"rounds": [], "have": {}, "end": "void"}
        if not all(got.values()):
            return {"rounds": rounds, "have": {s: x for s, x in got.items() if x}, "end": None}
        rounds.append(got)
        a, b = got["A"]["percent"], got["B"]["percent"]
        if r and abs(a - b) <= NEAR:
            return {"rounds": rounds, "have": have, "end": "agreed"}
        if r and all(abs(got[s]["percent"] - rounds[-2][s]["percent"]) < STILL for s in "AB"):
            return {"rounds": rounds, "have": have, "end": "stuck"}
    return {"rounds": rounds, "have": have, "end": "time"}


def _own(task: dict, side: str) -> list:
    ids = set(task["halves"][side])
    return [x for x in task["items"] if x["id"] in ids]


class Room:
    """All games of one folder. ``run`` answers whatever is open, round by round: all local answers of a round in one go, Sonnet's beside them."""

    def __init__(self, out, side_a, side_b, max_rounds: int = MAX_ROUNDS, controls=CONTROLS, a_controls: int = 0, a_names=("alone",), say=print, should_stop=lambda: False):
        self.out, self.sides, self.max_rounds, self.controls, self.say, self.should_stop = Path(out), {"A": side_a, "B": side_b}, int(max_rounds), tuple(controls), say, should_stop
        limit = self.out / "settings.json"
        if limit.exists() and json.loads(limit.read_text(encoding="utf-8"))["max_rounds"] != self.max_rounds:
            raise SystemExit(f"{limit} says another number of exchanges: use a new folder")
        limit.write_text(json.dumps({"max_rounds": self.max_rounds}), encoding="utf-8")
        self.tasks, self.halt = load_tasks(out), {"A": None, "B": None}
        ranked = sorted(self.tasks, key=lambda t: _h(t["id"], "control for A"))
        self.a_ids, self.a_names = {t["id"] for t in ranked[:a_controls]}, tuple(a_names)  # Sonnet gets these controls on the first ``a_controls`` questions in hash order

    def dir(self, t: dict) -> Path:
        return self.out / "games" / t["id"]

    @staticmethod
    def _ask(t: dict, side: str, said: list, control: Optional[str] = None) -> str:
        return prompt(t, _own(t, side), said, control, notes=side == "B")

    def todo(self) -> list:
        """[(side, name, task, prompt)] that can be asked now."""
        jobs = []
        for t in self.tasks:
            d = self.dir(t)
            g = game_state(d, self.max_rounds)
            if g["end"] != "void" and g["end"] is None:
                r = len(g["rounds"])
                for s in "AB":
                    if s not in g["have"]:
                        jobs.append((s, f"{s}{r}", t, self._ask(t, s, said_by(g["rounds"], s))))
            if g["rounds"]:
                first = said_by(g["rounds"][:1], "B")[0]
                fake = made_up(t["id"], first["you"]["percent"])
                for c in self.controls:
                    if not (d / f"c_{c}.json").exists():
                        jobs.append(("B", f"c_{c}", t, self._control(t, "B", first, c, fake)))
                mine = said_by(g["rounds"][:1], "A")[0]
                for c in self.a_names if t["id"] in self.a_ids else ():
                    if not (d / f"ca_{c}.json").exists():
                        jobs.append(("A", f"ca_{c}", t, self._control(t, "A", mine, c, made_up(t["id"], mine["you"]["percent"]))))
        return jobs

    @staticmethod
    def _control(t: dict, side: str, first: dict, c: str, fake: float) -> str:
        if c.startswith("again"):
            return Room._ask(t, side, [])
        other = {"percent": first["other"]["percent"] if c == "mute" else fake, "reason": ""}
        return Room._ask(t, side, [{"you": first["you"], "other": other}], c)

    def stale(self) -> list:
        """Stored answers whose prompt would be different today (a changed prompt text or task): the run refuses to mix them."""
        bad = []
        for t in self.tasks:
            d, g = self.dir(t), game_state(self.dir(t), self.max_rounds)
            for r in range(len(g["rounds"]) + 1):
                for s in "AB":
                    x = _load(d / f"{s}{r}.json")
                    if x and x["prompt"] != self._ask(t, s, said_by(g["rounds"][:r], s)):
                        bad.append(f"{t['id']}/{s}{r}")
        return bad

    def _answer(self, job: tuple) -> None:
        side, name, t, text = job
        if self.halt[side]:
            raise Stop(self.halt[side])
        if self.should_stop():
            raise Stop("the queue asked us to stop")
        d, model, tries, why, got = self.dir(t), self.sides[side], [], "", None
        d.mkdir(parents=True, exist_ok=True)
        for k in range(2):
            ask = text if not k else text + f"\n\nYour last answer could not be read: {why}. Answer again with the JSON object only."
            try:
                r = model.ask(ask, f"{self.out.name} {t['id']} {name}{' again' if k else ''}", d / "runs" / f"{name}_{k}")
            except Stop as e:
                self.halt[side] = str(e)  # the answers still waiting on this side are not asked
                raise
            got, why = read_answer(r["reply"]) if r["status"] == "ok" else (None, f"the call ended with {r['status']}")
            tries.append({**r, "problem": why or None})
            if got:
                break
        prev = _load(d / f"{side}{int(name[1:]) - 1}.json") if re.fullmatch(r"[AB][1-9]", name) else None
        if got is None:  # keep the last number and say so; a first answer that is missing ends the game
            got = {"percent": prev["percent"] if prev else None, "reason": "", "working": "", "unreadable": True}
        obj = {"side": side, "name": name, "model": tries[-1].get("model") or model.name, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **got,
               "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(), "prompt": text, "tries": tries}
        tmp = d / f"{name}.json.part"
        tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, d / f"{name}.json")

    def _batch(self, side: str, jobs: list) -> Optional[str]:
        """Runs one side's jobs; -> why it stopped, or None. Answers that were already under way are kept."""
        why = None
        with ThreadPoolExecutor(self.sides[side].workers) as ex:
            for f in [ex.submit(self._answer, j) for j in jobs]:
                try:
                    f.result()
                except Stop as e:
                    why = str(e)
        return why

    def run(self, who: str = "AB") -> dict:
        bad = self.stale()
        if bad:
            raise SystemExit(f"stored answers belong to other prompts: {bad[:5]}. Use a new folder.")
        why, n = None, 0
        while not why:
            jobs = [j for j in self.todo() if j[0] in who]
            if not jobs:
                break
            by = {s: [j for j in jobs if j[0] == s] for s in who}
            self.say(f"asking: {', '.join(f'{len(v)} for side {s}' for s, v in by.items() if v)}")
            with ThreadPoolExecutor(2) as ex:
                res = list(ex.map(lambda s: self._batch(s, by[s]), by))
            why = next((w for w in res if w), None)
            n += len(jobs)
        left = len(self.todo())
        ends = {}
        for t in self.tasks:
            e = game_state(self.dir(t), self.max_rounds)["end"] or "open"
            ends[e] = ends.get(e, 0) + 1
        return {"stopped": why, "asked": n, "open": left, "games": ends}
