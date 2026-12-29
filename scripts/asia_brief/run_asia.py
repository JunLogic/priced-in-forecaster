"""Runs the ten questions of the Asia brief with the local model, one after another, as ONE resumable job of the GPU queue.

    python scripts/asia_brief/run_asia.py --out E:\\priced-in-pc\\DEMO\\asia_brief --snapshot <folder> --done <file> [--only slug,slug] [--votes 3]

* The question text comes from ``eval/asia_brief/questions.json`` word for word, so the model never writes the question.
* A question with a finished ``result.json`` is never asked again, valid or not. A crash is a named fault: it is written to ``runlog.jsonl`` and tried
  once more in the same job. Nothing else leads to a rerun.
* Stop request: before each model call, and during one (a watcher ends the process within a second or two). Answers that are in are kept
  in ``<slug>/calls/`` and used again after a restart, so only the call in progress is lost.
* Nothing is written to ``skill_data``: the harness function is called directly, not the command that appends to the forecast log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.method.harness import snapshot as S  # noqa: E402
from implied.method.harness.local import OllamaJudge  # noqa: E402
from implied.method.harness.run4 import run_parts  # noqa: E402

try:
    from gpuq_job import STOPPED, progress, should_stop
except ImportError:  # outside the queue: tests only
    STOPPED, progress, should_stop = 75, print, lambda: False

MODEL = "qwen3:30b-a3b"
LABEL = "Experimental forecasts by a student project, made with a small AI model on a home PC. Nobody named here has endorsed them. Not advice."


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class KeptCalls:
    """The local model behind the harness, with every answer kept on disk: (prompt, how often it was asked in this run) -> answer."""

    def __init__(self, inner, folder: Path, stop=should_stop):
        self.inner, self.folder, self.stop, self.seen = inner, folder, stop, {}
        self.model, self.think = inner.model, inner.think
        folder.mkdir(parents=True, exist_ok=True)

    def ask_json(self, prompt: str, schema: dict, think: bool = False, num_predict=None) -> dict:
        h = hashlib.sha256(json.dumps([prompt, schema, think, num_predict], sort_keys=True).encode("utf-8")).hexdigest()[:20]
        n = self.seen[h] = self.seen.get(h, 0) + 1
        f = self.folder / f"{h}-{n}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        if self.stop():
            raise SystemExit(STOPPED)
        r = self.inner.ask_json(prompt, schema, think=think, num_predict=num_predict)
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
        return r


def unload() -> None:
    """Free the graphics card after the job. Not between 10:20 and 19:00, when a pilot run may be using ollama."""
    t = datetime.now()
    if 620 <= t.hour * 60 + t.minute < 1140:
        return
    try:
        body = json.dumps({"model": MODEL, "keep_alive": 0}).encode()
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body, headers={"Content-Type": "application/json"}), timeout=30).read()
    except Exception as e:  # noqa: BLE001 - a courtesy
        print("unload:", e, flush=True)


def pages(cmd: str) -> None:
    """Rebuild the brief's pages from what is there, so that they are complete even if nobody is watching. It never stops the job."""
    if not cmd:
        return
    e = ROOT / "eval" / "asia_brief"
    argv = [sys.executable, "-m", "implied.method.brief", "--questions", str(e / "questions.json"), "--facts", str(e / "facts.json"), "--runs", cmd + "/asia_brief", "--out", cmd]
    argv += ["--review", str(e / "review.json")] if (e / "review.json").exists() else []
    try:
        p = subprocess.run(argv, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True, timeout=120)
        print("pages:", "built" if p.returncode == 0 else p.stderr[-600:], flush=True)
    except Exception as x:  # noqa: BLE001
        print("pages:", x, flush=True)


def watch() -> None:
    def loop():
        while True:
            time.sleep(1)
            if should_stop():
                print("stop request: leaving; the answers that are in are kept", flush=True)
                unload()
                os._exit(STOPPED)
    threading.Thread(target=loop, daemon=True).start()


def main(argv=None, backend=None, search=None, same_kind="default") -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", default=str(ROOT / "eval" / "asia_brief" / "questions.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--done", required=True, help="written at the very end (the queue's expected output)")
    ap.add_argument("--only", default="")
    ap.add_argument("--pages", default=None, help="where the pages go, rebuilt after every question (default: the folder above --out; empty: none)")
    ap.add_argument("--votes", type=int, default=3)
    a = ap.parse_args(argv)
    qs = json.loads(Path(a.questions).read_text(encoding="utf-8"))["questions"]
    only = [x for x in a.only.split(",") if x]
    if set(only) - {q["slug"] for q in qs}:
        raise SystemExit(f"unknown question: {only}")
    qs = [q for q in qs if not only or q["slug"] in only]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    watch()
    snap = S.load(a.snapshot) if backend is None else a.snapshot

    def log(**k):
        with open(out / "runlog.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": now(), **k}, ensure_ascii=False) + "\n")
        print(k, flush=True)
    for i, q in enumerate(qs, 1):
        d = out / q["slug"]
        if (d / "result.json").exists():
            continue
        progress(f"question {i}/{len(qs)}: {q['slug']}")
        for attempt in (1, 2):
            t = d / "transcript.jsonl"
            if t.exists():  # of a run that was cut off: keep it, but do not mix it with this one
                t.rename(d / f"transcript.cut-{int(time.time())}.jsonl")
            t0 = time.time()
            try:
                be = KeptCalls(backend or OllamaJudge(model=MODEL), d / "calls")
                r = run_parts(snap, d, question_spec=q["spec"], model=f"ollama:{MODEL}", mode="live", votes=a.votes, label=LABEL, backend=be, search=search, same_kind=same_kind)
                log(slug=q["slug"], event="finished", valid=r["valid"], q=r.get("q"), failed=r.get("failed"), wall_s=round(time.time() - t0), attempt=attempt)
                break
            except urllib.error.URLError as e:  # the server is away: the queue tries the whole job again later
                log(slug=q["slug"], event="fault: ollama did not answer", error=str(e)[:300], attempt=attempt)
                raise
            except Exception as e:  # noqa: BLE001 - one question may not stop the others; it stays visible as "no valid forecast"
                log(slug=q["slug"], event="fault: crash", error=f"{type(e).__name__}: {e}"[:500], trace=traceback.format_exc()[-1500:], attempt=attempt)
        pages(str(out.parent) if a.pages is None else a.pages)
    if backend is None:
        unload()
    Path(a.done).parent.mkdir(parents=True, exist_ok=True)
    Path(a.done).write_text(json.dumps({"at": now(), "finished": [q["slug"] for q in qs if (out / q["slug"] / "result.json").exists()],
                                        "asked": [q["slug"] for q in qs]}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
