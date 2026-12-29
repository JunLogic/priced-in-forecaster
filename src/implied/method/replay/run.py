"""Asks the local model. Runs in the GPU queue; can stop and go on at any point (every answer is saved at once).

    python -m implied.method.replay.run --part speed|main|again|without --model qwen3:8b --samples 5 --out FOLDER [--minutes 30]

It reads ``inputs.jsonl`` only, never the market's line or the outcomes. ``speed``: 3 forecasts. ``main``: every date. ``again``: a few dates once more with other
seeds (the run-to-run spread). ``without``: the biggest jumps again without the headline the model named, and without one it did not name (needs ``jumps.json`` from ``score``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from .inputs import OUT, SCHEMA, SYSTEM, prompt

HOST = "http://127.0.0.1:11434"
OPTIONS = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "num_ctx": 4096, "num_predict": 400}

try:
    from gpuq_job import STOPPED, progress, should_stop           # the queue puts it on the path
except ImportError:
    STOPPED, should_stop = 75, lambda: False
    progress = lambda s: print(s, flush=True)


def post(path: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ask(model: str, message: str, seed: int) -> dict:
    """One answer: {"p", "used", "reasoning", "seconds", "tokens"} or {"error"}."""
    r = post("/api/chat", {"model": model, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "5m", "options": {**OPTIONS, "seed": seed},
                           "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]})
    base = {"seconds": round(r.get("total_duration", 0) / 1e9, 2), "tokens_in": r.get("prompt_eval_count"), "tokens_out": r.get("eval_count")}
    try:
        a = json.loads(r["message"]["content"])
        p = float(a["probability"])
        if not 1 <= p <= 99:
            raise ValueError(f"probability {p}")
        return {"p": round(p / 100, 4), "used": [[int(u["headline"]), u["direction"]] for u in a["used"]], "reasoning": str(a["reasoning"]), **base}
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:200], **base}


def wait_for_memory(gib: float = 25, minutes: float = 20) -> bool:
    """The 30B model needs about 20 GB of normal memory. Waits until there is room; False if the queue asked us to stop or the time is over."""
    if sys.platform != "win32":
        return True
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
    end = time.time() + minutes * 60
    while True:
        m = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        if m.free / 2 ** 30 >= gib:
            return True
        if should_stop() or time.time() > end:
            return False
        progress(f"waiting for memory: {m.free / 2 ** 30:.0f} of {gib:.0f} GB free")
        time.sleep(15)


def jobs(part: str, samples: int, folder: Path) -> list[dict]:
    """[{key, id, message, seed}] in a fixed order."""
    rows = [json.loads(x) for x in (OUT / "inputs.jsonl").read_text(encoding="utf-8").split("\n") if x]
    order = lambda what: sorted(rows, key=lambda r: hashlib.sha256(f"time-machine-v1|{what}|{r['id']}".encode()).hexdigest())
    out = []
    if part == "speed":
        out = [{"id": r["id"], "message": r["prompt"], "seed": 1} for r in order("speed")[:3]]
    elif part == "main":                                             # sample by sample, so that a run cut short still covers all dates
        out = [{"id": r["id"], "message": r["prompt"], "seed": s} for s in range(1, samples + 1) for r in rows]
    elif part == "again":
        few: dict = {}
        for r in order("again"):
            few.setdefault(r["event_id"], []).append(r)
        out = [{"id": r["id"], "message": r["prompt"], "seed": 100 + s} for s in range(1, samples + 1) for e in sorted(few) for r in few[e][:3]]
    elif part == "without":
        at = {r["id"]: r for r in rows}
        for j in json.loads((folder / "jumps.json").read_text(encoding="utf-8")):
            for kind in ("named", "control"):
                if j.get(kind):
                    out += [{"id": j["id"], "kind": kind, "message": prompt(at[j["id"]], (j[kind],)), "seed": s} for s in range(1, samples + 1)]
    for j in out:
        j["key"] = f"{part}|{j.get('kind', '')}|{j['id']}|{j['seed']}"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=("speed", "main", "again", "without"))
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=30, help="stop by itself after this time; the same command goes on")
    ap.add_argument("--done", help="file written when this start has nothing left to do, or its time is over")
    a = ap.parse_args(argv)
    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    file, have = out / f"answers_{a.model.replace(':', '-')}.jsonl", set()
    if file.exists():
        for line in file.read_text(encoding="utf-8").split("\n"):
            try:
                x = json.loads(line)
            except ValueError:                                       # a line cut off when a run was stopped
                continue
            have.add((x["key"], x["sha"]))
    todo = jobs(a.part, a.samples, out)
    if "30b" in a.model and not wait_for_memory():
        print("not enough free memory; start me again later", flush=True)
        return STOPPED
    t0 = time.time()
    code, n = 0, 0
    cut = file.exists() and not file.read_bytes().endswith(b"\n") and file.stat().st_size > 0
    with open(file, "a", encoding="utf-8", newline="\n") as f:
        if cut:                                                      # the last start died in the middle of a line: keep the next answer apart
            f.write("\n")
        for k, j in enumerate(todo, 1):
            sha = hashlib.sha256((SYSTEM + j["message"]).encode("utf-8")).hexdigest()[:16]
            if (j["key"], sha) in have:
                continue
            if should_stop():
                code = STOPPED
                break
            if time.time() - t0 > a.minutes * 60:
                break
            got = ask(a.model, j["message"], j["seed"])
            f.write(json.dumps({"key": j["key"], "id": j["id"], "part": a.part, "kind": j.get("kind"), "seed": j["seed"], "model": a.model, "sha": sha, **got}, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 5 == 0 or k == len(todo):
                progress(f"{a.part}: answer {k} of {len(todo)}, {(time.time() - t0) / n:.1f} s each")
    try:
        post("/api/generate", {"model": a.model, "keep_alive": 0}, 60)         # unload the model with the normal call
    except OSError as e:
        print(f"unload: {e}", file=sys.stderr)
    if code == 0 and a.done:
        Path(a.done).write_text(json.dumps({"part": a.part, "asked_now": n, "seconds": round(time.time() - t0)}) + "\n", encoding="utf-8")
    print(f"{n} answers in {time.time() - t0:.0f} s, exit {code}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
