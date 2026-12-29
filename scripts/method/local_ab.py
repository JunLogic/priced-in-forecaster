"""Old against new with the LOCAL model on one frozen bank, question by question, as one resumable job of the GPU queue.

    python scripts/method/local_ab.py run --root <folder> --bank l-20261224 --arm v03=L30+M@<checkout> --arm v046=V4L30+M@<checkout> ... --done <file>
    python scripts/method/local_ab.py score --root <folder> --bank l-20261224 --arm ... --out <file.json>

Each arm is a name, a benchmark arm and the checkout whose code runs it. Its results are in ``<root>/<name>/bench/<bank>``. A finished question
is never asked again. A stop request ends the question in progress; its half-finished folder is moved to ``<root>/_cut``, never deleted.
No Claude call is possible: only the benchmark's local arms are accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
try:
    from gpuq_job import STOPPED, progress, should_stop
except ImportError:  # outside the queue: tests only
    STOPPED, progress, should_stop = 75, print, lambda: False

LOCAL = ("L30+M", "V4L30+M", "L8+M")
MODEL = "qwen3:30b-a3b"


def arms_of(texts) -> dict:
    out = {}
    for t in texts:
        name, _, rest = t.partition("=")
        arm, _, code = rest.partition("@")
        if arm not in LOCAL or not (Path(code) / "src" / "implied").is_dir() or name in out:
            raise SystemExit(f"not a local arm with a checkout: {t}")
        out[name] = (arm, Path(code))
    return out


def head(code: Path) -> str:
    dirty = subprocess.run(["git", "-C", str(code), "status", "--porcelain", "--", "src"], capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"{code} has changes in src that are not committed")
    return subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def unload() -> None:
    """Free the card. Not between 10:20 and 19:00, when a run of the live experiment may be using ollama."""
    t = time.localtime()
    if 620 <= t.tm_hour * 60 + t.tm_min < 1140:
        return
    try:
        body = json.dumps({"model": MODEL, "keep_alive": 0}).encode()
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body, headers={"Content-Type": "application/json"}), timeout=30).read()
    except Exception as e:  # noqa: BLE001 - a courtesy
        print("unload:", e, flush=True)


def folder(root: Path, name: str, bank: str) -> Path:
    return root / name / "bench" / bank


def one(root: Path, name: str, arm: str, code: Path, bank: str, ticker: str) -> str:
    """'done', 'stopped' or 'failed' for one question of one arm, in its own process with that arm's code."""
    d = folder(root, name, bank) / arm.replace("+", "p")
    env = {**os.environ, "PYTHONPATH": str(code / "src"), "IMPLIED_HARNESS_ROOT": str(root / name), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
           "IMPLIED_SKILL_DATA": str(root / "_skill")}
    p = subprocess.Popen([sys.executable, "-m", "implied.method", "harness-bench", "run", "--bank", bank, "--arm", arm, "--max-runs", "0", "--resume", "--only", ticker],
                         cwd=code, env=env, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stopped = False
    while p.poll() is None:
        time.sleep(1)
        if should_stop():
            stopped = True
            p.kill()  # our own child; it starts no process of its own (the model runs inside ollama)
            p.wait(timeout=30)
    res = d / ticker / "result.json"
    away = res.is_file() and "URLError" in str(json.loads(res.read_text(encoding="utf-8")).get("error"))  # ollama did not answer: no forecast was made
    if res.is_file() and not away:
        return "done"
    cut = root / "_cut" / f"{time.strftime('%Y%m%dT%H%M%S')}-{name}-{ticker}"
    for x in (d / ticker, d / "runner.lock"):
        if x.exists():
            cut.mkdir(parents=True, exist_ok=True)
            shutil.move(str(x), str(cut / x.name))
    return "stopped" if stopped else "failed"


def run(a) -> int:
    arms, root = arms_of(a.arm), Path(a.root)
    first = folder(root, next(iter(arms)), a.bank)
    bank_files = {f: (first / f).read_bytes() for f in ("tasks.json", "frozen.json")}
    tasks, frozen = json.loads(bank_files["tasks.json"]), json.loads(bank_files["frozen.json"])
    if hashlib.sha256(bank_files["tasks.json"]).hexdigest() != frozen["tasks_sha256"]:
        raise SystemExit("the bank is not the frozen one")
    for name in arms:
        d = folder(root, name, a.bank)
        d.mkdir(parents=True, exist_ok=True)
        for f, raw in bank_files.items():
            if not (d / f).exists():
                (d / f).write_bytes(raw)
            elif (d / f).read_bytes() != raw:
                raise SystemExit(f"{d / f} is another bank")
    code = {n: head(c) for n, (_, c) in arms.items()}
    seen = root / f"code-{a.bank}.json"
    if seen.exists() and json.loads(seen.read_text(encoding="utf-8")) != code:
        raise SystemExit(f"the code of an arm changed since the first question: {seen}")
    seen.write_text(json.dumps(code, indent=1), encoding="utf-8")
    failed, n = [], len(tasks["tasks"]) * len(arms)
    for i, t in enumerate(tasks["tasks"]):
        order = list(arms)
        for k, name in enumerate(order[i % len(order):] + order[:i % len(order)]):  # each arm goes first equally often
            arm, c = arms[name]
            if (folder(root, name, a.bank) / arm.replace("+", "p") / t["ticker"] / "result.json").is_file():
                continue
            if should_stop():
                unload()
                return STOPPED
            progress(f"{i * len(arms) + k + 1}/{n}: {name} {t['ticker']}")
            got = one(root, name, arm, c, a.bank, t["ticker"])
            if got == "stopped":
                unload()
                return STOPPED
            if got == "failed":
                failed.append([name, t["ticker"]])
                if len(failed) >= 3:
                    raise SystemExit(f"three questions without a result: {failed}")
    unload()
    Path(a.done).write_text(json.dumps({"code": code, "failed": failed, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), encoding="utf-8")
    return 0


def score(a) -> int:
    from implied.live.score import _cluster_mean_ci, kl
    from implied.method.harness import snapshot as S
    arms, root = arms_of(a.arm), Path(a.root)
    first = folder(root, next(iter(arms)), a.bank)
    tasks = json.loads((first / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    snap = S.load(json.loads((first / "frozen.json").read_text(encoding="utf-8"))["snapshot_path"])
    same = json.loads(Path(a.clusters).read_text(encoding="utf-8")) if a.clusters else {}
    rows = {}
    for name, (arm, _) in arms.items():
        for t in tasks:
            f = folder(root, name, a.bank) / arm.replace("+", "p") / t["ticker"] / "result.json"
            r = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
            c, q = snap.by_ticker[t["ticker"]]["price"], r.get("q")
            rows.setdefault(name, {})[t["ticker"]] = {"cluster": same.get(t["ticker"], t["cluster"]), "price": c, "q": q, "valid": bool(r.get("valid")),
                                                      "failed": r.get("failed"), "kl": None if q is None else kl(c, q), "brier": None if q is None else (q - c) ** 2}
    ok = lambda n, t, v: rows[n][t]["q"] is not None and (rows[n][t]["valid"] or not v)  # noqa: E731
    out = {"bank": a.bank, "label": f"SMOKE, {len(tasks)} questions, distance to a hidden market price, not to an outcome", "arms": {}, "paired": {}, "rows": rows}
    for n, rs in rows.items():
        have = [r for r in rs.values() if r["q"] is not None]
        out["arms"][n] = {"forecasts": len(have), "valid": sum(r["valid"] for r in have), **{k: sum(r[k] for r in have) / len(have) if have else None for k in ("kl", "brier")}}
    names = list(arms)
    for v in (False, True):
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                common = [t["ticker"] for t in tasks if ok(x, t["ticker"], v) and ok(y, t["ticker"], v)]
                d = {"n": len(common), "better": sum(rows[y][t]["kl"] < rows[x][t]["kl"] for t in common)}
                for k in ("kl", "brier"):
                    by = {}
                    for t in common:
                        by.setdefault(rows[x][t]["cluster"], []).append(rows[y][t][k] - rows[x][t][k])
                    ci = _cluster_mean_ci(by, boots=10000) if by else {"mean": None, "ci95": None}
                    d[k] = {"diff": ci["mean"], "ci95": ci["ci95"]}
                out["paired"][f"{y} - {x}" + (" (both valid)" if v else "")] = d
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("label", "arms", "paired")}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "score"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--done", default="")
    ap.add_argument("--clusters", default="", help="{ticker: cluster} for questions that belong together although their series differ")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if not (a.done if a.what == "run" else a.out):
        ap.error("--done (run) or --out (score) is missing")
    return run(a) if a.what == "run" else score(a)


if __name__ == "__main__":
    raise SystemExit(main())
