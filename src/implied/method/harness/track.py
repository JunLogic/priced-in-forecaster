"""``python -m implied.method track draw|run|status``: a real, outcome-scored track record for /forecast (WORKLIST_dec21d).

**draw** (once, before any forecast): ``N`` open Kalshi markets from one skill_data snapshot that resolve inside a date window
(``question.deadline_of``, the earlier of the stated deadline and the close date, AND the close date itself, when
trading stops because the answer is known: "in 2026" questions whose data come out in late January are out), non-sports and in band
(``sample.filter_rows``), traded (thin, middle or liquid; never untraded), not market-derived (index levels, rates,
commodities), at least one related priced market (a sibling, a same-series market or a keyword match >= 0.5, as in the
benchmark), at most one per series, spread over five topic groups with a thin / liquid mix in each.

Excluded before the draw, with the existing helpers: the pilot's candidates (pulls 1-3 and every live pull committed on the
local ``method-pilot-launch`` branch, read with ``git show``: candidate packets only, no prices, never sealed data), their
cluster links and twin events, M5 (the D-90.1 drop file), the two benchmark banks, the demo forecasts, and any market whose
keyword twin (>= ``twins.TWIN_SIM``) is an excluded event. ``seal.unit_of`` is checked as well, on a registry built with
``seal.registry``'s rule (``split_of`` = confirm, ``seal._candidate_keys``) from every pilot pull, the live ones included.

``questions.json`` and ``frozen.json`` (its SHA-256) are written BEFORE any forecast; ``run`` refuses a changed file.

**run** ``--model claude|ollama:<name> --max-runs N --resume``: one folder per question and model under the batch folder; a
finished question is never run again; a lock file stops a second runner on the same model; every finished forecast is
appended to ``skill_data/forecast_log.jsonl`` with the batch id. The run cap counts forecasts (Step E calls); a schema
repair is logged apart. Local models wait while the GPU is busy (``--gpu-wait``), or stop when a process other than
ollama uses more than 20% of it (``--gpu-stop``, checked before each question); ``--stop-by HH:MM`` starts no local
question within 15 minutes of that time; a local batch stops when ollama does not answer.

**status**: how many questions are done per model, valid records and mean seconds per run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import skill_data as K, snapshot as S
from .home import project_path

__all__ = ["GROUPS", "QUOTAS", "topic_of", "exclusions", "eligible", "draw", "freeze", "load_frozen", "run_batch",
           "status", "main"]

SEED = "track-record-20261221"
N = 30
WINDOW = ("2026-12-24", "2027-01-15")
GROUPS = ("economics", "politics", "geopolitics", "tech", "culture")
QUOTAS = {"economics": 7, "politics": 6, "geopolitics": 6, "tech": 6, "culture": 5}
PILOT_BRANCH = "method-pilot-launch"  # the local branch: it carries the pilot's data commits (live pulls)
PILOT_FILES = ("eval/method_v1/pilot/pilot_pull_1_20261212T192911Z.json",
               "eval/method_v1/pilot/pilot_pull_2_20261213T010830Z.json",
               "eval/method_v1/pilot/pilot_pull_3_20261217T133053Z.json")
LIVE_PULL_DIR = "eval/method_v1/pilot/live/"
M5_FILE = "eval/method_v1/pilot/pilot_drop_m5.json"
BENCH_ROOT = Path(os.environ.get("IMPLIED_BENCH_ROOT") or r"E:\priced-in-pc\priced-in-skill\runs\harness\bench")
BENCH_BANKS = ("skill-bench-1", "skill-bench-2")
DEMO_FORECASTS = Path(os.environ.get("IMPLIED_DEMO_DIR") or project_path("DEMO")) / "forecasts"
USAGE_STOP = {"five_hour": 0.85, "seven_day": 0.95}  # WORKLIST_dec21d winds down at 90% / 97%: leave room for that

MAX_SNAPSHOT_AGE_H = 12     # a run starts at most this long after the snapshot (the batch of 21 Dec took 8 h)
GEO = re.compile(r"\b(russia\w*|ukrain\w*|putin|zelensk\w*|china|chinese|xi jinping|taiwan|israel\w*|gaza|hamas|iran\w*|"
                 r"hezbollah|netanyahu|nato|north korea\w*|kim jong|syria\w*|venezuela\w*|maduro|cuba\w*|mexic\w*|canad\w*|"
                 r"carney|europe\w*|\beu\b|germany|german|france|french|macron|merz|uk\b|britain|british|starmer|japan\w*|"
                 r"india\w*|modi|pakistan\w*|saudi|turkey|erdogan|brazil\w*|lula|argentin\w*|milei|south korea\w*|greenland|"
                 r"denmark|panama|suez|bab el|red sea|houthi\w*|strait|canal|ceasefire|sanction\w*|tariff\w*|treaty|foreign|prime minister|president of (?!the united))",
                 re.I)
CULTURE = re.compile(r"\b(movie|film|box office|oscar\w*|grammy\w*|golden globe\w*|emmy\w*|album|song|billboard|spotify|"
                     r"netflix|youtube|mrbeast|tiktok|celebrit\w*|taylor swift|time person|person of the year|tv|television|"
                     r"show|streaming|game of the year|video game|book|music|concert|tour|award\w*|pope|wikipedia|google search|"
                     r"most searched|app store|chart)\b", re.I)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _h(seed: str, s: str) -> str:
    return hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _wording(r: dict) -> str:
    return " ".join(str(r.get(k) or "") for k in ("event_title", "market_title", "title", "yes_sub_title"))


def topic_of(r: dict) -> str:
    """The topic group of a market row: culture by wording first, then by Kalshi category (politics split by wording)."""
    w, cat = _wording(r), str(r.get("category") or "").lower()
    if CULTURE.search(w) and cat not in ("economics",):
        return "culture"
    if cat in ("economics", "companies", "financials", "commodities", "business"):
        return "economics"
    if cat == "science and technology":
        return "tech"
    if cat in ("politics", "elections", "world"):
        return "geopolitics" if GEO.search(w) else "politics"
    return "culture"  # climate and weather, health, anything else: the nearest in-scope stand-in for "culture / other"


# ------------------------------------------------------------------ exclusions
def _git_show(path: str, ref: str = PILOT_BRANCH, repo: Optional[Path] = None) -> dict:
    cmd = ["git"] + (["-C", str(repo)] if repo else []) + ["show", f"{ref}:{path}"]
    return json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout.decode("utf-8"))


def _git_ls(prefix: str, ref: str = PILOT_BRANCH) -> list:
    out = subprocess.run(["git", "ls-tree", "--name-only", f"{ref}", prefix], capture_output=True, check=True)
    return [x for x in out.stdout.decode("utf-8").splitlines() if x.endswith(".json") and "pilot_pull_" in x]


def exclusions(loader: Callable = _git_show, lister: Callable = _git_ls, bench_root: Path = BENCH_ROOT,
               banks: Sequence[str] = BENCH_BANKS, demo: Path = DEMO_FORECASTS) -> dict:
    """Events, series and tickers that a track-record question may not share: pilot candidates (pulls 1-3 and the live
    pulls, their cluster links and twin events), M5, the benchmark banks and the demo forecasts."""
    from .. import seal, split as split_mod
    ev, se, tk, src, confirm = set(), set(), set(), [], {}
    for f in [*PILOT_FILES, *lister(LIVE_PULL_DIR)]:
        d = loader(f)
        src.append(f"{PILOT_BRANCH}:{f}")
        for c in d["candidates"]:
            if split_mod.split_of(c["cluster_id"]) == split_mod.CONFIRM:  # seal.registry's rule, on every pull incl. live
                for k in seal._candidate_keys(c):
                    confirm[k] = c["cluster_id"]
            ev.add(c["event_ticker"])
            se.add(c.get("series_ticker") or c["event_ticker"].split("-")[0])
            tk.add(c["ticker"])
            for ln in c.get("cluster_links") or []:
                if ln.startswith("event:"):
                    ev.add(ln[6:])
            ev.update(c.get("twin_events") or [])
    m5 = loader(M5_FILE)
    src.append(f"{PILOT_BRANCH}:{M5_FILE}")
    for e in m5["m5"]["events"]:
        ev.add(e)
        se.add(e.split("-")[0])
    for b in banks:
        p = Path(bench_root) / b / "tasks.json"
        if not p.is_file():
            raise SystemExit(f"benchmark bank {b} not found at {p}: refusing to draw without it")
        for t in json.loads(p.read_text(encoding="utf-8"))["tasks"]:
            ev.add(t["event_ticker"])
            se.add(t.get("series_ticker") or t["event_ticker"].split("-")[0])
            tk.add(t["ticker"])
        src.append(f"bank:{b}")
    for rec in sorted(Path(demo).glob("*/record.json")) if Path(demo).is_dir() else []:
        q = json.loads(rec.read_text(encoding="utf-8")).get("question") or {}
        if q.get("market_ticker"):
            tk.add(q["market_ticker"])
            ev.add(q.get("event_ticker") or q["market_ticker"].rsplit("-", 1)[0])
            se.add((q.get("event_ticker") or q["market_ticker"]).split("-")[0])
        src.append(f"demo:{rec.parent.name}")
    return {"events": sorted(ev), "series": sorted(se), "tickers": sorted(tk), "sources": src,
            "confirm_keys": len(confirm),
            "_registry": {"keys": confirm, "tasks": sorted(k[5:] for k in confirm if k.startswith("task:"))}}


def _sealed_unit(r: dict, reg) -> Optional[str]:
    if reg is None:
        return None
    from .. import seal
    return seal.unit_of({"ticker": r.get("ticker"), "market_id": r.get("market_id"), "event_ticker": r.get("event_ticker"),
                         "cluster_links": [f"event:{r.get('event_ticker')}"]}, reg)


def eligible(snap, excl: dict, window: tuple = WINDOW, reg=None) -> tuple[list, dict]:
    from ..bank.question import deadline_of
    from ..bank.sample import filter_rows, market_derived
    from ..bank.twins import TWIN_SIM
    from .market import _wording as mwording, keyword_matches
    rows, funnel = filter_rows(snap.rows)
    ev, se, tk = set(excl["events"]), set(excl["series"]), set(excl["tickers"])
    view = snap.view()
    why = {"untraded": 0, "market_derived": 0, "excluded": 0, "sealed": 0, "window": 0, "already_closed": 0,
           "no_related": 0, "twin_of_excluded": 0}
    out = []
    for r in rows:
        if r["stratum"] not in ("thin", "middle", "liquid"):
            why["untraded"] += 1
            continue
        if market_derived(r):
            why["market_derived"] += 1
            continue
        if r["ticker"] in tk or r["event_ticker"] in ev or (r.get("series_ticker") or "") in se:
            why["excluded"] += 1
            continue
        d, dsrc = deadline_of(r)
        close_d = datetime.fromtimestamp(r["close_time"], timezone.utc).strftime("%Y-%m-%d") if r.get("close_time") else None
        # resolves in the window: the stated deadline and the close (when Kalshi stops trading, the answer known) both in it;
        # "in 2026" questions whose data come out in late January close later and are left out
        if not d or not close_d or not (window[0] <= d <= window[1]) or not (window[0] <= close_d <= window[1]):
            why["window"] += 1
            continue
        if (r.get("close_time") or 0) <= snap.as_of:
            why["already_closed"] += 1
            continue
        if _sealed_unit(r, reg) is not None:
            why["sealed"] += 1
            continue
        sib = [x for x in snap.by_event.get(r["event_ticker"], []) if x["ticker"] != r["ticker"]]
        ser = [x for x in snap.by_series.get(r.get("series_ticker") or "", []) if x["event_ticker"] != r["event_ticker"]]
        kw = keyword_matches(view, mwording(r), k=5, skip_events={r["event_ticker"]})
        if any(s >= TWIN_SIM and x["event_ticker"] in ev for s, x in kw):
            why["twin_of_excluded"] += 1
            continue
        strong = [x for s, x in kw if s >= 0.5]
        if not (sib or ser or strong):
            why["no_related"] += 1
            continue
        out.append({**r, "_deadline": d, "_deadline_source": dsrc, "_resolves_by": close_d, "_topic": topic_of(r),
                    "_related": {"siblings": len(sib), "series": len(ser), "keyword_ge_0.5": len(strong)}})
    by_topic: dict = {}
    for r in out:
        by_topic.setdefault(r["_topic"], {}).setdefault(r["stratum"], 0)
        by_topic[r["_topic"]][r["stratum"]] += 1
    return out, {"filter": funnel, "eligibility": why, "eligible": len(out), "by_topic": by_topic}


def draw(snap, excl: dict, n: int = N, seed: str = SEED, quotas: Optional[dict] = None, window: tuple = WINDOW,
         reg=None) -> dict:
    """Hash order per topic group; inside a group thin and traded-more (middle/liquid) alternate; one market per series; a
    group that runs short gives its places to the others in turn."""
    quotas = dict(quotas or QUOTAS)
    rows, funnel = eligible(snap, excl, window, reg)
    rows.sort(key=lambda r: _h(seed, r["ticker"]))
    pools = {g: {"thin": [r for r in rows if r["_topic"] == g and r["stratum"] == "thin"],
                 "deep": [r for r in rows if r["_topic"] == g and r["stratum"] != "thin"]} for g in GROUPS}
    series, picked, got = set(), [], {g: 0 for g in GROUPS}

    def take(g: str, first: str) -> bool:
        for kind in (first, "deep" if first == "thin" else "thin"):
            pool = pools[g][kind]
            while pool:
                r = pool.pop(0)
                s = r.get("series_ticker") or r["event_ticker"]
                if s in series:
                    continue
                series.add(s)
                picked.append(r)
                got[g] += 1
                return True
        return False

    for g in GROUPS:
        for i in range(quotas.get(g, 0)):
            if not take(g, "deep" if i % 2 == 0 else "thin"):
                break
    i = 0
    while len(picked) < n and any(pools[g]["thin"] or pools[g]["deep"] for g in GROUPS):
        g = GROUPS[i % len(GROUPS)]
        take(g, "deep" if i % 2 == 0 else "thin")
        i += 1
    picked = picked[:n]
    qs = [{"question_id": f"tr:{r['ticker']}", "ticker": r["ticker"], "event_ticker": r["event_ticker"],
           "series_ticker": r.get("series_ticker"), "title": (r.get("market_title") or r.get("title") or "").strip(),
           "yes_sub_title": r.get("yes_sub_title"), "category": r.get("category"), "topic": r["_topic"],
           "stratum": r["stratum"], "deadline": r["_deadline"], "deadline_source": r["_deadline_source"],
           "resolves_by": r["_resolves_by"],
           "close_time": r.get("close_time"), "related": r["_related"], "cluster": r.get("series_ticker") or r["event_ticker"]}
          for r in picked]
    qs.sort(key=lambda q: (q["resolves_by"], q["ticker"]))
    return {"batch": None, "snapshot_id": snap.snapshot_id, "snapshot_path": str(snap.path), "as_of": snap.as_of_utc,
            "seed": seed, "window": list(window), "n": len(qs), "quotas": quotas, "drawn_per_topic": got,
            "questions": qs, "funnel": funnel,
            "exclusions": {"events": len(excl["events"]), "series": len(excl["series"]), "tickers": len(excl["tickers"]),
                           "sources": excl["sources"],
                           "sha256": hashlib.sha256(json.dumps(excl, sort_keys=True).encode()).hexdigest()}}


def freeze(folder: Path, bank: dict, batch: str) -> dict:
    folder = Path(folder)
    if (folder / "questions.json").exists():
        raise SystemExit(f"{folder / 'questions.json'} exists: a batch is drawn once and never redrawn")
    folder.mkdir(parents=True, exist_ok=True)
    bank = {**bank, "batch": batch, "drawn_at": _now()}
    (folder / "questions.json").write_text(json.dumps(bank, indent=1, ensure_ascii=False), encoding="utf-8")
    fr = {"batch": batch, "questions_sha256": _sha(folder / "questions.json"), "frozen_at": _now(),
          "snapshot_path": bank["snapshot_path"], "n": bank["n"]}
    (folder / "frozen.json").write_text(json.dumps(fr, indent=1), encoding="utf-8")
    return fr


def load_frozen(folder: Path) -> tuple[dict, dict]:
    folder = Path(folder)
    bank = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
    fr = json.loads((folder / "frozen.json").read_text(encoding="utf-8"))
    got = _sha(folder / "questions.json")
    if got != fr["questions_sha256"]:
        raise SystemExit(f"questions.json changed after the freeze ({got} != {fr['questions_sha256']}): refusing")
    return bank, fr


# ------------------------------------------------------------------ running
def model_dir(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def gpu_busy(threshold: int = 20) -> bool:
    """True when nvidia-smi reports GPU utilisation above ``threshold`` % in 3 samples 3 s apart (another job runs)."""
    hits = 0
    for i in range(3):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, timeout=20).stdout.decode()
            hits += int(max(int(x) for x in out.split() if x.strip().isdigit()) > threshold)
        except Exception:  # noqa: BLE001 - no nvidia-smi: treat the GPU as free
            return False
        if i < 2:
            time.sleep(3)
    return hits == 3


_GPU_PS = ("$s=(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction Stop).CounterSamples;"
           "$s | ForEach-Object { if ($_.InstanceName -match '^pid_(\\d+)_.*engtype_(.+)$') "
           "{ '{0} {1} {2}' -f $matches[1], $matches[2], $_.CookedValue } }")


def gpu_by_process(run: Callable = subprocess.run) -> dict:
    """{pid: utilisation %} from the Windows 'GPU Engine' counters: per process, the busiest engine type (3D, compute,
    copy ...), its engines summed. Raises when the counters cannot be read."""
    out = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _GPU_PS], capture_output=True, timeout=60)
    per: dict = {}
    for line in out.stdout.decode(errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        pid, eng, val = int(parts[0]), parts[1], float(parts[2].replace(",", "."))
        per.setdefault(pid, {}).setdefault(eng, 0.0)
        per[pid][eng] += val
    if not per and out.returncode != 0:
        raise RuntimeError(out.stderr.decode(errors="replace")[:300])
    return {pid: max(e.values()) for pid, e in per.items()}


_PROCS_PS = "Get-CimInstance Win32_Process | ForEach-Object { '{0} {1} {2}' -f $_.ProcessId, $_.ParentProcessId, $_.Name }"


def ollama_family(procs: list) -> set:
    """PIDs of ollama and everything it started: ``ollama.exe serve`` runs the model in a child (``llama-server.exe``),
    which is where the GPU work shows up. ``procs``: [(pid, ppid, name)]."""
    fam = {p for p, _, n in procs if n.lower().startswith(("ollama", "llama-server"))}
    grew = True
    while grew:
        new = {p for p, pp, _ in procs if pp in fam and p not in fam}
        fam |= new
        grew = bool(new)
    return fam


def _ollama_pids() -> set:
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _PROCS_PS], capture_output=True,
                         timeout=60).stdout.decode(errors="replace")
    procs = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            procs.append((int(parts[0]), int(parts[1]), parts[2].strip()))
    return ollama_family(procs)


def other_gpu_user(threshold: float = 20, samples: int = 3, gap: float = 3, by_process: Callable = gpu_by_process,
                   ollama_pids: Callable = _ollama_pids, sleep: Callable = time.sleep) -> Optional[dict]:
    """A process other than ollama above ``threshold`` % of the GPU in every one of ``samples`` samples (a game, another
    job): {"pid", "pct"} of the busiest; None when the GPU is free of other users. Without the Windows counters, falls
    back to nvidia-smi's total utilisation (checked between questions, when ollama itself is idle)."""
    worst = None
    for i in range(samples):
        try:
            mine = ollama_pids()
            others = {p: u for p, u in by_process().items() if p not in mine}
        except Exception:  # noqa: BLE001 - no counters (not Windows): the total-utilisation check
            return {"pid": None, "pct": None, "via": "nvidia-smi"} if gpu_busy(int(threshold)) else None
        top = max(others.items(), key=lambda kv: kv[1], default=(None, 0.0))
        if top[1] <= threshold:
            return None
        worst = {"pid": top[0], "pct": round(top[1], 1), "via": "gpu-engine-counters"}
        if i < samples - 1:
            sleep(gap)
    return worst


def usage_over(res: dict, stop: Optional[dict] = None) -> dict:
    """{window: utilisation} of the windows at or above their stop level in the run's rate-limit events ({} = go on)."""
    stop = stop or USAGE_STOP
    meta = res.get("meta") or {}
    out: dict = {}
    for ev in [c.get("rate_limit") for c in meta.get("calls") or []] + [meta.get("rate_limit")]:
        for name, w in ((ev or {}).get("unifiedWindows") or {}).items():
            u = w.get("utilization") if isinstance(w, dict) else None
            if isinstance(u, (int, float)) and name in stop and u >= stop[name]:
                out[name] = max(float(u), out.get(name, 0.0))
    return out


def ollama_up(url: str = "http://localhost:11434/api/tags", timeout: float = 10) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _clock() -> datetime:
    return datetime.now().astimezone()


def _too_late(q: dict, as_of: str, now: datetime) -> Optional[str]:
    """Why no forecast of this question may start now (62-M1). Claude searches the live web: after the market's close the answer
    may be there, long before Kalshi settles; and an old snapshot's price is no fair comparison."""
    if q.get("close_time") and now.timestamp() >= float(q["close_time"]):
        return "market_closed"
    if now - datetime.fromisoformat(as_of.replace("Z", "+00:00")) > timedelta(hours=MAX_SNAPSHOT_AGE_H):
        return "snapshot_too_old"
    return None


class Cap:
    """Forecast runs (Step E calls) this invocation; repairs are counted apart."""

    def __init__(self, max_runs: int, journal: Path):
        self.max_runs, self.used, self.repairs, self.journal = int(max_runs), 0, 0, journal

    def __call__(self, kind: str) -> None:
        if kind == "repair":
            self.repairs += 1
        elif self.used >= self.max_runs:
            raise StopIteration(f"run cap reached ({self.max_runs} forecast runs this invocation)")
        else:
            self.used += 1
        _journal(self.journal, {"event": "model_call", "kind": kind})


def _journal(p: Path, d: dict) -> None:
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({**d, "at": _now()}) + "\n")


def _finished(td: Path) -> bool:
    if not (td / "result.json").exists():
        return False
    prev = json.loads((td / "result.json").read_text(encoding="utf-8"))
    return prev.get("status") in ("ok", "error", "timeout", "max_turns", "limit") or "q" in prev


def run_batch(folder: Path, model: str, max_runs: int, resume: bool, only: Optional[list] = None, say=print,
              gpu_wait: bool = False, gpu_check: Callable = gpu_busy, sleep: Callable = time.sleep,
              forecast: Optional[Callable] = None, log: Optional[Callable] = None,
              health: Optional[Callable] = None, gpu_stop: bool = False, other_gpu: Callable = other_gpu_user,
              stop_by: Optional[datetime] = None, clock: Optional[Callable] = None,
              margin_s: int = 900) -> dict:
    from .cli import run_forecast
    from . import scoreboard
    clock = clock or _clock
    forecast = forecast or run_forecast
    log = log or (lambda td, batch: scoreboard.append(td, batch=batch, source="track-record"))
    bank, fr = load_frozen(folder)
    batch = bank["batch"]
    snap = S.load(fr["snapshot_path"])
    d = Path(folder) / model_dir(model)
    if d.exists() and not resume:
        raise SystemExit(f"{d} exists: pass --resume to continue it")
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "runner.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {_now()}".encode())
        os.close(fd)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another runner holds this model (delete the lock only if no runner is alive)")
    journal = d / "attempts.jsonl"
    cap = Cap(max_runs, journal)
    local = not (model == "claude" or model.startswith("claude:"))
    ran = skipped = 0
    try:
        for q in bank["questions"]:
            if only and q["ticker"] not in only:
                continue
            td = d / q["ticker"]
            if _finished(td):
                skipped += 1
                continue
            if local and not (health or ollama_up)():
                # ollama stopped (Arjun's games, a restart): stop, so the question is not recorded as failed; --resume later
                say("ollama does not answer at localhost:11434: stopping (resume with the same command and --resume)")
                _journal(journal, {"event": "ollama_down", "task": q["ticker"]})
                break
            if local and stop_by is not None and (stop_by - clock()).total_seconds() < margin_s:
                # a local run takes up to ~7 min: start none that could still be running at the stop time
                say(f"stop time {stop_by.isoformat(timespec='minutes')} is less than {margin_s // 60} min away: stopping")
                _journal(journal, {"event": "stop_by", "task": q["ticker"], "stop_by": stop_by.isoformat()})
                break
            if local and gpu_stop:
                who = other_gpu()
                if who:
                    # Arjun's rule (P86): another process (a game) on the GPU -> stop, leave ollama up, no retry this session
                    say(f"another process uses the GPU ({who}): stopping local runs (resume next session with --resume)")
                    _journal(journal, {"event": "gpu_busy_stop", "task": q["ticker"], **who})
                    break
            if local and gpu_wait:
                waited = 0
                while gpu_check():
                    if waited == 0:
                        say("GPU busy (another job): waiting")
                        _journal(journal, {"event": "gpu_wait", "task": q["ticker"]})
                    sleep(60)
                    waited += 60
            why = _too_late(q, bank["as_of"], clock())           # after any wait for the GPU
            if why:
                say(f"{q['ticker']}: {why.replace('_', ' ')}: no forecast is made")
                _journal(journal, {"event": why, "task": q["ticker"]})
                continue
            td.mkdir(parents=True, exist_ok=True)
            _journal(journal, {"event": "start", "task": q["ticker"]})
            t0 = time.time()
            try:
                res = forecast(snap, td, ticker=q["ticker"], model=model, mode="live",
                               record_id=f"{batch}:{model_dir(model)}:{q['ticker']}", counter=cap,
                               label=f"TRACK RECORD {batch}: forecast made before the answer was known; unresolved")
            except StopIteration as e:
                say(str(e))
                _journal(journal, {"event": "cap", "task": q["ticker"]})
                break
            except Exception as e:  # noqa: BLE001 - one failed question is recorded, the batch goes on
                res = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:400]}", "q": None, "valid": False,
                       "failed": ["exception"], "meta": {"wall_s": round(time.time() - t0, 2)}}
                (td / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            logged = None
            if res.get("status") == "ok":
                try:
                    logged = log(td, batch)
                except Exception as e:  # noqa: BLE001 - the forecast is saved; the log can be backfilled
                    say(f"WARNING: not logged: {type(e).__name__}: {e}")
            _journal(journal, {"event": "result", "task": q["ticker"], "status": res.get("status"), "q": res.get("q"),
                               "valid": res.get("valid"), "wall_s": round(time.time() - t0, 1),
                               "logged": bool(logged)})
            ran += 1
            say(f"[{model}] {q['ticker']}: status={res.get('status')} q={res.get('q')} valid={res.get('valid')} "
                f"({round(time.time() - t0)} s)")
            if res.get("status") == "limit":
                say("usage limit reached: stopping")
                break
            over = usage_over(res)
            if over:
                say(f"usage {over} (stop at {USAGE_STOP}): stopping")
                _journal(journal, {"event": "usage_stop", "over": over})
                break
    finally:
        lock.unlink(missing_ok=True)
    return {"model": model, "ran": ran, "skipped": skipped, "forecast_runs": cap.used, "repairs": cap.repairs}


def status(folder: Path) -> dict:
    bank, _ = load_frozen(folder)
    out = {}
    for md in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        rows = []
        for q in bank["questions"]:
            f = md / q["ticker"] / "result.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                rows.append({"valid": bool(r.get("valid")), "status": r.get("status", "ok" if "q" in r else None),
                             "wall_s": (r.get("meta") or {}).get("wall_s")})
        walls = [r["wall_s"] for r in rows if isinstance(r["wall_s"], (int, float))]
        out[md.name] = {"done": len(rows), "of": bank["n"], "valid": sum(r["valid"] for r in rows),
                        "mean_wall_s": round(statistics.fmean(walls), 1) if walls else None,
                        "statuses": {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}}}
    return out


# ------------------------------------------------------------------ CLI
def parse_stop_by(s: str, now: Optional[datetime] = None) -> datetime:
    """'11:00' -> the next 11:00 local time (today, or tomorrow if already past); an ISO time is taken as given."""
    now = now or datetime.now().astimezone()
    if re.fullmatch(r"\d{1,2}:\d{2}", s):
        hh, mm = (int(x) for x in s.split(":"))
        t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        return t if t > now else t + timedelta(days=1)
    t = datetime.fromisoformat(s)
    return t if t.tzinfo else t.astimezone()


def _batch_folder(batch_dir: str) -> Path:
    return K.DEFAULT_ROOT / "track_record" / batch_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method track", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--folder", default="batch-20261221")
    d.add_argument("--batch", default="tr-20261221")
    d.add_argument("--snapshot", default=None, help="a snapshot folder (default: the newest skill_data snapshot)")
    d.add_argument("--n", type=int, default=N)
    d.add_argument("--dry-run", action="store_true", help="print the draw, write nothing")
    r = sub.add_parser("run")
    r.add_argument("--folder", default="batch-20261221")
    r.add_argument("--model", required=True)
    r.add_argument("--max-runs", type=int, required=True)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--only", nargs="*")
    r.add_argument("--gpu-wait", action="store_true", help="local models: wait while another job uses the GPU")
    r.add_argument("--gpu-stop", action="store_true",
                   help="local models: before each question, stop if a process other than ollama uses > 20%% of the GPU")
    r.add_argument("--stop-by", default=None,
                   help="local models: local time HH:MM (today, or tomorrow if past) or ISO time; start no question "
                        "within 15 min of it")
    s = sub.add_parser("status")
    s.add_argument("--folder", default="batch-20261221")
    a = ap.parse_args(argv)
    folder = _batch_folder(a.folder)
    if a.cmd == "draw":
        snap = S.load(a.snapshot) if a.snapshot else S.load(K.newest())
        excl = exclusions()
        bank = draw(snap, excl, n=a.n, reg=excl.pop("_registry"))
        if a.dry_run:
            print(json.dumps({k: bank[k] for k in ("snapshot_id", "as_of", "n", "drawn_per_topic", "funnel")}, indent=1))
            for q in bank["questions"]:
                print(q["resolves_by"], q["topic"], q["stratum"], q["ticker"], "|", q["title"][:90])
            return 0
        fr = freeze(folder, bank, a.batch)
        print(json.dumps({"questions": str(folder / "questions.json"), **fr, "drawn_per_topic": bank["drawn_per_topic"]},
                         indent=1))
        return 0
    if a.cmd == "run":
        res = run_batch(folder, a.model, a.max_runs, a.resume, a.only, gpu_wait=a.gpu_wait, gpu_stop=a.gpu_stop,
                        stop_by=parse_stop_by(a.stop_by) if a.stop_by else None,
                        say=lambda m: print(m, flush=True))
        print(json.dumps(res, indent=1))
        return 0
    print(json.dumps(status(folder), indent=1))
    return 0
