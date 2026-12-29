"""``python -m implied.method harness-bench draw|run|score``: does the skill beat plain frontier forecasting? (SMOKE)

**draw** (once, before any run): 20 hidden-price tasks from one live snapshot. Thin or middle liquidity, non-sports
(``sample.filter_rows``: sports fallback, D-54, price band, no market-site link), not market-derived, a deadline 3-400
days out, at least one related priced market (a sibling or a same-series market, or a keyword match >= 0.5), disjoint
from the pilot's candidate clusters (pulls 1-3: events, series, cluster links, twin events) and from M5's events (the
D-90.1 drop file), read from ``origin/method-pilot-launch`` with ``git show`` (read-only), and not twinned with them (a
keyword match >= ``twins.TWIN_SIM`` to an excluded event). At most one task per series (one task per cluster), seeded
hash order. ``tasks.json`` is written and its SHA-256 printed BEFORE any run; ``run`` refuses a changed file.

**run** ``--arm A --max-runs N --resume``: arms (all Step-E models Sonnet unless named):

* ``S+M``: the skill with market inputs, live WebSearch news;   ``S``: the same without market inputs;
* ``P``: plain Sonnet with WebSearch and a minimal prompt (``judge.plain_prompt``), no skill;  ``BR``: q = p0 (no model);
* ``S+M-GKG``: the skill with market inputs, news from the frozen GKG news-search (pre-computed hits + run-tool search);
* ``L30+M`` / ``L8+M``: qwen3:30b-a3b / qwen3:8b through ollama, market inputs, GKG news (branch forecast-local);
* ``L30S+M``: as L30+M, but the runner makes the model write at least 2 news searches first (structured output);
* ``V4+M``, ``V4+M-GKG``, ``V4L30+M``: S+M, S+M-GKG and L30+M with harness-v0.4 (Prompt 90, item A5);
* ``V4S+M``: V4+M with three starting points (``--starts three``). It takes over every step of the finished V4+M run that asks word for word the same, so it costs two or three calls;
* ``L30T+M``: as L30+M, with thinking on in the search rounds (at least 2 searches) and in the answer.

``draw --disjoint-from BANK`` also excludes an earlier bank's events and series. ``score --bank A B`` pools banks whose series
do not overlap.

One folder per task and arm; a finished task is never run again (``--resume`` skips it); a lock file stops a second
runner on the same arm; every model invocation (Step E, a repair) counts against ``--max-runs`` and the shared
``runs.json`` counter.

**score**: KL(crowd || q) per task, crowd = the target's snapshot price (D-49 mid/last) at as_of. Mean, median, and
paired differences with a cluster bootstrap 95% CI (cluster = series; one task per series). Leak-flagged runs
(a denied site in a search listing, or the target's or a twin's price next to the question's key terms) are reported
apart and left out of the primary numbers. Everything is SMOKE.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from . import snapshot as S

__all__ = ["ARMS", "exclusion_sets", "eligible_rows", "draw", "run_arm", "score", "main"]

ROOT = Path(__file__).resolve().parents[4]
BENCH_ROOT = S.HARNESS_ROOT / "bench"
SEED = "skill-bench-20261218"
N_TASKS = 20
ARMS = ("S+M", "S", "P", "BR", "S+M-GKG", "L30+M", "L30S+M", "L30T+M", "L8+M", "V4+M", "V4S+M", "V4+M-GKG", "V4L30+M")
LOCAL_ARMS = {"L30+M": "ollama:qwen3:30b-a3b", "L30S+M": "ollama-search:qwen3:30b-a3b",
              "L30T+M": "ollama-think:qwen3:30b-a3b", "L8+M": "ollama:qwen3:8b", "V4L30+M": "ollama:qwen3:30b-a3b"}
FIRST = "V4+M first judge"  # derived from V4+M when it is scored, never run by itself
V4_ARMS = ("V4+M", "V4S+M", "V4+M-GKG", "V4L30+M")  # the same as S+M, S+M-GKG and L30+M with harness-v0.4; every other arm stays on v0.3
SONNET_ARMS = ("S+M", "S", "P", "S+M-GKG", "V4+M", "V4S+M", "V4+M-GKG")
LEAVE_OUT = ("any", "odds")  # which flags keep a question out of the main numbers: every flag, or only real odds (``odds_pattern``)
PILOT_REF = "origin/method-pilot-launch"
PILOT_FILES = ("eval/method_v1/pilot/pilot_pull_1_20261212T192911Z.json",
               "eval/method_v1/pilot/pilot_pull_2_20261213T010830Z.json",
               "eval/method_v1/pilot/pilot_pull_3_20261217T133053Z.json")
M5_FILE = "eval/method_v1/pilot/pilot_drop_m5.json"
MAIN_CLONE = Path(r"E:\priced-in-pc\priced-in")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_show(path: str, repo: Path = MAIN_CLONE) -> dict:
    out = subprocess.run(["git", "-C", str(repo), "show", f"{PILOT_REF}:{path}"], capture_output=True, check=True)
    return json.loads(out.stdout.decode("utf-8"))


def exclusion_sets(loader=_git_show) -> dict:
    """Events, series and tickers of the pilot's candidates (pulls 1-3, their cluster links and twin events) and M5."""
    ev, se, tk, src = set(), set(), set(), []
    for f in PILOT_FILES:
        d = loader(f)
        src.append(f)
        for c in d["candidates"]:
            ev.add(c["event_ticker"])
            se.add(c.get("series_ticker") or c["event_ticker"].split("-")[0])
            tk.add(c["ticker"])
            for ln in c.get("cluster_links") or []:
                if ln.startswith("event:"):
                    ev.add(ln[6:])
            ev.update(c.get("twin_events") or [])
    m5 = loader(M5_FILE)
    src.append(M5_FILE)
    m5ev = set(m5["m5"]["events"])
    ev |= m5ev
    se |= {e.split("-")[0] for e in m5ev}
    return {"events": sorted(ev), "series": sorted(se), "tickers": sorted(tk), "sources": src, "ref": PILOT_REF}


def with_banks(excl: dict, banks: Sequence[str]) -> dict:
    """The exclusion sets plus the events, series and tickers of earlier (frozen) benchmark banks."""
    out = {k: set(excl[k]) for k in ("events", "series", "tickers")}
    for b in banks:
        for t in _load_bank(b)[0]["tasks"]:
            out["events"].add(t["event_ticker"])
            out["series"].add(t.get("series_ticker") or t["event_ticker"].split("-")[0])
            out["tickers"].add(t["ticker"])
    return {**excl, **{k: sorted(v) for k, v in out.items()}, "sources": [*excl["sources"], *(f"bank:{b}" for b in banks)]}


def full_exclusions(track_batches: Sequence[str] = ()) -> tuple[dict, dict]:
    """(sets, registry) for a bank that has to be new to everything: the track record's own exclusions (every pull that the live experiment has
    committed, read with ``git show``; M5; both benchmark banks; the demo forecasts) and the questions of the track record itself."""
    from . import track
    excl = track.exclusions()
    reg = excl.pop("_registry")
    out = {k: set(excl[k]) for k in ("events", "series", "tickers")}
    src = list(excl["sources"])
    for f in track_batches:
        for q in track.load_frozen(Path(f))[0]["questions"]:
            out["events"].add(q["event_ticker"])
            out["series"].add(q.get("series_ticker") or q["event_ticker"].split("-")[0])
            out["tickers"].add(q["ticker"])
        src.append(f"track:{Path(f).name}")
    return {**{k: sorted(v) for k, v in out.items()}, "sources": src, "ref": track.PILOT_BRANCH}, reg


def _kin(a: dict, b: dict) -> bool:
    """Two series that ask about one event ("who wins the Mexican Chamber of Deputies", "who comes second in it")."""
    from .find import words
    from .market import _wording
    x, y = str(a.get("series_ticker") or a["event_ticker"]), str(b.get("series_ticker") or b["event_ticker"])
    s, t = words(_wording(a)), words(_wording(b))
    return len(os.path.commonprefix([x, y])) >= 9 or bool(s and t) and len(s & t) / len(s | t) >= 0.5


def draw_topics(snap, excl: dict, reg: Optional[dict], quotas: dict, seed: str, days: tuple = (3, 400)) -> dict:
    """A bank with a fixed number of questions per topic (``track.topic_of``), one per series and one per event across series, in seeded hash order. A topic that runs short gives its places to
    the next one in ``quotas``. Unlike ``draw`` it also takes liquid markets: a price with more money behind it is the better yardstick."""
    from ..bank.question import deadline_of
    from .track import _sealed_unit, topic_of
    rows, funnel = eligible_rows(snap, excl, *days, strata=("thin", "middle", "liquid"))
    left = [r for r in rows if r["ticker"] not in set(excl["tickers"]) and _sealed_unit(r, reg) is None]
    funnel["sealed_or_named"] = len(rows) - len(left)
    pools = {g: sorted((r for r in left if topic_of(r) == g), key=lambda r: _h(seed, r["ticker"])) for g in quotas}
    funnel["eligible_series_per_topic"] = {g: len({r.get("series_ticker") or r["event_ticker"] for r in p}) for g, p in pools.items()}
    series, picked, owed = set(), [], 0
    for g, k in [*quotas.items(), *((g, 0) for g in quotas)]:
        want, owed = k + owed, 0
        for r in pools[g]:
            s = r.get("series_ticker") or r["event_ticker"]
            if want and s not in series and not any(_kin(r, x) for _, x in picked):
                series.add(s)
                picked.append((g, r))
                want -= 1
        owed = want
    tasks = [{"task_id": f"bench:{r['ticker']}", "ticker": r["ticker"], "event_ticker": r["event_ticker"], "series_ticker": r.get("series_ticker"),
              "title": " ".join((r.get("market_title") or r.get("title") or "").split()), "outcome": r.get("yes_sub_title"), "topic": g,
              "category": r.get("category"), "stratum": r["stratum"], "deadline": deadline_of(r)[0], "days_to_deadline": r["_days"],
              "related": r["_related"], "cluster": r.get("series_ticker") or r["event_ticker"]} for g, r in picked]
    return {"snapshot_id": snap.snapshot_id, "as_of": snap.as_of_utc, "seed": seed, "n": len(tasks), "quotas": quotas, "tasks": tasks, "funnel": funnel,
            "exclusions": {"events": len(excl["events"]), "series": len(excl["series"]), "tickers": len(excl["tickers"]), "sources": excl["sources"],
                           "ref": excl["ref"], "sha256": hashlib.sha256(json.dumps(excl, sort_keys=True).encode()).hexdigest()}}


def eligible_rows(snap, excl: dict, min_days: float = 3, max_days: float = 400, strata: Sequence[str] = ("thin", "middle")) -> tuple[list, dict]:
    from ..bank.sample import filter_rows, market_derived
    from ..bank.question import deadline_of
    from ..bank.twins import TWIN_SIM
    from .market import keyword_matches, _keyword_pool, _wording, MIN_KEYWORD_SIM  # noqa: F401
    rows, funnel = filter_rows(snap.rows)
    ev, se = set(excl["events"]), set(excl["series"])
    view = snap.view()
    out, why = [], {"not_thin_or_middle": 0, "market_derived": 0, "excluded_pilot_m5": 0, "deadline": 0,
                    "no_related": 0, "twin_of_excluded": 0}
    for r in rows:
        if r["stratum"] not in strata:
            why["not_thin_or_middle"] += 1
            continue
        if market_derived(r):
            why["market_derived"] += 1
            continue
        if r["event_ticker"] in ev or (r.get("series_ticker") or "") in se:
            why["excluded_pilot_m5"] += 1
            continue
        d, _ = deadline_of(r)
        days = None
        if d:
            days = (datetime.fromisoformat(d + "T23:59:59+00:00").timestamp() - snap.as_of) / 86400
        if days is None or not (min_days <= days <= max_days):
            why["deadline"] += 1
            continue
        sib = [x for x in snap.by_event.get(r["event_ticker"], []) if x["ticker"] != r["ticker"]]
        ser = [x for x in snap.by_series.get(r.get("series_ticker") or "", []) if x["event_ticker"] != r["event_ticker"]]
        kw = keyword_matches(view, _wording(r), k=5, skip_events={r["event_ticker"]})
        if any(s >= TWIN_SIM and x["event_ticker"] in ev for s, x in kw):
            why["twin_of_excluded"] += 1
            continue
        strong_kw = [x for s, x in kw if s >= 0.5]
        if not (sib or ser or strong_kw):
            why["no_related"] += 1
            continue
        out.append({**r, "_days": round(days, 2), "_related": {"siblings": len(sib), "series": len(ser),
                                                               "keyword_ge_0.5": len(strong_kw)}})
    return out, {"filter": funnel, "eligibility": why, "eligible": len(out)}


def _h(seed: str, s: str) -> str:
    return hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()


def draw(snap, n: int = N_TASKS, seed: str = SEED, excl: Optional[dict] = None, skip_series=()) -> dict:
    excl = excl or exclusion_sets()
    rows, funnel = eligible_rows(snap, excl)
    rows.sort(key=lambda r: _h(seed, r["ticker"]))
    picked, series = [], set(skip_series)
    for r in rows:
        s = r.get("series_ticker") or r["event_ticker"]
        if s in series:
            continue
        series.add(s)
        picked.append(r)
        if len(picked) >= n:
            break
    tasks = [{"task_id": f"bench:{r['ticker']}", "ticker": r["ticker"], "event_ticker": r["event_ticker"],
              "series_ticker": r.get("series_ticker"), "category": r.get("category"), "stratum": r["stratum"],
              "days_to_deadline": r["_days"], "related": r["_related"], "cluster": r.get("series_ticker") or r["event_ticker"]}
             for r in picked]
    return {"snapshot_id": snap.snapshot_id, "as_of": snap.as_of_utc, "seed": seed, "n": len(tasks), "tasks": tasks,
            "funnel": funnel, "exclusions": {"events": len(excl["events"]), "series": len(excl["series"]),
                                             "sources": excl["sources"], "ref": excl["ref"],
                                             "sha256": hashlib.sha256(json.dumps(excl, sort_keys=True).encode()).hexdigest()}}


# ------------------------------------------------------------------ running
def newest_skill() -> Path:
    from . import skill_data as K
    return K.newest()


class Cap:
    """The shared run counter (``runs.json``) and this invocation's cap."""

    def __init__(self, path: Path, max_runs: int, max_total: Optional[int] = None):
        self.path, self.max_runs, self.used_here, self.max_total = path, int(max_runs), 0, max_total
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"total": 0, "by_arm": {}}

    def __call__(self, arm: str, kind: str) -> None:
        if self.used_here >= self.max_runs:
            raise StopIteration(f"run cap reached ({self.max_runs} this invocation)")
        with self._alone():
            if self.path.exists():  # another runner may have counted since
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.max_total is not None and self.data["total"] >= self.max_total:
                raise StopIteration(f"run cap reached ({self.max_total} for the whole bank)")
            self.used_here += 1
            self.data["total"] += 1
            self.data["by_arm"][arm] = self.data["by_arm"].get(arm, 0) + 1
            self.data.setdefault("log", []).append({"arm": arm, "kind": kind, "at": _now()})
            self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")

    @contextlib.contextmanager
    def _alone(self, wait_s: float = 30.0):
        """One runner counts at a time."""
        lock, until = self.path.with_suffix(".lock"), time.time() + wait_s
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except (FileExistsError, PermissionError):  # Windows says PermissionError while the other one is removing it
                if time.time() > until:
                    raise SystemExit(f"{lock} stays: remove it if no runner is alive")
                time.sleep(0.02)
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)


def _bank_dir(bank: str) -> Path:
    return BENCH_ROOT / bank


def _load_bank(bank: str) -> tuple[dict, dict]:
    d = _bank_dir(bank)
    tasks = json.loads((d / "tasks.json").read_text(encoding="utf-8"))
    frozen = json.loads((d / "frozen.json").read_text(encoding="utf-8"))
    got = hashlib.sha256((d / "tasks.json").read_bytes()).hexdigest()
    if got != frozen["tasks_sha256"]:
        raise SystemExit(f"tasks.json changed after the freeze ({got} != {frozen['tasks_sha256']}): refusing")
    return tasks, frozen


def leak_flags(transcript: Optional[str], question: dict, target_price: Optional[float], twins: dict,
               family: Optional[dict] = None) -> tuple[list, list]:
    """(flags, strict_extra) with the leak scanner's standard settings (``leak.scan_run``: ``_prepare``, the question's
    wording numbers, the percent-question rule, family prices only next to odds words). Flags: the target's or a twin's
    price next to the key terms, or an odds pattern. ``strict_extra``: denied sites that a search merely LISTED (the
    standard scanner counts these and flags them only with ``strict_domains``); reported apart, not in the primary rule."""
    if not transcript or not Path(transcript).exists():
        return [], []
    from ..leak import _prepare, find_numbers, key_terms, percent_question, read_transcript, scan_text, urls_in
    from ..runners.denylist import denied_by
    terms = key_terms(question.get("text") or "")
    pct_q = percent_question(" ".join(str(question.get(k) or "") for k in ("text", "resolution_criteria")))
    wording = [n.value for n in find_numbers("\n".join(str(x) for x in (
        question.get("text"), question.get("resolution_criteria"), *(question.get("edge_cases") or [])) if x))]
    flags, strict = [], []
    for tr in read_transcript(Path(transcript)):
        if tr.is_error or not tr.text or not tr.answered:
            continue
        for u in urls_in(tr.text):
            d = denied_by(u, "hidden_price")
            if d:
                strict.append({"kind": "denied_site_listed", "url": u[:200], "domain": d, "tool": tr.tool})
        hits, _ = scan_text(_prepare(tr.tool, tr.input, tr.text), terms, target_price, family or {}, twins, wording, pct_q)
        for h in hits:
            flags.append({"kind": h.get("class") or "hit", "tool": tr.tool,
                          **{k: h.get(k) for k in ("value", "context", "snippet") if k in h}})
    return flags, strict


def run_plain(snap, task: dict, out: Path, cap, arm: str) -> dict:
    from .judge import ClaudeJudge, parse_json, plain_prompt
    from .pack import question_for_ticker
    q, row = question_for_ticker(snap, task["ticker"])
    j = ClaudeJudge(model="sonnet", max_turns=20)
    cap(arm, "plain")
    r = j.run(plain_prompt(q, snap.as_of_utc), out, news="web", mode="hidden_price", as_of=snap.as_of_utc)
    d = parse_json(r["reply"]) or {}
    qv = d.get("q")
    ok = isinstance(qv, (int, float)) and 0 <= qv <= 1 and r["status"] == "ok"
    res = {"status": r["status"], "q": float(qv) if ok else None, "valid": ok, "failed": [] if ok else ["no_q"],
           "meta": {"wall_s": r["wall_s"], "model": r["model"], "num_turns": r["num_turns"], "transcript": r["transcript"],
                    "rate_limit": r.get("rate_limit"), "n_searches": sum(1 for t in r["tool_log"]
                                                                         if (t.get("tool") or "") == "WebSearch")}}
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def run_arm(bank: str, arm: str, max_runs: int, resume: bool, only: Optional[list] = None, say=print,
            retry_errors: bool = False, max_total: Optional[int] = None, lane: str = "") -> dict:
    from .cli import run_forecast
    from .pack import base_rate_for, question_for_ticker
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}: {ARMS}")
    tasks, frozen = _load_bank(bank)
    snap = S.load(frozen["snapshot_path"])
    d = _bank_dir(bank) / arm.replace("+", "p")
    if d.exists() and not resume:
        raise SystemExit(f"{d} exists: pass --resume to continue it (a batch is never started twice)")
    d.mkdir(parents=True, exist_ok=True)
    lock = d / f"runner{lane}.lock"  # a lane holds its own questions only (``run_pairs``)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {_now()}".encode())
        os.close(fd)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another runner holds this arm (delete the lock only if no runner is alive)")
    cap = Cap(_bank_dir(bank) / "runs.json", max_runs if arm != "BR" and arm not in LOCAL_ARMS else 10 ** 6, max_total)
    journal = d / "attempts.jsonl"
    done = skipped = 0
    try:
        for t in tasks["tasks"]:
            if only and t["ticker"] not in only:
                continue
            td = d / t["ticker"]
            if (td / "result.json").exists():
                prev = json.loads((td / "result.json").read_text(encoding="utf-8"))
                crashed = prev.get("status") == "error" and prev.get("failed") == ["exception"]
                if retry_errors and crashed and not (td / "transcript.jsonl").exists():
                    pass  # a code crash before any model call: no model output exists, so running it is not a re-run
                elif prev.get("status") in ("ok", "error", "timeout", "max_turns") or "q" in prev:
                    skipped += 1
                    continue
                else:
                    pass
            td.mkdir(parents=True, exist_ok=True)
            with open(journal, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "start", "task": t["ticker"], "at": _now()}) + "\n")
            t0 = time.time()
            try:
                if arm == "BR":
                    q, row = question_for_ticker(snap, t["ticker"])
                    br = base_rate_for(q, snap.as_of_utc, row.get("category"), row.get("series_ticker"))
                    res = {"status": "ok", "q": br["p0"], "valid": True, "failed": [], "meta": {"wall_s": 0.0}}
                    (td / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
                elif arm == "P":
                    res = run_plain(snap, t, td, cap, arm)
                else:
                    base = d.parent / "V4pM" / t["ticker"] if arm == "V4S+M" else None
                    if base is not None and not (base / "result.json").exists():
                        say(f"[{arm}] {t['ticker']}: waits, because V4+M has not finished this question")
                        continue
                    model = LOCAL_ARMS.get(arm, "claude")
                    mode = "comparison" if arm in ("S+M-GKG", "V4+M-GKG") or arm in LOCAL_ARMS else "live"
                    res = run_forecast(snap, td, ticker=t["ticker"], model=model, mode=mode, use_market=(arm != "S"),
                                       record_id=f"{bank}:{arm}:{t['ticker']}", counter=lambda k: cap(arm, k),
                                       label=f"BENCHMARK arm {arm} (SMOKE): hidden-price task", harness="v0.4" if arm in V4_ARMS else "v0.3", votes=3 if arm in ("V4+M", "V4S+M") else 1,
                                       **({"reuse": base, "starts": "three"} if base is not None else {}))
            except StopIteration as e:
                say(str(e))
                with open(journal, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"event": "cap", "task": t["ticker"], "at": _now()}) + "\n")
                break
            except Exception as e:  # noqa: BLE001 - one failed task is recorded, the batch goes on
                res = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:400]}", "q": None, "valid": False,
                       "failed": ["exception"], "meta": {"wall_s": round(time.time() - t0, 2)}}
                (td / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            with open(journal, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "result", "task": t["ticker"], "status": res.get("status"),
                                    "q": res.get("q"), "valid": res.get("valid"), "at": _now()}) + "\n")
            done += 1
            say(f"[{arm}] {t['ticker']}: status={res.get('status')} q={res.get('q')} valid={res.get('valid')} "
                f"({round(time.time() - t0)} s)")
            if res.get("status") == "limit":
                say("usage limit reached: stopping this arm")
                break
            util = _utilisation(res)
            if util is not None and util >= USAGE_STOP:
                say(f"usage at {util:.0%} of a window (stop at {USAGE_STOP:.0%}): stopping this arm")
                with open(journal, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"event": "usage_stop", "utilisation": util, "at": _now()}) + "\n")
                break
    finally:
        lock.unlink(missing_ok=True)
    return {"arm": arm, "ran": done, "skipped": skipped, "runs_used_here": cap.used_here, "runs_total": cap.data["total"]}


def paired_order(tasks: Sequence[dict]) -> list:
    """The bank's questions, topic by topic in turn, so that a stop leaves a mixed set."""
    by = {}
    for t in tasks:
        by.setdefault(t["topic"], []).append(t["ticker"])
    return [q[i] for i in range(max(map(len, by.values()))) for q in by.values() if i < len(q)]


def run_pairs(bank: str, arms: Sequence[str], max_total: int, lane: int = 0, lanes: int = 1, say=print, run=None) -> dict:
    """Question by question, every arm in turn. ``lane`` of ``lanes`` takes every lanes-th question, so that several of these can run side by side. A finished
    question is skipped, so the same command goes on after a stop. It never computes a score."""
    run, done, use = run or run_arm, [], 0.0
    for x in paired_order(_load_bank(bank)[0]["tasks"])[lane::lanes]:
        for arm in arms:
            out = run(bank, arm, 10 ** 6, True, [x], say=say, max_total=max_total, lane=f"-{lane}")
            f = _bank_dir(bank) / arm.replace("+", "p") / x / "result.json"
            res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            stop = "cap" if not res else "limit" if res.get("status") == "limit" or "model_limit" in (res.get("failed") or []) else None
            if (res.get("meta") or {}).get("votes_stopped") == "limit":  # fewer judge runs than planned: put it aside, its finished steps are taken over later
                f.replace(f.with_name("result_stopped.json"))
                stop = "limit"
            if stop:
                return {"lane": lane, "stopped_at": x, "arm": arm, "why": stop, "done": done, "runs_total": out["runs_total"]}
            use = max(use, _utilisation(res) or 0.0) if arm != arms[0] else _utilisation(res) or 0.0
        done.append(x)
        if use >= USAGE_STOP:  # only between questions, so that the pairs stay complete
            return {"lane": lane, "stopped_after": x, "why": f"usage at {use:.0%}", "done": done, "runs_total": out["runs_total"]}
    return {"lane": lane, "done": done, "runs_total": out["runs_total"] if done else None}


USAGE_STOP = 0.85


def _utilisation(res: dict) -> Optional[float]:
    """The highest five-hour / seven-day utilisation in the run's rate-limit events (None if none was logged)."""
    meta = res.get("meta") or {}
    events = [c.get("rate_limit") for c in meta.get("calls") or []] + [meta.get("rate_limit")]
    vals = []
    for ev in events:
        for w in ((ev or {}).get("unifiedWindows") or {}).values():
            if isinstance(w, dict) and isinstance(w.get("utilization"), (int, float)):
                vals.append(float(w["utilization"]))
    return max(vals) if vals else None


# ------------------------------------------------------------------ scoring
def _kl(p: float, q: float) -> float:
    from ...live.score import kl
    return kl(p, q)


def _read_by_the_answer(folder: Path, res: dict) -> list:
    """The transcripts of every step whose reply was used. A try that saw odds and was thrown away (harness-v0.4.5 and later) told the answer nothing."""
    gone = {x["step"] for x in (res.get("meta") or {}).get("odds_seen") or [] if x.get("dropped")}
    return [str(p) for p in sorted((folder / "steps").glob("*/transcript*.jsonl")) if p.parent.name not in gone]


def bank_rows(bank: str, arms: Sequence[str] = ARMS) -> tuple[dict, dict]:
    """({arm: {ticker: row}}, {"snapshot", "as_of", "n"}) of one bank."""
    tasks, frozen = _load_bank(bank)
    snap = S.load(frozen["snapshot_path"])
    rows = {}
    for arm in arms:
        d = _bank_dir(bank) / arm.replace("+", "p")
        for t in tasks["tasks"]:
            f = d / t["ticker"] / "result.json"
            if not f.exists():
                continue
            res = json.loads(f.read_text(encoding="utf-8"))
            row = snap.by_ticker[t["ticker"]]
            crowd = row["price"]
            q = res.get("q")
            transcript = (res.get("meta") or {}).get("transcript")
            if transcript is None:
                for cand in (d / t["ticker"] / "transcript.jsonl",):
                    if cand.exists():
                        transcript = str(cand)
            twins, family = {}, {}
            pk = d / t["ticker"] / "pack.json"
            from ..bank.question import build_question
            from .pack import question_for_ticker
            qblock = question_for_ticker(snap, t["ticker"])[0]
            if pk.exists():
                pj = json.loads(pk.read_text(encoding="utf-8"))
                twins = {x: snap.by_ticker[x]["price"] for x in pj["denied"]["tickers"]
                         if x != t["ticker"] and x in snap.by_ticker}
            family = {r["ticker"]: r["price"] for r in snap.by_event.get(t["event_ticker"], []) if r["ticker"] != t["ticker"]}
            leaks, strict = [], []
            for tr in [transcript] if transcript else _read_by_the_answer(d / t["ticker"], res):  # v0.4 has one per step and vote
                a, b = leak_flags(tr, qblock, crowd, twins, family) if arm != "BR" else ([], [])
                leaks, strict = leaks + a, strict + b
            meta = res.get("meta") or {}
            calls = meta.get("calls") or []
            rows.setdefault(arm, {})[t["ticker"]] = {
                "task": t["ticker"], "cluster": t["cluster"], "crowd": crowd, "q": q,
                "kl": None if q is None else _kl(crowd, q), "brier": None if q is None else (q - crowd) ** 2, "valid": bool(res.get("valid")), "status": res.get("status"),
                "failed": res.get("failed"), "leak": bool(leaks), "leak_kinds": sorted({x["kind"] for x in leaks}), "leaks": leaks[:5], "wall_s": meta.get("wall_s"),
                "denied_listed": len(strict), "denied_listed_domains": sorted({x["domain"] for x in strict}),
                "schema_error_first": bool(meta.get("schema_errors_first")),
                "schema_error_final": bool(meta.get("schema_errors_final")),
                "tool_errors": meta.get("tool_errors", 0), "tool_calls": meta.get("tool_calls_made"),
                "n_market_used": None, "repair": any(c.get("step") == "E-repair" for c in calls)}
            rf = d / t["ticker"] / "record.json"
            if rf.exists():
                rec = json.loads(rf.read_text(encoding="utf-8"))
                votes = [v["q"] for v in meta.get("votes") or [] if v.get("valid")]
                if votes and arm == "V4+M":  # the first run of the judge alone: does a gain come from the reasoning, or only from asking three times?
                    rows.setdefault(FIRST, {})[t["ticker"]] = {**rows[arm][t["ticker"]], "q": votes[0], "kl": _kl(crowd, votes[0]), "brier": (votes[0] - crowd) ** 2}
                rows[arm][t["ticker"]]["n_market_used"] = sum(1 for e in rec["evidence"] if e["enabled"] and e["id"].startswith("m"))
    return rows, {"snapshot": frozen["snapshot_id"], "as_of": tasks["as_of"], "n": tasks["n"]}


def score(banks, arms: Sequence[str] = ARMS, boots: int = 2000, leave_out: str = "any") -> dict:
    """The report of one bank, or of several pooled (their tasks and clusters must not overlap). ``leave_out``: "odds" keeps a question whose only flag is a number near the
    hidden price (``near_target``); five of the eight flags of A5 were of that kind. Fix it before the first run, never after a look at a score."""
    if leave_out not in LEAVE_OUT:
        raise ValueError(f"unknown rule {leave_out!r}: {LEAVE_OUT}")
    from ...live.score import _cluster_mean_ci
    banks = [banks] if isinstance(banks, str) else list(banks)
    rows, metas, owner = {}, [], {}
    for b in banks:
        for t in _load_bank(b)[0]["tasks"]:
            if owner.setdefault(t["cluster"], b) != b:
                raise SystemExit(f"cluster {t['cluster']} is in {owner[t['cluster']]} and {b}: these banks cannot be pooled")
        got, m = bank_rows(b, arms)
        metas.append(m)
        for arm, rs in got.items():
            rows.setdefault(arm, {}).update(rs)
    if leave_out == "odds":
        for rs in rows.values():
            for x in rs.values():
                x["leak"] = "odds_pattern" in x["leak_kinds"]
    n = sum(m["n"] for m in metas)
    out = {"bank": " + ".join(banks), "snapshot": ", ".join(m["snapshot"] for m in metas),
           "as_of": ", ".join(m["as_of"] for m in metas), "n_tasks": n,
           "label": f"SMOKE (n = {n}): a pilot result, not a final claim", "leave_out": leave_out, "arms": {}, "paired": {}, "rows": rows}
    for arm, rs in rows.items():
        prim = [r for r in rs.values() if r["kl"] is not None and not r["leak"]]
        kls = [r["kl"] for r in prim]
        out["arms"][arm] = {"n_results": len(rs), "n_primary": len(prim), "n_leak_flagged": sum(r["leak"] for r in rs.values()),
                            "n_denied_site_listed": sum(1 for r in rs.values() if r.get("denied_listed")),
                            "valid_rate": round(sum(r["valid"] for r in rs.values()) / len(rs), 3) if rs else None,
                            "mean_kl": round(statistics.fmean(kls), 5) if kls else None,
                            "median_kl": round(statistics.median(kls), 5) if kls else None,
                            "mean_brier": round(statistics.fmean(r["brier"] for r in prim), 5) if prim else None,
                            "schema_fail_first": sum(r["schema_error_first"] for r in rs.values()),
                            "schema_fail_final": sum(r["schema_error_final"] for r in rs.values()),
                            "tool_errors": sum(int(r["tool_errors"] or 0) for r in rs.values()),
                            "mean_wall_s": round(statistics.fmean([r["wall_s"] for r in rs.values() if r["wall_s"]]), 1)
                            if any(r["wall_s"] for r in rs.values()) else None}
    pairs = [("S+M", "P"), ("S+M", "S"), ("S+M", "BR"), ("L30+M", "S+M-GKG"), ("L30+M", "P"), ("L30+M", "BR"),
             ("L8+M", "L30+M"), ("S+M-GKG", "S+M"), ("S+M-GKG", "P"), ("S+M-GKG", "BR"), ("L30S+M", "S+M-GKG"),
             ("L30S+M", "P"), ("L30S+M", "L30+M"), ("L30T+M", "L30+M"), ("L30T+M", "S+M-GKG"), ("L30T+M", "P"),
             ("L30T+M", "L30S+M"), ("V4+M", "S+M"), ("V4S+M", "V4+M"), ("V4S+M", "S+M"), (FIRST, "S+M"), ("V4+M", FIRST), ("V4+M-GKG", "S+M-GKG"), ("V4L30+M", "L30+M"), ("V4L30+M", "V4+M-GKG")]
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        common = [t for t in rows[a] if t in rows[b] and rows[a][t]["kl"] is not None and rows[b][t]["kl"] is not None
                  and not rows[a][t]["leak"] and not rows[b][t]["leak"]]
        by, by2 = {}, {}
        for t in common:
            by.setdefault(rows[a][t]["cluster"], []).append(rows[a][t]["kl"] - rows[b][t]["kl"])
            by2.setdefault(rows[a][t]["cluster"], []).append(rows[a][t]["brier"] - rows[b][t]["brier"])
        ci2 = _cluster_mean_ci(by2, boots=boots) if by2 else {"mean": None, "ci95": None}
        ci = _cluster_mean_ci(by, boots=boots) if by else {"mean": None, "ci95": None, "n": 0}
        diffs = [v for vs in by.values() for v in vs]
        out["paired"][f"{a} - {b}"] = {"n": len(common), "mean_diff": None if ci["mean"] is None else round(ci["mean"], 5),
                                       "median_diff": round(statistics.median(diffs), 5) if diffs else None,
                                       "ci95": None if not ci.get("ci95") else [round(x, 5) for x in ci["ci95"]],
                                       "a_better_on": sum(1 for v in diffs if v < 0),
                                       "brier_diff": None if ci2["mean"] is None else round(ci2["mean"], 5),
                                       "brier_ci95": None if not ci2.get("ci95") else [round(x, 5) for x in ci2["ci95"]]}
    return out


def to_markdown(rep: dict) -> str:
    L = [f"Benchmark {rep['bank']} (snapshot {rep['snapshot']}, as_of {rep['as_of']}): {rep['label']}", "",
         "| arm | results | primary (no leak flag) | leak-flagged | runs that saw a denied site listed | valid records | mean KL | median KL | schema fail (first/final) | tool errors | mean wall s |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in (*ARMS, FIRST):
        a = rep["arms"].get(arm)
        if not a:
            continue
        L.append(f"| {arm} | {a['n_results']} | {a['n_primary']} | {a['n_leak_flagged']} | {a['n_denied_site_listed']} | {a['valid_rate']} | {a['mean_kl']} | "
                 f"{a['median_kl']} | {a['schema_fail_first']}/{a['schema_fail_final']} | {a['tool_errors']} | {a['mean_wall_s']} |")
    L += ["", "Paired KL differences (negative = the first arm is closer to the crowd price); cluster-bootstrap 95% CI:", "",
          "| pair | n | mean diff | median diff | 95% CI | first arm better on | Brier diff | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for k, v in rep["paired"].items():
        L.append(f"| {k} | {v['n']} | {v['mean_diff']} | {v['median_diff']} | {v['ci95']} | {v['a_better_on']}/{v['n']} | {v['brier_diff']} | {v['brier_ci95']} |")
    return "\n".join(L)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method harness-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--snapshot", default="latest")
    d.add_argument("--bank", required=True)
    d.add_argument("--n", type=int, default=N_TASKS)
    d.add_argument("--seed", default=SEED)
    d.add_argument("--disjoint-from", nargs="*", default=[], metavar="BANK")
    d.add_argument("--topics", nargs="+", metavar="TOPIC=N", help="a bank by topic, new to the live experiment, the earlier banks and the track record")
    d.add_argument("--track-batch", nargs="*", default=[], metavar="FOLDER", help="with --topics: track-record batches whose questions are excluded")
    d.add_argument("--dry-run", action="store_true", help="with --topics: print the draw's counts, write nothing")
    r = sub.add_parser("run")
    r.add_argument("--bank", required=True)
    r.add_argument("--arm", required=True)
    r.add_argument("--max-runs", type=int, required=True)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--only", nargs="*")
    r.add_argument("--retry-errors", action="store_true", help="rerun tasks that crashed in code before any model call")
    w = sub.add_parser("pairs", help="question by question, every arm in turn; the same command goes on after a stop")
    w.add_argument("--bank", required=True)
    w.add_argument("--arms", nargs="+", required=True)
    w.add_argument("--max-total", type=int, required=True, help="model calls of the whole bank, all arms and lanes together")
    w.add_argument("--lane", type=int, default=0)
    w.add_argument("--lanes", type=int, default=1)
    s = sub.add_parser("score")
    s.add_argument("--bank", required=True, nargs="+", help="one bank, or several to pool")
    s.add_argument("--out")
    s.add_argument("--leave-out", choices=LEAVE_OUT, default="any", help="which flags keep a question out of the main numbers")
    a = ap.parse_args(argv)
    if a.cmd == "draw":
        bd = _bank_dir(a.bank)
        if (bd / "tasks.json").exists():
            raise SystemExit(f"{bd / 'tasks.json'} exists: a bank is drawn once")
        snap = S.load(S.latest()) if a.snapshot == "latest" else S.load(newest_skill()) if a.snapshot == "skill" else S.load(a.snapshot)
        if a.topics:
            excl, reg = full_exclusions(a.track_batch)
            bank = draw_topics(snap, with_banks(excl, a.disjoint_from), reg, {k: int(v) for k, v in (t.split("=") for t in a.topics)}, a.seed)
            if a.dry_run:
                print(json.dumps({"n": bank["n"], "funnel": bank["funnel"], "exclusions": bank["exclusions"]}, indent=1))
                return 0
        else:
            bank = draw(snap, n=a.n, seed=a.seed, excl=with_banks(exclusion_sets(), a.disjoint_from))
        bd.mkdir(parents=True, exist_ok=True)
        (bd / "tasks.json").write_text(json.dumps(bank, indent=1), encoding="utf-8")
        h = hashlib.sha256((bd / "tasks.json").read_bytes()).hexdigest()
        (bd / "frozen.json").write_text(json.dumps({"tasks_sha256": h, "frozen_at": _now(), "snapshot_id": snap.snapshot_id,
                                                    "snapshot_path": str(snap.path)}, indent=1), encoding="utf-8")
        print(json.dumps({"bank": a.bank, "n": bank["n"], "tasks_sha256": h, "funnel": bank["funnel"]}, indent=1))
        return 0
    if a.cmd == "run":
        print(json.dumps(run_arm(a.bank, a.arm, a.max_runs, a.resume, a.only, retry_errors=a.retry_errors), indent=1))
        return 0
    if a.cmd == "pairs":
        print(json.dumps(run_pairs(a.bank, a.arms, a.max_total, a.lane, a.lanes), indent=1))
        return 0
    rep = score(a.bank, leave_out=a.leave_out)
    md = to_markdown(rep)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        Path(a.out).with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0
