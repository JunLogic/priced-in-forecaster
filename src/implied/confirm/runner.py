"""The resumable Haiku batch runner of the Kalshi confirmation (build only; PR 6 makes no model call).

Schedule: ``batching.plan`` (arms alternate; at most 20 tasks per call; one arm per call). Keys k01..k20 are opaque and
fixed by position. A reply is parsed by the amended parser. Keys still missing or invalid are asked again once, in a
single follow-up call that keeps their keys; then the stratum base rate stands in (``fallback``). Operational rules
that are not in the Haiku freeze and are written into the new freeze:

* a usage limit is slept out (30 minutes) and the same call is repeated; it never uses the re-ask;
* a call that returns no reply (CLI error, wrong model) is repeated after a back-off and does not use the re-ask;
  after ``ERRORS_MAX`` such calls in a row the worker stops with exit code 1 and can be resumed;
* an interrupted worker repeats the call that had no result.

Every call is appended to an attempt journal before the next one starts; a restart replays the journal and repeats
nothing that finished. Predictions are written and hashed before the done marker; the scorer checks that hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import frozen
from .parse import parse_amended

LIMIT_SLEEP = 1800
ERRORS_MAX = 12
CALL_TIMEOUT = 1800


class Stop(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def read_records(path) -> list:
    """JSON lines of the journal; a last line cut short by a crash is ignored."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def append_record(path, rec: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            torn = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if torn else "") + json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2)
    tmp.unlink(missing_ok=True)


class CliCaller:
    """One call of the frozen CLI, from an empty directory, with keys and override variables removed."""

    def __init__(self, workdir: Path, exe: str = frozen.CLAUDE):
        self.cwd = frozen.empty_dir(workdir)
        self.exe = exe

    def __call__(self, prompt: str) -> dict:
        t0 = time.perf_counter()
        try:
            r = subprocess.run(frozen.command(self.exe), input=prompt, encoding="utf-8", errors="replace",
                               capture_output=True, env=frozen.child_env(), cwd=str(self.cwd), timeout=CALL_TIMEOUT,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            return {"status": "error", "error": "Claude CLI timeout", "wall_seconds": time.perf_counter() - t0}
        rec = {"wall_seconds": time.perf_counter() - t0, "exit": r.returncode}
        try:
            data = json.loads(r.stdout)
        except ValueError:
            text = (r.stdout + "\n" + r.stderr)[-1500:]
            return {**rec, "status": "limit" if frozen.is_limit(text) else "error", "error": text}
        usage, used = data.get("usage") or {}, data.get("modelUsage") or {}
        raw = data.get("result") or ""
        rec.update(raw_reply=raw, stop_reason=data.get("stop_reason"), models_reported=sorted(used),
                   tokens={"input": usage.get("input_tokens", 0), "cache_write": usage.get("cache_creation_input_tokens", 0),
                           "cache_read": usage.get("cache_read_input_tokens", 0), "output": usage.get("output_tokens", 0),
                           "thinking": (usage.get("output_tokens_details") or {}).get("thinking_tokens")})
        if r.returncode or data.get("is_error"):
            text = f"{data.get('api_error_status')} {data.get('subtype')} {raw} {r.stderr}"[-1500:]
            return {**rec, "status": "limit" if frozen.is_limit(text) else "error", "error": text}
        if frozen.MODEL not in used:
            return {**rec, "status": "error", "error": "CLI did not attest the frozen model"}
        return {**rec, "status": "reply"}


class Runner:
    """``schedule``: [(arm, [task ids])]. ``messages``: {(arm, task id): user content}. ``base``: {task id: b} for the
    fallback. ``call``: prompt -> result dict (see :class:`CliCaller`; tests pass a scripted one)."""

    def __init__(self, schedule, messages, base, call, *, journal, progress, done, predictions, config: dict,
                 sleep=time.sleep, say=print, limit_sleep=LIMIT_SLEEP, errors_max=ERRORS_MAX, backoff=60,
                 finish_hook=None):
        self.schedule, self.messages, self.base, self.call = schedule, messages, base, call
        self.journal, self.progress, self.done, self.predictions = map(Path, (journal, progress, done, predictions))
        self.config, self.sleep, self.say = config, sleep, say
        self.limit_sleep, self.errors_max, self.backoff = limit_sleep, errors_max, backoff
        self.finish_hook = finish_hook
        self.config_sha = sha256_bytes(json.dumps(config, sort_keys=True).encode())
        self.finished: dict = {}  # batch index -> rows
        self.stats = Counter()
        self.tokens = Counter()
        self.arm_counts = {a: Counter() for a in frozen.ARMS}
        self.resume_after = None
        self.t0 = time.time()

    # ------------------------------------------------------------ journal
    def _replay(self) -> dict:
        """Per batch: {"valid": {key: p}, "attempts": n} for a batch in progress."""
        records = read_records(self.journal)
        if not records:
            append_record(self.journal, {"kind": "header", "config_sha256": self.config_sha, "config": self.config,
                                         "at": utc_now().isoformat()})
            return {}
        head = records[0]
        if head.get("kind") != "header" or head.get("config_sha256") != self.config_sha:
            raise Stop(3, "the attempt journal belongs to a different configuration")
        partial: dict = {}
        for rec in records[1:]:
            i = rec.get("batch")
            if rec["kind"] == "batch_done":
                self.finished[i] = rec["rows"]
                partial.pop(i, None)
            elif rec["kind"] == "result":
                self.stats["requests"] += 1
                self.stats["limits"] += rec["status"] == "limit"
                self.stats["errors"] += rec["status"] == "error"
                self.stats["wall_ms"] += int(1000 * (rec.get("wall_seconds") or 0))
                for k, v in (rec.get("tokens") or {}).items():
                    self.tokens[k] += v or 0
                if rec["status"] == "reply" and i not in self.finished:
                    st = partial.setdefault(i, {"valid": {}, "attempts": 0})
                    st["valid"].update(rec["valid"])
                    st["attempts"] += 1
        return partial

    # ------------------------------------------------------------ one batch
    def _batch(self, i: int, arm: str, ids: list, partial: dict) -> list:
        keys = dict(zip(frozen.keys_for(len(ids)), ids))
        st = partial.get(i) or {"valid": {}, "attempts": 0}
        valid, attempts, errors = dict(st["valid"]), st["attempts"], 0
        while attempts < 2 and len(valid) < len(keys):
            remaining = [k for k in keys if k not in valid]
            prompt = frozen.batch_prompt([(k, self.messages[arm, keys[k]]) for k in remaining])
            meta = {"batch": i, "arm": arm, "validation_attempt": attempts + 1,
                    "task_ids": {k: keys[k] for k in remaining},
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}
            append_record(self.journal, {**meta, "kind": "start", "at": utc_now().isoformat()})
            rec = self.call(prompt)
            result = {**meta, "kind": "result", "at": utc_now().isoformat(), **rec}
            if rec["status"] == "reply":
                got = parse_amended(rec.get("raw_reply", ""), remaining)
                result["valid"] = got
                valid.update(got)
                attempts += 1
                errors = 0
            append_record(self.journal, result)
            self.stats["requests"] += 1
            self.stats["wall_ms"] += int(1000 * (rec.get("wall_seconds") or 0))
            for k, v in (rec.get("tokens") or {}).items():
                self.tokens[k] += v or 0
            if rec["status"] == "limit":
                self.stats["limits"] += 1
                self.resume_after = (utc_now() + timedelta(seconds=self.limit_sleep)).isoformat()
                self._progress()
                self.say(f"usage limit: sleeping {self.limit_sleep // 60} minutes before repeating batch {i}")
                self.sleep(self.limit_sleep)
                self.resume_after = None
            elif rec["status"] != "reply":
                self.stats["errors"] += 1
                errors += 1
                if errors >= self.errors_max:
                    raise Stop(1, f"{errors} calls in a row returned no reply: {str(rec.get('error'))[-200:]}")
                self.sleep(min(self.backoff * 2 ** (errors - 1), 1800))
        rows = []
        for pos, (k, tid) in enumerate(keys.items(), 1):
            fallback = k not in valid
            rows.append({"task_id": tid, "arm": arm, "key": k, "position": pos, "batch": i, "batch_size": len(keys),
                         "p": float(self.base[tid]) if fallback else valid[k], "fallback": fallback})
        append_record(self.journal, {"kind": "batch_done", "batch": i, "arm": arm, "rows": rows,
                                     "at": utc_now().isoformat()})
        return rows

    # ------------------------------------------------------------ run
    def run(self) -> dict:
        if self.done.exists():
            raise Stop(0, f"{self.done} exists: nothing to do")
        partial = self._replay()
        self._progress()
        for i, (arm, ids) in enumerate(self.schedule):
            if i in self.finished:
                continue
            self.finished[i] = self._batch(i, arm, ids, partial)
            self._progress()
            self.say(f"batch {len(self.finished)}/{len(self.schedule)} done ({arm}, {len(ids)} tasks)")
        return self._finish()

    def _progress(self) -> None:
        per_arm = {a: {"tasks": 0, "fallback": 0} for a in frozen.ARMS}
        for rows in self.finished.values():
            for r in rows:
                per_arm[r["arm"]]["tasks"] += 1
                per_arm[r["arm"]]["fallback"] += r["fallback"]
        done = len(self.finished)
        mean = (self.stats["wall_ms"] / 1000) / max(self.stats["requests"], 1)
        eta = (len(self.schedule) - done) * mean * 1.1
        write_atomic(self.progress, {
            "pid": os.getpid(), "batches_done": done, "batches_total": len(self.schedule),
            "requests": self.stats["requests"], "limits": self.stats["limits"], "errors": self.stats["errors"],
            "resume_after_utc": self.resume_after, "per_arm": per_arm, "eta_seconds": round(eta),
            "tokens": dict(self.tokens), "updated_utc": utc_now().isoformat()})

    def _finish(self) -> dict:
        arms: dict = {a: {} for a in frozen.ARMS}
        for rows in self.finished.values():
            for r in rows:
                arms[r["arm"]][r["task_id"]] = {k: r[k] for k in ("p", "fallback", "position", "batch", "batch_size")}
        write_atomic(self.predictions, {"config_sha256": self.config_sha, "arms": arms})
        counts = {a: {"tasks": len(v), "fallback": sum(x["fallback"] for x in v.values())} for a, v in arms.items()}
        marker = {"config_sha256": self.config_sha, "config": self.config, "batches": len(self.schedule),
                  "requests": self.stats["requests"], "limits": self.stats["limits"], "errors": self.stats["errors"],
                  "counts": counts, "tokens": dict(self.tokens), "wall_seconds": self.stats["wall_ms"] / 1000,
                  "predictions_file": str(self.predictions), "predictions_sha256": sha256_file(self.predictions),
                  "attempts_sha256": sha256_file(self.journal), "finished_utc": utc_now().isoformat()}
        if self.finish_hook:
            marker.update(self.finish_hook())
        write_atomic(self.done, marker)
        self._progress()
        return marker
