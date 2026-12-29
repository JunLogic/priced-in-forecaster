"""The batch engine both runners share: one question per run, a hard cap on runs, and nothing lost in a crash.

The operational pattern is the repo's headless one (``implied.confirm.runner``, ``scripts/kalshi_confirm``): an OS lock per
batch, an append-only attempt journal, a 30-minute sleep on a usage limit (the same call is then repeated and does not use
the re-ask), resume by rerunning, a done marker. Journal and atomic-write helpers come from ``implied.confirm.runner``; the
lock is ``scripts/kalshi_confirm/labels/label_engine.Lock``.

Layout (``<root>`` is ``runs/method``):

    <root>/usage.csv                 one row per invocation
    <root>/chain/records.jsonl       hash chain, one ``record`` entry per stored record
    <root>/<batch>/batch.json        configuration (a resume must match it)
    <root>/<batch>/attempts.jsonl    journal: start/result of every invocation; the run counter is replayed from it
    <root>/<batch>/counter.json, progress.json, done.json, runner.lock
    <root>/<batch>/records.jsonl     every schema-valid record (``status.json`` says whether L1 passed)
    <root>/<batch>/<task>/           prompt.txt command.json kalshi_run.json task.json transcript.jsonl tool_log.jsonl
                                     retrieval_log.jsonl kalshi_calls.jsonl record.json status.json scratch/

A **run** is one invocation of the agent. A repair re-ask and a retried error are runs too. Only an invocation the usage
limit refused before the model did anything is not counted.
"""

from __future__ import annotations

import csv
import json
import os
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from ...confirm.runner import append_record, read_records, sha256_bytes, write_atomic
from ..bank.tasks import FORECAST
from .. import seal
from ..chain import Chain
from ..l1 import check_records
from ..provenance import fill_base_rate, n_in_texts, texts_from_calls, tool_outputs_for_run
from ..schema import ForecastRecord, record_to_dict
from ..version import METHOD_VERSION
from . import RUNNER_VERSION
from .check_record import TASK_FILE
from .prompts import (REPO, build_prompt, extract_json, finalise, record_id_for, repair_prompt, safe_name, sha256_text,
                      skill_text, task_mismatches)
from .denylist import load as load_denylist
from .transcript import RUNNER_LOG

__all__ = ["DEFAULT_ROOT", "DEFAULT_MAX_RUNS", "LIMIT_SLEEP_S", "Stop", "Lock", "RunDir", "Backend", "BatchRunner", "outcome_rates"]

DEFAULT_ROOT = REPO / "runs" / "method"
DEFAULT_MAX_RUNS = 30
LIMIT_SLEEP_S = 1800
MAX_LIMIT_SLEEPS = 48  # 24 hours of consecutive sleeps, then stop (resume later)
ERROR_RETRIES = 1  # invocations that died without an answer are repeated once per task
# M3-S3: the longest time from a task's as_of to the start of its run. Search is live: a task run days after its as_of
# (a resume after a usage limit) reads news and prices the no-change baseline does not have. 12 h lets a batch sleep off a
# daily usage limit and resume the same day, but not run tomorrow on today's bank. 0 or None = no limit.
# D-88.4 / FX2-S4 (runner-v0.7): per mode. hidden_price and stale_anchor score the price AT as_of, so every hour of lag lets
# a search or a fetched page see post-as_of news: 2 h. forecast (and anything else): 12 h. --max-age-h N overrides all modes.
DEFAULT_MAX_AGE_H = {"hidden_price": 2.0, "stale_anchor": 2.0, "forecast": 12.0}
OTHER_MAX_AGE_H = 12.0
STALE_POLICIES = ("refuse", "flag")
MAX_ERRORS_IN_A_ROW = 3  # M3-S6: unexpected exceptions in consecutive tasks before the batch stops
LOCAL_FIELDS = ("done_reasons", "loop_warnings", "nudged")  # only the local runner reports these
USAGE_FIELDS = ("batch", "task_id", "model", "mode", "started_at", "wall_s", "num_turns", "status")


class Stop(Exception):
    """End the batch process. Codes: 1 gave up after limits, 2 usage, 3 other configuration, 4 locked, 5 run cap,
    6 three runner errors in a row, 7 the model server is down (nothing is lost: start it and rerun with --resume)."""

    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


def utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Lock:
    """One runner per batch; the operating system drops the lock if the process dies (label_engine.Lock)."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a+")
        self.f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            raise Stop(4, f"another runner holds {self.path}")
        return self

    def __exit__(self, *exc):
        self.f.close()
        return False


class RunDir:
    """The files of one task's run."""

    def __init__(self, batch_dir: Path, task: dict):
        self.task = task
        self.path = seal.run_folder(Path(batch_dir), task) / safe_name(task["task_id"])  # WS-7b: confirm -> sealed store
        self.scratch = self.path / "scratch"
        self.output = self.scratch / "record.json"
        for name, file in (("prompt", "prompt.txt"), ("command", "command.json"), ("transcript", "transcript.jsonl"),
                           ("tool_log", "tool_log.jsonl"), ("retrieval_log", "retrieval_log.jsonl"),
                           ("record", "record.json"), ("status", "status.json"), ("run_file", "kalshi_run.json"),
                           ("kalshi_log", "kalshi_calls.jsonl"), ("stderr", "stderr.txt"), ("task_file", TASK_FILE), ("tools_server_log", RUNNER_LOG)):
            setattr(self, name, self.path / file)

    def read_status(self) -> dict:
        try:
            return json.loads(self.status.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def set_aside(self) -> None:
        """Move the files of an unfinished attempt into ``aborted_<k>/`` (nothing is deleted)."""
        if not self.path.exists():
            return
        items = [p for p in self.path.iterdir() if not p.name.startswith("aborted_")]
        if not items:
            return
        k = 1 + sum(1 for p in self.path.iterdir() if p.name.startswith("aborted_"))
        dest = self.path / f"aborted_{k}"
        dest.mkdir()
        for p in items:
            p.rename(dest / p.name)


class Backend:
    """What a runner supplies. ``invoke`` runs the agent once and appends to ``rd.transcript``; it returns a dict with
    ``status`` (ok | max_turns | timeout | limit | error | loop | step_cap | server_down), ``num_turns``, ``wall_s``, ``model`` (attested)
    and anything else worth keeping in the journal. ``logs`` returns (tool log, retrieval log, last text)."""

    runner_id: str
    model: str

    def config(self) -> dict:
        raise NotImplementedError

    def record_note(self) -> dict:
        """Settings that belong in the record's own log (``log.tool_calls[0]``, next to the hashes)."""
        return {}

    def run_file_extra(self) -> dict:
        """Settings the run's tools read from the run file (news search source and index)."""
        return {}

    def output_path(self, rd: RunDir) -> str:
        return "record.json (in your current directory)"  # no absolute path: the prompt never names the repo or a bank

    def tools_section(self, task: dict) -> str:
        raise NotImplementedError

    def command(self, rd: RunDir) -> dict:
        raise NotImplementedError

    def preflight(self) -> Optional[str]:
        """Why no run can start now (None = it can). Asked once, before the batch."""
        return None

    def invoke(self, rd: RunDir, prompt: str) -> dict:
        raise NotImplementedError

    def logs(self, rd: RunDir) -> tuple[list, list, str]:
        raise NotImplementedError


class BatchRunner:
    def __init__(self, backend: Backend, batch: str, *, root=None, max_runs: int = DEFAULT_MAX_RUNS, workers: int = 1,
                 resume: bool = False, chain_path=None, skill: Optional[str] = None, sleep: Callable = time.sleep,
                 say: Callable = print, limit_sleep: float = LIMIT_SLEEP_S, repair: bool = True,
                 max_age_h="default", stale: str = "refuse", clock: Callable = time.time):
        if safe_name(batch) != batch:
            raise Stop(2, f"batch name {batch!r} is not a plain folder name")
        self.b, self.batch, self.root = backend, batch, Path(root or DEFAULT_ROOT).resolve()
        self.dir = self.root / batch
        self.max_runs, self.workers, self.resume = int(max_runs), max(1, min(int(workers), 3)), resume
        self.chain = Chain(chain_path or self.root / "chain" / "records.jsonl")
        self.explicit_chain = chain_path is not None
        self.sealed = False
        self.skill = skill or skill_text()
        self.sleep, self.say, self.limit_sleep, self.repair = sleep, say, limit_sleep, repair
        self.mutex = threading.RLock()
        self.used = self.limits = 0
        self.limit_until = 0.0
        self.stopping: Optional[Stop] = None
        self.outcomes: dict = {}
        if stale not in STALE_POLICIES:
            raise Stop(2, f"stale policy {stale!r}: use one of {', '.join(STALE_POLICIES)}")
        if max_age_h == "default":  # read when the runner is made, so a test can switch the limit off for its fixed dates
            max_age_h = DEFAULT_MAX_AGE_H
        self.max_age_h = dict(max_age_h) if isinstance(max_age_h, dict) else (float(max_age_h) if max_age_h else None)
        self.stale, self.clock = stale, clock
        self.errors_in_a_row = 0
        self.unstarted: set = set()  # task ids that have not had their first run in this process

    # ------------------------------------------------------------ prompt and setup (also used by --dry-run)
    def select_stream(self, tasks: list[dict], *, dry_run: bool = False) -> None:
        streams = {seal.is_confirm(task) for task in tasks}
        if streams == {False, True}:
            raise Stop(2, 'submit explore and confirm tasks in separate batches')
        self.sealed = streams == {True}
        if not self.sealed:
            return
        cfg = seal.load_config()
        private_root = seal.sealed_root(cfg).resolve()
        self.root = private_root / 'runs'
        self.dir = self.root / self.batch
        if self.explicit_chain and not self.chain.path.resolve().is_relative_to(private_root):
            raise Stop(2, 'confirm chain must stay inside the sealed store')
        if not self.explicit_chain:
            self.chain = Chain(self.root / 'chain' / 'records.jsonl')
        if not dry_run:
            seal._ensure_store(cfg)
            self.say = lambda message: None

    def prompt_for(self, task: dict) -> str:
        rd = RunDir(self.dir, task)
        return build_prompt(task, self.b.runner_id, self.b.model, self.b.output_path(rd), self.b.tools_section(task),
                            self.skill)

    def run_file(self, rd: RunDir) -> dict:
        t = rd.task
        deny = t["mode"] != FORECAST
        return {"task_id": t["task_id"], "mode": t["mode"], "as_of": t["as_of"], "as_of_ts": t["as_of_ts"],
                "denied_tickers": t["denied_tickers"], "denied_events": [t["event_ticker"]] if deny else [],
                "log_path": str(rd.kalshi_log), "cache_dir": str(self.root / "cache"), "event_ticker": t.get("event_ticker"),
                "tools_log_path": str(rd.tools_server_log), **self.b.run_file_extra()}

    def config(self) -> dict:
        return {"runner_version": RUNNER_VERSION, "method_version": METHOD_VERSION, "runner_id": self.b.runner_id,
                "model": self.b.model, "skill_sha256": sha256_text(self.skill),
                "denylist_version": load_denylist()["version"], **self.b.config()}

    # ------------------------------------------------------------ journal and counter
    def _replay(self) -> None:
        cfg, journal = self.config(), self.dir / "attempts.jsonl"
        rows = read_records(journal)
        if rows and not self.resume:
            raise Stop(2, f"batch {self.batch!r} exists in {self.dir}: pass --resume to continue it, or use a new name")
        sha = sha256_bytes(json.dumps(cfg, sort_keys=True).encode())
        if not rows:
            append_record(journal, {"kind": "header", "at": utc_iso(), "config_sha256": sha, "config": cfg})
            write_atomic(self.dir / "batch.json", {"batch": self.batch, "created_at": utc_iso(), "config": cfg,
                                                   "config_sha256": sha})
            return
        if rows[0].get("config_sha256") != sha:
            old = rows[0].get("config") or {}
            diff = sorted(k for k in {*cfg, *old} if cfg.get(k) != old.get(k))
            raise Stop(3, f"batch {self.batch!r} was started with another configuration (differs in {diff}); use a new name")
        self.used = sum(r.get("kind") == "start" for r in rows) - sum(r.get("kind") == "result" and r.get("not_counted", False)
                                                                      for r in rows)
        self.limits = sum(r.get("kind") == "result" and r.get("status") == "limit" for r in rows)

    def _save_counter(self) -> None:
        write_atomic(self.dir / "counter.json", {"batch": self.batch, "runs_used": self.used, "max_runs": self.max_runs,
                                                 "limit_hits": self.limits, "updated_at": utc_iso()})

    def _claim_repeat(self, tid: str) -> bool:
        """May this task run again after a fault? Not when the runs left are exactly what the waiting tasks need: one fault
        would then leave a batch unfinished that can still finish (RR7-S1). The run is set aside for it until it starts. A cap
        that is too small for the tasks anyway stops the batch as before, and a resume with a larger one goes on."""
        with self.mutex:
            if self.used + len(self.unstarted) == self.max_runs:
                return False
            self.unstarted.add(tid)
            return True

    def _take_run(self, tid: str) -> int:
        with self.mutex:
            self.unstarted.discard(tid)
            if self.used >= self.max_runs:
                raise Stop(5, f"run cap reached: {self.used} of {self.max_runs} runs used in batch {self.batch!r}")
            self.used += 1
            self._save_counter()
            return self.used

    def _usage(self, task: dict, started: str, res: dict) -> None:
        path = self.root / "usage.csv"
        with self.mutex:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            with open(path, "a", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                if new:
                    w.writerow(USAGE_FIELDS)
                w.writerow([self.batch, task["task_id"], res.get("model") or self.b.model, task["mode"], started,
                            round(res.get("wall_s") or 0, 1), res.get("num_turns"), res["status"]])

    # ------------------------------------------------------------ one task
    def _wait_for_limit(self) -> None:
        while not self.stopping and (left := self.limit_until - time.time()) > 0:
            self.sleep(min(left, 60) if self.sleep is time.sleep else left)

    def _invoke(self, rd: RunDir, prompt: str, purpose: str) -> dict:
        """One counted invocation, journalled before and after. Sleeps out usage limits (the call is then repeated)."""
        sleeps = 0
        while True:
            self._wait_for_limit()
            if self.stopping:
                raise self.stopping
            tid = rd.task["task_id"]
            n, started = self._take_run(tid), utc_iso()
            with self.mutex:
                append_record(self.dir / "attempts.jsonl", {"kind": "start", "run": n, "task_id": tid, "purpose": purpose,
                                                            "at": started, "prompt_sha256": sha256_text(prompt)})
            append_record(rd.transcript, {"type": "runner", "event": "invocation", "run": n, "purpose": purpose,
                                          "at": started, "prompt_sha256": sha256_text(prompt)})
            self.say(f"[{started}] run {n}/{self.max_runs} {purpose}: {tid}")
            res = self.b.invoke(rd, prompt)
            down = res["status"] == "server_down"
            free = down or (res["status"] == "limit" and not res.get("assistant_turns"))
            with self.mutex:
                if free:
                    self.used -= 1
                    res["not_counted"] = True
                self.limits += res["status"] == "limit"
                append_record(self.dir / "attempts.jsonl", {"kind": "result", "run": n, "task_id": tid, "purpose": purpose,
                                                            "at": utc_iso(), **res})
                self._save_counter()
            self._usage(rd.task, started, res)
            self.say(f"[{utc_iso()}] run {n} -> {res['status']} ({round(res.get('wall_s') or 0)}s, {res.get('num_turns')} turns)")
            if down:  # 20 Dec 2026: else every task left ends as no_record, is never repeated and eats the run cap
                self.stopping = Stop(7, f"{res['error']}: stopped; start the server and rerun with --resume")
                raise self.stopping
            if res["status"] != "limit":
                return res
            sleeps += 1
            if sleeps > MAX_LIMIT_SLEEPS:
                self.stopping = Stop(1, "usage limit for a day: stopped; rerun with --resume")
                raise self.stopping
            self.limit_until = time.time() + self.limit_sleep
            self.say(f"usage limit: sleeping {self.limit_sleep / 60:.0f} minutes, then the same task again")
            if purpose == "forecast":
                rd.set_aside()
                self._prepare(rd, prompt)

    def _prepare(self, rd: RunDir, prompt: str) -> None:
        rd.scratch.mkdir(parents=True, exist_ok=True)
        rd.prompt.write_text(prompt, encoding="utf-8", newline="\n")
        write_atomic(rd.run_file, self.run_file(rd))
        write_atomic(rd.task_file, rd.task)  # for the agent's own check-record: the same L1 as ``_judge``
        write_atomic(rd.command, self.b.command(rd))
        write_atomic(rd.status, {"state": "running", "task_id": rd.task["task_id"], "pid": os.getpid(),
                                 "started_at": utc_iso()})

    def _judge(self, rd: RunDir, res: dict, started: str, prompt: str) -> dict:
        """Read the agent's record, fill the runner-owned fields, run the schema and L1."""
        tools, pages, last = _utf8(self.b.logs(rd))
        for path, rows in ((rd.tool_log, tools), (rd.retrieval_log, pages)):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        raw_text = rd.output.read_text(encoding="utf-8-sig", errors="replace") if rd.output.exists() else None
        out = {"tools": tools, "pages": pages, "last": last, "raw_text": raw_text, "record": None, "l1": None, "notes": {}}
        raw = _utf8(extract_json(raw_text) if raw_text is not None else extract_json(last) if "base_rate" in (last or "") else None)
        if raw is None:
            return {**out, "outcome": "no_record", "problem": "there is no JSON record at output_path" if raw_text is None
                    else "the file at output_path does not parse as one JSON object"}
        outputs = tool_outputs_for_run(rd.path) or []  # D-87.5: the base rate's n must be in one of these
        fill = fill_base_rate(raw, rd.task["mode"], outputs)  # D-88.2: n, k, rate, query come from the logged answer
        setup = {"batch": self.batch, "task_id": rd.task["task_id"], "skill_sha256": sha256_text(self.skill),
                 "prompt_sha256": sha256_text(prompt), "denylist_version": load_denylist()["version"],
                 "command_sha256": sha256_bytes(rd.command.read_bytes()), **self.age(rd.task, started),
                 **self.b.record_note()}
        rec, notes = finalise(raw, rd.task, runner_id=self.b.runner_id, model=res.get("model") or self.b.model, setup=setup,
                              tool_log=tools, retrieval_log=pages, started_at=started, finished_at=utc_iso(),
                              transcript_path=rd.transcript.relative_to(self.root).as_posix())
        notes = {**notes, **fill}
        rep = check_records([rec], tasks={rd.task["task_id"]: rd.task}, outputs={rec.get("record_id"): outputs})["records"][0]
        failed = {k: v["detail"] for k, v in rep["checks"].items() if not v["ok"]}
        out.update(record=rec, l1=rep, notes=notes)
        if task_mismatches(rec, rd.task, self.b.runner_id):  # cannot happen after finalise; a stored record must match its task
            raise RuntimeError(f"{rd.task['task_id']}: the record does not belong to its task")
        if "schema" in failed:
            return {**out, "outcome": "schema_fail", "problem": f"schema: {failed['schema']}"}
        if failed:
            return {**out, "outcome": "l1_fail", "problem": "; ".join(f"{k}: {v}" for k, v in failed.items())}
        return {**out, "outcome": "valid", "problem": None}

    def _one(self, task: dict) -> str:
        rd = RunDir(self.dir, task)
        if rd.read_status().get("state") == "done":
            return rd.read_status()["outcome"]
        prompt, started = self.prompt_for(task), utc_iso(self.clock())
        if self._recover(rd):
            return rd.read_status()["outcome"]
        age = self.age(task, started)
        if age["as_of_stale"] and self.stale == "refuse":
            return self._refuse_stale(rd, age, started)
        rd.set_aside()
        self._prepare(rd, prompt)
        runs, errors, ask, purpose = [], 0, prompt, "forecast"
        while True:
            res = self._invoke(rd, ask, purpose)
            runs.append(res)
            j = self._judge(rd, res, started, prompt)
            if res.get("no_server"):                     # RR6-S1: a machine fault, not a failed record of the arm
                j = {**j, "outcome": "no_record", "record": None, "l1": None, "problem": res["error"]}
            if j["outcome"] == "valid":
                break
            if res["status"] == "error" and j["outcome"] == "no_record" and errors < ERROR_RETRIES and purpose == "forecast":
                if not self._claim_repeat(rd.task["task_id"]):
                    j["problem"] = f"{j['problem']} (not repeated: the runs left under the cap belong to other tasks)"
                    break
                errors += 1
                self.sleep(30)
                if res.get("no_server"):                 # the answer it wrote without its tools must not be read again
                    rd.set_aside()
                    self._prepare(rd, prompt)
                continue
            if purpose == "repair" or not self.repair:
                break
            if self.used >= self.max_runs:
                j["problem"] = f"{j['problem']} (no repair: the run cap is reached)"
                break
            purpose = "repair"
            ask = repair_prompt(prompt, j["problem"], j["raw_text"], list(dict.fromkeys(p["url"] for p in j["pages"])),
                                j["last"])
            (rd.path / "prompt_repair.txt").write_text(ask, encoding="utf-8", newline="\n")
        return self._store(rd, j, runs, started)

    def _recover(self, rd: RunDir) -> bool:
        """A crash after the record was stored but before the status was: finish the status, do not run again."""
        rid = record_id_for(rd.task, self.b.runner_id)
        for r in read_records(self.dir / "records.jsonl"):
            if r.get("record_id") == rid and not task_mismatches(r, rd.task, self.b.runner_id):
                rep = check_records([r], tasks={rd.task["task_id"]: rd.task},
                                    outputs={rid: tool_outputs_for_run(rd.path) or []})["records"][0]
                write_atomic(rd.status, {"state": "done", "outcome": "valid" if rep["pass"] else "l1_fail", "l1_pass": rep["pass"],
                                         "task_id": rd.task["task_id"], "recovered": True, "finished_at": utc_iso()})
                return True
        return False

    def age(self, task: dict, started: str) -> dict:
        """The time from the task's as_of to the start of its run (M3-S3), as stored in the record (``runner:setup``),
        the status and the attempt journal."""
        t0 = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
        lag = int(t0 - int(task["as_of_ts"]))
        limit = self.max_age_for(task["mode"])
        stale = limit is not None and lag > limit * 3600
        return {"as_of_lag_s": lag, "max_age_h": limit, "as_of_stale": bool(stale),
                "stale_policy": self.stale if stale else None}

    def max_age_for(self, mode: str) -> Optional[float]:
        """The age limit of a task of this mode, hours (None = no limit): per mode by default, one number if overridden."""
        if isinstance(self.max_age_h, dict):
            return self.max_age_h.get(mode, OTHER_MAX_AGE_H)
        return self.max_age_h

    def _refuse_stale(self, rd: RunDir, age: dict, started: str) -> str:
        """No model call: the task's as_of is older than the limit. State ``refused`` (not ``done``): it stays out of the
        rates, and a resume refuses it again without a model call (it only gets older)."""
        rd.path.mkdir(parents=True, exist_ok=True)
        problem = (f"as_of {rd.task['as_of']} is {age['as_of_lag_s'] / 3600:.1f} h before the run, over the limit of "
                   f"{age['max_age_h']:g} h (--max-age-h, --stale flag)")
        write_atomic(rd.status, {"state": "refused", "outcome": "stale_as_of", "problem": problem, "task_id": rd.task["task_id"],
                                 "mode": rd.task["mode"], "l1_pass": False, "runs": [], "started_at": started,
                                 "finished_at": utc_iso(), **age})
        with self.mutex:
            append_record(self.dir / "attempts.jsonl", {"kind": "task_done", "task_id": rd.task["task_id"],
                                                        "outcome": "stale_as_of", **age, "at": utc_iso()})
        self.say(f"{rd.task['task_id']}: refused, {problem}")
        return "stale_as_of"

    def _store(self, rd: RunDir, j: dict, runs: list, started: str) -> str:
        rec = j["record"]
        if j["outcome"] in ("valid", "l1_fail"):
            rec = record_to_dict(ForecastRecord.model_validate(rec))
            body = json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            with self.mutex:
                e = self.chain.append("record", {"batch": self.batch, "task_id": rd.task["task_id"], "q": rec["q"],
                                                 "mode": rec["mode"], "as_of": rec["as_of"], "model": rec["log"]["model"],
                                                 "l1_pass": j["outcome"] == "valid", "record_sha256": sha256_text(body)},
                                      key=rec["record_id"])
                rec["chain"] = {"prev_hash": e["prev_hash"], "hash": e["row_hash"]}
                write_atomic(rd.record, rec)
                append_record(self.dir / "records.jsonl", rec)
        elif rec is not None:
            write_atomic(rd.path / "record_invalid.json", rec)
        calls = read_records(rd.kalshi_log)
        status = {"state": "done", "outcome": j["outcome"], "problem": j["problem"], "task_id": rd.task["task_id"],
                  "mode": rd.task["mode"], "record_id": record_id_for(rd.task, self.b.runner_id),
                  "q": rec.get("q") if rec else None, "l1_pass": j["outcome"] == "valid",
                  "l1_checks": {k: v["ok"] for k, v in (j["l1"] or {}).get("checks", {}).items()},
                  "l1_warnings": [f"{w['check']}: {w['detail']}" for w in (j["l1"] or {}).get("warnings", [])],
                  "runs": [{k: r.get(k) for k in ("status", "num_turns", "wall_s", "model", "cost_usd_cli", "tokens",
                                                  "permission_denials", "error", *(x for x in LOCAL_FIELDS if x in r))}
                           for r in runs],
                  "tool_counts": _counts(c["tool"] for c in j["tools"]),
                  "log_mismatches": sum(bool(c.get("log_mismatch")) for c in j["tools"]),  # the log or the transcript was changed (RR7-N3)
                  "pages_fetched": sum(p["via"] == "WebFetch" and p["status"] == "ok" for p in j["pages"]),
                  "pages_listed": sum(p["status"] == "listed" for p in j["pages"]),
                  "denied_domain_urls": sorted({f"{p['via']}:{p['denied_domain']}" for p in j["pages"] if p["denied_domain"]}),
                  "kalshi_calls": len(calls), "kalshi_refused": sum(c.get("status") == "refused" for c in calls),
                  **j["notes"], "base_rate_n_in_results": base_rate_n_seen(rec, j["tools"]), **self.age(rd.task, started),
                  "started_at": started, "finished_at": utc_iso()}
        write_atomic(rd.status, status)
        with self.mutex:
            append_record(self.dir / "attempts.jsonl", {"kind": "task_done", "task_id": rd.task["task_id"],
                                                        "outcome": j["outcome"], "at": utc_iso()})
        return j["outcome"]

    # ------------------------------------------------------------ the batch
    def rates(self, tasks: list[dict]) -> dict:
        return outcome_rates([s for s in (RunDir(self.dir, t).read_status() for t in tasks) if s.get("state") == "done"])

    def _guarded(self, task: dict) -> None:
        if self.stopping:
            return
        try:
            outcome = self._one(task)
        except Stop as e:
            with self.mutex:
                self.stopping = self.stopping or e
            return
        except Exception as e:  # M3-S6: one odd task must not end the batch; three in a row do
            outcome = self._runner_error(task, e)
        with self.mutex:
            self.unstarted.discard(task["task_id"])
            self.errors_in_a_row = self.errors_in_a_row + 1 if outcome == "runner_error" else 0
            self.outcomes[task["task_id"]] = outcome
            self._progress()
            if self.errors_in_a_row >= MAX_ERRORS_IN_A_ROW and not self.stopping:
                self.stopping = Stop(6, f"{self.errors_in_a_row} tasks in a row ended in a runner error; see their status.json")

    def _runner_error(self, task: dict, e: Exception) -> str:
        import traceback
        rd = RunDir(self.dir, task)
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-4000:]
        try:
            rd.path.mkdir(parents=True, exist_ok=True)
            write_atomic(rd.status, {"state": "error", "outcome": "runner_error", "problem": f"{type(e).__name__}: {e}"[:500],
                                     "traceback": tb, "task_id": task["task_id"], "mode": task.get("mode"),
                                     "l1_pass": False, "runs": [], "finished_at": utc_iso()})
            with self.mutex:
                append_record(self.dir / "attempts.jsonl", {"kind": "task_done", "task_id": task["task_id"],
                                                            "outcome": "runner_error", "at": utc_iso()})
        except Exception:  # the error report itself must not end the batch
            pass
        self.say(f"{task['task_id']}: runner error {type(e).__name__}: {str(e)[:200]}")
        return "runner_error"

    def _progress(self) -> None:
        write_atomic(self.dir / "progress.json", {"pid": os.getpid(), "tasks_done": len(self.outcomes), "tasks": self.n_tasks,
                                                  "outcomes": _counts(self.outcomes.values()), "runs_used": self.used,
                                                  "max_runs": self.max_runs, "limit_hits": self.limits,
                                                  "updated_at": utc_iso()})

    def run(self, tasks: list[dict]) -> dict:
        """Run every task that is not finished. Returns the summary; raises ``Stop`` (after saving) when it cannot go on."""
        self.select_stream(tasks)
        names = [safe_name(t["task_id"]) for t in tasks]
        if len(set(names)) != len(names):
            raise Stop(2, "two tasks map to the same folder name")
        self.n_tasks = len(tasks)
        self.dir.mkdir(parents=True, exist_ok=True)
        with Lock(self.dir / "runner.lock"):
            self._replay()
            self._save_counter()
            self._progress()
            self.unstarted = {t["task_id"] for t in tasks if RunDir(self.dir, t).read_status().get("state") != "done"}
            if self.workers == 1:
                for t in tasks:
                    self._guarded(t)
            else:
                with ThreadPoolExecutor(self.workers) as ex:
                    for f in [ex.submit(self._guarded, t) for t in tasks]:
                        f.result()
            summary = {"batch": self.batch, "dir": str(self.dir), "tasks": len(tasks), "done": len(self.outcomes),
                       "outcomes": _counts(self.outcomes.values()), "runs_used": self.used, "max_runs": self.max_runs,
                       "limit_hits": self.limits, "records": str(self.dir / "records.jsonl"), "rates": self.rates(tasks),
                       "at": utc_iso()}
            if self.stopping:
                self.say(f"stopped: {self.stopping.reason}")
                write_atomic(self.dir / "progress.json", {**summary, "stopped": self.stopping.reason})
                raise self.stopping
            write_atomic(self.dir / "done.json", summary)
            if self.sealed:
                return {'batch': self.batch, 'sealed': True, 'tasks': len(tasks), 'done': len(self.outcomes)}
            return summary


def _utf8(obj):
    """The same JSON value with each lone surrogate (half an emoji) as "?": UTF-8 cannot store one, and the record must
    not be lost for it (RR7-N2)."""
    return json.loads(json.dumps(obj, ensure_ascii=False).encode("utf-8", "replace"))


def base_rate_n_seen(rec: Optional[dict], tools: list[dict]) -> Optional[bool]:
    """A hint, not a check: does the base rate's ``n`` occur as a number (not as part of a date) in a page, a search result or
    a Kalshi market count of this run (the first characters, as kept in the tool log)? False is how an invented count looks,
    which L1 cannot see; a true count the agent added up itself is False too. None: no record, or n of 1 or less."""
    n = ((rec or {}).get("base_rate") or {}).get("n")
    if not isinstance(n, int) or n <= 1:
        return None
    return n_in_texts(n, texts_from_calls(tools))


def outcome_rates(statuses: list[dict]) -> dict:
    """The smoke counters of one batch, from the ``status.json`` of its finished tasks. Shares are of tasks, 0 to 1. A task's
    wall time is the sum over its runs (repair included)."""
    n = len(statuses)
    if not n:
        return {"n": 0}
    runs = [s.get("runs") or [] for s in statuses]

    def share(hits) -> float:
        return round(sum(map(bool, hits)) / n, 4)

    reasons: dict = {}
    for r in (r for rs in runs for r in rs):
        for k, v in (r.get("done_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + v
    return {"n": n, "valid_record_rate": share(s["outcome"] in ("valid", "l1_fail") for s in statuses),
            "l1_pass_rate": share(s["outcome"] == "valid" for s in statuses),
            "l1_pass_first_ask_rate": share(s["outcome"] == "valid" and len(rs) == 1 for s, rs in zip(statuses, runs)),
            "repair_or_retry_rate": share(len(rs) > 1 for rs in runs),
            "loop_detected_rate": share(any(r["status"] == "loop" or r.get("loop_warnings") for r in rs) for rs in runs),
            "loop_stopped_rate": share(any(r["status"] == "loop" for r in rs) for rs in runs),
            "cap_rate": share(any(r["status"] in ("step_cap", "max_turns") for r in rs) for rs in runs),
            "base_rate_n_unseen_rate": share(s.get("base_rate_n_in_results") is False for s in statuses),
            "log_mismatch_rate": share(s.get("log_mismatches") for s in statuses),
            "unretrieved_source_rate": share(s.get("unretrieved_sources") for s in statuses),
            "no_tool_call_rate": share(not s.get("tool_counts") for s in statuses),
            "error_or_timeout_rate": share(any(r["status"] in ("error", "timeout") for r in rs) for rs in runs),
            "median_wall_s": round(statistics.median(sum(r.get("wall_s") or 0 for r in rs) for rs in runs), 1),
            "median_turns": statistics.median(sum(r.get("num_turns") or 0 for r in rs) for rs in runs),
            "run_statuses": _counts(r["status"] for rs in runs for r in rs), "done_reasons": dict(sorted(reasons.items())),
            "failed_l1_checks": _counts(k for s in statuses for k, ok in (s.get("l1_checks") or {}).items() if not ok)}


def _counts(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))
