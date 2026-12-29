"""Grouping, batching, retries and resuming for the Kalshi pair labelling.

Copied from ``scripts/labels_v1/labels_common.py`` (label-bakeoff) and cut down to one Claude runner. Unchanged: pairs
sharing a target and first as-of date form a group of at most 4; ``per_call`` counts such groups; the targets take
turns, so a call holds different targets (seed 20261203); a reply that misses pairs is retried once for the groups
concerned (halved if cut off), then the pairs are INVALID; a usage limit is slept out (30 minutes at a time, 72 hours
in all); other errors back off.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np

import claude_cli
from frozen_prompts import build_compact_prompt, parse_compact

SEED = 20261203  # the labels-v1 seed (bake-off)
GROUP_MAX = 4
COMPACT_RULES = 150
RULES_CHARS = 4000
PROMPT_CAP = 100_000  # estimated input tokens of one call
CLI_OVERHEAD = 681  # input tokens the Claude CLI adds to each call
LIMIT_SLEEP, LIMIT_WAIT_MAX = 1800, 72 * 3600
ERRORS_MAX = 12  # consecutive non-limit errors; waits double from 1 to 30 minutes, about 3.5 hours in all
PROMPT_VERSION = "labels-v1"


class Stop(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


# ------------------------------------------------------------------ files
def read_rows(path: str) -> list:
    """JSON lines; a line cut short by a crash is ignored."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def append_rows(path: str, rows: list) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torn = False
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            torn = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if torn else "") + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())


def write_atomic(path: str, obj) -> bool:
    """Replace ``path`` with ``obj`` as JSON; False (not an error) if another program holds the file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.2)
    os.remove(tmp)
    return False


class Lock:
    """One runner at a time. The operating system drops the lock if the process dies."""

    def __init__(self, path: str):
        self.path = path

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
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


def keep_awake() -> None:
    """Ask Windows not to sleep while this process lives (a process request; no power setting is changed)."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


# ------------------------------------------------------------------ text, groups, prompts
def market_text(world, market_id: str, as_of: int) -> dict:
    """What the labeller may see: title, rules, event title, other titles listed by ``as_of``, listing date
    (``scripts/label_bakeoff/sample.py``). No price, volume, outcome, settlement or close time."""
    from implied.data.models import from_ts

    m = world.markets[market_id]
    others = [world.markets[x].title for x in world.index.by_series.get(m.series, [])
              if x != market_id and world.cache.first_ts(x) <= as_of] if m.series else []
    rules = m.rules.strip()
    return {"title": m.title, "rules": rules[:RULES_CHARS], "rules_truncated": len(rules) > RULES_CHARS,
            "event_title": (m.raw or {}).get("event_title", ""), "event_others": sorted(others),
            "open_date": from_ts(world.cache.first_ts(market_id))[:10]}


def ordered_groups(pairs: list, text_of) -> list:
    """Groups in labelling order. ``pairs`` = [(target id, candidate id, first as-of, same event)]."""
    rng = np.random.default_rng(SEED)
    by: dict = {}
    for t, c, a, same in sorted(pairs):
        by.setdefault((t, a), []).append((c, same))
    per_target: dict = {}
    for (t, a), mine in sorted(by.items()):
        mine = [mine[i] for i in rng.permutation(len(mine))]
        for i in range(0, len(mine), GROUP_MAX):
            per_target.setdefault(t, []).append((a, mine[i:i + GROUP_MAX]))
    chosen = sorted(per_target)
    order = [chosen[i] for i in rng.permutation(len(chosen))]
    groups = []
    for r in range(max((len(per_target[t]) for t in order), default=0)):
        for t in order:
            if r < len(per_target[t]):
                a, mine = per_target[t][r]
                key = f"T{len(groups):05d}"
                groups.append({"key": key, "target_id": t, "as_of": a, "text": text_of(t, a), "pairs": [
                    {"pair_id": f"{key}-C{j}", "candidate_id": c, "same_event": same, "pos": j,
                     "text": text_of(c, a)} for j, (c, same) in enumerate(mine, start=1)]})
    return groups


def short_rules(text: dict) -> dict:
    long = len(text["rules"]) > COMPACT_RULES
    return {**text, "rules": text["rules"][:COMPACT_RULES], "rules_truncated": long or bool(text.get("rules_truncated"))}


def prompt_of(groups: list) -> str:
    """The frozen compact prompt: the rubric word for word, rules cut to 150 characters."""
    targets = [{"key": g["key"], "text": short_rules(g["text"])} for g in groups]
    by = {g["key"]: [{**p, "text": short_rules(p["text"])} for p in g["pairs"]] for g in groups}
    return build_compact_prompt(targets, by)


def estimate(prompt: str, ratio: float) -> float:
    return len(prompt) * ratio + CLI_OVERHEAD


def next_batch(pending: list, per_call: int, ratio: float) -> list:
    """The next ``per_call`` groups, fewer if the estimated prompt would reach the cap."""
    batch = pending[:per_call]
    while len(batch) > 1 and estimate(prompt_of(batch), ratio) >= PROMPT_CAP:
        batch = batch[:-1]
    return batch


# ------------------------------------------------------------------ the engine
@dataclass
class Job:
    tag: str
    variant: str
    groups: list
    labels: str  # output file (JSON lines)
    attempts: str  # attempt log (JSON lines)
    progress: str  # progress file
    per_call: int
    effort: str | None
    ratio: float
    model: str = claude_cli.MODEL


class Engine:
    def __init__(self, job: Job, call_fn=None, sleep=time.sleep, say=None):
        self.job, self.sleep = job, sleep
        self.call_fn = call_fn or (lambda prompt, cwd: claude_cli.call_claude(job.model, job.effort, prompt, cwd))
        self.say = say or (lambda s: print(s, flush=True))
        self.cwd = tempfile.mkdtemp(prefix="kalshi_labels_")
        self.waited, self.errors, self.calls = 0, 0, 0
        self.state: dict = {}

    def progress(self, **changes) -> None:
        self.state.update(changes)
        write_atomic(self.job.progress, {
            "runner": "kalshi-haiku", **self.state, "calls_this_start": self.calls,
            "limit_wait_hours": round(self.waited / 3600, 2), "pid": os.getpid(),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def attempt(self, groups: list, number: int) -> dict:
        """One answered call. Usage limits are slept out; other errors back off; every try is logged."""
        job = self.job
        prompt = prompt_of(groups)
        keys = [[g["target_id"], p["candidate_id"], p["pair_id"]] for g in groups for p in g["pairs"]]
        while True:
            rec = self.call_fn(prompt, self.cwd)
            self.calls += 1
            rec.update(tag=job.tag, variant=job.variant, model=job.model, effort=job.effort or "default",
                       attempt=number, groups=len(groups), pairs=len(keys), keys=keys, prompt_chars=len(prompt),
                       at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            if rec["status"] == "reply":
                rec["labels"], rec["counts"] = parse_compact(rec["reply"], [k[2] for k in keys])
            append_rows(job.attempts, [rec])
            status = rec["status"]
            if status == "reply":
                self.errors = 0
                return rec
            message = str(rec.get("message", ""))[-300:].replace("\n", " ")
            if status == "wrong-model":
                raise Stop(3, message)
            if status == "limit":
                if self.waited >= LIMIT_WAIT_MAX:
                    raise Stop(10, f"usage limit: waited {self.waited / 3600:.0f} h in all. Last message: {message}")
                self.waited += LIMIT_SLEEP
                until = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + LIMIT_SLEEP))
                self.say(f"USAGE LIMIT; sleeping until {until} ({message})")
                self.progress(status=f"waiting for the usage limit until {until}")
                self.sleep(LIMIT_SLEEP)
                continue
            self.errors += 1
            if self.errors >= ERRORS_MAX:
                raise Stop(2, f"{self.errors} errors in a row. Last: {message}")
            wait = min(60 * 2 ** (self.errors - 1), LIMIT_SLEEP)
            self.say(f"error {self.errors}/{ERRORS_MAX}, retrying in {wait // 60} min: {message}")
            self.progress(status=f"error, retrying: {message}")
            self.sleep(wait)

    def run(self, max_calls: int | None = None) -> int:
        """Label every pair of the job not yet in its output file. Returns how many pairs are still unlabelled."""
        job = self.job
        everything = {(g["target_id"], p["candidate_id"]) for g in job.groups for p in g["pairs"]}
        rows = [r for r in read_rows(job.labels) if (r["target_id"], r["candidate_id"]) in everything]
        done = {(r["target_id"], r["candidate_id"]) for r in rows}
        invalid = sum(r["label"] == "INVALID" for r in rows)
        pending = []
        for g in job.groups:
            left = [p for p in g["pairs"] if (g["target_id"], p["candidate_id"]) not in done]
            if left:
                pending.append({**g, "pairs": left})
        total = len(everything)
        clock = {"pairs": 0, "seconds": 0.0, "tokens": 0, "token_pairs": 0}
        self.say(f"[{job.tag}] {len(done):,}/{total:,} pairs done, {total - len(done):,} to do")
        self.progress(status="running", job=job.tag, variant=job.variant, model=job.model, pairs_done=len(done),
                      pairs_total=total, invalid=invalid)
        batches = 0
        while pending and (max_calls is None or batches < max_calls):
            batch = next_batch(pending, job.per_call, job.ratio)
            pending = pending[len(batch):]
            batches += 1
            queue, number = [batch], 1
            while queue:
                part = queue.pop(0)
                rec = self.attempt(part, number)
                new, still = [], []
                for g in part:
                    left = []
                    for p in g["pairs"]:
                        key = (g["target_id"], p["candidate_id"])
                        if key in done:
                            continue
                        got = rec["labels"].get(p["pair_id"])
                        if got:
                            done.add(key)
                            new.append(self.row(g, p, got))
                        else:
                            left.append(p)
                    if left:
                        still.append(g)
                if number == 1:
                    if still:  # retry once: only the groups that lack an answer, halved if the reply was cut off
                        half = (len(still) + 1) // 2 if claude_cli.cut_off(rec) and len(still) > 1 else len(still)
                        queue = [still[:half], still[half:]] if half < len(still) else [still]
                        number = 2
                else:
                    for g in still:
                        for p in g["pairs"]:
                            key = (g["target_id"], p["candidate_id"])
                            if key not in done:
                                done.add(key)
                                invalid += 1
                                new.append(self.row(g, p, {"label": "INVALID", "strength": None}))
                append_rows(job.labels, new)
                self.report(rec, len(new), total, len(done), invalid, clock)
        return total - len(done)

    def row(self, g: dict, p: dict, got: dict) -> dict:
        from implied.data.models import from_ts

        return {"target_id": g["target_id"], "candidate_id": p["candidate_id"], "label": got["label"],
                "strength": got.get("strength"), "variant": self.job.variant, "model": self.job.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "as_of": from_ts(g["as_of"])[:10],
                "pair_id": p["pair_id"], "prompt_version": PROMPT_VERSION}

    def report(self, rec: dict, new: int, total: int, done: int, invalid: int, clock: dict) -> None:
        clock["pairs"] += new
        clock["seconds"] += rec.get("wall_s") or 0
        t = claude_cli.tokens_of(rec)
        if t:
            clock["tokens"] += t["input"] + t["output"]
            clock["token_pairs"] += rec["pairs"]
        pace = clock["seconds"] / clock["pairs"] if clock["pairs"] else None
        eta = None if pace is None else (total - done) * pace / 3600
        per_pair = clock["tokens"] / clock["token_pairs"] if clock["token_pairs"] else None
        c = rec["counts"]
        used = f"in {t['input']:,} out {t['output']:,} think {t['thinking']:,}" if t else "no token report"
        self.say(f"[{self.job.tag}] try {rec['attempt']} {rec['pairs']} pairs {rec.get('wall_s')}s {used} "
                 f"miss/dup/bad {c['missing']}/{c['duplicated']}/{c['invalid']} | done {done:,}/{total:,} "
                 f"invalid {invalid} ETA " + ("?" if eta is None else f"{eta:.1f} h"))
        self.progress(status="running", pairs_done=done, pairs_total=total, invalid=invalid,
                      eta_hours=None if eta is None else round(eta, 2),
                      seconds_per_pair=None if pace is None else round(pace, 3),
                      tokens_per_pair=None if per_pair is None else round(per_pair))
