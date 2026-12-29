"""Production labelling of train (target, candidate) pairs: what the Haiku and Terra runners share.

* **Universe:** every (target, candidate) pair in a train task's k = 20 context that the rules do not label structural
  (47,522). Only the registered D-32 train task file is read; ``pm.db`` is opened read-only and hash-checked.
* **Leak guard:** exactly the bake-off's. A prompt holds titles, rules, event titles, other titles in each event and the
  listing date, built by ``sample.market_text`` as of the pair's **first** train task. No price or outcome is rendered
  (prices only choose the context, through ``world.View``).
* **Groups:** pairs sharing a target and first as-of date, at most 4 per group, as in the bake-off (one target, 4
  candidates, one date). "N targets per call" means N such groups. The 400 signal-test targets come first; within a
  phase the targets take turns, so a call holds different targets.
* **Writing:** only under ``eval/labels_v1/``, plus the progress and message files in ``E:\\priced-in-pc``. The CLIs run
  in an empty temporary folder, as in the bake-off.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import dataclass

import numpy as np

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SCRIPTS, "label_bakeoff"))
import run_batch  # noqa: E402
import run_haiku_batch as hb  # noqa: E402
from bake_common import OUT, REPO, SEED, check_db, load_train, open_world, read_json  # noqa: E402
from final_analysis import method_metrics  # noqa: E402
from metrics import accepted, final_truth, pc, read_adjudication, table, truth_rows  # noqa: E402
from prompts import build_batch_prompt, build_compact_prompt, parse_batch, parse_compact  # noqa: E402

V1 = os.path.join(REPO, "eval", "labels_v1")
ROOT = r"E:\priced-in-pc"
SIGNAL_TARGETS = 400
UNIVERSE_PAIRS = 47_522
GROUP_MAX = 4
COMPACT_RULES = 150
PROMPT_CAP = 100_000  # estimated input tokens of one call
OUTPUT_GATE = 100_000  # thinking + labels of one call above which a grid variant is dropped
CLI_OVERHEAD = 681  # input tokens the Claude CLI adds to each call
TOKENS_PER_CHAR = hb.TOKENS_PER_CHAR
LIMIT_SLEEP, LIMIT_WAIT_MAX = 1800, 72 * 3600
ERRORS_MAX = 12  # consecutive non-limit errors; waits double from 1 to 30 minutes, about 3.5 hours in all
PROMPT_VERSION = "labels-v1"


class Stop(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


class Gated(Exception):
    """A grid variant whose thinking + labels do not fit."""


class Paths:
    def __init__(self, base: str = V1, root: str = ROOT):
        self.base, self.root = base, root
        self.message = os.path.join(root, "MESSAGE_FOR_ARCHITECTURE_CHAT_labels_v1.md")
        self.signal = os.path.join(base, "signal_targets.json")
        self.pick_log = os.path.join(base, "pick_log.txt")
        self.grid = os.path.join(base, "grid")

    def progress(self, runner: str) -> str:
        return os.path.join(self.root, f"labels_v1_progress_{runner}.json")

    def labels(self, runner: str) -> str:
        return os.path.join(self.base, f"labels_{runner}.jsonl")

    def calls(self, tag: str) -> str:
        return os.path.join(self.base, "calls", f"{tag}.jsonl")

    def lock(self, runner: str) -> str:
        return os.path.join(self.base, f"{runner}.lock")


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


def append_message(paths: Paths, text: str) -> None:
    os.makedirs(os.path.dirname(paths.message), exist_ok=True)
    head = "" if os.path.exists(paths.message) else "# Production labelling run, labels v1 (train pairs only)\n"
    with open(paths.message, "a", encoding="utf-8", newline="\n") as f:
        f.write(head + "\n" + text.rstrip() + "\n")


class Lock:
    """One runner of each kind at a time. The operating system drops the lock if the process dies."""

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
    """Ask Windows not to sleep while this process lives (the screen may still turn off)."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


# ------------------------------------------------------------------ universe and groups
def train_pairs(world, tasks) -> list:
    """[(target id, candidate id, first as-of, same event)] the rules do not label structural."""
    import rules
    from implied.forecaster.tasks import build_context

    first: dict = {}
    for t in sorted(tasks, key=lambda t: (t.as_of, t.task_id)):
        for c in build_context(world, t, k=20).candidates:
            first.setdefault((t.target_id, c.market_id), (t.as_of, c.same_event))
    return [(t, c, a, same) for (t, c), (a, same) in sorted(first.items()) if rules.label(world, t, c, a)[0] is None]


def signal_targets(pairs: list, paths: Paths, n: int = SIGNAL_TARGETS) -> list:
    """The seeded signal-test targets. Both runners come through here, and a stored list must match the draw."""
    targets = sorted({p[0] for p in pairs})
    draw = np.random.default_rng(SEED).choice(len(targets), size=min(n, len(targets)), replace=False)
    chosen = [targets[i] for i in sorted(draw)]
    if not os.path.exists(paths.signal):
        inside = set(chosen)
        write_atomic(paths.signal, {"seed": SEED, "n_targets": len(chosen), "universe_targets": len(targets),
                                    "universe_pairs": len(pairs), "signal_pairs": sum(p[0] in inside for p in pairs),
                                    "target_ids": chosen})
    if read_json(paths.signal)["target_ids"] != chosen:
        raise Stop(3, f"{paths.signal} does not match the seeded draw")
    return chosen


def ordered_groups(pairs: list, signal: list, text_of) -> tuple[list, list]:
    """(signal groups, other groups) in labelling order. ``text_of(market_id, as_of)`` gives a market's text."""
    rng = np.random.default_rng(SEED)
    by: dict = {}
    for t, c, a, same in sorted(pairs):
        by.setdefault((t, a), []).append((c, same))
    per_target: dict = {}
    for (t, a), mine in sorted(by.items()):
        mine = [mine[i] for i in rng.permutation(len(mine))]
        for i in range(0, len(mine), GROUP_MAX):
            per_target.setdefault(t, []).append((a, mine[i:i + GROUP_MAX]))
    inside, phases, index = set(signal), [], 0
    for chosen in (sorted(inside), sorted(set(per_target) - inside)):
        order = [chosen[i] for i in rng.permutation(len(chosen))]
        groups = []
        for r in range(max((len(per_target[t]) for t in order), default=0)):
            for t in order:
                if r < len(per_target[t]):
                    a, mine = per_target[t][r]
                    key = f"T{index:05d}"
                    index += 1
                    groups.append({"key": key, "target_id": t, "as_of": a, "text": text_of(t, a), "pairs": [
                        {"pair_id": f"{key}-C{j}", "candidate_id": c, "same_event": same, "pos": j,
                         "text": text_of(c, a)} for j, (c, same) in enumerate(mine, start=1)]})
        phases.append(groups)
    return phases[0], phases[1]


def load_universe(paths: Paths) -> tuple[list, list]:
    import sample as bake_sample

    world = open_world()
    pairs = train_pairs(world, load_train())
    if len(pairs) != UNIVERSE_PAIRS:
        raise Stop(3, f"{len(pairs)} non-rule train pairs, expected {UNIVERSE_PAIRS}")
    signal = signal_targets(pairs, paths)
    cache: dict = {}

    def text_of(m, a):
        if (m, a) not in cache:
            cache[(m, a)] = bake_sample.market_text(world, m, a)
        return cache[(m, a)]

    return ordered_groups(pairs, signal, text_of)


def bake_groups(sample: dict) -> list:
    """The 125 bake-off targets as groups, in the seeded order of the earlier batch tests; same pair ids."""
    by: dict = {}
    for p in sample["pairs"]:
        by.setdefault(p["target"], []).append(p)
    return [{"key": t["key"], "target_id": t["target_id"], "as_of": t["as_of"], "text": t["text"],
             "pairs": sorted(by[t["key"]], key=lambda p: p["pos"])} for (t,) in run_batch.chunks(sample, 1)]


def short_rules(text: dict) -> dict:
    long = len(text["rules"]) > COMPACT_RULES
    return {**text, "rules": text["rules"][:COMPACT_RULES], "rules_truncated": long or bool(text.get("rules_truncated"))}


def prompt_of(groups: list, compact: bool) -> str:
    cut = short_rules if compact else (lambda t: t)
    targets = [{"key": g["key"], "text": cut(g["text"])} for g in groups]
    by = {g["key"]: [{**p, "text": cut(p["text"])} for p in g["pairs"]] for g in groups}
    return build_compact_prompt(targets, by) if compact else build_batch_prompt(targets, by)


def estimate(prompt: str, ratio: float) -> float:
    return len(prompt) * ratio + CLI_OVERHEAD


def largest_call(groups: list, ratio: float, cap: int = PROMPT_CAP) -> int:
    """The most groups per call such that every call over ``groups``, cut in order, stays under ``cap`` tokens."""
    best = 0
    for n in range(1, len(groups) + 1):
        if any(estimate(prompt_of(groups[i:i + n], True), ratio) >= cap for i in range(0, len(groups), n)):
            break
        best = n
    return best


def parse(text: str, ids: list, compact: bool) -> tuple[dict, dict]:
    if compact:
        return parse_compact(text, ids)
    labels, _ = parse_batch(text, ids)
    return ({k: {"label": v["label"], "strength": None, "confidence": v["confidence"]} for k, v in labels.items()},
            hb.count_problems(text, ids))


def tokens_of(rec: dict) -> dict | None:
    """Input (cached included), cached, output (thinking included) and thinking tokens of one call, if reported."""
    u = rec.get("usage")
    if u:  # codex --json
        return {"input": u.get("input_tokens", 0), "cached": u.get("cached_input_tokens", 0),
                "output": u.get("output_tokens", 0), "thinking": u.get("reasoning_output_tokens", 0)}
    if rec.get("model_usage") or "output" in (rec.get("tokens") or {}):
        return hb.totals(rec)
    return None


# ------------------------------------------------------------------ the engine
@dataclass
class Job:
    tag: str  # names the call log
    variant: str
    model: str
    per_call: int
    compact: bool
    groups: list
    labels: str  # output file
    effort: str | None = None
    ratio: float = TOKENS_PER_CHAR
    gate: bool = False
    phase_of: object = None  # target id -> phase name, for the progress file


class Engine:
    def __init__(self, runner: str, paths: Paths, call_fn, sleep=time.sleep, say=None):
        self.runner, self.paths, self.call_fn, self.sleep = runner, paths, call_fn, sleep
        self.say = say or (lambda s: print(s, flush=True))
        self.cwd = tempfile.mkdtemp(prefix=f"labels_{runner}_")
        self.waited, self.errors, self.calls, self.started = 0, 0, 0, time.time()
        self.state: dict = {}

    def progress(self, **changes) -> None:
        self.state.update(changes)
        write_atomic(self.paths.progress(self.runner), {
            "runner": self.runner, **self.state, "calls_this_start": self.calls,
            "limit_wait_hours": round(self.waited / 3600, 2), "pid": os.getpid(),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def attempt(self, job: Job, groups: list, number: int) -> dict:
        """One answered call. Usage limits are slept out; other errors back off; every try is logged."""
        prompt = prompt_of(groups, job.compact)
        keys = [[g["target_id"], p["candidate_id"], p["pair_id"]] for g in groups for p in g["pairs"]]
        while True:
            rec = self.call_fn(job, prompt, self.cwd)
            self.calls += 1
            rec.update(tag=job.tag, variant=job.variant, attempt=number, groups=len(groups), pairs=len(keys),
                       keys=keys, prompt_chars=len(prompt), at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            if rec["status"] == "reply":
                rec["labels"], rec["counts"] = parse(rec["reply"], [k[2] for k in keys], job.compact)
            append_rows(self.paths.calls(job.tag), [rec])
            status = rec["status"]
            if status == "reply":
                self.errors = 0
                return rec
            message = str(rec.get("message", ""))[-300:].replace("\n", " ")
            if status in ("wrong-model", "wrong-header"):
                raise Stop(3, message)
            if status == "limit":
                if self.waited >= LIMIT_WAIT_MAX:
                    raise Stop(10, f"usage limit: waited {self.waited / 3600:.0f} h in all. Last message: {message}")
                self.waited += LIMIT_SLEEP
                until = time.strftime("%H:%M", time.localtime(time.time() + LIMIT_SLEEP))
                self.say(f"{self.runner} USAGE LIMIT; sleeping until {until} ({message})")
                self.progress(status=f"waiting for the usage limit until {until}")
                self.sleep(LIMIT_SLEEP)
                continue
            self.errors += 1
            if self.errors >= ERRORS_MAX:
                raise Stop(2, f"{self.errors} errors in a row. Last: {message}")
            wait = min(60 * 2 ** (self.errors - 1), LIMIT_SLEEP)
            self.say(f"{self.runner} error {self.errors}/{ERRORS_MAX}, retrying in {wait // 60} min: {message}")
            self.progress(status=f"error, retrying: {message}")
            self.sleep(wait)

    def run(self, job: Job, max_calls: int | None = None) -> None:
        """Label every pair of ``job`` not yet in its output file."""
        rows = read_rows(job.labels)
        done = {(r["target_id"], r["candidate_id"]) for r in rows}
        everything = [(g["target_id"], p["candidate_id"]) for g in job.groups for p in g["pairs"]]
        total, wanted = len(everything), set(everything)
        done &= wanted
        invalid = sum(r["label"] == "INVALID" for r in rows if (r["target_id"], r["candidate_id"]) in wanted)
        pending = []
        for g in job.groups:
            left = [p for p in g["pairs"] if (g["target_id"], p["candidate_id"]) not in done]
            if left:
                pending.append({**g, "pairs": left})
        phases = Counter(job.phase_of(t) for t, _ in everything) if job.phase_of else {}
        clock = {"pairs": 0, "seconds": 0.0}
        self.say(f"{self.runner} [{job.tag}] {len(done):,}/{total:,} pairs done, {total - len(done):,} to do")
        batches = 0
        while pending and (max_calls is None or batches < max_calls):
            batch = pending[:job.per_call]
            while len(batch) > 1 and estimate(prompt_of(batch, job.compact), job.ratio) >= PROMPT_CAP:
                batch = batch[:-1]
            pending = pending[len(batch):]
            batches += 1
            queue, number = [batch], 1
            while queue:
                part = queue.pop(0)
                rec = self.attempt(job, part, number)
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
                            new.append(self.row(job, g, p, got))
                        else:
                            left.append(p)
                    if left:
                        still.append(g)
                clock["seconds"] += rec.get("wall_s") or 0
                if number == 1:
                    if still:  # retry once: only the groups that lack an answer, halved if the reply was cut off
                        half = (len(still) + 1) // 2 if hb.cut_off(rec) and len(still) > 1 else len(still)
                        queue = [still[:half], still[half:]] if half < len(still) else [still]
                        number = 2
                else:
                    for g in still:
                        for p in g["pairs"]:
                            key = (g["target_id"], p["candidate_id"])
                            if key not in done:
                                done.add(key)
                                invalid += 1
                                new.append(self.row(job, g, p, {"label": "INVALID", "strength": None}))
                append_rows(job.labels, new)
                clock["pairs"] += len(new)
                self.report(job, rec, total, done, invalid, phases, clock)
                tokens = tokens_of(rec)
                if job.gate and (hb.cut_off(rec) or (tokens and tokens["output"] > OUTPUT_GATE)):
                    used = f"used {tokens['output']:,} output tokens ({tokens['thinking']:,} thinking)" if tokens else "failed"
                    raise Gated(f"a call of {rec['pairs']} pairs {used}"
                                + (", cut off at a length limit" if hb.cut_off(rec) else ", over 100,000"))

    def row(self, job: Job, g: dict, p: dict, got: dict) -> dict:
        row = {"target_id": g["target_id"], "candidate_id": p["candidate_id"], "label": got["label"],
               "strength": got.get("strength"), "variant": job.variant, "model": job.model,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "as_of": g["as_of"], "pair_id": p["pair_id"],
               "prompt_version": PROMPT_VERSION}
        if "confidence" in got:
            row["confidence"] = got["confidence"]
        return row

    def report(self, job: Job, rec: dict, total: int, done: set, invalid: int, phases: dict, clock: dict) -> None:
        pace = clock["seconds"] / clock["pairs"] if clock["pairs"] else None
        eta = None if pace is None else (total - len(done)) * pace / 3600
        rate = invalid / len(done) if done else 0.0
        extra = {}
        for name, size in phases.items():
            n = sum(job.phase_of(t) == name for t, _ in done)
            extra[name] = {"pairs_done": n, "pairs_total": size,
                           "eta_hours": None if pace is None else round((size - n) * pace / 3600, 2)}
        t = tokens_of(rec)
        tokens = f"in {t['input']:,} out {t['output']:,} think {t['thinking']:,}" if t else str(rec.get("tokens"))
        shown = " ".join(f"{k} {v['pairs_done']:,}/{v['pairs_total']:,}" for k, v in extra.items())
        c = rec["counts"]
        self.say(f"{self.runner} [{job.tag}] try {rec['attempt']} {rec['pairs']} pairs {rec.get('wall_s')}s {tokens} "
                 f"miss/dup/bad {c['missing']}/{c['duplicated']}/{c['invalid']} | done {len(done):,}/{total:,} "
                 f"{shown} invalid {100 * rate:.2f}% ETA " + ("?" if eta is None else f"{eta:.1f} h"))
        self.progress(status="running", job=job.tag, variant=job.variant, model=job.model, pairs_done=len(done),
                      pairs_total=total, invalid=invalid, invalid_pct=round(100 * rate, 3),
                      eta_hours=None if eta is None else round(eta, 2), phases=extra)


# ------------------------------------------------------------------ scoring on the bake-off sample
def truth_of(sample: dict) -> list:
    labels = read_json(os.path.join(OUT, "labels.json"))
    adj, problems = read_adjudication(os.path.join(OUT, "adjudicate.csv"))
    if problems:
        raise Stop(3, f"adjudicate.csv has {len(problems)} rows without a valid label")
    return truth_rows(sample, final_truth(sample, labels, adj), accepted(adj))


def score(sample: dict, rows: list, labels: list, calls: list) -> dict:
    """One variant on the 500 bake-off pairs. ``rows`` = truth rows; ``labels`` = its output; ``calls`` = its log."""
    said = {r["pair_id"]: r["label"] for r in labels}
    ids = [p["pair_id"] for p in sample["pairs"]]
    replies = [r for r in calls if r["status"] == "reply"]
    out = {"pairs_done": len(set(said) & set(ids)), "pairs": len(ids), "complete": set(ids) <= set(said),
           "calls": len(replies), "retries": sum(r["attempt"] == 2 for r in replies),
           "first_attempt": {k: sum(r["counts"][k] for r in replies if r["attempt"] == 1)
                             for k in ("missing", "duplicated", "invalid")}}
    used = [t for t in map(tokens_of, replies) if t]
    if used:
        # a call without a token report (Codex plain mode) is filled in at the rate of the others
        scale = sum(r["pairs"] for r in replies) / sum(r["pairs"] for r in replies if tokens_of(r)) / len(ids)
        out["calls_with_tokens"] = len(used)
        out["tokens_per_pair"] = sum(t["input"] + t["output"] for t in used) * scale
        out["thinking_per_pair"] = sum(t["thinking"] for t in used) * scale
    out["seconds_per_pair"] = sum(r.get("wall_s") or 0 for r in replies) / len(ids)
    if out["complete"]:
        m = method_metrics(rows, said)
        out.update(invalid=m["invalid"], invalid_rate=m["invalid"] / len(ids), keys=m["recall"]["n"],
                   caught=m["recall"]["k"], leaked=m["leak2"]["k"], leaked_as_clue=m["leak1"]["k"],
                   precision=m["precision"])
    return out


def score_table(results: dict) -> str:
    body = []
    for name, r in results.items():
        if r.get("skipped") or not r.get("complete"):
            body.append([name, r.get("per_call", "-"), r.get("skipped") or "incomplete", *["-"] * 6])
            continue
        f = r["first_attempt"]
        body.append([name, r.get("per_call", "-"), f"{r['invalid']}/{r['pairs']} = {pc(r['invalid_rate'])}",
                     f"{f['missing']}/{f['duplicated']}/{f['invalid']}", f"{r['caught']}/{r['keys']}",
                     f"{r['leaked']}/{r['keys']} ({r['leaked_as_clue']} as CLUE)",
                     f"{r['precision']['k']}/{r['precision']['n']}",
                     f"{r['tokens_per_pair']:,.0f} ({r['thinking_per_pair']:,.0f} thinking)"
                     if "tokens_per_pair" in r else "-", f"{r['seconds_per_pair']:.2f}"])
    return table(["variant", "targets / call", "invalid or missing after retry", "first try miss/dup/bad",
                  "keys caught", "keys leaked (CLUE or UNRELATED)", "precision", "tokens / pair", "seconds / pair"], body)


def label_counts(path: str) -> str:
    c = Counter(r["label"] for r in read_rows(path))
    return ", ".join(f"{k} {v:,}" for k, v in c.most_common()) or "none"


def guarded(runner: str, paths: Paths, body, output: str, check=check_db) -> int:
    """Lock, hash checks, and a message-file section however the runner ends."""
    try:
        with Lock(paths.lock(runner)):
            keep_awake()
            engine_state: dict = {}
            code, why, trace = 0, "finished", ""
            try:
                check("start")
                body(engine_state)
            except SystemExit as e:
                code, why = 3, f"stopped: {e}"
            except Stop as s:
                code, why = s.code, f"stopped: {s.reason}"
            except KeyboardInterrupt:
                code, why = 130, "stopped with Ctrl+C"
            except Exception as e:  # unattended: record the crash where the morning reader will look
                code, why, trace = 1, f"crashed: {type(e).__name__}: {e}", traceback.format_exc()
                print(trace, flush=True)
            try:
                check("end")
                db = "pm.db hash verified at start and end."
            except SystemExit as e:
                code, db = 3, f"PM.DB HASH CHECK FAILED AT THE END: {e}"
            engine = engine_state.get("engine")
            if engine:
                engine.progress(status=why, exit_code=code)
            when = time.strftime("%Y-%m-%d %H:%M")
            rows = read_rows(output)
            append_message(paths, f"## {runner} runner {why} ({when})\n\n- Exit code {code}. {db}\n"
                           f"- `{os.path.relpath(output, REPO) if output.startswith(REPO) else output}`: {len(rows):,} "
                           f"pairs ({label_counts(output)}).\n"
                           f"- Calls this start: {engine.calls if engine else 0}; usage-limit waiting "
                           f"{engine.waited / 3600 if engine else 0:.1f} h.\n"
                           + ("- The label file is not committed (git ignores *.jsonl).\n" if code == 0 else
                              "- Run the same command again to resume; labelled pairs are skipped.\n")
                           + (f"\n```\n{trace[-2000:]}\n```\n" if trace else ""))
            print(f"{runner}: {why} (exit {code})", flush=True)
            return code
    except Stop as s:
        print(f"{runner}: {s.reason}", flush=True)
        return s.code
    except KeyboardInterrupt:
        print(f"{runner}: stopped with Ctrl+C", flush=True)
        return 130
