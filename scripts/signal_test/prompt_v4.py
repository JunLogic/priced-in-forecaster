"""Prompt v4 exploration on the frozen 309-task prompt-dev set. EXPLORATORY: dev set only.

Variants (cumulative, each logged with prompt hash, settings and seed):
  V0  v3c P as already scored (no new calls)
  V1  v3c P prompt + Qwen3 thinking-mode sampling          (isolates sampling / loops)
  V2  V1 without the reference anchor (= the plain-run C prompt, with thinking)
  V3  V2 on context v5 (twin cap, deadlines, rules summaries, relations)
  V4  V3 + prompt v4 core: baseline B, procedure, explicit rules, relevance wording, word budget, loop stop
  V5  V4 + confidence output + confidence-scaled shrink toward B
  V6  V5 + bound hint, only on tasks with a code-directed Haiku BOUND candidate
  V7  V5 + framework hint, only on framework-covered tasks

Run under ``python -I`` through ``scripts/signal_test/pv4_launch.py``:

  pv4_launch.py scripts.signal_test.prompt_v4 --prepare      # build and freeze inputs (no model calls)
  pv4_launch.py scripts.signal_test.prompt_v4 --smoke        # V1-V5 on 8 seeded dev tasks
  pv4_launch.py scripts.signal_test.prompt_v4 --queue        # V1..V7 on the dev set, resumable

Invariants kept: prices only through ``world.View`` (context v4 build, candidate prices, bound prices);
truth is never read here (the scorer reads it); outputs are validated; every request is seeded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .baselines import K, LABEL_DIR, OUT, ROOT, SEED, check_db, load_train, open_world, read_labels, sha256

SCOPE = "EXPLORATORY (prompt-dev set only, f98e818); not a held-out result; the frozen NO-GO stands"
PROMPT_VERSION = "signal-forecast-v4"
VARIANT_PROMPT_VERSIONS = {
    "V1": "signal-forecast-v3-commit",          # unchanged v3c P text; only sampling differs
    "V2": "signal-forecast-v1",                 # unchanged plain-run C text (SYSTEM + clue JSON)
    "V3": "signal-forecast-v4/V3-context-v5",
    "V4": "signal-forecast-v4/V4-core",
    "V5": "signal-forecast-v4/V5-confidence",
    "V6": "signal-forecast-v4/V6-bound-hint",
    "V7": "signal-forecast-v4/V7-framework-hint",
}
VARIANTS = ("V1", "V2", "V3", "V4", "V5", "V6", "V7")
SMOKE_VARIANTS = ("V1", "V2", "V3", "V4", "V5")
MODEL = "qwen3:8b"
DIGEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
OLLAMA_PID = 20836
OLLAMA_EXE = Path(r"C:\Users\user\AppData\Local\Programs\Ollama\ollama.exe")
OLLAMA_MODELS = ROOT.parent / "ollama-models"
SLOTS = 2
NUM_CTX = 9216              # v3c used 8192; context v5 prompts reach ~4.3k tokens + 4096 generated
# Qwen3 model card, thinking mode. v3c was greedy (temperature 0), which the card warns causes loops.
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0}
NUM_PREDICT_LONG = 4096        # V1-V3: the v3c cap, so only sampling / anchor / context change
# V4+: hard thinking cap. 1536 (fixed before smoke) stopped 6/8 smoke tasks: Qwen writes ~1000 words
# despite the 400-word budget. Arjun approved 3072 (about where V3 runs naturally top out) on 2026-12-06.
THINK_CAP = 3072
NUM_PREDICT_SHORT = THINK_CAP + 256
LOOP_SPAN, LOOP_REPEATS = 30, 3
CONF_MULT = {"low": 0.5, "medium": 1.0, "high": 1.5}
SKIP_AFTER, SKIP_RATE = 40, 0.30
DEV_COMMIT = "f98e818aaac325775ea8fa143bdd152c8977200c"
RESCORE_COMMIT = "9828cbb17ff93ed079a63db7d6d796027ed21b83"
FOLD_FITS = OUT / "priors_rescore" / "fold_fits.csv"
RESCORE_TASKS = OUT / "priors_rescore" / "per_task.csv"
TRACE_SELECTION = OUT / "trace_viewer_selection.json"
PROMPT_DIR = OUT / "prompt_v4" / "prompts" / PROMPT_VERSION
RUN_DIR = ROOT / "runs" / "signal_test" / "prompt_v4"
INPUTS = RUN_DIR / "inputs.json"
SMOKE_DIR = RUN_DIR / "smoke"
QUEUE_DIR = RUN_DIR / "queue"
PROGRESS = ROOT.parent / "prompt_v4_progress.json"
LOG = ROOT.parent / "prompt_v4.log"
SMOKE_TASKS = 8
V3C_JOURNAL = ROOT / "runs" / "signal_test" / "run_qwen3_8b_think_v3c_attempts.jsonl"
PLAIN_JOURNAL = ROOT / "runs" / "signal_test" / "run_qwen3_8b_attempts.jsonl"
FRAMEWORK_ORDER = ("F-DEADLINE-BY", "F-DEADLINE-ON", "F-LADDER", "F-PARTITION", "F-COMBINED")
FRAMEWORK_TEXT = {
    "F-DEADLINE-BY": "transfers the same question's price from another deadline (constant hazard)",
    "F-DEADLINE-ON": "transfers the same question's price from another date",
    "F-LADDER": "interpolates a threshold ladder on the same underlying",
    "F-PARTITION": "uses the other outcomes of an exhaustive event",
    "F-COMBINED": "moves same-underlying threshold prices to the target's horizon and reads the ladder",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    line = f"{utc_now()} {message}"
    if sys.stdout is not None:            # pythonw has no console
        try:
            print(line, flush=True)
        except (OSError, ValueError):
            pass
    with LOG.open("a", encoding="utf-8") as out:
        out.write(line + "\n")


def task_seed(task_id: str, variant: str) -> int:
    return int(hashlib.sha256(f"{task_id}|{variant}".encode("utf-8")).hexdigest()[:8], 16) % 2**31


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def confidence_shrink(q_model: float, baseline: float, lam: float, confidence: str) -> tuple[float, float]:
    """logit q = logit B + m_c * lam * (logit q_model - logit B), never moving past q_model.

    Returns (q_final, effective factor). The factor is capped at 1 so q_final stays between B and q_model.
    """
    factor = min(CONF_MULT[confidence] * lam, 1.0)
    q = sigmoid(logit(baseline) + factor * (logit(q_model) - logit(baseline)))
    lo, hi = sorted((baseline, q_model))
    return min(max(q, lo), hi), factor


class LoopDetector:
    """Fires when any span of ``span`` consecutive stream tokens has occurred ``repeats`` times."""

    def __init__(self, span: int = LOOP_SPAN, repeats: int = LOOP_REPEATS):
        self.span, self.repeats = span, repeats
        self.tokens: list[str] = []
        self.counts: dict[tuple, int] = {}
        self.fired_at: int | None = None
        self.repeated: str | None = None

    def add(self, token: str) -> bool:
        self.tokens.append(token)
        if len(self.tokens) >= self.span:
            key = tuple(self.tokens[-self.span:])
            n = self.counts.get(key, 0) + 1
            self.counts[key] = n
            if n >= self.repeats and self.fired_at is None:
                self.fired_at = len(self.tokens)
                self.repeated = "".join(key)
        return self.fired_at is not None

    def feed_text(self, text: str, tokenize=None) -> bool:
        """Test helper: feed a whole string split into tokens (whitespace-preserving words by default)."""
        pieces = tokenize(text) if tokenize else [w for w in text.replace("\n", " \n ").split(" ") if w != ""]
        for piece in pieces:
            self.add(piece)
        return self.fired_at is not None


# ----------------------------------------------------------------------------------------------- prompts

def prompt_files() -> dict:
    texts = {}
    for path in sorted(PROMPT_DIR.glob("*.txt")):
        texts[path.name] = path.read_text(encoding="utf-8")
    return texts


def prompt_files_sha256() -> dict:
    return {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in prompt_files().items()}


def write_reference_prompt_files() -> None:
    """V1-V3 reuse frozen v3c / plain-run text. Record them next to the new texts (verified in tests)."""
    from .smoke import SYSTEM
    from .think_common import REFERENCE

    files = {
        "V1.system.txt": SYSTEM + "\n", "V1.user.txt": REFERENCE + "\n\n{details}\n",
        "V2.system.txt": SYSTEM + "\n", "V2.user.txt": "{details}\n",
        "V3.system.txt": SYSTEM + "\n", "V3.user.txt": "{payload}\n",
    }
    for name, text in files.items():
        path = PROMPT_DIR / name
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"{path} differs from the frozen text it records")
            continue
        path.write_text(text, encoding="utf-8", newline="\n")


def _template(variant: str, part: str) -> str:
    return (PROMPT_DIR / f"{variant}.{part}.txt").read_text(encoding="utf-8")


def _compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def bound_block(bounds: dict) -> str:
    lines = []
    for side, word, sign in (("lower", "at least", "≥"), ("upper", "at most", "≤")):
        value = bounds[side]
        if value is None:
            continue
        source = next(b for b in bounds["items"] if b["side"] == side and b["value"] == value)
        lines.append(
            f"Hard constraint: the target's probability must be {word} {value:.3f} (p {sign} {value:.3f}). "
            f"Reason: \"{source['title']}\" is priced {source['price']:.3f} as of the as-of date, and "
            f"{source['reason']}.")
    return "\n".join(lines)


def framework_block(framework: dict) -> str:
    return (f"Framework hint: a code framework ({framework['name']}, which {FRAMEWORK_TEXT[framework['name']]}) "
            f"computes p = {framework['p']:.3f} for the target from the clues above.")


def build_messages(inp: dict, variant: str) -> list[dict]:
    from .full_run import messages_for
    from .smoke import make_prompt
    from .think_common import messages as v3c_messages

    if variant == "V1":
        job = SimpleNamespace(row={"p_base": inp["p_base_text"], "as_of": inp["as_of"]},
                              question=inp["question"], clues=inp["v3c_clues"])
        return v3c_messages(job, "P")
    if variant == "V2":
        return messages_for(make_prompt(inp["question"], inp["as_of"], inp["v3c_clues"]))
    if variant == "V3":
        return [{"role": "system", "content": _template("V3", "system").rstrip("\n")},
                {"role": "user", "content": _template("V3", "user").format(
                    payload=_compact(inp["payload_strength"])).rstrip("\n")}]
    baseline = inp["baseline_bound"] if variant == "V6" else inp["B"]
    fields = {"baseline": f"{baseline:.3f}", "payload": _compact(inp["payload_relevance"])}
    if variant == "V6":
        fields["bound_block"] = bound_block(inp["bounds"])
    if variant == "V7":
        fields["framework_block"] = framework_block(inp["framework"])
    return [{"role": "system", "content": _template(variant, "system").rstrip("\n")},
            {"role": "user", "content": _template(variant, "user").format(**fields).rstrip("\n")}]


def prompt_hash(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()


def schema_for(variant: str) -> dict:
    properties = {"p": {"type": "number", "minimum": 0.01, "maximum": 0.99}}
    required = ["p"]
    if variant in ("V5", "V6", "V7"):
        properties["confidence"] = {"type": "string", "enum": list(CONF_MULT)}
        required.append("confidence")
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def options_for(task_id: str, variant: str) -> dict:
    cap = NUM_PREDICT_LONG if variant in ("V1", "V2", "V3") else NUM_PREDICT_SHORT
    return {"seed": task_seed(task_id, variant), **SAMPLING, "num_predict": cap, "num_ctx": NUM_CTX}


def loop_stop(variant: str) -> bool:
    return variant not in ("V1", "V2", "V3")


def eligible(inp: dict, variant: str) -> bool:
    if variant == "V6":
        return inp["bounds"] is not None
    if variant == "V7":
        return inp["framework"] is not None
    return True


def validate_reply(text: str, variant: str) -> tuple[float, str | None]:
    """Strict: exactly the schema keys, numeric p in [0.01, 0.99], confidence in the enum when required."""
    pairs = json.loads(text, object_pairs_hook=list)
    if not text.lstrip().startswith("{") or not isinstance(pairs, list):
        raise ValueError("reply is not a JSON object")
    keys = [k for k, _ in pairs]
    want = ["p", "confidence"] if variant in ("V5", "V6", "V7") else ["p"]
    if sorted(keys) != sorted(want) or len(keys) != len(set(keys)):
        raise ValueError(f"expected keys {want}, got {keys}")
    values = dict(pairs)
    p = values["p"]
    if type(p) not in (int, float) or not 0.01 <= p <= 0.99:
        raise ValueError("p must be numeric and in [0.01, 0.99]")
    confidence = values.get("confidence")
    if "confidence" in want and confidence not in CONF_MULT:
        raise ValueError("confidence must be low, medium or high")
    return float(p), confidence


# ------------------------------------------------------------------------------------------------ inputs

def _git_blob_sha256(commit: str, path: Path) -> str:
    blob = subprocess.check_output(["git", "show", f"{commit}:{path.relative_to(ROOT).as_posix()}"], cwd=ROOT)
    return hashlib.sha256(blob).hexdigest()


def fold_lambdas() -> dict[int, float]:
    """The existing train-fold λ for P (thinking) blended toward B, from the Prompt 1 re-score. Not refit."""
    if sha256(FOLD_FITS) != _git_blob_sha256(RESCORE_COMMIT, FOLD_FITS):
        raise ValueError("fold_fits.csv differs from the re-score commit")
    with FOLD_FITS.open(encoding="utf-8", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["arm"] == "P" and r["prior"] == "B"]
    lams = {int(r["fold"]): float(r["lambda"]) for r in rows}
    if sorted(lams) != [0, 1, 2, 3, 4]:
        raise ValueError("expected five P->B fold lambdas")
    return lams


def task_folds() -> dict[str, int]:
    if sha256(RESCORE_TASKS) != _git_blob_sha256(RESCORE_COMMIT, RESCORE_TASKS):
        raise ValueError("priors_rescore/per_task.csv differs from the re-score commit")
    with RESCORE_TASKS.open(encoding="utf-8", newline="") as src:
        return {r["task_id"]: int(r["fold"]) for r in csv.DictReader(src)}


def _journal_hashes(path: Path, arm: str) -> dict[str, str]:
    found = {}
    with path.open(encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("arm") == arm and rec.get("prompt_sha256") and rec.get("attempt", 1) == 1:
                found.setdefault(rec["task_id"], rec["prompt_sha256"])
    return found


def read_bounds(view, target, t_deadline, candidates, contracts, as_of_ts) -> list:
    """Price each BOUND candidate through ``view`` at the as-of date and keep those with a code direction."""
    from implied.context.bounds import make_bound
    from implied.context.v4 import deadline_for

    found = []
    for mid in candidates:
        clue = contracts[mid]
        price = view.price(mid)               # as-of read; View raises LeakError on anything later
        bound = make_bound(target, t_deadline, clue, deadline_for(clue, as_of_ts), price)
        if bound is not None:
            found.append(bound)
    return found


def prepare_inputs() -> dict:
    """Build every model input for the 309 dev tasks. Reads no truth. Returns a JSON-ready dict."""
    sys.path.insert(0, str(ROOT / "scripts" / "label_bakeoff"))
    import rules as label_rules

    from implied.context.bounds import combine
    from implied.context.v4 import deadline_for
    from implied.context.v5 import cap_twins, prompt_payload
    from implied.data.models import to_ts
    from implied.forecaster.tasks import build_context as build_candidates

    from .framework_oracle import build_task, load_contracts, load_memberships
    from .rescore_priors import load_frozen_rows

    rows, dev, *_ = load_frozen_rows()
    if dev["counts"]["dev_tasks"] != 309 or len(dev["task_ids"]) != 309:
        raise ValueError("the frozen dev set must have 309 tasks")
    memberships = load_memberships(rows)
    dev_ids = set(dev["task_ids"])
    dev_rows = sorted((r for r in rows if r["task_id"] in dev_ids), key=lambda r: r["task_id"])
    with (OUT / "per_task.csv").open(encoding="utf-8", newline="") as src:
        baseline_rows = {r["task_id"]: r for r in csv.DictReader(src)}
    folds, lams = task_folds(), fold_lambdas()
    sources = json.loads((OUT / "baselines.json").read_text(encoding="utf-8"))["input_sha256"]
    for name in ("labels_haiku.jsonl", "labels_terra.jsonl"):
        if sha256(LABEL_DIR / name) != sources[name]:
            raise ValueError(f"{name} differs from the labels used by the baseline")
    targets = {r["target_id"] for r in dev_rows}
    haiku = read_labels(LABEL_DIR / "labels_haiku.jsonl", targets, 47_522)
    terra = read_labels(LABEL_DIR / "labels_terra.jsonl", targets, 11_636)
    v3c_hashes = _journal_hashes(V3C_JOURNAL, "P")
    plain_hashes = _journal_hashes(PLAIN_JOURNAL, "C")
    tasks = {t.task_id: t for t in load_train() if t.task_id in dev_ids}
    out = {}
    world = open_world()
    try:
        contracts, _, members = load_contracts(world.store)
        for row in dev_rows:
            tid = row["task_id"]
            task = tasks[tid]
            base_row = baseline_rows[tid]
            # v3c clue list: frozen membership, prices from the same as-of candidate build as v3c.
            candidates = build_candidates(world, task, k=K)
            by_id = {c.market_id: c for c in candidates.candidates}
            v3c_clues = [{"question": by_id[mid].title, "price": by_id[mid].price, "strength": strength}
                         for mid, strength in json.loads(base_row["clues"])]
            # Context v4 -> v5. build_task reads every price through View at the as-of date.
            context, frameworks = build_task(row, memberships[tid], world.cache, contracts, members)
            target = contracts[row["target_id"]]
            capped = cap_twins(context, target, contracts)
            # Bound hint: Haiku BOUND, never an EQUIVALENT from any source, direction from code.
            as_of_ts = to_ts(row["as_of"])
            bound_ids = []
            for cand in candidates.candidates:
                key = (row["target_id"], cand.market_id)
                labels = [src[key] for src in (haiku, terra) if key in src]
                if any(label.as_of > as_of_ts for label in labels):
                    raise ValueError(f"{tid}: a label was derived after the as-of date")
                rule = label_rules.label(world, *key, as_of_ts)[0]
                if key in haiku and haiku[key].kind == "BOUND" and rule != "EQUIVALENT" and not any(
                        label.kind == "EQUIVALENT" for label in labels):
                    bound_ids.append(cand.market_id)
            view = task.view(world)
            if view.as_of != as_of_ts:
                raise ValueError(f"{tid}: task view as-of differs")
            bounds = combine(read_bounds(view, target, context.target.deadline, bound_ids, contracts, as_of_ts))
            B, V = float(row["p_base"]), float(row["p_v12_clues"])
            bound_info = None
            if bounds is not None and bounds.consistent:
                bound_info = {
                    "lower": bounds.lower, "upper": bounds.upper, "tightness": bounds.tightness(B),
                    "items": [{"market_id": b.market_id, "title": b.title, "side": b.side, "value": b.value,
                               "price": b.price, "reason": b.reason} for b in bounds.bounds],
                }
            framework = None
            for name in FRAMEWORK_ORDER:
                estimate = frameworks[name]
                if estimate.probability is not None:
                    framework = {"name": name, "p": float(estimate.probability),
                                 "explanation": json.loads(json.dumps(estimate.explanation, default=str))}
                    break
            inp = {
                "task_id": tid, "event": row["event"], "stratum": row["stratum"], "as_of": row["as_of"],
                "target_id": row["target_id"], "question": context.target.title,
                "p_base_text": base_row["p_base"], "B": B, "V": V, "fold": folds[tid], "lambda": lams[folds[tid]],
                "v3c_clues": v3c_clues, "payload_strength": prompt_payload(capped.context, "strength"),
                "payload_relevance": prompt_payload(capped.context, "relevance"),
                "twin_cap": {"before": len(context.clues), "after": len(capped.context.clues),
                             "twins": len(capped.twins), "rules": [r for r in capped.rules if r],
                             "swapped_in": capped.swapped_in,
                             "dropped_titles": [context.clues[i].title for i in capped.dropped]},
                "bounds": bound_info, "bound_haiku_candidates": len(bound_ids),
                "bound_inconsistent": bounds is not None and not bounds.consistent,
                "baseline_bound": None, "V_bound": None, "framework": framework,
                "target_rules": target.rules,
                "clue_rules": {c.market_id: contracts[c.market_id].rules for c in context.clues},
            }
            if bound_info is not None:
                inp["baseline_bound"] = bounds.clip(B)
                inp["V_bound"] = bounds.clip(V)
            # The rebuilt V1 / V2 prompts must be byte-identical to the frozen v3c P and plain C prompts.
            if prompt_hash(build_messages(inp, "V1")) != v3c_hashes[tid]:
                raise ValueError(f"{tid}: rebuilt V1 prompt differs from the v3c P prompt")
            if prompt_hash(build_messages(inp, "V2")) != plain_hashes[tid]:
                raise ValueError(f"{tid}: rebuilt V2 prompt differs from the plain-run C prompt")
            out[tid] = inp
    finally:
        world.store.conn.close()
    return out


def prompt_token_check(inputs: dict) -> dict:
    """Largest prompt per variant in Qwen tokens; must leave room for num_predict plus framing."""
    from .think_common import thinking_counter

    count = thinking_counter()
    result = {}
    for variant in VARIANTS:
        sizes = [count("".join(m["content"] for m in build_messages(inp, variant)))
                 for inp in inputs.values() if eligible(inp, variant)]
        cap = options_for("x", variant)["num_predict"]
        result[variant] = {"max_prompt_tokens": max(sizes), "mean_prompt_tokens": sum(sizes) / len(sizes),
                           "num_predict": cap, "fits": max(sizes) + cap + 128 <= NUM_CTX, "tasks": len(sizes)}
    return result


def load_inputs() -> dict:
    data = json.loads(INPUTS.read_text(encoding="utf-8"))
    manifest = json.loads((RUN_DIR / "inputs_manifest.json").read_text(encoding="utf-8"))
    if sha256(INPUTS) != manifest["inputs_sha256"]:
        raise ValueError("inputs.json differs from its manifest")
    if prompt_files_sha256() != manifest["prompt_files_sha256"]:
        raise ValueError("prompt files changed after inputs were frozen")
    return data


def prepare() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    write_reference_prompt_files()
    before = check_db("before prompt v4 prepare")
    try:
        inputs = prepare_inputs()
    finally:
        after = check_db("after prompt v4 prepare")
    if INPUTS.exists():
        existing = json.loads(INPUTS.read_text(encoding="utf-8"))
        if existing != json.loads(json.dumps(inputs)):
            raise ValueError("rebuilt inputs differ from the frozen inputs.json")
        print("Rebuilt inputs match inputs.json.")
        return
    with INPUTS.open("x", encoding="utf-8", newline="\n") as dest:
        json.dump(inputs, dest, ensure_ascii=False, indent=1)
    tokens = prompt_token_check(inputs)
    manifest = {"scope": SCOPE, "inputs_sha256": sha256(INPUTS), "prompt_files_sha256": prompt_files_sha256(),
                "prompt_version": PROMPT_VERSION, "variant_prompt_versions": VARIANT_PROMPT_VERSIONS,
                "pm_db_sha256": {"before": before, "after": after}, "prompt_tokens": tokens,
                "counts": coverage_counts(inputs), "created": utc_now()}
    (RUN_DIR / "inputs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(json.dumps(tokens, indent=2))
    if not all(t["fits"] for t in tokens.values()):
        raise ValueError("a prompt does not fit the context window")


def coverage_counts(inputs: dict) -> dict:
    vals = list(inputs.values())
    with_clues = [v for v in vals if v["twin_cap"]["before"] > 0]
    return {
        "dev_tasks": len(vals),
        "twin_cap": {
            "tasks_losing_clues": sum(v["twin_cap"]["after"] < v["twin_cap"]["before"] for v in vals),
            "tasks_becoming_clue_free": sum(v["twin_cap"]["before"] > 0 and v["twin_cap"]["after"] == 0 for v in vals),
            "tasks_clue_free_before": len(vals) - len(with_clues),
            "mean_clues_before": sum(v["twin_cap"]["before"] for v in vals) / len(vals),
            "mean_clues_after": sum(v["twin_cap"]["after"] for v in vals) / len(vals),
            "twin_rows_v4_family": sum(r == "v4_family" for v in vals for r in v["twin_cap"]["rules"]),
            "twin_rows_template": sum(r == "template" for v in vals for r in v["twin_cap"]["rules"]),
            "entity_swaps": sum(v["twin_cap"]["swapped_in"] is not None for v in vals),
        },
        "bound": {
            "tasks_with_haiku_bound_candidate": sum(v["bound_haiku_candidates"] > 0 for v in vals),
            "tasks_qualifying": sum(v["bounds"] is not None for v in vals),
            "tasks_inconsistent_bounds": sum(v["bound_inconsistent"] for v in vals),
            "events_qualifying": len({v["event"] for v in vals if v["bounds"] is not None}),
        },
        "framework": {
            "tasks_covered": sum(v["framework"] is not None for v in vals),
            "events_covered": len({v["event"] for v in vals if v["framework"] is not None}),
            "by_framework": {name: sum(v["framework"] is not None and v["framework"]["name"] == name for v in vals)
                             for name in FRAMEWORK_ORDER},
        },
    }


# ------------------------------------------------------------------------------------------------ Ollama

def driver_version() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                       text=True, timeout=30).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def _get(path: str, timeout: float = 15):
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = json.loads(resp.read())
        if resp.status != 200:
            raise ValueError(f"Ollama HTTP {resp.status}")
        return body
    finally:
        conn.close()


def server_state() -> dict:
    """Which process listens on 11434, its version, and whether the pinned model is present."""
    tcp = subprocess.check_output(["netstat.exe", "-ano", "-p", "tcp"], text=True)
    pids = {cols[4] for cols in (line.split() for line in tcp.splitlines())
            if len(cols) == 5 and cols[1] == "127.0.0.1:11434" and cols[3] == "LISTENING"}
    state = {"listening_pids": sorted(pids)}
    try:
        state["version"] = _get("/api/version")["version"]
        model = next((m for m in _get("/api/tags")["models"] if m["name"] == MODEL), None)
        state["digest_ok"] = bool(model) and model["digest"] == DIGEST
    except (OSError, ValueError, http.client.HTTPException) as exc:
        state["error"] = str(exc)
    return state


def ensure_server() -> dict:
    """Reuse a healthy server. If none answers, start one the v3c way (OLLAMA_NUM_PARALLEL=2 on that process)."""
    state = server_state()
    if state.get("digest_ok"):
        return state
    if state["listening_pids"]:
        raise RuntimeError(f"Ollama listener {state} is unhealthy; not killing a process this run did not start")
    env = {**os.environ, "OLLAMA_NUM_PARALLEL": str(SLOTS), "OLLAMA_MODELS": str(OLLAMA_MODELS)}
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    proc = subprocess.Popen([str(OLLAMA_EXE), "serve"], env=env, creationflags=flags,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    log(f"Started Ollama serve PID {proc.pid} with OLLAMA_NUM_PARALLEL={SLOTS}")
    for _ in range(60):
        time.sleep(2)
        state = server_state()
        if state.get("digest_ok"):
            state["started_pid"] = proc.pid
            return state
    raise RuntimeError(f"Ollama did not come up: {state}")


def stream_chat(messages: list[dict], schema: dict, options: dict, *, stop_loops: bool,
                think_cap: int | None, timeout: float = 600) -> dict:
    """Stream one chat request. Counts stream chunks as tokens. Optionally aborts on a loop or thinking cap."""
    body = {"model": MODEL, "messages": messages, "format": schema, "stream": True, "think": True,
            "options": options}
    detector = LoopDetector()
    thinking, content = [], []
    think_tokens = 0
    final, stop_reason = None, None
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request("POST", "/api/chat", body=json.dumps(body).encode("utf-8"),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise ValueError(f"Ollama HTTP {resp.status}: {resp.read()[:300]!r}")
        for raw in resp:
            if not raw.strip():
                continue
            chunk = json.loads(raw)
            if "error" in chunk:
                raise ValueError(f"Ollama error: {chunk['error']}")
            message = chunk.get("message") or {}
            piece_t, piece_c = message.get("thinking") or "", message.get("content") or ""
            if piece_t:
                thinking.append(piece_t)
                think_tokens += 1
                detector.add(piece_t)
            if piece_c:
                content.append(piece_c)
                detector.add(piece_c)
            if chunk.get("done"):
                final = chunk
                break
            if stop_loops and detector.fired_at is not None:
                stop_reason = "loop_span"
                break
            if stop_loops and think_cap is not None and think_tokens > think_cap:
                stop_reason = "think_cap"
                break
    finally:
        conn.close()                     # closing the stream cancels generation in Ollama
    final = final or {}
    if final and final.get("model") != MODEL:
        raise ValueError("unexpected model in reply")
    return {
        "thinking": "".join(thinking), "content": "".join(content), "stream_think_tokens": think_tokens,
        "stream_tokens": len(detector.tokens), "stop_reason": stop_reason, "done_reason": final.get("done_reason"),
        "eval_count": final.get("eval_count"), "prompt_eval_count": final.get("prompt_eval_count"),
        "eval_seconds": final.get("eval_duration", 0) / 1e9 if final else None,
        "loop_detected_at": detector.fired_at, "loop_span_text": detector.repeated,
        "wall_seconds": time.perf_counter() - started,
    }


def run_one(inp: dict, variant: str) -> dict:
    messages = build_messages(inp, variant)
    options = options_for(inp["task_id"], variant)
    stop = loop_stop(variant)
    baseline = inp["baseline_bound"] if variant == "V6" else inp["B"]
    record = {
        "scope": SCOPE, "variant": variant, "task_id": inp["task_id"], "event": inp["event"],
        "stratum": inp["stratum"], "as_of": inp["as_of"], "prompt_version": VARIANT_PROMPT_VERSIONS[variant],
        "prompt_sha256": prompt_hash(messages), "options": options, "think": True, "loop_stop": stop,
        "think_cap": THINK_CAP if stop else None, "baseline": baseline, "lambda": inp["lambda"],
        "started": utc_now(),
    }
    error = None
    for attempt in (1, 2, 3):
        try:
            reply = stream_chat(messages, schema_for(variant), options, stop_loops=stop,
                                think_cap=THINK_CAP if stop else None)
            break
        except (OSError, http.client.HTTPException, ValueError) as exc:   # transport / server errors: retried
            error = f"attempt {attempt}: {exc}"
            time.sleep(10 * attempt)
            if attempt == 3:
                reply = None
    if reply is None:
        record.update(status="ERROR", error=error, p_model=None, confidence=None, q_raw=baseline, q_final=baseline,
                      factor=None)
        return record
    record.update(reply)
    p_model = confidence = None
    if reply["stop_reason"] is not None or reply["done_reason"] == "length":
        status = "LOOP"
    elif reply["done_reason"] != "stop":
        status = "INVALID"
        record["error"] = f"done_reason {reply['done_reason']}"
    else:
        try:
            p_model, confidence = validate_reply(reply["content"], variant)
            status = "VALID"
        except (ValueError, TypeError) as exc:
            status = "INVALID"
            record["error"] = str(exc)
    q_raw = p_model if status == "VALID" else baseline
    q_final, factor = q_raw, None
    if status == "VALID" and confidence is not None:
        q_final, factor = confidence_shrink(p_model, baseline, inp["lambda"], confidence)
    record.update(status=status, p_model=p_model, confidence=confidence, q_raw=q_raw, q_final=q_final,
                  factor=factor, thinking_words=len(reply["thinking"].split()), finished=utc_now())
    return record


# ------------------------------------------------------------------------------------------------ runner

def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with path.open("rb") as src:
        data = src.read()
    lines = data.split(b"\n")
    if lines and lines[-1].strip():
        # A torn final line from an interrupted write: drop it so the task is re-run.
        with path.open("wb") as dest:
            dest.write(b"\n".join(lines[:-1]) + (b"\n" if len(lines) > 1 else b""))
        lines = lines[:-1]
    for line in lines:
        if line.strip():
            rec = json.loads(line)
            if rec.get("kind") != "header":
                ids.add(rec["task_id"])
    return ids


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as src:
        return [r for r in (json.loads(line) for line in src if line.strip()) if r.get("kind") != "header"]


@dataclass
class VariantState:
    total: int
    done: int = 0
    loop: int = 0
    invalid: int = 0
    error: int = 0
    skipped: bool = False
    gpu_seconds: float = 0.0


def run_variant(inputs: dict, variant: str, task_ids: list[str], out_dir: Path, states: dict,
                progress_cb=None, allow_skip: bool = True) -> VariantState:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{variant}.jsonl"
    if not path.exists():
        with path.open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(json.dumps({"kind": "header", "scope": SCOPE, "variant": variant, "model": MODEL,
                                   "digest": DIGEST, "prompt_version": VARIANT_PROMPT_VERSIONS[variant],
                                   "prompt_files_sha256": prompt_files_sha256(), "sampling": SAMPLING,
                                   "num_predict": options_for("x", variant)["num_predict"],
                                   "think_cap": THINK_CAP if loop_stop(variant) else None,
                                   "loop_rule": f"{LOOP_SPAN}-token span x{LOOP_REPEATS}",
                                   "seed_scheme": "int(sha256(task_id|variant)[:8], 16) % 2**31",
                                   "driver": driver_version(), "at": utc_now()}) + "\n")
    finished = done_ids(path)
    state = VariantState(total=len(task_ids))
    for rec in read_records(path):
        state.done += 1
        state.loop += rec["status"] == "LOOP"
        state.invalid += rec["status"] == "INVALID"
        state.error += rec["status"] == "ERROR"
        state.gpu_seconds += rec.get("wall_seconds") or 0
    states[variant] = state
    todo = [t for t in task_ids if t not in finished]
    mutex = threading.Lock()

    def over_limit() -> bool:
        return (allow_skip and state.done >= SKIP_AFTER
                and (state.loop / state.done > SKIP_RATE or state.invalid / state.done > SKIP_RATE))

    if over_limit():
        state.skipped = True
        return state
    stop_flag = threading.Event()

    def work(tid: str) -> None:
        if stop_flag.is_set():
            return
        rec = run_one(inputs[tid], variant)
        with mutex:
            with path.open("a", encoding="utf-8", newline="\n") as dest:
                dest.write(json.dumps(rec, ensure_ascii=False) + "\n")
            state.done += 1
            state.loop += rec["status"] == "LOOP"
            state.invalid += rec["status"] == "INVALID"
            state.error += rec["status"] == "ERROR"
            state.gpu_seconds += rec.get("wall_seconds") or 0
            log(f"{variant} {state.done}/{state.total} {tid} {rec['status']} "
                f"q={rec['q_final']:.4f} ({rec.get('wall_seconds', 0):.1f}s)")
            if over_limit() and not stop_flag.is_set():
                stop_flag.set()
                state.skipped = True
                log(f"{variant}: LOOP {state.loop}/{state.done} or INVALID {state.invalid}/{state.done} "
                    f"above {SKIP_RATE:.0%} after {SKIP_AFTER}+ tasks; skipping the rest of {variant}")
            if progress_cb:
                progress_cb()

    pending = iter(todo)
    with ThreadPoolExecutor(max_workers=SLOTS) as pool:
        futures = {pool.submit(work, t) for t in (next(pending, None) for _ in range(SLOTS)) if t}
        while futures:
            finished_now, futures = wait(futures, return_when=FIRST_COMPLETED)
            for fut in finished_now:
                fut.result()
                if not stop_flag.is_set() and (t := next(pending, None)) is not None:
                    futures.add(pool.submit(work, t))
    return state


def smoke_task_ids(inputs: dict) -> list[str]:
    """Seeded: the dev members among cards 3, 5, 9, 32, then a seeded sample to make eight."""
    cards = {c["card"]: c["task_id"] for c in json.loads(TRACE_SELECTION.read_text(encoding="utf-8"))["cards"]}
    forced = [cards[c] for c in (3, 5, 9, 32) if cards[c] in inputs]
    rest = sorted(set(inputs) - set(forced))
    return forced + random.Random(20261205).sample(rest, SMOKE_TASKS - len(forced))


def smoke() -> None:
    inputs = load_inputs()
    state = ensure_server()
    log(f"SMOKE start. Ollama {state}. Driver {driver_version()}.")
    ids = smoke_task_ids(inputs)
    before = check_db("before prompt v4 smoke")
    states = {}
    try:
        for variant in SMOKE_VARIANTS:
            run_variant(inputs, variant, ids, SMOKE_DIR, states, allow_skip=False)
    finally:
        after = check_db("after prompt v4 smoke")
    summary = {"scope": SCOPE, "tasks": ids, "pm_db_sha256": {"before": before, "after": after},
               "driver": driver_version(), "states": {k: vars(v) for k, v in states.items()}}
    (SMOKE_DIR / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def write_progress(states: dict, current: str | None, started: float, note: str = "") -> None:
    done = sum(s.done for s in states.values())
    total = sum(s.total for s in states.values())
    payload = {
        "scope": SCOPE, "pid": os.getpid(), "current_variant": current, "note": note,
        "variants": {k: vars(v) for k, v in states.items()}, "tasks_done": done, "tasks_planned": total,
        "elapsed_seconds": round(time.time() - started), "updated_utc": utc_now(), "log": str(LOG),
    }
    tmp = PROGRESS.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, PROGRESS)


def queue() -> None:
    inputs = load_inputs()
    started = time.time()
    log(f"QUEUE start PID {os.getpid()}. {SCOPE}")
    state = ensure_server()
    log(f"Ollama {state}. Driver {driver_version()}.")
    before = check_db("before prompt v4 queue")
    states: dict = {}
    order = sorted(inputs)
    for variant in VARIANTS:
        ids = [t for t in order if eligible(inputs[t], variant)]
        states[variant] = VariantState(total=len(ids))
    try:
        for variant in VARIANTS:
            ids = [t for t in order if eligible(inputs[t], variant)]
            ensure_server()
            log(f"{variant}: {len(ids)} tasks")
            write_progress(states, variant, started)
            run_variant(inputs, variant, ids, QUEUE_DIR, states,
                        progress_cb=lambda v=variant: write_progress(states, v, started))
            write_progress(states, variant, started, note=f"{variant} finished")
    finally:
        after = check_db("after prompt v4 queue")
    log(f"QUEUE finished. pm.db before {before} after {after}. Scoring.")
    write_progress(states, None, started, note="scoring")
    from . import score_prompt_v4

    try:
        score_prompt_v4.main(["--queue"])
        write_progress(states, None, started, note="done; results in docs/build/PROMPT_V4_DEV_results.md")
        log("Scoring finished: docs/build/PROMPT_V4_DEV_results.md")
    except Exception:
        log("Scoring FAILED:\n" + traceback.format_exc())
        write_progress(states, None, started, note="scoring failed; see log")
        raise


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--queue", action="store_true")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if sys.stdout is not None:
        print(SCOPE, flush=True)
    if args.prepare:
        prepare()
    elif args.smoke:
        smoke()
    else:
        try:
            queue()
        except BaseException:
            log("QUEUE crashed:\n" + traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
