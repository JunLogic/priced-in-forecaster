"""The one Qwen look at the frozen Kalshi cohort, forecast side: freeze checks, Q and Q0 messages, predictions.

Nothing here reads a truth or imports a scorer (a test checks the imports). ``scripts/qwen_test/forecast_cohort.py``
writes the predictions and hashes them into the done marker; the analysis is in :mod:`implied.qwen_test.analysis`,
used only by ``scripts/qwen_test/score_qwen_cohort.py``.

Q = the trained model on the HP message of the capped clue-only context (``distill.data.make_prompt``, D-71 caps).
Q0 = the same model on the same message with an empty clue list (``"clues":[]``, the form the 124 no-clue cohort
tasks and the no-clue TRAIN tasks already have), so Q0 differs from Q only by the clues (draft section 2).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Callable, Mapping, Optional

from implied.distill import data as D

from .probe import sha256_file

__all__ = ["FREEZE_PATH", "CONTEXTS_SHA256", "B_FIT_SHA256", "ARMS", "CohortRefused", "parse_freeze", "freeze_commit",
           "check_inputs", "check_adapter", "check_caps", "q_message", "q0_message", "cohort_rows", "forecast"]

FREEZE_PATH = "docs/build/QWEN_KALSHI_FREEZE.md"
FREEZE_BLOCK = re.compile(r"```json qwen-freeze\n(.*?)\n```", re.S)
CONTEXTS_SHA256 = "C6954687969BD967E26DA3D452FE80CA433FB5B1FD7BA2294575E704C32E45EA"  # FINAL STEP 1 table
B_FIT_SHA256 = "4999035795E9A34DE09E89438502E36AD89FF10DEE271166056CA844CCBD222B"
ARMS = ("Q", "Q0")
FREEZE_KEYS = ("candidate_id", "model", "target_mode", "adapter_sha256", "head_sha256", "config_sha256", "data_sha256",
               "lambda_Q", "lambda_Q0", "max_prompt_tokens", "caps", "contexts_sha256", "b_fit_sha256",
               "probe_sets_sha256", "q0_construction")


class CohortRefused(RuntimeError):
    pass


# ------------------------------------------------------------------ the freeze
def parse_freeze(text: str) -> dict:
    """The machine-readable block of the freeze: one fenced ```json qwen-freeze ... ``` object with every key of
    ``FREEZE_KEYS``, non-null (``head_sha256`` may be null only for a text-mode model)."""
    blocks = FREEZE_BLOCK.findall(text)
    if len(blocks) != 1:
        raise CohortRefused(f"the freeze must hold exactly one ```json qwen-freeze block, found {len(blocks)}")
    f = json.loads(blocks[0])
    missing = [k for k in FREEZE_KEYS if k not in f or (f[k] is None and not (k == "head_sha256"
                                                                                and f.get("target_mode") == "text"))]
    if missing:
        raise CohortRefused(f"the freeze block lacks {missing}")
    if f["q0_construction"] != "hp_message_empty_clues":
        raise CohortRefused(f"unknown q0_construction {f['q0_construction']!r}")
    for k in ("lambda_Q", "lambda_Q0"):
        if not 0.0 <= float(f[k]) <= 1.0:
            raise CohortRefused(f"{k} = {f[k]} is outside [0, 1]")
    return f


def _git(root: Path) -> Callable[..., str]:
    def run(*args) -> str:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            raise CohortRefused(f"git {' '.join(args)} failed: {out.stderr.strip()}")
        return out.stdout.strip()
    return run


def freeze_commit(root, rel: str = FREEZE_PATH) -> str:
    """The commit that added the freeze: it must hold that file alone, and the file must be unchanged since (working
    tree and index). As ``scripts/kalshi_confirm/run_forecast.freeze_commit``."""
    git = _git(Path(root))
    if not (Path(root) / rel).exists():
        raise CohortRefused(f"{rel} does not exist: no Qwen forecast on the cohort before the freeze")
    commit = git("log", "-1", "--format=%H", "--", rel)
    if not commit:
        raise CohortRefused(f"{rel} is not committed")
    if git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != rel:
        raise CohortRefused(f"{rel} must be committed on its own")
    if git("diff", commit, "--", rel) or git("diff", "--cached", commit, "--", rel):
        raise CohortRefused(f"{rel} differs from its freeze commit")
    return commit


def check_inputs(freeze: dict, contexts_path, b_fit_path, sha=None) -> None:
    sha = sha or sha256_file
    for name, path, frozen_sha in (("contexts.json", contexts_path, CONTEXTS_SHA256), ("b_fit.json", b_fit_path,
                                                                                         B_FIT_SHA256)):
        got = sha(path).upper()
        key = "contexts_sha256" if name == "contexts.json" else "b_fit_sha256"
        if got != str(freeze[key]).upper() or got != frozen_sha:
            raise CohortRefused(f"{name}: {got[:12]} differs from the freeze ({str(freeze[key])[:12]}) or the "
                                f"confirmation's FINAL table ({frozen_sha[:12]})")


def check_adapter(adapter_dir, freeze: dict, manifest: Optional[dict] = None, sha=None) -> dict:
    """The adapter (and the head, in soft mode) must have the freeze's hashes; so must the run manifest's config."""
    sha = sha or sha256_file
    d = Path(adapter_dir)
    got = {"adapter_sha256": sha(d / "adapter_model.safetensors").lower()}
    if freeze["target_mode"] == "soft":
        got["head_sha256"] = sha(d / "head.pt").lower()
    for k, v in got.items():
        if v != str(freeze[k]).lower():
            raise CohortRefused(f"{k} of {d} is {v[:12]}, the freeze says {str(freeze[k])[:12]}: only the frozen "
                                "adapter is ever scored on the cohort")
    if manifest is not None:
        if str(manifest.get("config_sha256", "")).lower() != str(freeze["config_sha256"]).lower():
            raise CohortRefused("the run manifest's config hash differs from the freeze")
        if (manifest.get("config") or {}).get("target_mode") != freeze["target_mode"]:
            raise CohortRefused("the run manifest's target_mode differs from the freeze")
    return got


def check_caps(freeze: dict) -> None:
    caps = freeze["caps"]
    now = {"max_clues": D.MAX_CLUES, "question_chars": D.QUESTION_CHARS, "target_chars": D.TARGET_CHARS}
    if {k: caps.get(k) for k in now} != now:
        raise CohortRefused(f"the code's context caps {now} differ from the freeze's {caps}")


# ------------------------------------------------------------------ messages and predictions
def q_message(row: dict, b: float) -> str:
    return D.make_prompt(row, b, "HP")


def q0_message(row: dict, b: float) -> str:
    return D.make_prompt(dict(row, clues=[]), b, "HP")


def cohort_rows(contexts: Mapping[str, dict], base: Mapping[str, float]) -> tuple:
    """({arm: [{"task_id", "prompt", "b"}]}, cap descriptives). Tasks in task-id order. As-of information only."""
    ids = sorted(contexts)
    arms = {"Q": [], "Q0": []}
    cut_clues = cut_question = 0
    for t in ids:
        r = contexts[t]
        b = float(base[r["stratum"]])
        arms["Q"].append({"task_id": t, "prompt": q_message(r, b), "b": b})
        arms["Q0"].append({"task_id": t, "prompt": q0_message(r, b), "b": b})
        cut_clues += len(r["clues"]) > D.MAX_CLUES
        cut_question += D.cap_context(r)["question"] != " ".join(str(r["question"]).split())
    return arms, {"tasks": len(ids), "tasks_with_clues_cut": cut_clues, "tasks_with_question_cut": cut_question,
                  "tasks_without_clues": sum(not contexts[t]["clues"] for t in ids)}


def forecast(contexts: Mapping[str, dict], base: Mapping[str, float], predict: Callable[[list], list]) -> dict:
    """``predict(rows) -> [{"task_id", "p", "fallback"}]`` (``distill.trainer.predict`` with the frozen adapter).
    Returns the predictions file body: ``{"arms": {"Q": {tid: {"p", "fallback"}}, "Q0": ...}, "caps": ...}``. Every
    task gets a prediction in both arms or this raises (the trainer never skips or truncates a prompt)."""
    arms, caps = cohort_rows(contexts, base)
    out: dict = {"arms": {}, "caps_descriptive": caps}
    for arm in ARMS:
        got = predict(arms[arm])
        by = {g["task_id"]: {"p": float(g["p"]), "fallback": bool(g["fallback"])} for g in got}
        if sorted(by) != sorted(contexts):
            raise CohortRefused(f"{arm}: predictions do not cover exactly the cohort tasks")
        bad = [t for t, v in by.items() if not 0.0 < v["p"] < 1.0]
        if bad:
            raise CohortRefused(f"{arm}: predictions outside (0, 1), e.g. {bad[:3]}")
        out["arms"][arm] = by
    return out
