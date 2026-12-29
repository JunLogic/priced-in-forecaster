"""D-74 sensitivity rule for the TUNE eval (Prompt 31; pinned in Prompt 52 for the rereview_tune MUST 1).

The rule is the file frozen on 7 Dec 2026 ~14:40, before any TUNE prediction or truth existed:
``E:\\priced-in-pc\\qwen_train1_notes\\d74_rule.py``, SHA-256 ``79f048bf…b721``. A byte-identical copy is committed as
:mod:`implied.distill.d74_rule_frozen`; this module takes ``is_fed``, ``quantities``, ``d74_pair`` and ``excluded``
from that copy and changes nothing in them (in particular the period token is ``re.match(r"(\\d{2})", ev)``, so
"2026" reads as "20"). The frozen rule wins over the Prompt 31 rewrite because it was fixed before any TUNE number.

D-74: "Every TUNE eval also reports a sensitivity excluding tasks whose *shown* CLUEs include a Fed-rate or
same-quantity count pair". The clues shown are the ones ``data.cap_context`` keeps (``data.shown_clue_order``: at most
``MAX_CLUES``, strongest first), so the rule is applied to those (Manko's PR 2 finding 1). :func:`pinned_excluded`
also refuses a TUNE row with more than ``MAX_CLUES`` clues, so "all clues in the context" and "shown clues" give the
same set, and refuses unless the set equals the committed list.

Pinned here (checked by :func:`pinned_excluded`, which the freeze, the truth read and the report all call):
  * ``RULE_SHA256``      the frozen rule file (the committed copy is hashed at every call);
  * ``EXCLUDED_SHA256``  ``eval/qwen_train1/d74_excluded_tune.json`` (14 = 10 Fed + 4 count), hashed with CRLF read
                         as LF, because Prompt 31 wrote it with CRLF on Windows and git stores it with LF;
  * ``CONTEXTS_TUNE_SHA256``  ``runs/distill_data/contexts_tune.json`` (the 604 TUNE contexts, raw bytes).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Mapping, Optional

from . import data as D
from .d74_rule_frozen import FED_SERIES, d74_pair, excluded, is_fed, quantities  # noqa: F401  (the frozen rule)

__all__ = ["FED_SERIES", "is_fed", "quantities", "d74_pair", "excluded", "shown_clue_ids", "excluded_tasks",
           "excluded_tasks_all_clues", "pinned_excluded", "D74Mismatch", "RULE_SHA256", "EXCLUDED_SHA256",
           "CONTEXTS_TUNE_SHA256", "RULE_FILE", "EXCLUDED_FILE", "N_EXCLUDED", "sha256_lf"]

ROOT = Path(__file__).resolve().parents[3]
RULE_FILE = Path(__file__).resolve().parent / "d74_rule_frozen.py"
EXCLUDED_FILE = ROOT / "eval" / "qwen_train1" / "d74_excluded_tune.json"
RULE_SHA256 = "79f048bfe9fd11bd83a877d27acdf7f8d9c1740416a165d72787d39b3185b721"
EXCLUDED_SHA256 = "0ff9c32dc7382cc16aee4e7b3bd9ada4ef1a8e275dc15941bacac627dd8405d9"  # LF bytes (CRLF copy: ad09c095…)
CONTEXTS_TUNE_SHA256 = "6ecdc4c4f31f5dc5625befa7e02defa192578f566ade083d1142ccab6bb3fd08"
N_EXCLUDED = {"fed": 10, "count": 4}


class D74Mismatch(RuntimeError):
    """The D-74 inputs or the computed set differ from the pinned ones. STOP and report; never pick a set."""


def sha256_lf(path) -> str:
    """SHA-256 of a text file with CRLF read as LF (the same value on a Windows and a Linux checkout)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shown_clue_ids(row: Mapping) -> list:
    """The ids of the clues the prompt shows (``data.shown_clue_order``, the order ``cap_context`` uses)."""
    return [row["clues"][i]["id"] for i in D.shown_clue_order(row)]


def excluded_tasks(ctx_rows: Mapping[str, dict]) -> dict:
    """{task_id: 'fed' | 'count'} over clue-only context rows, on the SHOWN clues (D-74 wording)."""
    out = {}
    for tid, r in ctx_rows.items():
        why = excluded(r["target_id"], shown_clue_ids(r) if r.get("clues") else [])
        if why:
            out[tid] = why
    return out


def excluded_tasks_all_clues(ctx_rows: Mapping[str, dict]) -> dict:
    """The same rule on every clue in the context row (the Prompt 31 reading); used only to show both agree."""
    out = {}
    for tid, r in ctx_rows.items():
        why = excluded(r["target_id"], [c["id"] for c in r.get("clues", [])])
        if why:
            out[tid] = why
    return out


def _frozen_file_rule(rule_file):
    spec = importlib.util.spec_from_file_location("_d74_rule_file_check", rule_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pinned_excluded(ctx_rows: Mapping[str, dict], contexts_path, *, excluded_file=None, rule_file=None) -> dict:
    """The D-74 set of the TUNE contexts, or :class:`D74Mismatch`. Checks, in order: the rule file's hash; the
    contexts file's hash; the committed list's hash and the contexts hash written in it; no row with more clues than
    ``MAX_CLUES``; the set on shown clues == the set on all clues == the frozen file's own functions run on the shown
    clues == the committed list. Returns ``{"excluded": {...}, "by": {...}, hashes...}`` for the freeze and report."""
    excluded_file = Path(EXCLUDED_FILE if excluded_file is None else excluded_file)
    rule_file = Path(RULE_FILE if rule_file is None else rule_file)
    got = sha256_lf(rule_file)
    if got != RULE_SHA256:
        raise D74Mismatch(f"{rule_file}: sha256 {got}, the frozen D-74 rule is {RULE_SHA256}")
    got = _sha256(contexts_path)
    if got != CONTEXTS_TUNE_SHA256:
        raise D74Mismatch(f"{contexts_path}: sha256 {got}, the TUNE contexts are {CONTEXTS_TUNE_SHA256}")
    got = sha256_lf(excluded_file)
    if got != EXCLUDED_SHA256:
        raise D74Mismatch(f"{excluded_file}: sha256 {got} (LF), the committed D-74 list is {EXCLUDED_SHA256}")
    committed = json.loads(excluded_file.read_text(encoding="utf-8"))
    if str(committed.get("contexts_tune_sha256", "")).lower() != CONTEXTS_TUNE_SHA256:
        raise D74Mismatch(f"{excluded_file} was computed on contexts {committed.get('contexts_tune_sha256')}")
    over = sorted(t for t, r in ctx_rows.items() if len(r.get("clues") or []) > D.MAX_CLUES)
    if over:
        raise D74Mismatch(f"{len(over)} TUNE row(s) have more than MAX_CLUES={D.MAX_CLUES} clues, for example "
                          f"{over[:3]}: 'shown' and 'all' clues could differ")
    shown = excluded_tasks(ctx_rows)
    every = excluded_tasks_all_clues(ctx_rows)
    frozen = _frozen_file_rule(rule_file)
    by_file = {t: w for t, r in ctx_rows.items() if (w := frozen.excluded(r["target_id"], shown_clue_ids(r)))}
    if not shown == every == by_file == committed["excluded"]:
        raise D74Mismatch(f"D-74 sets differ: shown {len(shown)}, all clues {len(every)}, frozen file {len(by_file)}, "
                          f"committed {len(committed['excluded'])}. STOP: do not pick one")
    by = {k: sum(v == k for v in shown.values()) for k in ("fed", "count")}
    return {"excluded": dict(sorted(shown.items())), "by": by, "n": len(shown),
            "rule_sha256": RULE_SHA256, "excluded_file_sha256_lf": EXCLUDED_SHA256,
            "contexts_tune_sha256": CONTEXTS_TUNE_SHA256, "max_clues": D.MAX_CLUES,
            "max_clues_in_tune": max((len(r.get("clues") or []) for r in ctx_rows.values()), default=0),
            "applied_to": "shown clues (data.shown_clue_order, as cap_context)"}


def expected_counts_ok(info: Mapping, expected: Optional[Mapping] = None) -> bool:
    """True when the pinned set has the expected 10 Fed + 4 count (Prompt 52: a different count means STOP)."""
    return dict(info["by"]) == dict(N_EXCLUDED if expected is None else expected)
