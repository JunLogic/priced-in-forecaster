"""The analysis of the one Qwen look: the confirmation's scorer, with the freeze's lambdas and arms Q and Q0.

Used only by ``scripts/qwen_test/score_qwen_cohort.py``, after the one-look guard. Same KL, shrink, event-clustered
bootstrap (2,000 draws, seed 0), M2, M3, slices with and without crypto, D-67d sensitivities as
``implied.confirm.scoring.analyse``: :func:`analyse_qwen` runs that function with the freeze's lambdas (fitted on
TRAIN out-of-fold predictions, D-71) and renames the keys (HP -> Q, HP0 -> Q0). A test checks that with the
confirmation's lambdas it gives the confirmation's numbers.

M1q (the memory probe on Qwen) combines in code as D-67e: the ADAPTER's post-cutoff AUC lower 95% bound > 0.65 flags;
the base model's AUC is the no-memory reference, reported with the paired adapter-minus-base difference, never a flag.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Mapping, Optional

from implied.confirm import scoring

from .cohort import CohortRefused

__all__ = ["READINGS", "rename_keys", "analyse_qwen", "check_probe_inputs", "final_reading_qwen",
           "numbers_markdown_qwen"]

READINGS = {
    "inconclusive": "inconclusive: fallbacks",
    "confirmed": "confirmed: a Qwen3 clue-reader trained on pre-window prices beats B and v1.2 on fresh Kalshi events",
    "confounded": "confounded: possible memory; only the Q-vs-Q0 increment is interpretable",
    "not_confirmed": "not confirmed: the trained Qwen3 clue-reader does not beat both B and v1.2 on the cohort",
}
_FWD = re.compile(r"HP0|HP")
_BACK = re.compile(r"Q0|Q")


def rename_keys(obj, back: bool = False):
    """HP -> Q and HP0 -> Q0 in every dict key (``back``: the reverse). Values are left alone."""
    pat, rep = (_BACK, {"Q0": "HP0", "Q": "HP"}) if back else (_FWD, {"HP0": "Q0", "HP": "Q"})
    if isinstance(obj, dict):
        return {(pat.sub(lambda m: rep[m.group()], k) if isinstance(k, str) else k): rename_keys(v, back)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename_keys(v, back) for v in obj]
    return obj


def _has_q(obj) -> bool:
    if isinstance(obj, dict):
        return any((isinstance(k, str) and "Q" in k) or _has_q(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has_q(v) for v in obj)
    return False


@contextmanager
def _lambdas(lam_q: float, lam_q0: float):
    saved = dict(scoring.LAMBDA)
    scoring.LAMBDA.clear()
    scoring.LAMBDA.update({"HP": float(lam_q), "HP0": float(lam_q0)})
    try:
        yield
    finally:
        scoring.LAMBDA.clear()
        scoring.LAMBDA.update(saved)


def _reading(out: dict, m1_flag: bool) -> str:
    """The confirmation's reading rule (``scoring.reading``) with the Qwen texts."""
    if out["fallback"]["fallback_guard_tripped"]:
        return READINGS["inconclusive"]
    if out["primary_pass"]:
        mem = out["memory"]
        return READINGS["confounded"] if (mem["M2_flag"] or mem["M3_flag"] or m1_flag) else READINGS["confirmed"]
    return READINGS["not_confirmed"]


def analyse_qwen(rows: dict, preds: dict, base: dict, truth: dict, lambdas: Mapping[str, float], **kw) -> dict:
    """``scoring.analyse`` with ``lambdas`` {"Q", "Q0"} and arms Q, Q0. ``kw``: ``sealed``, ``pm_base``,
    ``clusters`` as there. The confirmation's LAMBDA is restored afterwards, also on an error."""
    with _lambdas(lambdas["Q"], lambdas["Q0"]):
        out = scoring.analyse(rows, {"HP": preds["Q"], "HP0": preds["Q0"]}, base, truth, **kw)
    if _has_q(out):
        raise CohortRefused("the confirmation's output has a key with 'Q' in it: the renaming would be ambiguous")
    out = rename_keys(out)
    out["lambdas"] = {"Q": float(lambdas["Q"]), "Q0": float(lambdas["Q0"]), "source": "TRAIN out-of-fold (D-71)"}
    out["memory"]["M1"] = "combined by final_reading_qwen() from the adapter's M1q result; not part of 'flag' here"
    out["reading_before_M1"] = _reading(out, False)
    out["reading_note"] = "reading_before_M1 (M2 and M3 only) is NOT the final reading; see final_reading_qwen()"
    return out


def check_probe_inputs(probe_adapter: Optional[dict], probe_base: Optional[dict], freeze: dict,
                       sets_sha256: Optional[str] = None) -> tuple:
    """(M1q of the adapter, M1q of the base) via ``scoring.m1_reading`` (frozen sets, flag consistency). Refuses a
    missing result, an adapter result for another adapter than the frozen one, or a base result run with an adapter."""
    if probe_base is None:
        raise CohortRefused("no base-model M1q result (the no-memory reference is pre-registered)")
    if probe_adapter is None:
        raise CohortRefused("no adapter M1q result")
    if str(probe_adapter.get("adapter_sha256") or "").lower() != str(freeze["adapter_sha256"]).lower():
        raise CohortRefused("the adapter M1q result is not for the frozen adapter")
    if probe_base.get("adapter_sha256"):
        raise CohortRefused("the base M1q result was run with an adapter")
    return scoring.m1_reading(probe_adapter, sets_sha256), scoring.m1_reading(probe_base, sets_sha256)


def final_reading_qwen(scored: Optional[dict], probe_adapter: Optional[dict], probe_base: Optional[dict],
                       freeze: dict, sets_sha256: Optional[str] = None) -> dict:
    """The final reading from the cohort analysis and both M1q results; refuses if any is missing."""
    if scored is None:
        raise CohortRefused("no cohort analysis: no final reading")
    m1, m1_base = check_probe_inputs(probe_adapter, probe_base, freeze, sets_sha256)
    mem = scored["memory"]
    flags = [n for n, on in (("M1", m1["M1_flag"]), ("M2", mem["M2_flag"]), ("M3", mem["M3_flag"])) if on]
    line = _reading(scored, m1["M1_flag"])
    return {"reading": line, "memory_flags_raised": flags, "M1": m1,
            "M1_base_reference": {**m1_base, "M1_flag": None, "note": "reference only, never a flag"},
            "M1_adapter_minus_base": probe_adapter.get("vs_base"),
            "M2": {"M2_flag": mem["M2_flag"], "Q0_direction_rate": mem["M2_Q0_direction_rate"],
                   "lower_95": mem["M2_lower_95"], "threshold": scoring.M2_THRESHOLD},
            "M3": {"M3_flag": mem["M3_flag"], "G1_late_mean": mem["M3_G1_late_mean"], "late_tasks": mem["M3_late_tasks"],
                   "G1_mean": scored["G1"]["mean"], "late_from": scoring.LATE_FROM},
            "G1_pass": scored["G1"]["pass"], "G2_pass": scored["G2"]["pass"],
            "fallback_guard_tripped": scored["fallback"]["fallback_guard_tripped"],
            "changed_by_M1": line != scored.get("reading_before_M1", line)}


def numbers_markdown_qwen(out: dict, final: dict) -> str:
    """The confirmation's numbers file (``scoring.numbers_markdown``) on the renamed-back analysis, relabelled for
    Qwen, plus the base-model reference and the cap descriptives."""
    text = scoring.numbers_markdown(rename_keys(out, back=True), final)
    text = text.replace("# Kalshi confirmation: numbers (written by score_confirm.py; no hand edits)",
                        "# Qwen cohort test: numbers (written by score_qwen_cohort.py; no hand edits)")
    text = re.sub(r"(?<![A-Za-z])HP0", "Q0", text)  # also inside names such as HP0_shrunk
    text = re.sub(r"(?<![A-Za-z])HP(?![A-Za-z0-9])", "Q", text)
    base, diff = final["M1_base_reference"], (final.get("M1_adapter_minus_base") or {}).get("post_cutoff") or {}
    extra = ["## M1q reference (base model, never a flag)", "",
             f"- base post-cutoff AUC {base['post_cutoff_auc']} [{base['post_cutoff_lower_95']}, "
             f"{base['post_cutoff_upper_95']}]; base 'positive_control' AUC {base['positive_control_auc']} (for Qwen "
             "this set is also after the training-data boundary)",
             f"- adapter minus base, post_cutoff, paired: {diff.get('diff')} [{diff.get('lo')}, {diff.get('hi')}]",
             "", f"Lambdas (TRAIN OOF, D-71): Q {out['lambdas']['Q']}, Q0 {out['lambdas']['Q0']}."]
    if out.get("caps_descriptive"):
        extra += ["", f"Context caps (descriptive): {json.dumps(out['caps_descriptive'], sort_keys=True)}"]
    return text + "\n" + "\n".join(extra) + "\n"
