"""Audit Haiku reply formats from its completed journal, without scoring."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from . import run_haiku as original
from .baselines import OUT, sha256
from .relaunch_common import frozen
from .run_think import records
from .think_common import SCOPE

AUDIT = OUT / "haiku_parse_audit.json"
CATEGORIES = (
    "accepted", "code_fenced_otherwise_valid", "missing_keys", "extra_keys", "out_of_range",
    "non_numeric", "truncated_or_empty", "cli_error", "other",
)
# A complete, outer triple-backtick fence, with an optional JSON label.
FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*(.*?)```\s*\Z", re.DOTALL)


class ObjectPairs(list):
    """Keep JSON objects distinct from arrays and retain duplicate keys."""


def decode_object(text):
    try:
        value = json.loads(text, object_pairs_hook=ObjectPairs)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, ObjectPairs) else None


def unwrap_object(text):
    """Return object pairs and the first syntax route that succeeds."""
    if not isinstance(text, str):
        return None, "unparsed"
    value = decode_object(text)
    if value is not None:
        return value, "plain"
    fence = FENCE.fullmatch(text)
    if fence:
        value = decode_object(fence[1])
        if value is not None:
            return value, "fence"
    left, right = text.find("{"), text.rfind("}")
    if 0 <= left < right:
        value = decode_object(text[left:right + 1])
        if value is not None:
            return value, "outer_span"
    return None, "unparsed"


def parse_amended(text, expected):
    pairs, _ = unwrap_object(text)
    if pairs is None or {k for k, _ in pairs} != set(expected):
        return {}
    counts = Counter(k for k, _ in pairs)
    # Validate each result separately once the exact set of requested keys is present.
    return {k: float(v) for k, v in pairs if counts[k] == 1 and type(v) in (int, float) and 0.01 <= v <= 0.99}


def reasons(entry, strict, amended):
    """An exclusive primary category and all identified rejection reasons."""
    if entry["status"] != "reply":
        return ("cli_error",)
    text, expected = entry.get("raw_reply", ""), set(entry["task_ids"])
    pairs, route = unwrap_object(text)
    if pairs is None:
        body = text.strip() if isinstance(text, str) else ""
        if not body or entry.get("stop_reason") in ("max_tokens", "length") or ("{" in body and "}" not in body):
            return ("truncated_or_empty",)
        return ("other",)
    if len(strict) == len(expected):
        return ("accepted",)
    if route == "fence" and len(amended) == len(expected):
        return ("code_fenced_otherwise_valid",)
    found = Counter(k for k, _ in pairs)
    issues = []
    if expected - found.keys():
        issues.append("missing_keys")
    if found.keys() - expected:
        issues.append("extra_keys")
    if any(k in expected and type(v) in (int, float) and not 0.01 <= v <= 0.99 for k, v in pairs):
        issues.append("out_of_range")
    if any(k in expected and type(v) not in (int, float) for k, v in pairs):
        issues.append("non_numeric")
    if route != "plain" or any(n > 1 for n in found.values()) or not issues:
        issues.append("other")
    return tuple(issues)


@dataclass
class Batch:
    arm: str
    keys: dict
    strict: dict = field(default_factory=dict)
    amended: dict = field(default_factory=dict)
    attempts: int = 0


def inspect_journal():
    """Return a count-only audit and the first validated values for later scoring."""
    if not original.DONE.is_file():
        raise SystemExit(f"Waiting for {original.DONE}")
    done = json.loads(original.DONE.read_text(encoding="utf-8"))
    digest = sha256(original.ATTEMPTS)
    if done["config"]["freeze_commit"] != frozen(original.FREEZE) or digest != done["attempts_sha256"]:
        raise ValueError("Haiku journal or freeze differs from its completion marker")
    source = iter(records(original.ATTEMPTS))
    header = next(source)
    if header["kind"] != "header" or header["config"] != done["config"]:
        raise ValueError("Haiku journal header differs")

    batches, pending = {}, None
    groups = {arm: {str(i): {"validation_attempts": 0, "quota_events": 0, "primary": Counter(),
                             "all_reasons": Counter(), "strict_valid_keys": 0, "amended_valid_keys": 0}
                    for i in (1, 2)} for arm in original.ARMS}
    total_requests = 0
    fields = ("batch", "arm", "validation_attempt", "task_ids", "prompt_sha256")
    for entry in source:
        index, arm, attempt = entry["batch"], entry["arm"], entry["validation_attempt"]
        if entry["kind"] == "start" and pending is None:
            if index not in batches:
                if index != len(batches) + 1 or attempt != 1:
                    raise ValueError("unexpected first Haiku batch attempt")
                batches[index] = Batch(arm, entry["task_ids"])
            pending = entry
            total_requests += 1
            continue
        if entry["kind"] != "result" or pending is None or any(entry[k] != pending[k] for k in fields):
            raise ValueError("Haiku request and result disagree")
        pending = None
        batch = batches[index]
        expected = {key: value for key, value in batch.keys.items() if key not in batch.strict}
        if batch.arm != arm or attempt != batch.attempts + 1 or entry["task_ids"] != expected:
            raise ValueError("Haiku journal requests differ from original selective re-ask")
        group = groups[arm][str(attempt)]
        if entry["status"] == "limit":
            group["quota_events"] += 1
            continue
        batch.attempts += 1
        text = entry.get("raw_reply", "")
        strict = original.parse_reply(text, expected) if entry["status"] == "reply" else {}
        amended = parse_amended(text, expected) if entry["status"] == "reply" else {}
        why = reasons(entry, strict, amended)
        group["validation_attempts"] += 1
        group["primary"][why[0]] += 1
        group["all_reasons"].update(why)
        group["strict_valid_keys"] += len(strict)
        group["amended_valid_keys"] += len(amended)
        batch.strict.update(strict)
        batch.amended.update({key: (p, attempt, entry.get("thinking")) for key, p in amended.items()
                              if key not in batch.amended})

    if pending is not None or len(batches) != done["batches"] or total_requests != done["requests"]:
        raise ValueError("Haiku audit did not cover the completed journal")
    counts, selections = {}, {}
    for arm in original.ARMS:
        matches = [b for b in batches.values() if b.arm == arm]
        tasks = sum(len(b.keys) for b in matches)
        first = sum(a == 1 for b in matches for _, a, _ in b.amended.values())
        second = sum(a == 2 for b in matches for _, a, _ in b.amended.values())
        strict_fallback = tasks - sum(len(b.strict) for b in matches)
        if {"tasks": tasks, "fallback": strict_fallback} != done["counts"][arm]:
            raise ValueError("audit could not reproduce strict fallback counts")
        counts[arm] = {"tasks": tasks, "strict_valid": tasks - strict_fallback, "strict_fallback": strict_fallback,
                       "amended_valid_first": first, "amended_valid_second": second,
                       "amended_fallback": tasks - first - second}
        for b in matches:
            for key, selected in b.amended.items():
                selections[b.keys[key], arm] = selected
    report = {"scope": SCOPE, "run_freeze": done["config"]["freeze_commit"], "attempts_sha256": digest,
              "categories": list(CATEGORIES), "total_requests": total_requests, "by_arm_and_attempt": groups,
              "task_validity": counts}
    return report, selections


def main():
    print(SCOPE, flush=True)
    report, _ = inspect_journal()
    with AUDIT.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for arm, counts in report["task_validity"].items():
        print(arm, json.dumps(counts))


if __name__ == "__main__":
    main()
