"""Build the distillation dataset from clue-only context rows (Prompt 21's tasks, when they exist).

Inputs are ``implied.confirm.contexts.build_rows`` rows (as-of information only: question, clues with price and strength,
the heuristic v1.2 prediction) and the per-stratum B. TRAIN rows get their target:

* PRIMARY ``realised_t7``: the realised price at as-of + 7 d, read by ``truth_fn`` (:class:`RealisedT7Reader`, which
  goes through ``implied.confirm.scoring.load_truths`` and the Kalshi scorer's D-49 seal check). It is called with TRAIN
  rows only, and only after the eligibility check (:func:`implied.distill.data.check_rows`) passed on them.
* ABLATION ``teacher:<model>``: forecasts from a JSONL file ``{"task_id", "p"}`` (Prompt 22).

TUNE rows never carry a realised value; a TUNE row may carry a teacher forecast (it is not truth).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from . import data as D

__all__ = ["load_context_rows", "load_teacher", "build_dataset", "RealisedT7Reader", "report"]


def load_context_rows(path) -> dict:
    """{task_id: row} from a ``contexts.json``-style file (``{"rows": {...}}``) or a JSONL of rows."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        body = json.loads(text)
        rows = body["rows"] if isinstance(body, dict) and "rows" in body else body
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(rows, list):
        rows = {r["task_id"]: r for r in rows}
    return rows


def load_teacher(path) -> dict:
    """{task_id: p} from a JSONL of ``{"task_id", "p"}`` rows. A repeated task id is an error."""
    out: dict = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["task_id"] in out:
            raise D.RowError(f"{path}: duplicate teacher forecast for {r['task_id']}")
        p = float(r["p"])
        if not 0.0 <= p <= 1.0:
            raise D.RowError(f"{path}: {r['task_id']}: p {p} is not a probability")
        out[r["task_id"]] = p
    return out


class RealisedT7Reader:
    """Reads the realised price at as-of + 7 d for TRAIN tasks: ``world.cache.at(target, as_of + 7 d, max_age=2 d)``
    through ``implied.confirm.scoring.load_truths`` (the one place that reads truth prices), after the Kalshi scorer
    confirms each target is known and opened before the D-49 seal."""

    def __init__(self, world, scorer=None):
        self.world, self.scorer = world, scorer

    def __call__(self, ctx_rows: Mapping[str, dict]) -> dict:
        from implied.confirm.scoring import ScoringRefused, load_truths

        if self.scorer is not None:
            unknown = [t for t, r in ctx_rows.items() if self.scorer.record(r["target_id"]) is None]
            if unknown:
                raise ScoringRefused(f"{len(unknown)} target(s) unknown to the scorer or opened after the seal, "
                                     f"for example {unknown[:3]}")
        return load_truths(self.world, {t: {"target_id": r["target_id"], "as_of": r["as_of"]}
                                        for t, r in ctx_rows.items()})


def build_dataset(train_ctx: Mapping[str, dict], tune_ctx: Mapping[str, dict], b: Mapping[str, float], *,
                  truth_fn: Optional[Callable] = None, teacher: Optional[Mapping[str, float]] = None,
                  teacher_name: str = "", primary: str = "realised_t7") -> list:
    """The dataset rows (TRAIN then TUNE, sorted by task id). ``primary``: "realised_t7" or "teacher"."""
    if primary not in ("realised_t7", "teacher"):
        raise ValueError(primary)
    if primary == "teacher" and not (teacher and teacher_name):
        raise ValueError("a teacher-target build needs the forecasts and the model name")
    if primary == "realised_t7" and truth_fn is None and train_ctx:
        raise ValueError("a realised-target build needs a truth reader")
    src_t = D.teacher_source(teacher_name) if teacher_name else None
    train = [D.make_row(train_ctx[t], "train", b[train_ctx[t]["stratum"]]) for t in sorted(train_ctx)]
    tune = [D.make_row(tune_ctx[t], "tune", b[tune_ctx[t]["stratum"]]) for t in sorted(tune_ctx)]
    # eligibility first: windows, exclusions, sports, event-disjointness. Only then is any truth read.
    D.check_rows(train + tune, "build_dataset (eligibility)", require_targets=False)
    if primary == "realised_t7":
        if any(r["split"] != "train" for r in train):
            raise D.RowError("a non-TRAIN row reached the truth reader")
        truth = truth_fn({r["task_id"]: train_ctx[r["task_id"]] for r in train}) if train else {}
        missing = [r["task_id"] for r in train if r["task_id"] not in truth]
        if missing:
            raise D.RowError(f"{len(missing)} TRAIN task(s) have no realised price, for example {missing[:3]}")
        for r in train:
            r["target_source"], r["target_p"] = "realised_t7", float(truth[r["task_id"]])
    if teacher is not None and src_t:
        if primary == "teacher":
            missing = [r["task_id"] for r in train if r["task_id"] not in teacher]
            if missing:
                raise D.RowError(f"{len(missing)} TRAIN task(s) have no teacher forecast, for example {missing[:3]}")
            for r in train:
                r["target_source"], r["target_p"] = src_t, float(teacher[r["task_id"]])
        for r in tune:
            if r["task_id"] in teacher:
                r["target_source"], r["target_p"] = src_t, float(teacher[r["task_id"]])
    rows = train + tune
    D.check_rows(rows, "build_dataset", require_targets=True)
    return rows


def report(rows: Sequence[dict]) -> dict:
    """Counts per split: events, tasks, strata, as-of months, categories, target sources."""
    out = {}
    for split in ("train", "tune"):
        rs = [r for r in rows if r["split"] == split]
        out[split] = {"tasks": len(rs), "events": len({r["event_id"] for r in rs}),
                      "strata": dict(sorted(Counter(r["stratum"] for r in rs).items())),
                      "as_of_months": dict(sorted(Counter(r["as_of"][:7] for r in rs).items())),
                      "categories": dict(sorted(Counter(str(r.get("category")) for r in rs).items())),
                      "target_sources": dict(sorted(Counter(str(r["target_source"]) for r in rs).items()))}
    out["sha256"] = D.rows_sha256(rows)
    return out
