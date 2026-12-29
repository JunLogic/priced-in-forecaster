"""``assert_trainable(rows)``: refuse evaluation-only rows as training data (D-49, M2-S8).

The method's questions are live ones, asked after 2026-12-01. Their Tasks, Targets and bank manifests carry
``evaluation_only: true``. Any builder of training rows calls this next to ``forecaster.exclusions.check_rows`` (which
checks events, not dates). Open decision for the architecture chat: fitting H1 on our own scored forecasts needs an
explicit exception to D-49.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Iterable, Optional

__all__ = ["EVALUATION_FROM", "EvaluationOnlyError", "assert_trainable"]

EVALUATION_FROM = "2026-12-01"  # D-49: nothing with an as_of on or after this date (UTC) is training data
_FROM_TS = datetime.fromisoformat(EVALUATION_FROM).replace(tzinfo=timezone.utc).timestamp()
_DATE_KEYS = ("as_of", "as_of_ts", "as_of_utc")


class EvaluationOnlyError(ValueError):
    """A row that may only be evaluated on was offered as training data."""


def _ts(v) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    d = datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def assert_trainable(rows: Iterable, where: str = "training rows") -> int:
    """Raise ``EvaluationOnlyError`` if any row (a dict, a JSON line or a pydantic model) is marked
    ``evaluation_only``, has an as_of on or after ``EVALUATION_FROM``, or states no as_of at all (it cannot be shown
    to be trainable). Returns the number of rows."""
    bad, n = [], 0
    for n, row in enumerate(rows, 1):
        r = json.loads(row) if isinstance(row, str) else row.model_dump() if hasattr(row, "model_dump") else row
        name = r.get("task_id") or r.get("record_id") or f"row {n}"
        dates = [t for t in (_ts(r.get(k)) for k in _DATE_KEYS) if t is not None]
        if r.get("evaluation_only"):
            bad.append(f"{name}: evaluation_only")
        elif not dates:
            bad.append(f"{name}: no as_of")
        elif max(dates) >= _FROM_TS:
            bad.append(f"{name}: as_of on or after {EVALUATION_FROM}")
    if bad:
        raise EvaluationOnlyError(f"{where}: {len(bad)} of {n} rows are not training data (D-49): {bad[:5]}")
    return n
