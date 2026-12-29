"""ForecastRecord: the one JSON object a method run produces (DESIGN_method_v0.md steps 1-8).

Stable contract for every later phase (bank, runners, leak scanner, scorers, demo). Changing a
field, a type or a validator bumps METHOD_VERSION (version.py). Top-level layout::

    record_id      str, unique per record (the task gives it)
    mode           "forecast" | "hidden_price" | "stale_anchor" | "no_market"
    as_of          UTC ISO timestamp the forecast is made "as of" (tz-aware; "Z" preferred)
    question       Question       step 1: question_id, text, resolution_criteria, deadline,
                                  edge_cases, venue, market_ticker, event_ticker, family_id,
                                  family_relation {ladder?, exclusive?, implies[]}
    base_rate      BaseRate       step 2: reference_class, p0, n, source, computation,
                                  source_published_at
    decomposition  Decomposition? step 3: sub_questions[{id, text, p, reason}], formula,
                                  expression (custom_expression only), combined_p
    evidence       [Evidence]     step 4: id, claim, source_url, published_at, retrieved_at,
                                  direction "up"|"down"|"neutral", log_lr, reason, enabled
    updates        Updates        step 5: prior_source "base_rate"|"decomposition", prior,
                                  logit_prior, sum_log_lr, logit_q_raw, q_raw
    calibration    Calibration    step 6: method "identity"|"H1", params, q
    q              float          the final probability (== calibration.q)
    coherence      [CoherenceItem] step 7: related_question_id, relation, constraint, values, ok
    log            RunLog         step 8: runner_id, model, method_version, tool_calls,
                                  retrieval_log, market_price_seen, anchor_price, anchor_as_of,
                                  transcript_path, started_at, finished_at
    chain          Chain          prev_hash, hash (filled by the chain module; null when fresh)
    change_log     [ChangeEntry]  daily updates: as_of, evidence_added/removed/changed, q_before,
                                  q_after, reason
    notes          str?           free text

Arithmetic rule (arithmetic.py): q_raw = clip(expit(logit(clip(prior)) + sum of log_lr over
ENABLED evidence)), prior = p0 or decomposition.combined_p; clip to [1e-6, 1 - 1e-6].

What the schema enforces (a parse failure = L1 check "schema" fails): field names (extra fields
are forbidden, except inside log.tool_calls / log.retrieval_log entries, which runners may extend),
types, probabilities in [0, 1], finite log-odds, tz-aware timestamps, http(s) source URLs, unique
evidence and sub-question ids, sub-question ids usable in expressions, an expression for
custom_expression, a decomposition when prior_source is "decomposition", and a family_id
whenever family_relation is set.

What it deliberately leaves to the L1 checker (so the record parses and the report says exactly
what is wrong): the arithmetic, missing base-rate n/source, missing or late source dates,
direction-vs-sign, the large-update source rule, mode consistency and coherence.

Timestamps are kept as the strings the agent wrote (JSON round-trips exactly); use
``parse_utc`` / ``parse_when`` to compare them. ``parse_when`` reads a date-only value
("2026-12-10") as the END of that UTC day, so a date-only source dated on the as_of day is
treated as later than as_of (strict dating rule, see SKILL.md).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Annotated, Any, Iterable, Iterator, Literal, Optional, Union
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from .version import METHOD_VERSION_PARTS

MODES = ("forecast", "hidden_price", "stale_anchor", "no_market")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_IDS = {"min", "max"}


# --------------------------------------------------------------------------- time parsing

def parse_utc(value: str) -> datetime:
    """Parse a tz-aware ISO timestamp ("...Z" or "...+hh:mm") to an aware UTC datetime.
    Naive timestamps and date-only strings raise ValueError."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp must be a non-empty string")
    s = value.strip()
    if _DATE_RE.match(s):
        raise ValueError(f"{value!r} is a date, a full UTC timestamp is required")
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        raise ValueError(f"{value!r} is not an ISO timestamp") from None
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{value!r} has no time zone (use Z for UTC)")
    return dt.astimezone(timezone.utc)


def parse_when(value: str) -> datetime:
    """Like parse_utc but also accepts a date-only "YYYY-MM-DD", read as the END of that UTC day
    (23:59:59.999999), the conservative reading for the dating rule."""
    if isinstance(value, str) and _DATE_RE.match(value.strip()):
        d = datetime.strptime(value.strip(), "%Y-%m-%d").date()
        return datetime.combine(d, time.max, tzinfo=timezone.utc)
    return parse_utc(value)


def _check_utc(v: str) -> str:
    parse_utc(v)
    return v


def _check_when(v: str) -> str:
    parse_when(v)
    return v


def _check_url(v: str) -> str:
    parts = urlsplit(v.strip()) if isinstance(v, str) else None
    if not parts or parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{v!r} is not an http(s) URL with a host")
    return v


def _check_nonempty(v: str) -> str:
    if not v.strip():
        raise ValueError("must not be empty")
    return v


def _check_ident(v: str) -> str:
    if not _IDENT_RE.match(v) or v in _RESERVED_IDS:
        raise ValueError(f"{v!r} must be an identifier (letters, digits, _; not min/max)")
    return v


UtcStr = Annotated[str, AfterValidator(_check_utc)]
WhenStr = Annotated[str, AfterValidator(_check_when)]
UrlStr = Annotated[str, AfterValidator(_check_url)]
NonEmptyStr = Annotated[str, AfterValidator(_check_nonempty)]
IdentStr = Annotated[str, AfterValidator(_check_ident)]
Prob = Annotated[float, Field(ge=0.0, le=1.0)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- step 1: question

class LadderFacet(_Strict):
    """This question is one rung of a ladder: across the rungs of ``ladder_id`` in one family,
    q must be ``monotone`` in ``order_key`` (e.g. threshold 3.0, 3.5, 4.0 for "CPI >= x" is
    "nonincreasing"; a date ladder "by <date>" uses an ordinal date as key, "nondecreasing")."""
    ladder_id: str = "default"
    order_key: Finite
    monotone: Literal["nondecreasing", "nonincreasing"]


class ExclusiveFacet(_Strict):
    """This question is one outcome of a mutually exclusive group: the group's q's sum to <= 1,
    and to exactly 1 (within l1.EXHAUSTIVE_SUM_TOL) if ``exhaustive`` and all ``n_outcomes``
    members are in the batch."""
    group: str = "default"
    exhaustive: bool = False
    n_outcomes: Optional[Annotated[int, Field(ge=1)]] = None


class Implication(_Strict):
    """YES on this question implies YES on ``question_id``, so q(this) <= q(question_id).
    kind "conjunction": this is "A and B", question_id is A (or B).
    kind "primary_general": this is "wins the general", question_id is "wins the primary".
    kind "subset": any other implication."""
    question_id: NonEmptyStr
    kind: Literal["conjunction", "primary_general", "subset"] = "subset"


class FamilyRelation(_Strict):
    ladder: Optional[LadderFacet] = None
    exclusive: Optional[ExclusiveFacet] = None
    implies: list[Implication] = Field(default_factory=list)


class Question(_Strict):
    question_id: NonEmptyStr
    text: NonEmptyStr
    resolution_criteria: NonEmptyStr
    deadline: WhenStr
    edge_cases: list[str] = Field(default_factory=list)
    venue: Optional[str] = None
    market_ticker: Optional[str] = None
    event_ticker: Optional[str] = None
    family_id: Optional[str] = None
    family_relation: Optional[FamilyRelation] = None

    @model_validator(mode="after")
    def _family(self):
        if self.family_relation is not None and not (self.family_id or "").strip():
            raise ValueError("family_relation is set but family_id is empty")
        return self


# --------------------------------------------------------------------------- steps 2-4

class BaseRateTool(_Strict):
    """method-v0.4 (D-88.2): the base-rate tool output the RUNNER copied into the record; the model never types these.
    L1 ``base_rate_tool`` checks that one logged tool output has exactly these n, k, rate and query_hash."""
    n: int
    k: int
    rate: Prob                                   # the tool's p0 = (k + 1) / (n + 2)
    query: Optional[dict] = None                 # the tool's canonical query (question, horizon, category, series, as_of, ...)
    query_hash: NonEmptyStr
    rate_event_weighted: Optional[Prob] = None
    ci95: Optional[list[float]] = None
    ci95_event_weighted: Optional[list[float]] = None
    n_model: Optional[int] = None                # the n the model had written (kept for audit; base_rate.n is the tool's)
    filled_by: str = "runner"


class BaseRate(_Strict):
    reference_class: NonEmptyStr
    p0: Prob
    n: Optional[int] = None          # L1 "base_rate" requires n >= 1
    source: Optional[str] = None     # L1 "base_rate" requires a non-empty source
    computation: str = ""            # L1 "base_rate" requires how p0 was computed
    source_published_at: Optional[WhenStr] = None  # if given, L1 "source_dates" checks <= as_of
    tool: Optional[BaseRateTool] = None  # method-v0.4: filled by the runner from the logged base-rate output (D-88.2)


class SubQuestion(_Strict):
    id: IdentStr
    text: NonEmptyStr
    p: Prob
    reason: str = ""


class Decomposition(_Strict):
    sub_questions: list[SubQuestion] = Field(min_length=1)
    formula: Literal["product", "noisy_or", "sum_exclusive", "custom_expression"]
    expression: Optional[str] = None
    combined_p: Prob

    @model_validator(mode="after")
    def _ids_and_expression(self):
        ids = [s.id for s in self.sub_questions]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate sub-question ids: {ids}")
        if self.formula == "custom_expression" and not (self.expression or "").strip():
            raise ValueError("formula custom_expression needs an expression")
        return self


class Evidence(_Strict):
    id: NonEmptyStr
    claim: NonEmptyStr
    source_url: UrlStr
    published_at: Optional[WhenStr] = None   # L1 "source_dates" requires it and <= as_of
    retrieved_at: Optional[UtcStr] = None
    direction: Literal["up", "down", "neutral"]
    log_lr: Finite
    reason: str = ""
    enabled: bool = True


# --------------------------------------------------------------------------- steps 5-7

class Updates(_Strict):
    prior_source: Literal["base_rate", "decomposition"]
    prior: Prob
    logit_prior: Finite
    sum_log_lr: Finite
    logit_q_raw: Finite
    q_raw: Prob


class Calibration(_Strict):
    method: Literal["identity", "H1"] = "identity"
    params: dict[str, float] = Field(default_factory=dict)  # H1: a, b, w, base_rate
    q: Prob


class CoherenceItem(_Strict):
    related_question_id: NonEmptyStr
    relation: NonEmptyStr     # free text, e.g. "implies", "implied_by", "ladder", "exclusive"
    constraint: NonEmptyStr   # e.g. "q(self) <= q(KXFED-26DEC-T4.00)"
    values: dict[str, float] = Field(default_factory=dict)  # "self" must equal the record's q
    ok: bool


# --------------------------------------------------------------------------- step 8: log

class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")   # runners may add fields (duration, ok, ...)
    tool: str
    input: Any = None
    at: Optional[str] = None


class RetrievalEntry(BaseModel):
    model_config = ConfigDict(extra="allow")   # runners may add fields (status, title, ...)
    url: str
    retrieved_at: Optional[str] = None


class NewsSnapshot(_Strict):
    id: NonEmptyStr
    sha256: str = Field(pattern=r'^[a-f0-9]{64}$')


class RunLog(_Strict):
    runner_id: NonEmptyStr
    model: NonEmptyStr
    method_version: NonEmptyStr
    news_snapshot: Optional[NewsSnapshot] = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    retrieval_log: list[RetrievalEntry] = Field(default_factory=list)
    market_price_seen: Optional[Prob] = None   # must be null in hidden_price mode (L1)
    anchor_price: Optional[Prob] = None        # required in stale_anchor mode (L1)
    anchor_as_of: Optional[UtcStr] = None
    transcript_path: Optional[str] = None
    started_at: Optional[UtcStr] = None
    finished_at: Optional[UtcStr] = None


class Chain(_Strict):
    prev_hash: Optional[str] = None
    hash: Optional[str] = None


class ChangeEntry(_Strict):
    as_of: UtcStr
    evidence_added: list[str] = Field(default_factory=list)
    evidence_removed: list[str] = Field(default_factory=list)
    evidence_changed: list[str] = Field(default_factory=list)
    q_before: Prob
    q_after: Prob
    reason: NonEmptyStr


# --------------------------------------------------------------------------- the record

class ForecastRecord(_Strict):
    record_id: NonEmptyStr
    mode: Literal["forecast", "hidden_price", "stale_anchor", "no_market"]
    as_of: UtcStr
    question: Question
    base_rate: BaseRate
    decomposition: Optional[Decomposition] = None
    evidence: list[Evidence] = Field(default_factory=list)
    updates: Updates
    calibration: Calibration
    q: Prob
    coherence: list[CoherenceItem] = Field(default_factory=list)
    log: RunLog
    chain: Chain = Field(default_factory=Chain)
    change_log: list[ChangeEntry] = Field(default_factory=list)
    notes: Optional[str] = None

    @model_validator(mode="after")
    def _cross_fields(self):
        ids = [e.id for e in self.evidence]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"duplicate evidence ids: {dup}")
        if self.updates.prior_source == "decomposition" and self.decomposition is None:
            raise ValueError("updates.prior_source is 'decomposition' but decomposition is null")
        return self

    @property
    def as_of_dt(self) -> datetime:
        return parse_utc(self.as_of)


# --------------------------------------------------------------------------- method-v0.6: a record in parts (harness-v0.4)
#
# Subclasses, so that nothing about an older record changes. Every v0.6 record of this kind (the number is also used by a runner version, see version.py) has a decomposition of 1 to 4 parts ("single" is
# one part) and ``updates.prior_source`` = "parts": part p = clip(expit(logit(start.p) + the log_lr of ITS enabled items)), q = the
# product of the parts (a chain) or their sum (routes that exclude each other). ``arithmetic.parts_arithmetic``.

START_KINDS = ("category", "same_kind", "history", "market")


class PartCase(_Strict):
    case: NonEmptyStr
    yes: bool
    how: str = ""


class PartCount(_Strict):
    """One of the counts behind a pooled "history" start."""
    sentence: str
    k: int
    n: int
    p: Prob
    rule: Optional[str] = None
    source_label: NonEmptyStr
    source_url: Optional[UrlStr] = None


class PartStart(_Strict):
    """Where a part starts. ``lo``/``hi``: its own interval (a count's Wilson interval over events, a market's bid and ask),
    before the extra width that a weak start gets in the report."""
    kind: Literal["category", "same_kind", "history", "market"]
    p: Prob
    lo: Prob
    hi: Prob
    weak: bool = False
    sentence: str = ""
    source_label: NonEmptyStr
    source_url: Optional[UrlStr] = None
    published_at: Optional[WhenStr] = None
    n: Optional[int] = None
    k: Optional[int] = None
    n_events: Optional[int] = None
    event_votes: Optional[Finite] = None       # one event, one vote: p = (event_votes + 1) / (n_events + 2) for "same_kind"
    query_hash: Optional[str] = None           # "category": the logged base-rate answer
    shared_by: Optional[int] = Field(default=None, ge=2, le=4)  # "category" in a breakdown: a rate of whole questions, split over the parts
    ticker: Optional[str] = None               # "market"
    note: Optional[str] = None                 # why it is weak, in plain words
    widen: Optional[Finite] = None             # extra width of the report's range in log-odds, when it is more than any weak start gets
    rule: Optional[str] = None                 # "history": what was counted
    cases: Optional[list[PartCase]] = None     # "history": every case, so that a reader can check the count
    pages: Optional[list[str]] = None          # "history": the other pages opened for the count that name some of the cases
    counts: Optional[list[PartCount]] = None   # "history": the separate counts that were pooled into this start
    without: Optional["PartStart"] = None      # "history": the start without the subject's own record (``counts`` is that record then), which has half of the say


class PartQuestion(SubQuestion):
    name: NonEmptyStr
    given: Optional[str] = None                # the condition of a chain's link: P(this | given)
    start: PartStart


class PartsDecomposition(Decomposition):
    sub_questions: list[PartQuestion] = Field(min_length=1, max_length=4)
    formula: Literal["product", "sum_exclusive"]
    note: Optional[str] = None                 # one sentence: why this breakdown (or why none)


class PartEvidence(Evidence):
    part: Optional[str] = None
    kind: Literal["news", "market"] = "news"
    name: str = ""
    learned: str = ""
    why: str = ""
    note: Optional[str] = None                 # what code did to it: half strength, already in the price, the same fact twice
    log_lr_model: Optional[Finite] = None      # the model's own strength when code lowered it
    source_label: Optional[str] = None


class PartsUpdates(Updates):
    prior_source: Literal["parts"]


class WouldChange(_Strict):
    event: NonEmptyStr
    when: str = ""
    direction: Literal["up", "down"]
    why: str = ""


class Story(_Strict):
    because: str = ""
    would_change: list[WouldChange] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)


class PartsRecord(ForecastRecord):
    decomposition: PartsDecomposition
    evidence: list[PartEvidence] = Field(default_factory=list)
    updates: PartsUpdates
    story: Story = Field(default_factory=Story)

    @model_validator(mode="after")
    def _parts(self):
        ids = {s.id for s in self.decomposition.sub_questions}
        bad = [e.id for e in self.evidence if e.enabled and e.part not in ids]
        if bad:
            raise ValueError(f"enabled evidence without a known part: {bad}")
        return self


def record_class(d: Any) -> type:
    """``PartsRecord`` for a record in parts stamped method-v0.6, else ``ForecastRecord``. The pilot's line used the number 0.6 as well
    (version.py): its records name an ordinary ``updates.prior_source`` and stay ``ForecastRecord``."""
    log, up = (d.get("log"), d.get("updates")) if isinstance(d, dict) else (None, None)
    source = up.get("prior_source") if isinstance(up, dict) else None
    return PartsRecord if isinstance(log, dict) and log.get("method_version") == METHOD_VERSION_PARTS and source in (None, "parts") else ForecastRecord


# --------------------------------------------------------------------------- io

def record_from_dict(d: dict) -> ForecastRecord:
    return record_class(d).model_validate(d)


def record_to_dict(record: ForecastRecord) -> dict:
    """JSON-ready dict (field order = declaration order; None kept as null)."""
    return record.model_dump(mode="json")


def record_json_schema() -> dict:
    """JSON Schema of ForecastRecord (for runners that hand the schema to an agent)."""
    return ForecastRecord.model_json_schema()


def iter_jsonl(path: Union[str, Path]) -> Iterator[tuple[int, Union[dict, Exception]]]:
    """Yield (line_number, parsed object or the parse error) for each non-blank line.
    Tolerates a UTF-8 BOM (PowerShell writes one). The whole file is read first and passed to the WS-7b seal guard:
    sealed confirm-stream records, targets or resolutions raise ``seal.SealedContentError`` without a look."""
    from . import seal
    rows: list = []
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as e:
                rows.append((i, e))
    seal.guard([obj for _, obj in rows if isinstance(obj, dict)], f"jsonl {Path(path).name}", [path])
    yield from rows


def load_records(path: Union[str, Path]) -> list[ForecastRecord]:
    """Load and validate every record; raises ValueError naming the first bad line."""
    out = []
    for i, obj in iter_jsonl(path):
        if isinstance(obj, Exception):
            raise ValueError(f"{path}:{i}: not JSON: {obj}")
        try:
            out.append(record_from_dict(obj))
        except Exception as e:  # pydantic.ValidationError or TypeError
            raise ValueError(f"{path}:{i}: not a ForecastRecord: {e}") from e
    return out


def dump_records(records: Iterable[ForecastRecord], path: Union[str, Path]) -> int:
    """Write records as JSONL (UTF-8, one per line). Returns the number written."""
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(record_to_dict(r), ensure_ascii=False) + "\n")
            n += 1
    return n
