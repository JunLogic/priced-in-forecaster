"""Data contracts for the app (BUILD.md §5). The API, the CLI and the UI all speak these.

Rules that hold for every model here:

* probabilities are in [0, 1]; every :class:`EditPatch` value is range-checked
  (invalid patches fail validation, which the API turns into HTTP 422);
* ``Answer`` is self-contained: recompute (value overrides, knobs, candidate
  switch) needs only the answer and the patch, never the store or the LLM;
* overrides produce a labelled scenario, never a training label (D-18).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "QuestionKind", "Relation", "Threshold", "ParsedQuestion", "RelationLabel", "LabelBatch", "InputRow",
    "Assumption", "Candidate", "Provenance", "Answer", "SetPrice", "ResetPrice", "Exclude", "Include",
    "SetAssumption", "SelectCandidate", "RefitAddMarket", "PatchOp", "EditPatch", "Scenario", "AskRequest",
    "RecomputeRequest", "NLEditRequest", "NLEditResponse", "RefitRequest", "MarketHit", "MarketSearchResponse",
    "Status", "SyncResponse", "ScenarioSaveRequest", "ScenarioList", "STRUCTURAL_OPS",
]

Prob = Annotated[float, Field(ge=0.0, le=1.0)]

QuestionKind = Literal["by_deadline", "at_date", "threshold", "bucket", "exact", "complement", "one_of", "and", "or",
                       "unknown"]
Relation = Literal["exact", "same_event_other_deadline", "same_event_other_threshold", "exclusive_sibling",
                   "complement", "implies_target", "implied_by_target", "related", "unrelated"]
Comparator = Literal[">=", ">", "<=", "<"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Threshold(_M):
    value: float
    unit: str = ""
    comparator: Comparator = ">="


class ParsedQuestion(_M):
    raw: str
    kind: QuestionKind = "unknown"
    event_text: str = ""
    entities: list[str] = Field(default_factory=list)
    deadline: Optional[date] = None
    threshold: Optional[Threshold] = None
    parts: list["ParsedQuestion"] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)  # one_of: "someone other than X and Y"
    negated: bool = False
    ambiguities: list[str] = Field(default_factory=list)
    parser: Literal["rules", "llm", "fake"] = "rules"


class RelationLabel(_M):
    market_id: str
    venue: str = ""
    relation: Relation
    rung: Optional[Union[date, float]] = None
    rule_match: Literal["match", "mismatch", "unclear"] = "unclear"
    note: str = ""
    part: Optional[int] = None  # for and/or questions: which part this market prices
    source: Literal["rules", "llm", "fake"] = "rules"


class LabelBatch(_M):
    """What the labeller LLM returns: one label per candidate it was shown."""

    labels: list[RelationLabel]


class InputRow(_M):
    market_id: str
    venue: str
    title: str
    url: str = ""
    rules: str = ""
    relation: Relation
    role: Literal["used", "considered", "excluded"] = "considered"
    price: Optional[Prob] = None
    bid: Optional[Prob] = None
    ask: Optional[Prob] = None
    volume: Optional[float] = None
    last_trade_at: Optional[datetime] = None
    stale: bool = False
    original_price: Optional[Prob] = None
    overridden: bool = False
    sensitivity: float = 0.0  # d p_out / d price for the selected candidate
    rung: Optional[Union[date, float]] = None
    rule_match: Literal["match", "mismatch", "unclear"] = "unclear"
    note: str = ""
    user_excluded: bool = False


class Assumption(_M):
    name: str
    value: float
    min: float
    max: float
    step: float
    description: str = ""
    sensitivity: float = 0.0  # d p_out / d value

    @model_validator(mode="after")
    def _in_range(self):
        if not (self.min <= self.value <= self.max):
            raise ValueError(f"assumption {self.name}={self.value} outside [{self.min}, {self.max}]")
        return self


class Candidate(_M):
    id: str
    family: Literal["ladder", "partition", "logic", "copy", "prior", "none"]
    spec: dict  # passed forecaster.spec.validate_spec (or {} for family "none")
    p: Optional[Prob] = None
    valid: bool = True
    why: str = ""
    meta: dict = Field(default_factory=dict)  # rung keys, target key, part map: what recompute needs


class Provenance(_M):
    as_of: datetime
    mode: Literal["live", "as_of", "demo"] = "as_of"
    store: str
    store_hash: str
    llm_model: str
    prompt_version: str
    commit: str
    seed: int
    venues: Optional[list[str]] = None
    forced: list[str] = Field(default_factory=list)
    hidden: list[str] = Field(default_factory=list)  # evaluation/reconstruct: markets masked from the pipeline


class Answer(_M):
    id: str
    question: ParsedQuestion
    case: Literal["direct", "structural", "fallback", "no_basis"]
    p: Optional[Prob] = None
    # `spread` is the raw input + model spread: the primary range shown to users. `range` is that spread
    # widened by `reconstruction_padding` on each side and clipped to [0, 1]: the "90% band (dev-fitted)".
    # Evaluation scores `range` (frozen v1.1 calibration); older bundles carry `range` only.
    range: Optional[tuple[Prob, Prob]] = None
    spread: Optional[tuple[Prob, Prob]] = None
    bounds: Optional[tuple[Prob, Prob]] = None
    reconstruction_padding: Prob = 0.0
    how: str = ""
    warnings: list[str] = Field(default_factory=list)
    inputs: list[InputRow] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)
    selected: Optional[str] = None
    provenance: Provenance
    scenario: bool = False  # True once any patch was applied (a labelled what-if, D-18)
    timings: dict = Field(default_factory=dict)
    nearest: list[dict] = Field(default_factory=list)  # no-basis: nearest markets shown to the user


# ---------------------------------------------------------------- edit patches
class SetPrice(_M):
    op: Literal["set_price"] = "set_price"
    market_id: str
    value: Prob


class ResetPrice(_M):
    op: Literal["reset_price"] = "reset_price"
    market_id: str


class Exclude(_M):
    op: Literal["exclude"] = "exclude"
    market_id: str


class Include(_M):
    op: Literal["include"] = "include"
    market_id: str


class SetAssumption(_M):
    op: Literal["set_assumption"] = "set_assumption"
    name: str
    value: float


class SelectCandidate(_M):
    op: Literal["select_candidate"] = "select_candidate"
    id: str


class RefitAddMarket(_M):
    op: Literal["refit_add_market"] = "refit_add_market"
    market_id: str


PatchOp = Annotated[Union[SetPrice, ResetPrice, Exclude, Include, SetAssumption, SelectCandidate, RefitAddMarket],
                    Field(discriminator="op")]
STRUCTURAL_OPS = {"refit_add_market"}


class EditPatch(_M):
    ops: list[PatchOp] = Field(min_length=1, max_length=50)

    @property
    def structural(self) -> bool:
        return any(o.op in STRUCTURAL_OPS for o in self.ops)


class Scenario(_M):
    id: str = ""
    answer: Answer  # the original
    patches: list[EditPatch] = Field(default_factory=list)
    current: Answer
    saved_at: Optional[datetime] = None
    note: str = ""


# ---------------------------------------------------------------- API bodies
class AskRequest(_M):
    question: str = Field(min_length=3, max_length=500)
    as_of: Optional[date] = None
    venues: Optional[list[Literal["polymarket", "kalshi"]]] = None
    no_llm: bool = False


class RecomputeRequest(_M):
    answer_id: str
    patch: EditPatch


class NLEditRequest(_M):
    answer_id: str
    text: str = Field(min_length=2, max_length=500)


class NLEditResponse(_M):
    patch: Optional[EditPatch] = None
    explanation: str = ""
    structural: bool = False
    error: Optional[str] = None


class RefitRequest(_M):
    answer_id: str
    patch: EditPatch


class MarketHit(_M):
    market_id: str
    venue: str
    title: str
    url: str = ""
    price: Optional[Prob] = None
    score: float = 0.0
    event: str = ""


class MarketSearchResponse(_M):
    query: str
    as_of: datetime
    hits: list[MarketHit]


class Status(_M):
    ok: bool = True
    ollama_up: bool = False
    llm_model: str = ""
    model_present: bool = False
    mode: Literal["live", "as_of", "demo"] = "as_of"
    offline: bool = False
    stores: dict[str, Any] = Field(default_factory=dict)  # name -> {path, markets, last_synced}
    prompt_version: str = ""
    commit: str = ""
    demo_snapshot: Optional[str] = None


class SyncResponse(_M):
    ok: bool
    markets: int = 0
    new: int = 0
    updated: int = 0
    seconds: float = 0.0
    error: Optional[str] = None


class ScenarioSaveRequest(_M):
    scenario: Scenario


class ScenarioList(_M):
    scenarios: list[dict]  # [{id, note, saved_at, question}]
