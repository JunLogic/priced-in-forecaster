"""Pure feature extraction and event-held-out calibration for signal diagnostics."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import re

import numpy as np

from implied.forecaster.shrinkage import shrink_prob
from implied.forecaster.world import DAY
from spikes.mc.mc_common import event_folds, kl_vec

FOLD_SEED = 20261204
N_FOLDS = 5
LAMBDA_GRID = np.arange(151) / 100
K_GRID = (2, 5, 10, 20)
LEVELS = ("category × days × type", "type × days", "type", "stratum B")
BANDS = ("<=7", "8–30", "31–90", "91–180", ">180")
MARKET_TYPES = ("HIT", "BY_DATE", "ON_DATE", "WINNER", "LAUNCH_FDV", "OTHER")

_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = rf"(?:{_MONTH}\b|20\d{{2}}\b|\d{{1,2}}[/-]\d{{1,2}}\b|(?:the\s+)?end\s+of\b|(?:this|next)\s+(?:week|month|year)\b)"
_LAUNCH = re.compile(r"\bfdv\b|\bfully diluted valuation\b|\blaunch(?:es|ed|ing)?\s+(?:a|its|their)\s+(?:own\s+)?token\b")
_HIT = re.compile(r"\b(?:hit|reach|touch)\b.{0,32}(?:[$€£]|\d|all[- ]time high)|\b(?:dip|fall|drop|rise|climb)\s+(?:to|below|above)\b")
_THRESHOLD_BY = re.compile(rf"\b(?:above|below|over|under|exceed)\s+(?:[$€£]|\d).{{0,24}}\b(?:by|before)\s+{_DATE}")
_BY = re.compile(rf"\b(?:by|before|prior to|no later than)\s+{_DATE}"
                 r"|\bbefore\s+(?:or after\b|(?:the\s+)?(?:deadline|launch|election)\b|(?:his|her|their)\s+term\s+ends\b)"
                 r"|\b(?:pandemic|recession|earthquake)\s+in\s+20\d{2}\b")
_ON = re.compile(rf"\bon\s+{_DATE}|\b(?:at\s+(?:the\s+)?)?end\s+of\s+{_MONTH}\b|\blargest\b.*\bon\s+{_DATE}")
_WINNER = re.compile(r"\b(?:winner|win|who will|which|meet next (?:in|at)|be (?:the )?next)\b")


def market_type(title: str, rules: str = "") -> str:
    """Use contract wording first, then the opening resolution clause for ambiguous titles."""
    text = " ".join(title.casefold().split())
    for code, pattern in (("LAUNCH_FDV", _LAUNCH), ("HIT", _HIT), ("HIT", _THRESHOLD_BY),
                          ("BY_DATE", _BY), ("ON_DATE", _ON), ("WINNER", _WINNER)):
        if pattern.search(text):
            return code
    clause = re.split(r"\.(?:\s|$)|\n\s*\n", rules.casefold().strip(), maxsplit=1)[0]
    for code, pattern in (("LAUNCH_FDV", _LAUNCH), ("HIT", _HIT), ("HIT", _THRESHOLD_BY),
                          ("ON_DATE", _ON), ("BY_DATE", _BY), ("WINNER", _WINNER)):
        if pattern.search(clause):
            return code
    return "OTHER"


@dataclass(frozen=True)
class CloseTimeObservation:
    observed_at: int
    close_time: int | None


@dataclass(frozen=True)
class ClassFeatures:
    category: str
    days: str
    kind: str

    def cells(self) -> tuple[tuple[str, ...], ...]:
        return (self.category, self.days, self.kind), (self.kind, self.days), (self.kind,)


def market_features(category: str, title: str, rules: str, as_of: int,
                    close_history: Sequence[CloseTimeObservation]) -> ClassFeatures:
    """Use the last close-time disclosure observable by as_of. An undated snapshot supplies none."""
    disclosure = max((item for item in close_history if item.observed_at <= as_of),
                     key=lambda item: item.observed_at, default=None)
    band = "unknown"
    if disclosure is not None and disclosure.close_time is not None:
        days = (disclosure.close_time - as_of) / DAY
        band = next(label for limit, label in zip((7, 30, 90, 180, np.inf), BANDS) if days <= limit)
    return ClassFeatures(category.strip().casefold() or "uncategorized", band, market_type(title, rules))


@dataclass(frozen=True)
class ClassCell:
    task_indices: tuple[int, ...]
    n_events: int
    rate: float


def class_table(features: Sequence[ClassFeatures], events: Sequence[str], truth: np.ndarray,
                train_indices: Sequence[int]) -> dict[tuple[str, ...], ClassCell]:
    """Aggregate only the supplied training rows, with event counts for shrinkage and backoff."""
    cells = defaultdict(list)
    for i in train_indices:
        for cell in features[i].cells():
            cells[cell].append(i)
    return {
        cell: ClassCell(tuple(indices), len({events[i] for i in indices}), float(truth[indices].mean()))
        for cell, indices in cells.items()
    }


def conditional_predictions(features: Sequence[ClassFeatures], base: np.ndarray,
                            table: dict[tuple[str, ...], ClassCell], k: int) -> tuple[np.ndarray, np.ndarray]:
    predictions = base.copy()
    levels = np.full(len(base), 3)
    for i, row in enumerate(features):
        for level, cell in enumerate(row.cells()):
            fitted = table.get(cell)
            if fitted is not None and fitted.n_events >= 3:
                weight = fitted.n_events / (fitted.n_events + k)
                predictions[i] += weight * (fitted.rate - base[i])
                levels[i] = level
                break
    return predictions, levels


def select_conditional_k(features: Sequence[ClassFeatures], events: Sequence[str], truth: np.ndarray,
                         base: np.ndarray, inner_folds: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Pick k on inner out-of-fold predictions and return those predictions for blend calibration."""
    predictions = np.empty((len(K_GRID), len(base)))
    for fold in range(N_FOLDS):
        test = inner_folds == fold
        table = class_table(features, events, truth, np.flatnonzero(~test))
        test_features = [features[i] for i in np.flatnonzero(test)]
        for j, k in enumerate(K_GRID):
            predictions[j, test], _ = conditional_predictions(test_features, base[test], table, k)
    losses = kl_vec(truth, predictions).mean(axis=1)
    best = int(np.argmin(losses))
    return K_GRID[best], predictions[best], losses


def blend_probability(answers, prior, lam):
    """Interpolate or stretch in log odds using the repository's probability floor."""
    blended = shrink_prob(answers, prior, lam, "logit")
    return np.select((lam == 0, lam == 1, answers == prior), (prior, answers, answers), default=blended)


def fit_lambda(truth: np.ndarray, answers: np.ndarray, prior: np.ndarray) -> float:
    candidates = blend_probability(answers, prior, LAMBDA_GRID[:, None])
    return float(LAMBDA_GRID[np.argmin(kl_vec(truth, candidates).mean(axis=1))])


def cross_fitted_blend(truth: np.ndarray, answers: np.ndarray, prior: np.ndarray,
                       folds: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Fit on available answers in four folds. NaN denotes an unscheduled arm."""
    predictions = np.full_like(answers, np.nan)
    lambdas = []
    available = np.isfinite(answers)
    for fold in range(N_FOLDS):
        train = available & (folds != fold)
        test = available & (folds == fold)
        lam = fit_lambda(truth[train], answers[train], prior[train])
        predictions[test] = blend_probability(answers[test], prior[test], lam)
        lambdas.append(lam)
    return predictions, lambdas
