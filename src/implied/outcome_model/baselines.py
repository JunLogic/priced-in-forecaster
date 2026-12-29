"""The forecasts without a language model (plan, rung 1; spec, section 6). CPU only.

B0  the starting rate of the row's topic, as known on its date
B1  counting: the share of the last results that would have been YES, otherwise the starting rate
B2  logistic regression on the features
B3  boosted trees on the features
B4  words and word pairs of the question added to B2

B0 and B1 learn nothing. B2 to B4 are fitted on training rows, each row weighted by 1 / (rows of its event); their settings
are chosen by 5-fold cross-validation with whole clusters, lowest log loss. For training rows the forecast comes from fits
that never saw the row's cluster, and there the settings too are chosen without it (a second, inner cross-validation).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .data import cluster_folds
from .messages import CLIP, clip

__all__ = ["NAMES", "GRIDS", "topic_rate", "start_rate", "b0", "b1", "fit_predict", "out_of_fold", "run_all"]

NAMES = ("B0", "B1", "B2", "B3", "B4")
C_GRID = [{"C": c} for c in (0.01, 0.1, 1.0)]
GRIDS = {"B2": C_GRID, "B4": C_GRID,
         "B3": [{"max_depth": d, "learning_rate": lr, "max_iter": n} for d in (2, 3) for lr in (0.03, 0.1) for n in (100, 300)]}

# names in ``features`` (implied.outcomes.facts.Builder.features)
F_SERIES, F_HAS_SERIES, F_TOPIC, F_SHARE, F_HISTORY = "series_rate_logit", "has_series_rate", "topic_rate_logit", "share_yes", "has_history"


def _sig(z) -> float:
    return 1 / (1 + math.exp(-float(z)))


def topic_rate(row: Mapping) -> float:
    return clip(_sig(row["features"][F_TOPIC]))


def start_rate(row: Mapping) -> float:
    """The series' rate where there is one, otherwise the topic's."""
    f = row["features"]
    return clip(_sig(f[F_SERIES])) if f[F_HAS_SERIES] else topic_rate(row)


def b0(rows: Sequence[Mapping]) -> np.ndarray:
    return np.array([topic_rate(r) for r in rows])


def b1(rows: Sequence[Mapping]) -> np.ndarray:
    return np.array([clip(r["features"][F_SHARE]) if r["features"][F_HISTORY] else start_rate(r) for r in rows])


# ------------------------------------------------------------------ fitted ones
def _columns(rows: Sequence[Mapping]) -> tuple:
    names = sorted({k for r in rows for k, v in r["features"].items() if not isinstance(v, str)})
    texts = sorted({(k, v) for r in rows for k, v in dict(r["features"], topic=r["topic"]).items() if isinstance(v, str)})
    return names, texts


def _numbers(rows: Sequence[Mapping], cols: tuple) -> np.ndarray:
    names, texts = cols
    out = np.zeros((len(rows), len(names) + len(texts)))
    for i, r in enumerate(rows):
        f = dict(r["features"], topic=r["topic"])
        for j, n in enumerate(names):
            v = f.get(n)
            out[i, j] = 0.0 if v is None else float(v)
        for j, (n, t) in enumerate(texts):
            out[i, len(names) + j] = float(f.get(n) == t)
    return out


class _Model:
    def __init__(self, name: str, params: Mapping, seed: int = 0):
        self.name, self.params, self.seed = name, dict(params), seed

    def fit(self, rows, y, w):
        from sklearn.preprocessing import StandardScaler

        self.cols = _columns(rows)
        x = _numbers(rows, self.cols)
        self.keep = np.ptp(x, axis=0) > 0  # a column that never changes says nothing and only makes rounding noise
        x = x[:, self.keep]
        if self.name == "B3":
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.m = HistGradientBoostingClassifier(**self.params, min_samples_leaf=20, early_stopping=False,
                                                    random_state=self.seed).fit(x, y, sample_weight=w)
            return self
        from sklearn.linear_model import LogisticRegression

        self.scale = StandardScaler().fit(x, sample_weight=w)
        self.words = None
        if self.name == "B4":
            from sklearn.feature_extraction.text import CountVectorizer

            self.words = CountVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000, binary=True, lowercase=True)
            self.words.fit([r["question"] for r in rows])
        self.m = LogisticRegression(C=self.params["C"], max_iter=5000).fit(self._x(rows, x), y, sample_weight=w)
        return self

    def _x(self, rows, x=None):
        x = self.scale.transform(_numbers(rows, self.cols)[:, self.keep] if x is None else x)
        if self.words is None:
            return x
        from scipy.sparse import csr_matrix, hstack

        return hstack([csr_matrix(x), self.words.transform([r["question"] for r in rows])]).tocsr()

    def predict(self, rows) -> np.ndarray:
        x = _numbers(rows, self.cols)[:, self.keep] if self.name == "B3" else self._x(rows)
        return np.clip(self.m.predict_proba(x)[:, 1], *CLIP)


def _take(rows, mask):
    return [r for r, m in zip(rows, mask) if m]


def _choose(name, rows, y, w, k, seed) -> tuple:
    """The settings with the lowest weighted log loss over k cluster folds of these rows."""
    fold = cluster_folds(rows, k)
    f = np.array([fold[r["cluster_id"]] for r in rows])
    table = []
    for params in GRIDS[name]:
        p = np.empty(len(rows))
        for i in range(k):
            t = f == i
            p[t] = _Model(name, params, seed).fit(_take(rows, ~t), y[~t], w[~t]).predict(_take(rows, t))
        loss = float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w))
        table.append({**params, "cv_log_loss": loss})
    best = min(range(len(table)), key=lambda i: (table[i]["cv_log_loss"], i))
    return GRIDS[name][best], table


def _yw(rows, outcomes):
    return np.array([int(outcomes[r["row_id"]]) for r in rows]), np.array([float(r["weight"]) for r in rows])


def fit_predict(name: str, train: Sequence[Mapping], outcomes: Mapping[str, int], new: Sequence[Mapping], *, k: int = 5,
                seed: int = 0) -> tuple:
    """Forecasts for ``new`` from a fit on all training rows. Returns (forecasts, {settings, table})."""
    y, w = _yw(train, outcomes)
    params, table = _choose(name, train, y, w, k, seed)
    return _Model(name, params, seed).fit(train, y, w).predict(new), {"settings": params, "cv": table}


def out_of_fold(name: str, train: Sequence[Mapping], outcomes: Mapping[str, int], *, k: int = 5, seed: int = 0) -> np.ndarray:
    """Forecasts for the training rows themselves, each from a fit without the row's cluster."""
    y, w = _yw(train, outcomes)
    fold = cluster_folds(train, k)
    f = np.array([fold[r["cluster_id"]] for r in train])
    out = np.empty(len(train))
    for i in range(k):
        t = f == i
        rest = _take(train, ~t)
        params, _ = _choose(name, rest, y[~t], w[~t], k, seed)
        out[t] = _Model(name, params, seed).fit(rest, y[~t], w[~t]).predict(_take(train, t))
    return out


def run_all(train: Sequence[Mapping], outcomes: Mapping[str, int], new: Sequence[Mapping], seed: int = 0) -> dict:
    """{name: {"train": out-of-fold forecasts, "new": forecasts, "info"}} for B0 to B4."""
    out = {"B0": {"train": b0(train), "new": b0(new), "info": {}}, "B1": {"train": b1(train), "new": b1(new), "info": {}}}
    for name in ("B2", "B3", "B4"):
        p, info = fit_predict(name, train, outcomes, new, seed=seed)
        out[name] = {"train": out_of_fold(name, train, outcomes, seed=seed), "new": p, "info": info}
    return out
