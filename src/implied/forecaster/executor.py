"""Run a validated spec on a :class:`View` and return a probability.

Everything goes through the view, so a spec can only ever read prices at or
before ``as_of`` and never a hidden market. Fitted families (``blend``,
``ridge``) are fitted on pairs (s, s + h) with s + h <= as_of, so no training
pair overlaps the evaluation window.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..logic.bounds import PricedEvent
from ..logic.maxent import maxent_estimate
from ..logic.worlds import WorldSpace
from .ladder import fit_date_ladder, fit_threshold_ladder, ladder_axis
from .tasks import ForecastTask
from .world import DAY, View, World

__all__ = ["ExecError", "Executor"]

_EPS = 1e-4


class ExecError(RuntimeError):
    pass


def _lg(p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    return math.log(p / (1 - p))


def _sg(x: float) -> float:
    return 1 / (1 + math.exp(-max(min(x, 30), -30)))


class Executor:
    def __init__(self, world: World):
        self.w = world

    # ------------------------------------------------------------ public
    def predict(self, spec: dict, task: ForecastTask, *, view: Optional[View] = None) -> float:
        if view is None:
            view = task.view(self.w)
        p = self._eval(spec, view, task, view.as_of)
        if p is None or not math.isfinite(p):
            raise ExecError("spec produced no prediction (missing input prices?)")
        return float(min(max(p, _EPS), 1 - _EPS))

    # ----------------------------------------------------------- helpers
    def _p(self, view: View, mid: str, t: int) -> float:
        p = view.price(mid, t)
        if p is None:
            raise ExecError(f"no price for {mid} at {t}")
        return p

    @staticmethod
    def _parse_target_key(v, dim: str) -> float:
        if dim == "date" and isinstance(v, str):
            from ..data.models import to_ts

            ts = to_ts(v)
            if ts is None:
                raise ExecError(f"cannot parse target_key {v!r}")
            return float(ts + 86399)
        try:
            return float(v)
        except (TypeError, ValueError):
            raise ExecError(f"cannot parse target_key {v!r}")

    # -------------------------------------------------------- evaluation
    def _eval(self, spec: dict, view: View, task: ForecastTask, t: int) -> Optional[float]:
        f = spec["family"]
        if f == "copy":
            p = self._p(view, spec["input"], t)
            p = 1 - p if spec.get("complement") else p
        elif f == "linear":
            x = spec.get("intercept", 0.0) + sum(w * _lg(self._p(view, i, t)) for i, w in zip(spec["inputs"], spec["weights"]))
            p = _sg(x)
        elif f == "ladder":
            p = self._ladder(spec, view, task, t)
        elif f == "partition":
            s = sum(self._p(view, i, t) for i in spec["inputs"])
            rest = max(0.0, 1.0 - s)
            p = rest if spec["complete"] else spec["residual_share"] * rest
        elif f == "logic":
            p = self._logic(spec, view, t)
        elif f == "prior":
            p = spec["p"]
        elif f == "nochange":
            p = self._p(view, task.target_id, t)
        elif f == "blend":
            p = self._blend(spec, view, task, t)
        elif f == "ridge":
            p = self._ridge(spec, view, task, t)
        elif f == "ensemble":
            xs, ws = [], []
            for c, w in zip(spec["components"], spec["weights"]):
                pc = self._eval(c, view, task, t)
                if pc is not None and w > 0:
                    xs.append(_lg(pc)); ws.append(w)
            if not xs:
                raise ExecError("no ensemble component produced a prediction")
            p = _sg(float(np.average(xs, weights=ws)))
        else:  # pragma: no cover - validated earlier
            raise ExecError(f"unknown family {f}")
        if spec.get("shrink"):
            p = _sg((1 - spec["shrink"]) * _lg(p))
        return p

    def _ladder(self, spec: dict, view: View, task: ForecastTask, t: int) -> float:
        keys = [self.w.index.key(i) for i in spec["inputs"]]
        tk = self.w.index.key(task.target_id)
        dim, pos = ladder_axis([tk] + keys)
        if spec.get("dimension", "auto") != "auto" and spec["dimension"] != dim:
            dim = spec["dimension"]
            pos = 0 if dim == "threshold" else None
        if dim is None:
            raise ExecError("inputs do not form a date or threshold ladder with the target")

        def keyval(k):
            if dim == "date":
                return k.date
            return k.numbers[pos] if pos is not None and pos < len(k.numbers) else None

        vals, probs = [], []
        for i, k in zip(spec["inputs"], keys):
            v, p = keyval(k), view.price(i, t)
            if v is not None and p is not None:
                vals.append(v); probs.append(p)
        if not vals:
            raise ExecError(f"no ladder rungs with a {dim} key and a price")
        target = float(self._parse_target_key(spec["target_key"], dim)) if spec.get("target_key") is not None else keyval(tk)
        if target is None:
            raise ExecError(f"cannot read a {dim} key from the target title")
        if dim == "date":
            surv = True if (tk.survival or any(k.survival for k in keys)) else None
            return fit_date_ladder(vals, probs, target, t, extrapolation=spec.get("extrapolation", "damped"), survival=surv)
        direction = spec.get("direction", "auto")
        if direction == "auto":
            direction = tk.direction or (keys[0].direction if keys else None)
        damp = {"constant": 1.0, "damped": 0.5, "flat": 0.0}[spec.get("extrapolation", "damped")]
        return fit_threshold_ladder(vals, probs, target, direction, extrapolation_damping=damp)

    def _logic(self, spec: dict, view: View, t: int) -> float:
        atoms = list(spec["atoms"])
        space = WorldSpace(atoms, spec.get("constraints", []))
        events = []
        for sym, mid in spec["atoms"].items():
            if mid:
                p = self._p(view, mid, t)
                events.append(PricedEvent(sym, p, p, p, sym))
        v, _ = maxent_estimate(space, events, spec["formula"])
        return v

    def _pairs(self, view: View, task: ForecastTask, t: int, window_days: float) -> list[int]:
        """Training anchors s with s + h <= t (no overlap with the evaluation window)."""
        h = int(task.horizon_days * DAY) if task.mode != "resolve" else 7 * DAY
        last = t - h
        first = t - int(window_days * DAY)
        step = DAY if window_days <= 60 else 2 * DAY
        return [s for s in range(last - (last - first) // step * step, last + 1, step)], h

    def _blend(self, spec: dict, view: View, task: ForecastTask, t: int) -> float:
        pT = self._p(view, task.target_id, t)
        anchor = self._eval(spec["anchor"], view, task, t)
        kappa = spec.get("kappa")
        if kappa is None:
            anchors, h = self._pairs(view, task, t, spec.get("window_days", 45))
            xs, ys = [], []
            for s in anchors:
                try:
                    a = self._eval(spec["anchor"], view.earlier(s), task, s)
                    p0, p1 = view.price(task.target_id, s), view.price(task.target_id, s + h)
                except ExecError:
                    continue
                if a is None or p0 is None or p1 is None:
                    continue
                xs.append(_lg(a) - _lg(p0)); ys.append(_lg(p1) - _lg(p0))
            if len(xs) >= 8 and np.dot(xs, xs) > 1e-9:
                kappa = float(np.clip(np.dot(xs, ys) / np.dot(xs, xs), 0.0, 1.0))
            else:
                kappa = 0.0
        return _sg(_lg(pT) + kappa * (_lg(anchor) - _lg(pT)))

    def _features(self, spec: dict, view: View, task: ForecastTask, s: int) -> Optional[list]:
        pT = view.price(task.target_id, s)
        if pT is None:
            return None
        row = []
        for i in spec["inputs"]:
            pi = view.price(i, s)
            if pi is None:
                return None
            if "gap" in spec["features"]:
                row.append(_lg(pi) - _lg(pT))
            if "momentum" in spec["features"]:
                pi7 = view.price(i, s - 7 * DAY)
                row.append(0.0 if pi7 is None else _lg(pi) - _lg(pi7))
        if spec["self_momentum"]:
            p7 = view.price(task.target_id, s - 7 * DAY)
            row.append(0.0 if p7 is None else _lg(pT) - _lg(p7))
        return row

    def _ridge(self, spec: dict, view: View, task: ForecastTask, t: int) -> float:
        anchors, h = self._pairs(view, task, t, spec.get("window_days", 45))
        X, y = [], []
        for s in anchors:
            row = self._features(spec, view, task, s)
            p0, p1 = view.price(task.target_id, s), view.price(task.target_id, s + h)
            if row is None or p0 is None or p1 is None:
                continue
            X.append(row); y.append(_lg(p1) - _lg(p0))
        pT = self._p(view, task.target_id, t)
        x_now = self._features(spec, view, task, t)
        if len(X) < 10 or x_now is None:
            return pT  # not enough history: fall back to no change
        X, y = np.asarray(X), np.asarray(y)
        A = np.hstack([np.ones((len(X), 1)), X])
        reg = spec["alpha"] * np.eye(A.shape[1])
        reg[0, 0] = 0.0
        beta = np.linalg.solve(A.T @ A + reg, A.T @ y)
        dy = float(np.r_[1.0, x_now] @ beta)
        return _sg(_lg(pT) + float(np.clip(dy, -3, 3)))
