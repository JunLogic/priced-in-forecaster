"""Sibling ladders: parse the key that distinguishes sibling markets, and fit them.

Prediction markets list families of near-identical contracts:

* **date ladders**: "Will X happen by November 30?", "... by December 31?". The
  probability is a cumulative distribution in the deadline, so it must be
  non-decreasing in the date.
* **threshold ladders**: "Will gold hit $6,000?", "... $8,000?", "Brent above
  $80?". The probability is monotone in the threshold, decreasing for
  "above / hit (HIGH)" and increasing for "below / dip to (LOW)".
* **windows and buckets**: "in November", "between 20 and 24 ships". These are
  partitions, not monotone ladders.

The siblings are the best evidence for a missing rung, so the forecaster's most
important structural model is "fit the ladder and read off the target key". For
date ladders we interpolate the cumulative hazard H(T) = -log(1 - P(by T)),
which is linear in T under a locally constant hazard rate. This is the same
idea as bootstrapping a credit curve from CDS quotes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

import numpy as np

__all__ = ["LadderKey", "parse_key", "ladder_axis", "ladder_dimension", "isotonic", "fit_date_ladder", "fit_threshold_ladder", "date_ladder_violations"]

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

# cumulative deadline phrases ("by ...", "before ...") -> date ladder; "in <Month>" is a window
_DATE_DAY = re.compile(rf"\b(by|before|on or before|until|through|by the end of|by end of)\s+{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?", re.I)
_DATE_MONTH = re.compile(rf"\b(by|before|by the end of|by end of)\s+{_MON}(?:,?\s*(\d{{4}}))?\b(?!\s*\d)", re.I)
_DATE_YEAR = re.compile(r"\b(by|before|by the end of|by end of|in)\s+(\d{4})\b", re.I)
_WINDOW_MONTH = re.compile(rf"\bin\s+{_MON}(?:\s+(\d{{4}}))?\b", re.I)
_RANGE = re.compile(r"\bbetween\s+[$]?\d|\b\d[\d,.]*\s*[-–]\s*\d[\d,.]*\b|\bor more\b|\bor fewer\b|\bfewer than\b", re.I)
_NUM = re.compile(r"(?<![\w.])([$€£]?)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|k\b|K\b|bn\b|b\b|m\b|M\b|bps\b)?")
_UP = re.compile(r"\b(above|over|more than|greater than|at least|exceed|exceeds|hit \(high\)|reach|reaches|high\)|or higher|\+)", re.I)
_SURVIVAL = re.compile(r"\b(continue|continues|remain|remains|stay|stays|still|hold|holds|holding|survive|survives|last|lasts|keep|keeps)\b", re.I)
_DOWN = re.compile(r"\b(below|under|less than|lower than|dip to|\(low\)|low\)|or lower|fall to|drop to)", re.I)


@dataclass(frozen=True)
class LadderKey:
    """Keys found in one title. Which key forms the ladder is decided per sibling group."""

    template: str  # title with the date phrase and every number replaced by placeholders
    date: Optional[float] = None  # cumulative deadline (epoch seconds)
    numbers: tuple = ()  # every non-year number, in order
    direction: Optional[str] = None  # thresholds: "decreasing" (above/hit high) | "increasing" (below/dip low)
    window: bool = False  # "in <Month>": a window, not cumulative
    bucket: bool = False  # ranges "20-24", "between": a partition, not monotone
    survival: bool = False  # "ceasefire continues through <date>": P falls as the date gets later

    @property
    def threshold(self) -> Optional[float]:
        return self.numbers[0] if self.numbers else None

    @property
    def kind(self) -> str:
        if self.bucket:
            return "bucket"
        if self.numbers:
            return "threshold"
        if self.date is not None:
            return "date"
        if self.window:
            return "window"
        return "none"


def _end_of_month(y: int, m: int) -> datetime:
    if m == 12:
        return datetime(y, 12, 31, 23, 59, tzinfo=timezone.utc)
    nxt = datetime(y, m + 1, 1, tzinfo=timezone.utc)
    return datetime.fromtimestamp(nxt.timestamp() - 60, tz=timezone.utc)


def _year_for(month: int, day: int, ref_ts: Optional[int], open_ts: Optional[int] = None) -> int:
    """Year for a year-less "by <Month> <day>" title.

    Market close dates on venues are unreliable (a "by December 31" market may close on
    June 30), so the close date is trusted only when it falls within 45 days of a candidate
    date. Otherwise the deadline is the first such date on or after the market opened.
    """
    if ref_ts is not None:
        ref = datetime.fromtimestamp(ref_ts, tz=timezone.utc)
        for y in (ref.year - 1, ref.year, ref.year + 1):
            c = datetime(y, month, min(day, 28), tzinfo=timezone.utc).timestamp()
            if abs(c - ref_ts) <= 45 * 86400:
                return y
    if open_ts is not None:
        o = datetime.fromtimestamp(open_ts, tz=timezone.utc)
        for y in (o.year, o.year + 1):
            if datetime(y, month, min(day, 28), 23, 59, tzinfo=timezone.utc).timestamp() >= open_ts - 86400:
                return y
    if ref_ts is not None:
        ref = datetime.fromtimestamp(ref_ts, tz=timezone.utc)
        return min([ref.year - 1, ref.year, ref.year + 1],
                   key=lambda y: abs(datetime(y, month, min(day, 28), tzinfo=timezone.utc).timestamp() - ref_ts))
    return datetime.now(timezone.utc).year


def _month_num(tok: str) -> int:
    return _MONTHS[tok.lower().rstrip(".")[:3]]


def parse_key(title: str, close_ts: Optional[int] = None, open_ts: Optional[int] = None) -> LadderKey:
    """Find the date / threshold keys in a market title (``close_ts``/``open_ts`` resolve missing years)."""
    t = " ".join(title.split())
    date = None
    window = False
    m = _DATE_DAY.search(t)
    if m:
        mon, day = _month_num(m.group(2)), int(m.group(3))
        y = int(m.group(4)) if m.group(4) else _year_for(mon, day, close_ts, open_ts)
        try:
            dt = datetime(y, mon, day, 23, 59, tzinfo=timezone.utc)
        except ValueError:
            dt = _end_of_month(y, mon)
        date = dt.timestamp() - (86400 if m.group(1).lower() == "before" else 0)
        t = t[:m.start()] + "<DATE>" + t[m.end():]
    else:
        m = _DATE_MONTH.search(t)
        if m:
            mon = _month_num(m.group(2))
            y = int(m.group(3)) if m.group(3) else _year_for(mon, 28, close_ts, open_ts)
            date = (datetime(y, mon, 1, tzinfo=timezone.utc).timestamp() - 60 if m.group(1).lower() == "before"
                    else _end_of_month(y, mon).timestamp())
            t = t[:m.start()] + "<DATE>" + t[m.end():]
        else:
            m = _DATE_YEAR.search(t)
            if m and 1990 < int(m.group(2)) < 2100:
                y = int(m.group(2))
                date = (datetime(y, 1, 1, tzinfo=timezone.utc).timestamp() - 60 if m.group(1).lower() == "before"
                        else datetime(y, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp())
                t = t[:m.start()] + "<DATE>" + t[m.end():]
            else:
                m = _WINDOW_MONTH.search(t)
                if m:
                    window = True
                    t = t[:m.start()] + "<MONTH>" + t[m.end():]
    survival = bool(date is not None and _SURVIVAL.search(title))
    if _RANGE.search(t):
        return LadderKey(_NUM.sub("<X>", t).strip(), date, (), None, window, True, survival)
    nums, pieces, last = [], [], 0
    for nm in _NUM.finditer(t):
        raw = nm.group(2).replace(",", "")
        val = float(raw)
        if nm.group(1) == "" and nm.group(3) is None and raw.isdigit() and 1990 < val < 2100:
            continue  # a year, not a threshold
        mult = {"k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6, "bn": 1e9, "b": 1e9}.get(nm.group(3) or "", 1.0)
        nums.append(val * mult)
        pieces.append(t[last:nm.start()] + "<X>")
        last = nm.end()
    template = ("".join(pieces) + t[last:]).strip()
    direction = ("decreasing" if _UP.search(t) else "increasing" if _DOWN.search(t) else None) if nums else None
    return LadderKey(template, date, tuple(nums), direction, window, False, survival)


def ladder_axis(keys: Sequence[LadderKey]) -> tuple[Optional[str], Optional[int]]:
    """For siblings sharing a template: ("date", None) or ("threshold", position) if that key varies."""
    if len(keys) < 2 or any(k.bucket for k in keys):
        return None, None
    lens = {len(k.numbers) for k in keys}
    if len(lens) == 1 and lens != {0}:
        n = lens.pop()
        varying = [i for i in range(n) if len({k.numbers[i] for k in keys}) > 1]
        if len(varying) == 1 and len({k.numbers[varying[0]] for k in keys}) == len(keys) and len({k.date for k in keys}) == 1:
            return "threshold", varying[0]
    dates = [k.date for k in keys]
    if None not in dates and len(set(dates)) == len(keys) and len({k.numbers for k in keys}) == 1:
        return "date", None
    return None, None


def ladder_dimension(keys: Sequence[LadderKey]) -> Optional[str]:
    return ladder_axis(keys)[0]


def isotonic(y: Sequence[float], w: Optional[Sequence[float]] = None, increasing: bool = True) -> np.ndarray:
    """Pool-adjacent-violators regression (weighted)."""
    y = np.asarray(y, float)
    if not increasing:
        return -isotonic(-y, w, True)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


def _clip(p, lo=1e-4, hi=1 - 1e-4):
    return float(min(max(p, lo), hi))


def fit_date_ladder(keys: Sequence[float], probs: Sequence[float], target_key: float, as_of: float,
                    min_rung_days: float = 2.0, extrapolation: str = "damped", damping: float = 0.5,
                    survival: Optional[bool] = None) -> float:
    """P(by target_key) from sibling P(by key_i), via a monotone cumulative hazard.

    H(as_of) = 0 anchors the curve (the event has not happened yet, as the open
    market implies). Between rungs H is linear in time. Beyond the last rung the
    curve continues at the last segment's hazard rate, scaled by ``extrapolation``:
    "constant" (x1), "damped" (x ``damping``) or "flat" (x0, so the last rung is a
    lower bound).

    Rungs closer than ``min_rung_days`` to their deadline are used only as lower
    bounds. Their prices are dominated by tick floors and longshot bias, and
    reading them as hazards makes extrapolation explode (a 1.8c price one day out
    would imply an 1.8% daily hazard).

    Survival ladders ("ceasefire continues through <date>") price P(no event by T), which
    *falls* with T. They are fitted as 1 - P on the cumulative curve. ``survival=None``
    infers this from the rungs (prices falling with the date) when there are two or more.
    """
    if survival is None:
        kk, pp = np.asarray(keys, float), np.asarray(probs, float)
        survival = bool(len(kk) >= 2 and np.std(pp) > 0 and np.corrcoef(kk, pp)[0, 1] < 0)
    if survival:
        return 1.0 - fit_date_ladder(keys, [1 - p for p in probs], target_key, as_of, min_rung_days,
                                     extrapolation, damping, survival=False)
    if extrapolation not in ("constant", "damped", "flat"):
        raise ValueError("extrapolation must be constant|damped|flat")
    k = np.asarray(keys, float)
    p = np.clip(np.asarray(probs, float), 1e-4, 1 - 1e-4)
    keep = k > as_of
    k, p = k[keep], p[keep]
    if len(k) == 0:
        raise ValueError("no sibling deadlines after as_of")
    near = (k - as_of) < min_rung_days * 86400
    floor = max([pi for ki, pi in zip(k[near], p[near]) if ki <= target_key], default=1e-4)
    k, p = k[~near], p[~near]
    if target_key <= as_of:
        return 1e-4
    if len(k) == 0:
        return _clip(floor)
    order = np.argsort(k)
    k, p = k[order], p[order]
    H = isotonic(-np.log1p(-p), increasing=True)
    xs = np.concatenate([[as_of], k])
    hs = np.concatenate([[0.0], np.maximum(H, 0.0)])
    if target_key <= xs[-1]:
        h = float(np.interp(target_key, xs, hs))
    else:
        rate = (hs[-1] - hs[-2]) / max(xs[-1] - xs[-2], 1.0)
        scale = {"constant": 1.0, "damped": damping, "flat": 0.0}[extrapolation]
        h = hs[-1] + scale * max(rate, 0.0) * (target_key - xs[-1])
    return _clip(max(1 - math.exp(-h), floor))


def fit_threshold_ladder(values: Sequence[float], probs: Sequence[float], target_value: float,
                         direction: Optional[str] = None, extrapolation_damping: float = 0.5,
                         tick_floor: float = 0.01) -> float:
    """P at a missing threshold from sibling thresholds (monotone in logit space).

    Prices are censored at ``tick_floor`` (and 1 - tick_floor) before fitting: rungs
    priced at 0.3c, 0.4c and 0.7c are all "at the floor", but in logit space they
    look like a steep slope and make extrapolation overshoot.
    """
    v = np.asarray(values, float)
    pc = np.clip(np.asarray(probs, float), tick_floor, 1 - tick_floor)
    lp = np.log(pc / (1 - pc))
    order = np.argsort(v)
    v, lp = v[order], lp[order]
    if len(v) == 1:
        return _clip(1 / (1 + math.exp(-lp[0])))
    if direction is None:
        rho = np.corrcoef(np.arange(len(v)), lp)[0, 1] if np.std(lp) > 0 else -1.0
        direction = "increasing" if rho > 0 else "decreasing"
    fit = isotonic(lp, increasing=(direction == "increasing"))
    if v[0] <= target_value <= v[-1]:
        x = float(np.interp(target_value, v, fit))
    else:
        i, j = (0, 1) if target_value < v[0] else (-2, -1)
        slope = (fit[j] - fit[i]) / max(v[j] - v[i], 1e-12)
        edge = v[0] if target_value < v[0] else v[-1]
        x = (fit[0] if target_value < v[0] else fit[-1]) + extrapolation_damping * slope * (target_value - edge)
    return _clip(1 / (1 + math.exp(-x)))


def date_ladder_violations(keys: Sequence[float], probs: Sequence[float], tol: float = 0.02,
                           survival: bool = False) -> list[tuple[int, int, float]]:
    """Pairs (earlier, later, gap) where P(by later) < P(by earlier) - tol: a free-money inconsistency.
    For survival ladders the inequality is reversed (the later date must be priced lower)."""
    k = np.asarray(keys, float)
    p = np.asarray(probs, float)
    if survival:
        p = 1 - p
    out = []
    for i in range(len(k)):
        for j in range(len(k)):
            if k[i] < k[j] and p[j] < p[i] - tol:
                out.append((i, j, float(p[i] - p[j])))
    return out
