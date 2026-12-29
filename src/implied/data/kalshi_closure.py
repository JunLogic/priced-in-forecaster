"""The one thing a Kalshi world knows about closing: whether a market had already closed by a given time.

Kalshi's ``close_time`` is the actual close once a market has closed, and is rewritten when that happens early
(D-52). That a market *has* closed by ``t`` is public at ``t``; that it *will* close is not. So the times are held
here and only ever compared with a ``t`` the caller supplies: no method returns, prints or serialises one. A close
at or after the D-49 seal is not stored at all.

Python cannot hide an attribute from code that goes looking for it. The guarantee is about the interface: nothing
that task, context or policy code can call gives a close time, and with ``t`` limited to the as-of date (see
:class:`implied.data.kalshi_world.KalshiView`) every close after it answers exactly like no close.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

__all__ = ["ClosureOracle", "ClosureMask"]

_NEVER = 2**62


class _Opaque:
    __slots__ = ()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def __reduce__(self):
        raise TypeError(f"a {type(self).__name__} is not serialised: that would write close times out")


class ClosureMask(_Opaque):
    """:meth:`ClosureOracle.closed_by` for a fixed list of markets: ``mask(t)`` is a boolean array."""

    __slots__ = ("__times",)

    def __init__(self, times: np.ndarray):
        self.__times = times

    def __call__(self, t: int) -> np.ndarray:
        return self.__times <= int(t)


class ClosureOracle(_Opaque):
    __slots__ = ("__times",)

    def __init__(self, close_times: Mapping[str, int], seal_ts: int):
        self.__times = {m: int(t) for m, t in close_times.items() if t is not None and t < seal_ts}

    def closed_by(self, market_id: str, t: int) -> bool:
        """True only if the market closed at or before ``t``. False otherwise, also for an unknown market."""
        return self.__times.get(market_id, _NEVER) <= int(t)

    def masker(self, market_ids: Sequence[str]) -> ClosureMask:
        """The same question for each of ``market_ids`` at once."""
        return ClosureMask(np.array([self.__times.get(m, _NEVER) for m in market_ids], dtype=np.int64))
