"""Live forecast log (G4): snapshot collector, frozen forecasters, append-only hash-chained log.

Everything here writes only to ``live.db`` and ``live_raw/`` (and ``runs/live/``). It never opens pm.db, kalshi.db or
feeds.db, and nothing outside this package, ``scripts/live`` and the live tests may open ``live.db``: G3 code and the
confirmation code must never read it (``tests/test_live_isolation.py``).
"""

LIVE_DB = r"E:\priced-in-pc\live.db"
LIVE_RAW = r"E:\priced-in-pc\live_raw"
HORIZON_DAYS = 7
