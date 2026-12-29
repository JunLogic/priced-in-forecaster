"""The questions, prices and results that the replay may use. Built with the outcome dataset's own code (``implied.outcomes``), with more events kept out."""

from __future__ import annotations

import json
import pickle
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ...outcomes import rules as R
from ...outcomes.election_dates import ElectionDates
from ...outcomes.links import Links, exclude_twins
from ...outcomes.source import Banned, World, load_outcomes, load_wording, ro

KALSHI = "E:/priced-in-pc/kalshi.db"
DATASET = Path("E:/priced-in-pc/model_data/outcome-v1")
PILOT_BRANCH = "method-pilot-launch"        # its candidate files are read from git, never from the live experiment's folder
CLONE = "E:/priced-in-pc/priced-in"


@dataclass(frozen=True)
class Reserved:
    """Events kept for other studies: those of the outcome dataset's list, plus its own tuning and test events and all pilot pulls."""
    base: Banned
    dataset: dict = field(default_factory=dict)          # event -> split
    pilot: frozenset = frozenset()

    @property
    def d54(self):
        return self.base.d54

    def why(self, event: str, market_id: str = "") -> Optional[str]:
        if event in self.dataset:
            return f"outcome-v1 {self.dataset[event]} split"
        return self.base.why(event, market_id) or ("pilot candidates" if event in self.pilot else None)

    @classmethod
    def load(cls) -> "Reserved":
        split = {}
        for name in ("tune", "test"):                    # the questions only; the answers of the test are in a locked folder
            for line in (DATASET / f"rows_{name}.jsonl").read_text(encoding="utf-8").split("\n"):
                if line:
                    split[json.loads(line)["event_id"]] = name
        git = lambda *a: subprocess.run(["git", "-C", CLONE, *a], capture_output=True, check=True).stdout.decode("utf-8")
        files = [f for f in git("ls-tree", "-r", "--name-only", PILOT_BRANCH, "eval/method_v1/pilot").split("\n") if "pilot_pull_" in f and f.endswith(".json")]
        pilot = {c["event_ticker"] for f in files for c in json.loads(git("show", f"{PILOT_BRANCH}:{f}")).get("candidates") or ()}
        if not split or not pilot:
            raise ValueError("the reserved events could not be read")
        return cls(Banned.load(), split, frozenset(pilot))


def sealed_events(db) -> frozenset:
    """Events with a market that had no final result by 30 November (or that an earlier split calls sealed). From ids and flags only."""
    con = ro(db)
    return frozenset(e for (e,) in con.execute("SELECT DISTINCT event_ticker FROM markets WHERE sealed = 1 UNION "
                                               "SELECT event_ticker FROM kalshi_events WHERE d32_split = 'sealed'"))


def build(db=KALSHI, reserved=None, dates=None, log=print) -> tuple[World, Links]:
    """Wording first, then the reserved events and their twins, then sealed events, and only then results and prices of what is left."""
    w = load_wording(db, None, reserved or Reserved.load(), dates or ElectionDates(), log)
    links = exclude_twins(w, log)
    sealed, n = sealed_events(db), 0
    for e in w.events:
        if not e.banned and e.id in sealed:
            e.banned, n = "sealed: a market without a final result by 30 November", n + 1
    w.funnel["sealed"] = n
    log(f"sealed: {n} more events out")
    load_outcomes(w, log)
    return w, links


def cached(path: Path, db=KALSHI, log=print) -> tuple[World, Links]:
    """The same, kept in a file, because building it takes five minutes."""
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    w, links = build(db, log=log)
    w._con = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump((w, links), f, protocol=5)
    return w, links


def why_banned(e) -> str:
    """One of a few plain reasons, for the count of candidates."""
    b = e.banned or ""
    return "twin of a reserved event" if b.startswith("twin") else b.split(":")[0] if b else ""


def day(t: int) -> str:
    return R.day_of(t).isoformat()
