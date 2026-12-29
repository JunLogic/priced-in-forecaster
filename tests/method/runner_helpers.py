"""Shared by the runner tests: synthetic bank tasks (from the M2 fixture) and a backend that runs the fake claude."""

import json
import sys
from pathlib import Path

from implied.live.collect import kalshi_scope
from implied.method.bank import families, kalshi_live, tasks
from implied.method.bank.tasks import FORECAST, HIDDEN_PRICE, STALE_ANCHOR
from implied.method.runners.frontier import ClaudeBackend

HERE = Path(__file__).parent
FX = json.loads((HERE / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF, BANK = FX["as_of"], "20261212T060000Z"
FAKE = HERE / "fixtures" / "runners" / "fake_claude.py"


def make_bank(path: Path) -> Path:
    """A bank folder with two hidden_price tasks (one event), one stale_anchor and one forecast task."""
    scope, rows, events = kalshi_scope(FX["series"]), {}, {}
    for p in FX["pages"]:
        r, e, _ = kalshi_live.rows_from_page(p, scope, AS_OF, "p.json", "SHA")
        rows.update({x["ticker"]: x for x in r})
        events.update(e)
    fams = families.families_of(events)
    anchor = {"k_days": 3, "price": 0.37, "ts": AS_OF - 3 * 86400, "source": "mid"}
    ts, gs = [], []
    for ticker, mode, anc in (("KXPOLX-27-AL", HIDDEN_PRICE, None), ("KXPOLX-27-BO", HIDDEN_PRICE, None),
                              ("KXPOLW-28", STALE_ANCHOR, anchor), ("KXPOLX-27-CA", FORECAST, None)):
        row = rows[ticker]
        fam = fams.get(row["event_ticker"])
        t, g = tasks.build_task(row, mode, AS_OF, BANK, family=fam, anchor=anc, stratum="liquid",
                                family_prices={x: rows[x]["price"] for x in (fam["members"] if fam else ()) if x in rows})
        ts.append(t)
        gs.append(g)
    tasks.write_bank(path, ts, gs)
    return path


def fake_backend(home: Path, scenario: list, monkeypatch, **kw) -> ClaudeBackend:
    home.mkdir(parents=True, exist_ok=True)
    (home / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_AGENT", str(home))
    return ClaudeBackend("sonnet", exe=[sys.executable, "-I", str(FAKE)], **kw)


def fake_calls(home: Path) -> list:
    p = home / "calls.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
