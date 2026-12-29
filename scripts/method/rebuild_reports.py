r"""Write report.html again for every forecast in a demo folder, from the files that were saved next to it. No model runs and no number changes.

    python scripts/method/rebuild_reports.py E:\priced-in-pc\DEMO\forecasts_v04                    write the pages in place (the old ones are kept, see below)
    python scripts/method/rebuild_reports.py E:\priced-in-pc\DEMO\forecasts_v04 --out C:\trial     write them somewhere else, one folder for each forecast

In place, each old page is first copied to _earlier_runs\pages-before-<time>\<name>.html. A page is written only when the forecast on it is the one in
its record.json, to the last digit, and a folder without a record is left alone.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from implied.method.harness.explain import build_view, pct_text
from implied.method.harness.report import render_page


def view_of(d: Path) -> dict:
    """The finished view of a forecast's folder, as the page shows it."""
    read = lambda n, empty=None: json.loads((d / n).read_text(encoding="utf-8")) if (d / n).is_file() else empty  # noqa: E731
    return build_view(read("record.json"), read("result.json", {}), read("pack.json", {}), story=read("story.json"), judgement=read("judgement.json"))


def rebuild(root: Path, out: Path | None = None) -> list:
    """[(name, forecast in words, path)] of the pages written."""
    done, kept = [], root / "_earlier_runs" / f"pages-before-{datetime.now():%Y%m%d-%H%M%S}"
    for d in sorted(p.parent for p in root.glob("*/record.json")):
        v = view_of(d)
        page = render_page(v)
        q = json.loads((d / "record.json").read_text(encoding="utf-8"))["q"]
        on_page = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))["q"]
        if abs(on_page - q) > 1e-9:
            raise SystemExit(f"{d.name}: the page would say {on_page}, the record says {q}; nothing written for it")
        to = (out / d.name if out else d) / "report.html"
        to.parent.mkdir(parents=True, exist_ok=True)
        if not out and to.is_file():
            kept.mkdir(parents=True, exist_ok=True)
            shutil.copy2(to, kept / f"{d.name}.html")
        to.write_text(page, encoding="utf-8")
        done.append((d.name, pct_text(q), to))
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    for name, q, to in rebuild(a.root, a.out):
        print(f"{q:>14}  {name}  ->  {to}")
