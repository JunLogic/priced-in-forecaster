"""python -m implied.method.whatif --out DEMO/what_if.html [--reports DEMO/forecasts_v04]

Rebuilds the page from the JSON files beside this one. ``--reports`` first reads the finished reports again (it never writes there)."""
import argparse
import json
from pathlib import Path

from . import model as M
from .page import render

a = argparse.ArgumentParser(prog="python -m implied.method.whatif", description=__doc__.split("\n")[2])
a.add_argument("--out", type=Path, required=True)
a.add_argument("--reports", type=Path, help="folder of finished reports: refresh forecasts.json from it")
o = a.parse_args()
if o.reports:
    (M.HERE / "forecasts.json").write_text(json.dumps(M.extract(o.reports), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
o.out.write_text(render(M.load("forecasts"), M.load("scenarios"), M.load("links")), encoding="utf-8", newline="\n")
print(f"wrote {o.out} ({o.out.stat().st_size // 1024} KB)")
