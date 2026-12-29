"""``python -m implied.news <cmd>``: plan | download | sample | build-index | search | coverage | coverage-full | leakcheck | refresh | snapshot-info."""

from __future__ import annotations

import importlib
import sys
from typing import Optional

COMMANDS = {
    "plan": "implied.news.plan_cli:cli_main",
    "download": "implied.news.download:cli_main",
    "sample": "implied.news.questions:cli_main",
    "build-index": "implied.news.index:cli_main",
    "search": "implied.news.search:cli_main",
    "coverage": "implied.news.coverage:cli_main",
    "coverage-full": "implied.news.coverage_full:cli_main",
    "leakcheck": "implied.news.leak:cli_main",
    "refresh": "implied.news.refresh:cli_main",
    "snapshot-info": "implied.news.snapshot:info_main",
}


def cli_main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: python -m implied.news {" + "|".join(COMMANDS) + "} [args]")
        return 0 if argv and argv[0] in ("-h", "--help") else (2 if argv else 0)
    mod, fn = COMMANDS[argv[0]].split(":")
    return int(getattr(importlib.import_module(mod), fn)(argv[1:]) or 0)
