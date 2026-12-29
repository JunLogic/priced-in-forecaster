"""The one look at the test answers. See implied.outcome_model.final; without the long flag it reads nothing."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.outcome_model import final  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", default=str(ROOT / "docs" / "model" / "TEST_FREEZE.json"))
    ap.add_argument(final.FLAG, dest="flag", action="store_true")
    a = ap.parse_args()
    print(json.dumps(final.run(a.freeze, a.flag), indent=1))
