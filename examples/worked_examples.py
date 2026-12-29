"""Reproduce every number in the specification's worked examples.

Run:  python examples/worked_examples.py [--json out.json] [--samples 600]
All market quotes are ILLUSTRATIVE placeholders, not live prices.
"""

import argparse
import json

from implied.demos import print_results, run_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--samples", type=int, default=600)
    a = ap.parse_args()
    res = run_all(a.samples)
    print_results(res)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2, default=str)
