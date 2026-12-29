"""The second report of REPEAT_PLAN.md: both comparisons together, always with the two separate results beside it. It reads the two finished ``score.json`` files,
asks no model and changes nothing; pairs, leak rule and interval are the scorer's own (``compare.compare``).

    python scripts/method/compare_both.py <first score.json> <second score.json> [file for the result]
"""
import json
import sys
from pathlib import Path

from implied.method.harness import compare as C


def say_so(one: dict, two: dict) -> str:
    """The plan's table, for the main result of each run."""
    if min(one["n"], two["n"]) < C.MIN_PAIRS:
        return "one of the two has too few pairs to say anything; show both and the joint interval"
    side = [1 if x["kl_ci95"][0] > 0 else -1 if x["kl_ci95"][1] < 0 else 0 for x in (one, two)]
    if side[0] == side[1]:
        return "the result held up on new questions" if side[0] else "no clear difference; give the joint interval"
    return "they contradict each other; no claim" if all(side) else "not confirmed; show both and the joint interval"


def both(one: dict, two: dict, clusters: dict) -> dict:
    if any(set(one["rows"][k]) & set(two["rows"][k]) for k in ("old", "new")):
        raise SystemExit("a question is in both runs: nothing is added together")
    old, new = ({**one["rows"][k], **two["rows"][k]} for k in ("old", "new"))
    return {"label": "SMOKE: distance to a hidden market price, not to an outcome. A second reading, never without the two separate results", "first": one["main"], "second": two["main"],
            "main": C.compare(new, old, clusters, "odds"), "every flag": C.compare(new, old, clusters, "any"), "we say": say_so(one["main"], two["main"])}


if __name__ == "__main__":
    one, two = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:3])
    if (one["bank"], two["bank"]) != ("compare-20261224", C.BANK):
        raise SystemExit("these are not the first and the second comparison, in this order")
    out = both(one, two, json.loads((C.FROZEN / "clusters_both.json").read_text(encoding="utf-8")))
    print(json.dumps(out, indent=1))
    if sys.argv[3:]:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
