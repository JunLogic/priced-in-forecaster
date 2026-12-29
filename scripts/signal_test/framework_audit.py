"""Hand labels for the frozen seeded v4 review. Indices are one-based sample order."""

from collections import Counter

from implied.context.v4 import (
    OTHER, OTHER_LEVEL_OTHER_DEADLINE, SAME_FAMILY_OTHER_SUBJECT, deadline_for, summarize_rules,
)
from implied.data.models import to_ts

FAMILY_ROWS = {3, 8, 12, 13, 14, 16, 17, 20, 47, 51, 52, 56, 57, 61, 65, 66, 68, 69, 70, 71, 75, 76, 77, 78}
LEVEL_AND_DATE_ROWS = {11, 43, 45, 46, 48}
RELATION_NOTES = {
    1: "Separate CME futures underlyings, GC and SI.",
    11: "Same Binance ETH/USDT low, different levels and window ends.",
    21: "Entire city versus a specified railway station.",
    41: "Both price touches can happen in the same month.",
    65: "Two departures can both occur.",
    68: "The two concessions can both occur.",
    72: "Party winner field versus named candidate field for the same election.",
    80: "Entry into any territory versus full control.",
}

# Read from the stored contract wording, with close_time used for the nomination
# contract whose rules only identify the year and relative event.
EXPECTED_DATES = (
    "2026-06-30", "2026-09-30", "2026-12-31", "2026-03-31", "2026-12-31",
    "2026-12-31", "2026-10-31", "2026-10-04", "2026-03-31", "2026-12-31",
    "2026-08-31", "2026-06-30", "2026-12-31", "2026-12-31", "2026-02-28",
    "2026-12-31", "2026-12-31", "2027-12-31", "2028-11-07", "2026-01-31",
    "2026-12-31", "2026-06-21", "2026-08-22", "2026-08-31", "2026-08-31",
    "2026-06-30", "2026-08-31", "2026-10-04", "2026-03-31", "2026-06-30",
    "2026-12-31", "2026-10-31", "2026-12-31", "2027-12-31", "2026-04-30",
    "2026-12-31", "2026-08-31", "2026-10-04", "2026-11-03", "2028-11-08",
)
RULE_DATES = {8, 18, 19, 22, 28, 34, 36, 38, 39}
DEADLINE_NOTES = {
    8: "Scheduled first round; contract also allows a later runoff.",
    18: "No-launch fallback is the only fixed calendar deadline.",
    19: "Scheduled election day; inauguration applies to a conditional contingency.",
    22: "June 21 is the last explicitly scheduled round.",
    29: "The rules say to use the specified date; close_time is two months earlier.",
    34: "The question asks who is sworn in; the cutoff is December 2027.",
    40: "The nomination date is unspecified in the text.",
}


def audit(contexts, contracts, pairs, dates):
    relations, deadlines = [], []
    for i, (task_id, clue_index, mid) in enumerate(pairs, 1):
        context = contexts[task_id]
        clue = context.clues[clue_index]
        if clue.market_id != mid:
            raise ValueError(f"Clue order differs on {task_id}")
        expected = SAME_FAMILY_OTHER_SUBJECT if i in FAMILY_ROWS else OTHER
        if i in LEVEL_AND_DATE_ROWS:
            expected = OTHER_LEVEL_OTHER_DEADLINE
        relations.append({
            "row": i, "task_id": task_id, "clue_position": clue_index + 1, "clue_id": mid,
            "target_title": context.target.title, "target_rules_summary": context.target.rules_summary,
            "clue_title": clue.title, "clue_rules_summary": clue.rules_summary,
            "expected": expected, "actual": clue.relation, "review_note": RELATION_NOTES.get(i, ""),
        })

    for i, ((mid, as_of), expected) in enumerate(zip(dates, EXPECTED_DATES, strict=True), 1):
        contract = contracts[mid]
        actual = deadline_for(contract, to_ts(as_of))
        expected_source = "rules" if i in RULE_DATES else "title"
        if i == 40:
            expected_source = "close_time"
        deadlines.append({
            "row": i, "market_id": mid, "as_of": as_of, "title": contract.title,
            "rules_summary": summarize_rules(contract.rules)[0],
            "expected_date": expected, "actual_date": actual.date, "expected_source": expected_source,
            "actual_source": actual.source, "close_time_mismatch": actual.differs_from_close_time,
            "review_note": DEADLINE_NOTES.get(i, ""),
        })
    return relations, deadlines, confusion(relations), deadline_confusion(deadlines)


def confusion(records):
    counts = Counter((r["expected"], r["actual"]) for r in records)
    return [{"expected": expected, "actual": actual, "rows": n} for (expected, actual), n in sorted(counts.items())]


def deadline_confusion(records):
    return confusion([{"expected": row["expected_source"], "actual": row["actual_source"]} for row in records])
