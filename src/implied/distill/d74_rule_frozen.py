"""D-74 sensitivity rule (Prompt 31, qwen_train1). Fixed on 7 Dec 2026 ~14:40 from TUNE INPUTS only (labels, tickers),
before any TUNE prediction or truth existed. A task is excluded from the sensitivity when ANY of its shown CLUEs forms
with the target:
  (a) a Fed pair: both markets are Fed rate decision / level markets (series list FED_SERIES; KXCBRATEHIKE only its
      -FED market). No window condition (D-74 wording).
  (b) a same-quantity count pair: both markets count the same quantity (QUANTITY families below: a chamber's seat
      composition, or a chamber+party's primary / re-election losses) for the same election / period (the two-digit
      year token after the series). A count at another date is a different quantity.
Not counted: Fed dissent counts, Fed governor / regional Fed / Fed reform markets, foreign central banks, vote margins."""
import re

FED_SERIES = {"KXFED", "KXFEDDECISION", "KXFEDCOMBO", "KXFEDHIKE", "KXFEDCUT", "KXRATEHIKE", "KXRATECUT",
              "KXRATECUTCOUNT", "KXFEDCHGCOUNT", "KXFEDFUNDSYEAR", "KXEMERCUTS", "KXLARGECUT"}
SEN = {"KXSENATESEATSD", "KXSENATESEATSR", "KXDSENATESEATS", "KXRSENATESEATS"}
HOUSE = {"KXHOUSESEATSD", "KXHOUSESEATSR", "KXDHOUSESEATS", "KXRHOUSESEATS"}
BOTH = {"KXMEGATSUNAMICOMBO", "KXBLUETSUNAMI", "KXBALANCEPOWERCOMBO", "KXBALANCEPOWER"}
LOSS = {"KXLOSEPRIMARYSENATED": "sen_d", "KXLOSEREELECTIONDSEN": "sen_d", "KXLOSEPRIMARYSENATER": "sen_r",
        "KXLOSEREELECTIONRSEN": "sen_r", "KXLOSEPRIMARYHOUSED": "house_d", "KXLOSEPRIMARYHOUSER": "house_r",
        "KXLOSEREELECTIONDHOUSE": "house_d", "KXLOSEREELECTIONRHOUSE": "house_r"}


def _parts(mid: str):
    t = mid.split(":", 1)[-1].split("-")
    return t[0], (t[1] if len(t) > 1 else "")


def is_fed(mid: str) -> bool:
    s, _ = _parts(mid)
    return s in FED_SERIES or (s == "KXCBRATEHIKE" and mid.endswith("-FED"))


def quantities(mid: str) -> set:
    """{(quantity, period)} counted by the market; empty if it is not one of the D-74 count families."""
    s, ev = _parts(mid)
    m = re.match(r"(\d{2})", ev)
    per = m.group(1) if m else ""
    q = set()
    if s in SEN or s in BOTH:
        q.add(("senate_seats", per))
    if s in HOUSE or s in BOTH:
        q.add(("house_seats", per))
    if s in LOSS:
        q.add(("losses_" + LOSS[s], per))
    return q


def d74_pair(target: str, cand: str) -> str:
    if is_fed(target) and is_fed(cand):
        return "fed"
    if quantities(target) & quantities(cand):
        return "count"
    return ""


def excluded(target: str, shown_clues) -> str:
    """Reason ('fed' / 'count') if the task falls under the D-74 sensitivity, else ''."""
    for c in shown_clues:
        r = d74_pair(target, c)
        if r:
            return r
    return ""
