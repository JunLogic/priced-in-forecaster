"""The reply parser of the Haiku amendment (14330ec, ``docs/build/SIGNAL_HAIKU_PARSE_AMENDMENT.md``).

Parse the reply as one JSON object; failing that strip one surrounding code fence (optional ``json`` label); failing
that take the outermost ``{ ... }`` span. The decoded object must hold exactly the keys requested on that attempt; a
key is valid only if it occurs once with a numeric value in [0.01, 0.99] (no booleans, strings, non-finite numbers).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*(.*?)```\s*\Z", re.DOTALL)


class ObjectPairs(list):
    """Keeps a JSON object distinct from an array and keeps duplicate keys."""


def decode_object(text):
    try:
        value = json.loads(text, object_pairs_hook=ObjectPairs)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, ObjectPairs) else None


def unwrap_object(text):
    """(object pairs or None, route)."""
    if not isinstance(text, str):
        return None, "unparsed"
    value = decode_object(text)
    if value is not None:
        return value, "plain"
    fence = FENCE.fullmatch(text)
    if fence:
        value = decode_object(fence[1])
        if value is not None:
            return value, "fence"
    left, right = text.find("{"), text.rfind("}")
    if 0 <= left < right:
        value = decode_object(text[left:right + 1])
        if value is not None:
            return value, "outer_span"
    return None, "unparsed"


def parse_amended(text, expected) -> dict:
    """{key: p} for the valid requested keys; {} if the reply holds no JSON object.

    Validity is per key (freeze: "valid keys from the first reply are kept"; amendment: "keep ... for its key"): a key
    counts if it was requested, occurs once and is a number in [0.01, 0.99]. Keys that were not requested are
    rejected; missing and invalid keys are asked again once (``runner``)."""
    pairs, _ = unwrap_object(text)
    if pairs is None:
        return {}
    wanted, counts = set(expected), Counter(k for k, _ in pairs)
    return {k: float(v) for k, v in pairs if k in wanted and counts[k] == 1 and type(v) in (int, float)
            and math.isfinite(v) and 0.01 <= v <= 0.99}
