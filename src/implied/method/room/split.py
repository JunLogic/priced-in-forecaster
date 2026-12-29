"""Which half of the evidence each side sees: fixed by code, from ids and hashes only (no strength, no text is read)."""

from __future__ import annotations

import hashlib

__all__ = ["split", "grouped"]


def _h(qid: str, x: str) -> str:
    return hashlib.sha256(f"{qid}|{x}".encode("utf-8")).hexdigest()


def grouped(items: list) -> dict:
    """{group name: [item, ...]}: items that share any of their ``keys`` (page, market event, same fact) belong together."""
    root = {x["id"]: x["id"] for x in items}

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    seen: dict = {}
    for x in items:
        for k in x.get("keys") or []:
            if k in seen:
                a, b = sorted((find(seen[k]), find(x["id"])))
                root[b] = a
            else:
                seen[k] = x["id"]
    out: dict = {}
    for x in items:
        out.setdefault(find(x["id"]), []).append(x)
    return out


def split(qid: str, items: list) -> dict:
    """{"A": [item ids], "B": [item ids]}. Market groups first, then news, each in hash order; a group goes to the side with fewer items, a tie to the side the hash names."""
    first = "AB"[int(_h(qid, "first side"), 16) % 2]
    groups = grouped(items)
    order = sorted(groups, key=lambda g: (all(x["kind"] != "market" for x in groups[g]), _h(qid, g)))
    out = {"A": [], "B": []}
    for g in order:
        n = {s: len(out[s]) for s in "AB"}
        side = first if n["A"] == n["B"] else min("AB", key=lambda s: n[s])
        out[side] += [x["id"] for x in groups[g]]
    rank = {x["id"]: i for i, x in enumerate(items)}
    return {s: sorted(out[s], key=rank.get) for s in "AB"}
