"""The package supports Python 3.11, but the PCs run 3.12, which accepts f-strings that 3.11 cannot parse (PEP 701): a backslash, or
the enclosing quote again, inside ``{...}``. CI found one only after a push; this finds them here. (``scripts/`` is left out: one-off jobs that only ever ran on 3.12.)"""

from __future__ import annotations

import io
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def problems(src: str) -> list:
    out, stack = [], []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        name = tokenize.tok_name[t.type]
        if name == "FSTRING_START":
            if stack and stack[-1] in t.string:
                out.append((t.start[0], "the enclosing quote is used again"))
            stack.append(t.string.lstrip("rRbBfF"))
        elif name == "FSTRING_END":
            stack.pop()
        elif stack and name != "FSTRING_MIDDLE":
            if "\\" in t.string:
                out.append((t.start[0], "a backslash inside {...}"))
            if name == "STRING" and stack[-1] in t.string:
                out.append((t.start[0], "the enclosing quote is used again"))
    return out


@pytest.mark.skipif(sys.version_info < (3, 12), reason="3.11 refuses such a file by itself")
def test_every_f_string_parses_on_python_3_11():
    assert problems('f"{x[\'a\']}"') == [] and problems('f"""{x["a"]}"""') == []
    assert problems('f"{x["a"]}"') and problems("f'{a.replace(b, \"\\\\n\")}'")
    bad = [f"{p.relative_to(ROOT).as_posix()}:{n}: {why}" for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
           for n, why in problems(p.read_text(encoding="utf-8-sig"))]
    assert not bad, "\n".join(bad)
