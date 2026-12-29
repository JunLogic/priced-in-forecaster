"""The two system messages (plan, section 3 and amendment 4), the chat rendering, and the one parser of a written probability."""

from __future__ import annotations

import re
from typing import Optional

__all__ = ["DIRECT", "REASONED", "chat", "render", "parse_probability", "CLIP", "clip"]

_SHARED = ("You estimate how likely it is that a question resolves YES. Use only the message below. Everything in it was "
           "known on the date shown. Do not use knowledge of later events.")
DIRECT = _SHARED + " Will it resolve YES? Answer with one word: Yes or No."
# amendment 4: the first wording ended with the example "Probability: 0.37", and the models copied that number
REASONED = (_SHARED + " Reason in at most four short sentences. Then write a last line in the form \"Probability: X\", where X is "
            "your own estimate, a number between 0.01 and 0.99.")

CLIP = (0.01, 0.99)  # every method, before scoring

_PROB = re.compile(r"Probability:\s*\**\s*((?:0?\.\d+)|(?:[01](?:\.\d+)?))(?![\d.%])", re.IGNORECASE)


def clip(p: float) -> float:
    return min(max(float(p), CLIP[0]), CLIP[1])


def chat(user: str, message: str) -> list:
    return [{"role": "system", "content": message}, {"role": "user", "content": user}]


def render(tok, user: str, message: str) -> str:
    """The chat text up to and including the assistant's prefix, thinking switched off."""
    return tok.apply_chat_template(chat(user, message), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def parse_probability(text: str) -> Optional[float]:
    """The last ``Probability: x`` with x in [0, 1] in an answer, or None if there is none. ``37%`` or ``37`` is
    unreadable: the message asks for a number between 0 and 1. Used for inference and for the GRPO reward."""
    found = _PROB.findall(str(text))
    if not found:
        return None
    p = float(found[-1])
    return p if 0.0 <= p <= 1.0 else None
