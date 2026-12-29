"""The one bounded 30B experiment (``docs/method/LOCAL30B_PLAN.md`` with the lines that ``LOCAL30B_PLAN_v2.md`` changes, 26 December 2026). How to run it: ``docs/method/LOCAL30B_BUILD.md``.

All questions that fit, 70 to 100, three arms: A the formula alone, B the formula plus qwen3:30b-a3b reading the question's own evidence, C the same with another
question's evidence. The model gives each item a direction and a strength in words; code does every sum and every check.

``python -m implied.local30b --help``. Nothing here calls a model unless Arjun's go is on file (``run.check_go``).
"""

VERSION = "local30b-v2"
SEED = "local30b-202701"
LEAST, N = 70, 100                         # fewer: stop and tell Arjun; more are not asked
TOPICS = ("politics", "geopolitics", "economics")
WINDOW = ("2027-01-14", "2027-03-31")      # deadlines, both ends included
GATE = 0.40                                # share of the packets that must hold evidence
MODEL = "qwen3:30b-a3b"
DAY = 86400


def digest(*parts: str) -> str:
    """The one source of "randomness": SHA-256 of the seed and a name."""
    import hashlib
    return hashlib.sha256("|".join((SEED, *parts)).encode("utf-8")).hexdigest()
