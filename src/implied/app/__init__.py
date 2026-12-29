"""The v1 app ("market calculator", docs/BUILD.md): question -> related priced markets ->
relation labels -> small exact child model -> probability with a range, sources and assumptions.

Modules: ``config`` (paths, ~/.implied), ``offline`` (IMPLIED_OFFLINE guard), ``llm`` (Ollama,
FakeLLM, NoLLM, CachedLLM), ``schemas`` (data contracts), ``data`` (as-of / live views), ``sync``
(live.db), ``parse``, ``retrieve``, ``label``, ``planner``, ``execute``, ``pipeline`` (ask/recompute),
``evaluate`` (dev/test harness), ``api`` (FastAPI, M5), ``demo`` (bundle format, M6b), ``cli``.
"""

PROMPT_VERSION = "app-v1.0"  # bump on any change to app prompts (parse/label/nl-edit) - CLAUDE.md invariant 5
