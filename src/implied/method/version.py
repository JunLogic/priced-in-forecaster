"""The method version.

``METHOD_VERSION`` names one frozen combination of the bayes-forecast skill
(``.claude/skills/bayes-forecast/SKILL.md``), the ForecastRecord schema (``schema.py``) and the
arithmetic rule (``arithmetic.py``). Bump it on ANY change to one of them, exactly like
``PROMPT_VERSION`` (CLAUDE.md invariant 5): records made under different versions are not
comparable without saying so. The skill text quotes the version; a test checks that they agree.

History:
- method-v0.1 (12 Dec 2026, Prompt 62 / M1): first version (DESIGN_method_v0.md steps 1-8).
- method-v0.2 (12 Dec 2026, Prompt 64): the M1 review's fixes (M1-S1..S7, N6, N7). L1: a base-rate URL needs a date,
  sources must be in the retrieval log, a second source must carry 0.2 of a large update, stale_anchor rules,
  change_log checked, `check --tasks`, a `warnings` list. Skill text states these rules. Schema unchanged.
- method-v0.3 (13 Dec 2026, Prompt 65 / M-FIX2): D-87.5. A record whose log a runner wrote (``runner:setup``) FAILS L1
  when it cites a URL the run never opened or listed (an empty log = nothing retrieved: M3-S1) or when its base-rate n
  occurs in no tool output of the run (new check ``base_rate_provenance``). Skill text states the rule. Schema unchanged.
- method-v0.4 (13 Dec 2026, Prompt 68 / FIX3): D-88. L1: n <= 1 no longer passes provenance (only stale_anchor's anchor
  prior is exempt); pages seen only in search results are flagged ``snippet_only``; the base-rate block is filled by the runner
  from the logged base-rate tool output (schema: optional ``base_rate.tool``) and L1 checks it matches (``base_rate_tool``),
  p0 within the tool's interval; a stale_anchor record needs >= 1 search before it (``research_step``). Skill text states these.
- method-v0.5 (13 Dec 2026, Prompt 70): D-89 point tolerance and stricter provenance and research ordering.
- method-v0.6 (13 Dec 2026, Prompt 70): registered news snapshots and paired-snapshot L1.
- method-v0.7 (18 Dec 2026, Prompt 80 / WS-4f): Step 4 names the ``update_sizes`` tool as a scale for a scheduled release. Schema and
  arithmetic unchanged.
- method-v0.6 with ``prior_source`` "parts" (23 Dec 2026, Prompt 90, harness-v0.4 only): records in PARTS. The number was given twice, on two
  branches (see v0.6 above); stored records of both kinds exist, so ``schema`` tells them apart by ``updates.prior_source``. Additive: ``schema.PartsRecord`` extends the record
  (each sub-question has its own start, each evidence item names its part, plus the sentences of the report). Arithmetic
  ``parts_arithmetic``, L1 check ``parts``. A record of v0.6 says which kind it is by ``prior_source``, not by the number alone: records of v0.5 and before are
  parsed and checked exactly as before, and the bayes-forecast skill stays at v0.5.
"""

METHOD_VERSION = "method-v0.7"
METHOD_VERSION_PARTS = "method-v0.6"
