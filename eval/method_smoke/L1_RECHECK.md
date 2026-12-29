# L1 recheck under D-87.5 (method-v0.3): stored smoke records, no model call

What: the records already stored by the M3/M5 smoke runs, checked again by the new L1 (branch method-fix2) and by the old one
(method-m5 5f2846c, method-v0.2). Nothing was run again and nothing under `runs/` was written. The new check reads each run's
own `task.json` (task_match) and its tool outputs (`transcript.jsonl`, else `tool_log.jsonl`) for `base_rate_provenance`,
exactly as `python -m implied.method check <records.jsonl> --tasks ... --runs <batch>` does. Per-record details:
`L1_RECHECK.json`. Runs root: `E:\priced-in-pc\priced-in-m3\runs\method` (snapshot of 13 Dec, 26 m5-frontier records).

**Smoke numbers, not results.** n is tiny, and the frontier smoke ran in hidden_price mode only.

## The rule (D-87.5)

A record whose log a runner wrote (it has the `runner:setup` entry) FAILS L1 when:

* it cites an evidence URL or a base-rate URL that the run never opened or listed (`sources_retrieved`). An empty log now
  means "nothing retrieved" (before, the check was skipped, so a run with no retrieval passed with made-up sources: M3-S1);
* its base-rate `n` occurs in no output of a tool that brings in or computes data: a fetched page, a search result, a
  kalshi-tool answer, code run in Bash (`base_rate_provenance`, new). A count the agent typed in is in the input, not in an
  output. The local runner's `python_calc` (arithmetic on typed numbers) does not count. stale_anchor's "task anchor" prior
  (n = 1) needs nothing.

`no_tool_call_rate`, `unretrieved_source_rate` and `base_rate_n_unseen_rate` stay as reported metrics (below, from the stored
`status.json` files).

## Pass rates, old rule against new rule

| batch | records | L1 pass, old (v0.2) | L1 pass, new (v0.3) | failed checks, new | no_tool_call_rate | unretrieved_source_rate | base_rate_n_unseen_rate |
|---|---|---|---|---|---|---|---|
| m5-frontier (sonnet, hidden_price) | 26 | 26 (100%) | 17 (65%) | base_rate_provenance 9 | 0.00 | 0.00 | 0.35 |
| m5-local-smoke10 (qwen3:8b) | 10 | 9 (90%) | 0 (0%) | base_rate_provenance 10, sources_retrieved 2, large_update_sources 1 | 1.00 | 0.20 | 1.00 |
| m3-functional | 1 | 0 | 0 | source_dates 1 (unchanged) | 0.00 | 0.00 | 0.00 |
| m3-local-functional | 1 | 1 | 0 | base_rate_provenance 1 | 1.00 | 0.00 | 0.00 |
| m3-local-functional-2 | 1 | 1 | 0 | base_rate_provenance 1 | 0.00 | 0.00 | 0.00 |
| m3-local-functional-3 | 1 | 1 | 0 | base_rate_provenance 1 | 1.00 | 0.00 | 1.00 |

## What the failures are (read by hand)

**Local arm (10 of 10 fail).** The model called no tool in any of the 10 runs. Every record has base rate n = 40, the value in
the skill's record template, with sources such as "kalshi_tool markets --series ... --status settled" that it never ran, or
"Judgment, no data". Two records also cite pages never opened (google.com/ai/research, openai.com/blog, presidencia.gob.ve).
Under the old rule 9 of these passed. The new rule fails all of them, which is what it is for.

**Frontier arm (9 of 26 fail, all on `base_rate_provenance`; no cited URL fails).** Two kinds:

* counts the agent worked out in its head from data it did retrieve, so no tool ever printed them: Venezuela n = 18 (19-day
  windows counted from dates), GDP n = 41 (years in a FRED file it fetched), layoffs n = 25 (years 2001-2025), Trump-admin
  departures n = 65 ("an approximation"). They would pass if the agent had counted in code. The v0.3 skill text now says so;
* counts from memory or judgment, with no source in the run: n = 237 "president-years", impeachment n = 20 ("about 20
  opposition-House Congresses"), Insurrection Act n = 20 ("approximate"), Collatz n = 100 ("analyst judgment"), SoFi n = 4
  ("approximate recollection").

Both kinds break the rule as written ("a base rate must come from a tool output or a retrieved page"). The first kind is a
strictness cost: a correct count done mentally fails. That is deliberate (the count can't be checked), but it means the
frontier pass rate under v0.3 is partly a measure of whether the agent counts with code. The `computation` text can be read
to tell the two kinds apart.

## Caveats

* The stored records were made under method-v0.2 with the v0.2 skill text, which did not state the count rule. The new rates
  say how these records fare under the new rule, not how an agent that was told the rule would do.
* Tool outputs come from the full transcripts (Claude stream-json, also written by the local runner), so a count deep in a
  long page is seen. A count written in words ("forty") is not.
* m5-frontier was still being appended to by the lead's running batch; this is a snapshot of its first 26 records.
