# L1 recheck under D-88 (method-v0.4, method-fix3): stored smoke records, no model call

**Smoke numbers, not results** (n = 26 / 10 / 10, one bank, < 20 clusters).

What: the records already stored by the M5 and G0 smoke runs, checked by the old L1 (method-fix2 f1fd31b, method-v0.3)
and the new one (method-fix3, method-v0.4), both as `python -m implied.method check <records> --tasks <bank> --runs <batch>`
(task_match + each run's tool outputs). Nothing was run again; nothing under `runs/` was written. Batches (read only):
`priced-in-m3\runs\method\m5-frontier` (26: 12 hidden_price, 6 stale_anchor, 8 forecast), `priced-in-m3\runs\method\m5-local-smoke10`,
`priced-in-g0\runs\method\m5-local-tools10b`; bank `20261212T082147Z`. Script: `scripts/method/l1_recheck_fix3.py`; per-batch
numbers: `L1_RECHECK_FIX3.json`.

## Old against new

| batch | records | L1 pass old (fix2, v0.3) | L1 pass new (fix3, v0.4, comparable) | failed checks, new | would fail under D-88.2 (base_rate_tool) | snippet_only rate (records / items) | no_tool_call_rate | unretrieved_source_rate |
|---|---|---|---|---|---|---|---|---|
| m5-frontier | 26 | 17/26 | **13/26** | base_rate_provenance 12, research_step 1 | 20/26 | 0.47 / 0.24 | 0.00 | 0.00 |
| m5-local-smoke10 | 10 | 0/10 | **0/10** | base_rate_provenance 10, large_update_sources 1, sources_retrieved 2 | 10/10 | 0.00 / 0.00 | 1.00 | 0.20 |
| m5-local-tools10b | 10 | 1/10 | **1/10** | arithmetic 2, base_rate_provenance 6, coherence_declared 1, large_update_sources 2, source_dates 1, sources_retrieved 6 | 10/10 | 0.00 / 0.00 | 0.00 | 0.30 |

* **Comparable number** = every check except `base_rate_tool`. New rules in it: n <= 1 fails provenance outside the
  stale_anchor anchor prior (D-88.4, FX2-S2: KXCMGA n 1 p0 0.5, KXAFRMCC n 1 p0 0.5, KXPHXHOME n 1 p0 0.06), stale_anchor p0
  = the anchor, and `research_step` (D-88.3: POPVOTEMOV stale_anchor record had no search). m5-frontier by mode: hidden_price
  **5/12** (as REV3 found), stale_anchor 5/6, forecast 3/8. 17 -> 14 is the n <= 1 fix, 14 -> 13 the research step.
* **Would fail under D-88.2:** the old records have NO runner-filled base-rate block (`base_rate.tool`), because the runner did
  not fill one before method-fix3; every non-stale_anchor record fails `base_rate_tool` (20/26, 10/10, 10/10). This is reported
  apart and NOT mixed into the comparable number; it says nothing about the agents, only that the records predate the rule.
* **snippet_only** (D-88.4): records (of those with enabled evidence) citing >= 1 page seen only as a search snippet / share of
  enabled evidence items. The frontier smoke used live WebSearch, so about half its records cite at least one listed-only page.
  The local batches cite only opened pages (or none).
* no_tool_call_rate and unretrieved_source_rate are from the stored `status.json` files (as the runner wrote them then).
