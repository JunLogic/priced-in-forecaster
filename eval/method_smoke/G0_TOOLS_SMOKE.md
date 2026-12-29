# G0 with B's tools: re-smoke (D-87.6). SMOKE: n = 10, one bank, < 20 clusters, no intervals. Not a result.

Same 10 hidden_price questions as `m5-local-smoke10` (bank `20261212T082147Z`, as_of 2026-12-12 08:21 UTC, run ~7 h later),
qwen3:8b (Q4_K_M) on the owner's running ollama, inference only (nothing pulled, created or configured). Code: branch
`method-g0tools` on `method-fix2` (method-v0.3 L1 with the D-87.5 provenance rule, leak-v0.2, score-v0.3). Batches under
`priced-in-g0\runs\method\` (not committed). Numbers: `G0_TOOLS_SMOKE.json`.

**Tools (ollama native tool API, `tools` field + `message.tool_calls`):** base_rate (the runner sets as_of and the target's own
event; no opening price in hidden_price), kalshi_tool (same Policy as B: no open-market prices, family refused), news_search,
fetch_url (deny list on every redirect), python_calc, update_math. **Web search:** no key-free general web search can be used
without an account or key and within the site's terms, so news_search is the frozen GKG news corpus (headlines + URLs first
seen before as_of; coverage 5-day windows to 2026-11-27). B's live WebSearch is therefore still a different tool.

| | no tools (old, v0.3) | tools, `-tools10` (v0.5) | tools, `-tools10b` (v0.6) | sonnet B (M5) |
|---|---|---|---|---|
| valid record (schema) | 10/10 | 7/10 | 10/10 | 12/12 |
| L1 pass (runner; the old row is method-v0.2 L1) | 9/10 | 3/10 | **1/10** | 5/12 (v0.3 recheck; 12/12 was v0.2) |
| L1 pass, method-v0.4 recheck (FIX3; comparable, without D-88.2's base_rate_tool) | 0/10 (smoke10) | - | 1/10 | 5/12 |
| runs with >= 1 tool call / no_tool_call_rate | 0/10 / 1.0 | 10/10 / 0.0 | 10/10 / 0.0 | - |
| calls per task: fetch / news / base_rate / kalshi / calc / update | 0 | 5.4 / 1.9 / 1.5 / 3.6 / 0.6 / 0.2 | 3.2 / 1.2 / 1.1 / 3.7 / 0.3 / 0.1 | - |
| unretrieved_source_rate | 0.2 | 0.1 | 0.3 | - |
| base_rate_provenance fails (n not in any tool output) | (no rule) | 1 | 6 | - |
| loop detected / stopped | 0 / 0 | 0.4 / 0.1 | 0.5 / 0.1 | - |
| step cap | 0 | 0.4 | 0 | - |
| median wall per run | 39 s | 109 s | 86 s | 85 s |
| leak flags | 0/10 | 1/7 | 1/10 | 3/12 |
| KL unflagged, mean / median / 5%-trimmed (n) | 0.459 / 0.261 (10) | 0.160 / 0.050 / 0.160 (6) | **0.273 / 0.064 / 0.273 (9)** | 0.078 / 0.071 (9) |
| stratum base rate on the same records | 0.303 | 0.371 / 0.280 | 0.329 / 0.262 / 0.329 | 0.290 / 0.262 |
| flat 0.5 on the same records | 0.227 | 0.284 / 0.254 | 0.231 / 0.229 / 0.231 | 0.273 / 0.229 |

(FIX3, 13 Dec: the B column's L1 was 12/12 under method-v0.2 and is 5/12 under v0.3 and v0.4, against G0's 1/10: see
`L1_RECHECK_FIX3.md`. The two arms also differed in two tools in this smoke (B: live WebSearch/WebFetch, no base-rate tool;
G0: base-rate tool, frozen news search, live fetch_url); method-fix3 gives both arms one tool set (D-88.1). The news index
used here was not pinned; it is the corpus at `E:\priced-in-pc\ccnews` built from branch news-corpus, tree commit 3907e2e
(13 Dec, checked after the run; manifest.jsonl SHA-256 72ce0c83d51ff430...; every record carries the snapshot from runner-v0.7).
The trimmed mean equals the mean below 20 records. KL rows score every schema-valid unflagged record, L1 failures
included; the L1-pass-only slice of `-tools10b` is 2 records. Different record sets per column: compare with care.)

## What it shows (smoke-tested)
- The tool loop works: every run called tools, on average ~10 calls per task, and the base-rate tool was called in every task.
- **`-tools10` (v0.5) had a runner bug:** in 6 of 10 tasks a reply was cut where input + output reached num_ctx 16384 (the
  context budget did not count the tools list or the tool_calls; web text has fewer characters per token than the 3.2 assumed),
  which gave 3 schema failures and 4 step-cap runs. Fixed in runner-v0.6 (the tools list and tool_calls count; characters per
  token measured from each reply) and re-run as `-tools10b`, chosen on mechanics only, before its KL was read.
- **The model calls base_rate and then ignores it.** In `-tools10b` 8 of 10 records cite a base rate whose n is not the
  tool's (tool n 719, 293, 51, 98 ...; record n 40 in five records, 12 in two). The new L1 rule catches this (6 provenance
  fails, plus 6 evidence URLs never opened or listed). So L1 1/10 is the honest number; the no-tools 9/10 was L1 v0.2 passing
  invented counts.
- On KL the tools version is better than no tools and than the stratum base rate on the mean and median, but its mean is not
  better than flat 0.5 (one record carries 56% of the sum), and it is far from sonnet. n = 9: no claim.

## Leakage
- One flag per batch, both on KXSPACEXMARS-30, class `domain`: the model asked kalshi_tool for "series KXSPACEXMARS-30" (the
  target's own event ticker); the tool returned no market and no price (`n: 0`), and the scanner flags the denied id in the
  answer. Probably a false positive, but its `-tools10b` record sits 0.0002 nats from the crowd: hand-check before any use.
- No odds-pattern or near-target flag. fetch_url opened live pages (e.g. a leaderboard) whose present content may be newer
  than as_of; the leak scan found no price in them. This is the same exposure as B's WebFetch.
