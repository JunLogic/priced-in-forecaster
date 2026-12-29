# Method v0 runners (phase M3)

Code: `src/implied/method/runners/`, deny list: `src/implied/method/config/denied_domains.json`. A runner gives ONE task to ONE
agent, keeps everything the agent did, fills in the facts, and checks the record (schema and L1). Version constant:
`implied.method.runners.RUNNER_VERSION` (now `runner-v0.17`; bump it on any change to the prompt text, the tools or the limits).

| command | what it does |
|---|---|
| `python -m implied.method run` | frontier arm (B): headless `claude -p` on the subscription, no API key |
| `python -m implied.method run-local` | local arm (G0): ollama's native API with native tool calls (B's tools), or an OpenAI-compatible endpoint with a JSON tool loop |
| `python -m implied.method kalshi-tool` | the agent's read-only Kalshi lookups |
| `python -m implied.method tool-server` | B's `news_search` and `base_rate` as an MCP server; the runner starts it, never by hand |
| `python -m implied.method check-record <record.json>` | L1 on one pretty-printed record (`check` reads JSONL); inside a run also against the task and the pages really opened |

## Run a batch

```
set CUDA_VISIBLE_DEVICES=-1 & set PYTHONPATH=<worktree>\src          (PowerShell: $env:NAME='value')
python -m implied.method run --batch <name> --tasks <bank folder> ^
    --per-mode hidden_price=12,stale_anchor=6,forecast=8 --per-event 1 --max-runs 30 --workers 2 --model sonnet
```

- `--tasks`: bank folder(s), `tasks/<mode>.jsonl` file(s) or globs. Any path in a `targets` folder is refused.
- `--per-mode`, `--per-event`, `--task-ids`, `--limit`: which tasks, in file order; modes run in the order you name them.
- `--max-runs` (default 30) caps the WHOLE batch, restarts included. A run = one invocation of the agent, so a repair re-ask
  and a retried error count. Only an invocation the usage limit refused before the model did anything is not counted.
- `--resume` continues a batch: finished tasks are skipped, a half-written run is moved to `aborted_<k>/` and done again.
  Without it an existing batch is refused. Model, skill, deny list and limits must be the same as at the start.
- `--dry-run` prints the exact command lines and prompts and writes nothing.
- On a usage limit the runner sleeps 30 minutes and repeats the same task.
- `--max-age-h` (default per mode since runner-v0.7, D-88.4: 2 h for hidden_price and stale_anchor, whose target is the
  price AT as_of, 12 h for forecast and anything else; a number overrides every mode; 0 = no limit) and `--stale refuse|flag` (default refuse): the longest time from a task's
  as_of to the start of its run (M3-S3). Search is live, so a task run days later (a resume after a usage limit) could read
  news and prices newer than its as_of, which the no-change baseline does not have. 12 h lets a batch sleep off a daily
  usage limit and resume the same day, but not run tomorrow on today's bank. Past the limit, `refuse` stores the outcome
  `stale_as_of` (state `refused`, no model call, not counted in the rates; a resume refuses it again) and `flag` runs it.
  Every record stores `as_of_lag_s`, `max_age_h`, `as_of_stale` and `stale_policy` in its `runner:setup` entry, as do
  `status.json` and `attempts.jsonl`; the scorer reports the median and maximum lag per arm.
- An unexpected exception in one task (a runner bug) stores the outcome `runner_error` with the traceback in its
  `status.json` (state `error`: a resume tries it again) and the batch goes on; three in a row stop it (exit 6) (M3-S6).
- Exit codes: 0 done, 1 gave up after a day of limits, 2 usage, 3 the batch has another configuration, 4 another runner holds
  the batch, 5 run cap reached, 6 three runner errors in a row.
- Detached: `Start-Process -WindowStyle Hidden python -ArgumentList "-m","implied.method","run",...` (one lock per batch).

## Files

```
runs/method/usage.csv                      one row per invocation: batch, task_id, model, mode, started_at, wall_s, num_turns, status
runs/method/chain/records.jsonl            hash chain, one "record" entry per stored record (payload: record SHA-256, q, L1 result)
runs/method/<batch>/batch.json             configuration: model, tools, limits, skill SHA-256, METHOD_VERSION, deny-list version
runs/method/<batch>/attempts.jsonl         journal: start and result of every invocation (the run counter is replayed from it)
runs/method/<batch>/counter.json, progress.json, done.json, runner.lock
runs/method/<batch>/records.jsonl          every schema-valid record, L1 failures included: `check` on it gives the L1 pass rate
runs/method/<batch>/<task>/                <task> = the task id with ":" and other unsafe characters as "_"
    prompt.txt  command.json               exactly what was sent (prompt_repair.txt if there was a re-ask)
    transcript.jsonl                       every stream-json line as it arrived; "_at" = arrival time; a repair is appended
    tool_log.jsonl                         one row per tool call: tool, input, times, result (first 4,000 characters)
    retrieval_log.jsonl                    one row per page: url, retrieved_at, via WebFetch|WebSearch, status, denied_domain
    task.json                              the agent view; the agent's own check-record compares the record with it
    runner_tools.jsonl                     B: the tool server's own log of every news_search and base_rate call and answer (L1 reads it)
    kalshi_run.json  kalshi_calls.jsonl    the Kalshi tool's rules for this run, and its call log (refusals included)
    record.json                            the final record (chain filled)
    status.json                            outcome, L1 checks, runs, tool counts, leak hints, unretrieved sources
    scratch/                               the agent's working directory (its own record.json)
```

`status.json` outcomes: `valid` (schema and L1 pass), `l1_fail` (schema ok, L1 not; stored in `records.jsonl`), `schema_fail`
(kept as `record_invalid.json`), `no_record`. `record.log.transcript_path` is relative to `runs/method/`.

## What the agent gets

The prompt is the skill (verbatim) + the task's agent view + the tool notes. Nothing else: the runner never opens targets (a
test poisons them and compares prompts), and the prompt names no path of the repo, the runs or the bank except the Python to
call. The question block is `bank.tasks.question_block(task)`, ready to copy.

**Who owns what.** record_id, mode, as_of, the question block and `log` come from the Task and the transcript, never from the
agent. `status.json` lists every field where the agent wrote something else (`task_mismatches`). So L1 judges source dates
against the task's as_of even if a record says 2099. The base rate, evidence, updates, calibration and q are the agent's and
are never changed. The runner and the agent's own `check-record` run the same L1 (`docs/method/L1.md`), both with the task and
the run's retrieval log, so the agent can repair before it finishes; `status.json` also keeps `l1_warnings`. `log.tool_calls[0]` is `runner:setup`: the SHA-256 of the skill, the prompt and the command, the batch, and
the versions. One repair re-ask at most: same prompt, the failed checks, the record as it stands, the pages already seen.

## Leakage rules

1. **Deny list** (`config/denied_domains.json`, one file for both runners and the leak scanner). In `hidden_price` and
   `stale_anchor` every group is denied: prediction markets, aggregators, sportsbooks, odds sites, implied-probability pages
   (CME FedWatch). The frontier command carries `WebFetch(domain:D)`, `WebFetch(domain:*.D)` and `Bash(*D*)` for each, plus
   `curl`, `wget`, `Invoke-WebRequest` and friends. In `forecast` mode the prediction markets and the price aggregators are denied
   (deny list v0.3: kalshidata, oddpool, predictionhunt, polymarketanalytics, electionbettingodds, and futuresearch.ai, which
   publishes AI forecasts of single Kalshi markets): the price at as_of is in the task, and a live page shows a NEWER price
   than the no-change baseline has. One URL test, `denylist.match_url`, serves the runners and the leak scanner; it also
   catches a Google Translate proxy host (`kalshi-com.translate.goog`) and a denied host at the end of a proxy path
   (`r.jina.ai/kalshi.com`).
2. **kalshi-tool.** In the two denied modes it refuses the target, its event and its family, and gives **no price, book or
   volume of any open market**, because the same question often trades in another event (review M2-S1). Settled markets'
   outcomes and price history are allowed: base rates. In every mode nothing after as_of is shown (live quotes never; an
   outcome only if settled by then; a close time moved by an early close is withheld), and the D-54 test-only events are
   refused. 40 calls per run, all logged.
3. **The bank.** `raw/`, `targets/`, other banks' `tasks/forecast.jsonl` and the hash chains hold prices. The agent is never
   told where they are, Claude Code answers no permission prompt (so nothing outside the scratch folder can be read), deny
   rules name those folders, and Python started by the agent refuses to write outside the scratch folder, to start a process,
   to open a connection or a SQLite database, and to read anything not on an allow list: the `implied` source, the
   interpreter and its site-packages, the scratch folder, the run's task view and transcript, and Claude Code's tool-results
   folder of the run (`pyguard/sitecustomize.py`, M3-S2). Only `python -m implied.method kalshi-tool ...` runs unguarded, and
   only when those are its first arguments: a trailing `-m implied.method kalshi-tool` after `-c <code>` no longer switches
   the guard off, and the leak scanner scans such a command like any shell output.
4. **Not covered: WebSearch.** Claude Code has no permission rule that filters search RESULTS by domain, so a search can list a
   market page or quote odds in a snippet. `retrieval_log.jsonl` marks such rows (`denied_domain`), `status.json` counts them,
   and the M4 leak scanner decides. Flag, do not drop.
5. **Also not covered:** a news article that quotes a market price, an archive copy under an unlisted host, pages published
   after as_of (the record's `published_at` is the agent's claim; `unretrieved_sources` lists evidence URLs that no search
   listed and no fetch opened; since method-v0.3 such a URL fails L1). `pyguard` stops shortcuts, not an attacker.
6. **What the agent says it saw** (M3-S5). If the agent writes a `log.market_price_seen` the task does not show, the runner
   still sets the task's value, but keeps the agent's in a `runner:agent_report` entry of `log.tool_calls`
   (`agent_reported_price`); the leak scanner flags it in the denied modes as `self_reported`. `notes` that name a market or
   odds are kept there too (`notes_market_mention`) and listed by the scanner under `hand_check`.

The child runs with `--restricted`, `--strict-mcp-config`, no slash commands, empty setting sources and no CLAUDE*/ANTHROPIC*/key variables, so the owner's memory, skills,
hooks, plugins and permission rules do not reach it. That is why the skill text is in the prompt and not loaded as a skill.
`--settings` also turns off Claude Code's git block and memory files: without it the child's context showed the branch, the git
user name and recent commit titles (found with a stub server; the smoke run `m3-functional` still had that block, no price in it).

`tests/method/test_runner_permissions.py` runs the installed claude.exe with the real command line against a stub on 127.0.0.1
(no model call) and asks for 22 allowed and forbidden tool uses. It is opt-in (`IMPLIED_CLAUDE_PROBE=1`) and skipped in CI. Last
pass: Claude Code 2.1.346. Run it after every Claude Code update.

## What the first real run showed (SMOKE: one task, sonnet, not a result)

`m3-functional`: 45 s, 9 turns, 8 tool calls, nothing blocked, no market page or price in the transcript, valid on the first ask.
That run was made with method-v0.1 and runner-v0.1; a v0.2 check would refuse
its base rate (a URL without a date). Two things to know when reading such records. `evidence` was empty and the coherence step was skipped: all the research went into
the base rate, whose spread was not computed in a tool call; L1 allows both. WebFetch returned a PDF as unreadable bytes, and
`retrieval_log.jsonl` still says `ok`: that status means "the tool answered", not "the page was readable".

## Smoke counters

`done.json` has `rates` (both arms), computed from the `status.json` files of the batch; shares are of tasks:

| field | meaning |
|---|---|
| `valid_record_rate` | a schema-valid record exists (L1 may fail) |
| `l1_pass_rate`, `l1_pass_first_ask_rate` | L1 passes in the end / without a repair or retry |
| `loop_detected_rate`, `loop_stopped_rate` | the loop detector warned or stopped the run / stopped it (local arm) |
| `cap_rate` | a run ended at the step cap (local) or the turn cap (frontier) |
| `unretrieved_source_rate` | an evidence URL that no search listed and no fetch opened. L1 checks this only when the log has at least one page, so a run that opened nothing can cite an invented URL and pass |
| `no_tool_call_rate` | not one tool call in the whole task |
| `base_rate_n_unseen_rate` | the base rate's `n` appears in no page, search result or market count of the run: likely invented. A hint: a count the agent added up itself is flagged too |
| `error_or_timeout_rate`, `repair_or_retry_rate`, `median_wall_s`, `median_turns`, `run_statuses`, `done_reasons`, `failed_l1_checks` | as named; wall time is per task, repair included |

**L1 passing is not quality.** L1 checks form and arithmetic. Read `no_tool_call_rate` and `base_rate_n_unseen_rate` next to it.

## Local runner

```
python -m implied.method run-local --batch <name> --tasks <bank> --model <name> --base-url http://127.0.0.1:8080/v1
python -m implied.method run-local --batch <name> --tasks <bank> --model qwen3:8b --api ollama --base-url http://127.0.0.1:11434
```

Same options, files and checks as `run`. Each reply is one JSON object: a tool call (`fetch_url`, `web_search`, `kalshi_tool`,
`python_calc`, `update_math`) or `{"record": ...}`. Settings (research report, G0): non-thinking, temperature 0.7, top-p 0.8,
top-k 20, presence penalty 1.5, at most 12 replies, 16k context, a loop detector (the same 12 words 4 times, or the same call 3
times: one warning, then stop). There is no default endpoint, on purpose.

- `--api openai` (default): the SERVER sets the context length (`llama-server -c 16384`). Tested with a stub server only.
- `--api ollama`: `POST /api/chat`, the only ollama route that takes a context length per request (its OpenAI route ignores it).
  Every request carries `num_ctx` 16384, the sampling, `num_predict` 3072 and the seed; `think`, `truncate` and `shift` are off, so
  a prompt that does not fit is an error and never a silently shortened one. Nothing on the server is changed: no Modelfile, no
  pull, no setting; the server unloads the model by its own timer.
- `--format json` (default for ollama) makes the server force valid JSON. It forces syntax, not the right fields.
- API, format, sampling, context and seed are in the record itself (`log.tool_calls[0].input.local`). `transcript.jsonl` has one
  `reply` line per answer: tokens in and out, `done_reason`, seconds, model load time. The same prompt and seed did NOT give the
  same text twice on ollama, so a seed is a label here, not a guarantee.
- A record sent before any tool call is sent back once (`nudged` in `status.json`).

### Native tool calls and B's tools (runner-v0.5, D-87.6)

```
python -m implied.method run-local --batch <name> --tasks <bank> --model qwen3:8b --api ollama --base-url http://127.0.0.1:11434 --news-src
```

With `--api ollama` the default is `--tool-api native`: the request carries a `tools` list (JSON schemas) and the model calls
them with `message.tool_calls`; each result goes back as a `tool` message; the record comes back as JSON text (a call named
`submit_record` is accepted too). No forced JSON format in this mode. At most 4 calls are run per reply. Same step cap, send-back,
loop detector (the same call 3 times, or the same 12 words 4 times: one warning, then stop) and transcript format. The tools
(`runners/local_tools.py`); since runner-v0.7 the tool SET of each arm comes from `runners/arms.py` (below); in runner-v0.5/0.6
it was NOT the frontier arm's (REV3 G0-S1: B had no base-rate tool, G0 had no live search):

| tool | what | logged as |
|---|---|---|
| `base_rate` | `signals.base_rate.query`, i.e. `python -m implied.method base-rate`. The RUNNER sets `--as-of` (task as_of) and `--exclude-event` (the target's own event); `open_price` is not offered and is refused in hidden_price / stale_anchor | `base_rate`, input with the equivalent `command` |
| `kalshi_tool` | the same tool, run file and `Policy` as B: in hidden_price / stale_anchor no open-market price at all, the family (twins) refused | `kalshi_tool` |
| `news_search` (`--news-src`) | the frozen GKG news search (branch news-corpus, `python -m implied.news search --key-terms`) run as a subprocess from its own source folder (no code copied): titles and URLs first seen strictly before as_of, past as-ofs only, hits re-checked against as_of and filtered by the deny list. Coverage: 5-day windows from 2026-01-06 to 2026-11-27 | `WebSearch` with a `Links:` line |
| `fetch_url` | page text; deny list on the URL and every redirect | `WebFetch` |
| `python_calc`, `update_math` | arithmetic | as named |

### Equal tools for the comparison (runner-v0.7, D-88.1)

ONE definition, `runners/arms.py`: the **comparison** arm of both runners gets exactly `base_rate`, `kalshi_tool` (same run-file
`Policy`, same denied-mode rules), `news_search` (the frozen GKG corpus) and code/arithmetic. No live WebSearch, WebFetch or
fetch_url. Since runner-v0.12 (D-92.1) B calls `news_search` and `base_rate` as tools (`mcp__method__news_search`,
`mcp__method__base_rate`) of a small MCP server that the runner configures for each run (`runners/tool_server.py`); G0 calls the
same functions natively, with the same names, arguments and descriptions. The run file supplies as_of, the own event and the
denied events; an `as_of` argument that is not the run's is refused. The server writes every call and its answer to
`runner_tools.jsonl` (the agent cannot write or read it through its tools), and the retrieval log, the base-rate block and L1 take
the answers from there: a call it does not hold, or holds with another answer than the transcript shows, lists nothing. A run whose
server did not start is an error: it is repeated once, and no record of it is stored. Since v0.14 a fault is not repeated when the runs left
under `--max-runs` are just enough for the waiting tasks: the task ends as `no_record` and the batch finishes.
kalshi-tool stays a Bash command, one plain call at a time; the prompt forbids loops, variables and pipes.
**Since v0.13.1 (21 Dec, after the void pilot day).** The prompt, the tools, their answers and the limits are those of v0.13.
- *News search speed.* The first batch on a snapshot writes `<index>.docs.npz` beside it (about 125 MB, a few seconds: one row
  of numbers per document). `news_search` then ranks from the index's posting lists and that table and reads only the rows
  that can still reach the top; hits, order and scores are those of the old full read, which stays as the fallback.
- *No ollama.* `run-local --api ollama` asks the server and the model before the first task (`python -m implied.method
  ollama-check` does the same by hand). A server that goes away in the middle for more than a minute ends the batch with exit code 7: the task stays
  open, no run is counted, and `--resume` continues it. Before, every task failed twice and was closed without a record.
- *Hidden start.* `scripts/method/run_hidden.py LOG SCRIPT.ps1 [args]` runs a pilot step without a window (closing the window
  killed the run of 20 Dec), keeps the PC awake while it runs and writes start, end, exit code and a line every 10 minutes to
  the log. `scripts/method/pilot_tasks.ps1` points the four registered tasks at it; only Arjun runs that.

Since v0.13 (re-review 6) the Python guard also covers copies, truncation, junctions, SQLite `ATTACH` and raw Windows calls.
Since v0.14 it refuses pyarrow, torch and other packages that open files in compiled code. `status.json` has `log_mismatches`: the calls whose
logged answer differs from the one in the transcript.
Before v0.12 B ran both through Bash (`run-tool base-rate`, `run-tool news-search`); shell loops and pipes were not logged, so L1
`sources_retrieved` failed on genuine pages (4 of 6 records in the 18 Dec smoke). No Bash rule allows `run-tool` now.
`test_fix3.py::test_g0_and_b_have_identical_tools_in_the_comparison_arm` maps each runner's actual tool list back to these names
and asserts equality. Left out of the comparison on purpose: B's Read/Write/Edit of its record file and its `check-record`
self-check (G0 replies with the record and gets the runner's L1 repair re-ask, as B does).

`--arm live` (frontier `run` only; `run-local --arm live` adds fetch_url) is **B-live**, the product arm: the comparison tools
plus live WebSearch/WebFetch. Its runner_id is `frontier-live:<model>` and its records' `runner:setup` says
`arm: "B-live (live web; ...)"`; it is never the comparison arm. Every record of both arms stores `news_index` in its
`runner:setup` entry. It includes the news tree's commit and dirty status, the corpus manifest SHA-256 and the index SHA-256.
Each runner process caches the index digest by file metadata. `run-local --arm comparison` with the native tool API turns on
`--news-src` by default.

For pilot batches, pass `--news-snapshot <id>` to both `run` and `run-local`. Each runner resolves the same registry entry and
checks the SHA-256 of the index it will search. The record and batch config carry the snapshot ID and digest. L1 checks
the digest when B and G0 records for the same task and as-of are evaluated together. Give each pilot as-of batch and mid-week
update one refreshed snapshot and reuse that ID across its arms. The refresh cutoff includes the GKG publication lag.

t+7 scoring of m5-frontier (M5 t7 note): use `resolve.py` from method-v1-resolve (#26), not `t7_resolutions.py`.

**Why no web search:** no general web search can be used without an account or API key AND within the site's terms (Google, Bing
and DuckDuckGo forbid automated queries or need a key), so G0 gets the frozen news corpus instead. B's WebSearch is a live
search, so the two arms still differ here: G0 sees headlines only, and only from the corpus windows.

**Older JSON loop (`--tool-api json`, and every `--api openai` run):** without `--search module:function` there is no search backend. Without `--search module:function` the local arm has no web search; the prompt says so. It can
only use the rules text, base-rate arithmetic, the Kalshi tool and pages whose address it knows. So a local batch today is a
functional test of the loop, NOT a comparison with the frontier arm. Unlike Claude's WebSearch, a local search tool's results are
filtered by the deny list.

The skill and a large task take 6-7k tokens, so about 6k are left for tool results; the oldest are dropped first. `update_math`
computes the `updates` block, so the arithmetic check says less about a local model than about the frontier arm.

### What qwen3:8b did (SMOKE: one task, three launches, not a result)

Batches `m3-local-functional`, `-2`, `-3` (the runner changed between them). Mechanics: every reply was valid JSON, no
timeout, no context overflow, the model fully on the GPU, 46 to 111 s per task (the first with the model load). Behaviour:
poor, and L1 does not show it. All three ended `valid`, each only after the repair ask (`updates` worked out in the head and
wrong), and **all three rest on an invented base rate** ("12 similar markets"). In launches 1 and 3 it called no tool at all
(in 3 even after the send-back). In launch 2 the Kalshi tool returned zero settled markets, the model repeated the same
lookups until the loop warning and put the invented counts through `python_calc`. It also marked coherence entries `ok: true`
that its own numbers break (0.43 >= 0.55); L1's `coherence_declared` trusts that flag.

Known limit (review of 42a0181, A-S2): the rule that a repeat never takes the run of a waiting task covers machine faults only.
A usage limit that hits after the first turn, and a repair, can still use up the cap before the last task. Continue with `--resume`
and a higher `--max-runs` by hand (`pilot_day.ps1` sets its own cap, and the Opus ledger does not count a manual run).
An agent's Python can't import Tcl (`tkinter`) or `scipy.io` (with it `sklearn.datasets`): their compiled code opens files unseen.
