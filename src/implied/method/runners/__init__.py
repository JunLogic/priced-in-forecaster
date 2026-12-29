"""Runners of the method v0 (phase M3): give one task to one agent, keep everything, validate the record.

* :mod:`.denylist`     the ONE deny list (``config/denied_domains.json``): URL test and Claude Code rules
* :mod:`.prompts`      load tasks (never targets), build the prompt, fill the runner-owned record fields
* :mod:`.batch`        batch engine: lock, attempt journal, run cap, resume, usage-limit sleep, records, chain
* :mod:`.transcript`   stream-json transcript -> tool log, retrieval log, final result
* :mod:`.frontier`     ``run``: headless ``claude -p`` with the bayes-forecast skill
* :mod:`.local`        ``run-local``: a local chat server (OpenAI-compatible or ollama) with a small JSON tool loop
* :mod:`.tool_server`  ``tool-server``: B's ``news_search``, ``base_rate`` and ``update_sizes`` as an MCP server, with the runner's own call log
* :mod:`.kalshi_tool`  ``kalshi-tool``: the agent's read-only, as-of-limited Kalshi lookups

``docs/method/RUNNERS.md`` has the commands, the file layout and the limits.
"""

RUNNER_VERSION = "runner-v0.17"  # bump on any change to the prompt text, tool set, limits or finalisation
# v0.4 (M-FIX2): D-87.5 L1 with the run's tool outputs, as_of max age, pyguard allow list, deny list v0.3, agent_report.
# v0.5 (G0, D-87.6): local runner with ollama native tool calls and B's tools (base_rate, kalshi_tool, news_search).
# v0.6 (G0): native context budget counts the tools list and tool_calls, chars per token measured per reply (smoke
#   m5-local-tools10 on v0.5: 6 of 10 tasks had a reply cut at num_ctx).
# v0.7 (FIX3, D-88): age limit per mode (2 h hidden_price/stale_anchor, 12 h else); the runner fills the base-rate block from
#   the logged base-rate output; equal tools for G0 and B from one definition (arms.py: base-rate, kalshi-tool, frozen news
#   search; B-live = live web, opt-in); news index snapshot in every record.
# v0.17 (merge, PR #64): v0.16 plus the pilot's v0.13.1 below. The pilot itself runs v0.13.1 from its own checkout.
# v0.16 (review of PR #49): kalshi-tool hides markets listed after as_of; a local batch records its arm.
# v0.15 (WS-4d, 4f): update_sizes, a third tool of the runner for both arms; the prompt of an update no longer says mid-week.
# v0.14 (re-review 7): a fault is repeated only with a run no waiting task needs; Python in a run may not import packages that
#   open files without an audit event; a changed tool log is counted in the status.
# v0.13.1 (Prompt 82, after the void pilot day of 20 Dec 2026): news_search gives the same answers without reading the whole index
#   in each call; G0 stops at once, losing nothing, when ollama is not there. Prompt, tools and limits as in v0.13.
# v0.12 (D-92.1): B gets news_search and base_rate as tools of the runner's own MCP server (tool_server.py), logged by the runner;
#   Bash is for single plain Python commands only (prompt rule); --restricted replaces --safe-mode (which switches every MCP
#   server off); both arms are told what the run's news snapshot really covers.
# v0.11 (Prompt 74, WS-4d): a forecast task may carry prior_record (the arm's own earlier record): the prompt shows it under
#   "Earlier record (this is a mid-week UPDATE)" with the skill's update rule.

__all__ = ["RUNNER_VERSION"]
