"""CLI registry for ``python -m implied.method <command> ...``.

ONE dict, one line per command: "<command>": "<module.path>:<function>". The module is imported
only when its command runs (lazy), so a phase can register a command without the others
importing its dependencies. Each function takes ``argv`` (the arguments after the command name,
a list of str) and returns an int exit code (0 ok, 1 the command ran and found failures, 2 usage
error); commands an agent calls print JSON to stdout.

Phases add their own lines (keep one line per command so parallel branches rebase trivially):
M1 registers ``check``; M2 (bank), M3 (runners) and M4 (leak/scoring) add theirs below it.
"""

COMMANDS = {
    "check": "implied.method.l1:main",
    "sample": "implied.method.bank.sample:cli_main",
    "sample-pilot": "implied.method.bank.pilot:cli_main",
    "tasks": "implied.method.bank.tasks:cli_main",
    "update-bank": "implied.method.bank.update:cli_main",
    "update-log": "implied.method.bank.update_log:cli_main",
    "chain": "implied.method.chain:cli_main",
    "run": "implied.method.runners.frontier:main",
    "run-local": "implied.method.runners.local:main",
    "ollama-check": "implied.method.runners.local:check_main",
    "kalshi-tool": "implied.method.runners.kalshi_tool:main",
    "check-record": "implied.method.runners.check_record:main",
    "leak-scan": "implied.method.leak:main",
    "ablate": "implied.method.ablate:main",
    "score": "implied.method.scoring:main",
    "h1": "implied.method.h1:main",
    "export": "implied.method.export:main",
    "eval-local": "implied.method.eval_local:main",
    "base-rate": "implied.method.signals.base_rate:main",
    "update-sizes": "implied.method.signals.update_sizes:main",
    "synthetic": "implied.method.synthetic:main",
    "run-tool": "implied.method.runners.agent_tools:main",
    "tool-server": "implied.method.runners.tool_server:main",
    "resolve": "implied.method.resolve:main",
    "market-copy": "implied.method.marketcopy:main",
    "look": "implied.method.seal:main",
    "forecast": "implied.method.harness.cli:main_forecast",
    "demo-page": "implied.method.harness.cli:main_page",
    "demo-index": "implied.method.harness.cli:main_index",
    "trace-review": "implied.method.harness.trace:main",
    "usage": "implied.method.usage:main",
    "coherence-scan": "implied.method.harness.coherence:main",
    "harness-snapshot": "implied.method.harness.cli:main_snapshot",
    "skill-refresh": "implied.method.harness.skill_data:main",
    "scoreboard": "implied.method.harness.scoreboard:main",
    "harness-bench": "implied.method.harness.bench:main",
    "harness-compare": "implied.method.harness.compare:main",
    "track": "implied.method.harness.track:main",
    "serve": "implied.method.webapp:main",
}
