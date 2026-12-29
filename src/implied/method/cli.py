"""Dispatcher for ``python -m implied.method <command> [args...]``.

    python -m implied.method --help       list the registered commands (commands.COMMANDS)
    python -m implied.method --version    print METHOD_VERSION
    python -m implied.method check records.jsonl [--out report.json]

Exit codes: whatever the command returns (0 ok, 1 failures found); 2 for a missing or unknown
command, a registry entry that is malformed, or a module/function that cannot be imported (the
message names the command, the registry target and the import error).
"""

from __future__ import annotations

import importlib
import sys
from typing import Callable, Optional, Sequence

from .commands import COMMANDS
from .version import METHOD_VERSION


class CommandError(Exception):
    """A command that cannot be resolved (unknown, malformed target, import failure)."""


def usage() -> str:
    width = max((len(c) for c in COMMANDS), default=0)
    lines = [f"usage: python -m implied.method <command> [args...]   ({METHOD_VERSION})", "",
             "commands:"]
    lines += [f"  {name.ljust(width)}  {target}" for name, target in sorted(COMMANDS.items())]
    lines += ["", "Run 'python -m implied.method <command> --help' for a command's arguments."]
    return "\n".join(lines)


def resolve(command: str) -> Callable[[Sequence[str]], int]:
    target = COMMANDS.get(command)
    if target is None:
        raise CommandError(f"unknown command {command!r}; available: {', '.join(sorted(COMMANDS)) or 'none'}")
    module_name, sep, func_name = target.partition(":")
    if not sep or not module_name or not func_name:
        raise CommandError(f"command {command!r} has a malformed target {target!r} (want 'module:function')")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise CommandError(f"command {command!r} -> {target!r}: cannot import {module_name}: {e}") from None
    func = getattr(module, func_name, None)
    if not callable(func):
        raise CommandError(f"command {command!r} -> {target!r}: {module_name} has no function {func_name!r}")
    return func


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(usage(), file=sys.stderr)
        print("\nerror: no command given", file=sys.stderr)
        return 2
    if args[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    if args[0] == "--version":
        print(METHOD_VERSION)
        return 0
    from . import seal  # WS-7b: a global --look NAME opens one named look for this process
    try:
        orig, (args, look) = list(args), seal.pop_look_arg(args)
    except seal.SealError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    try:
        func = resolve(args[0]) if args else None
    except CommandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if func is None:
        print("error: no command given", file=sys.stderr)
        return 2
    if look is not None:
        seal.begin_look(look, ["implied.method", *orig])
    try:
        rc = func(args[1:])
    except seal.SealError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    finally:
        if look is not None:
            done = seal.end_look()
            print(f"look {look!r}: {done.get('parts', 0)} sealed read(s) logged", file=sys.stderr)
    return int(rc or 0)
