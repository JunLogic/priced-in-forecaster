"""Put first on PYTHONPATH of every agent run: what Python may do when the agent starts it.

The agent needs Python for arithmetic. Web pages go through WebFetch (logged, domain-filtered) and Kalshi data through
``python -m implied.method kalshi-tool`` (logged, as-of-limited). An audit hook therefore refuses, in every other Python
process of the run:

* any network connection and any child process;
* any read that is not on an ALLOW list (M3-S2): the ``implied`` source, the interpreter's own files and site-packages,
  the run's scratch folder, its task view, its own transcript and Claude Code's tool-results folder of this run. Banks,
  targets, chains, databases, other runs and other agents' scratch folders are therefore closed wherever they lie;
* any SQLite connection, ``:memory:`` too: ``ATTACH`` would open a database file without an event;
* any write, rename, copy, truncation or delete outside the scratch folder. Paths are resolved first, so a link or junction inside
  the folder does not lead out of it, and Python may not create a junction (RR6-M2);
* packages whose compiled code opens files or processes without an audit event (``_NATIVE``, RR7-S2): pandas works without them;
* the raw Windows calls that would go around these checks: ``_winapi`` files and processes, and ctypes beyond the one symbol that
  ``import ctypes`` itself needs (loading a library that an installed package ships is fine: scikit-learn does).

Only ``python -m implied.method kalshi-tool|run-tool ...`` runs without the hook, and only when those are the FIRST three
arguments (``python -c "<code>" -m implied.method kalshi-tool`` is guarded: the code runs, the tail is just argv) and
``implied`` resolves to the real source folder, not a shadow package in the agent's folder (F3-M2; the runner also sets
PYTHONSAFEPATH=1). The exemption requires Python's safe_path flag and rejects an explicit current-directory entry.

It is a guard against a shortcut, not a sandbox against an attacker; the permission rules allow no ``python -I`` or ``-S``
(which would skip it), and the transcript scan is the second line.
"""

import os
import sys

_TOOL = ["-m", "implied.method", "kalshi-tool"]
_RUN_TOOL = ["-m", "implied.method", "run-tool"]  # D-88.1: base-rate and news-search for B, run-file limited like kalshi-tool


def _norm(p):
    return os.path.normcase(os.path.realpath(p))


def _under(p, roots):
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


_HERE = os.path.dirname(os.path.abspath(__file__))  # src/implied/method/runners/pyguard
_SRC = _norm(os.path.join(_HERE, *[os.pardir] * 4))
_RUN_FILE = os.environ.get("IMPLIED_METHOD_RUN_FILE")
_SCRATCH = [_norm(os.path.join(os.path.dirname(_RUN_FILE), "scratch"))] if _RUN_FILE else []
# check-record compares the record with the run's own task view and transcript: nothing the agent has not seen
_OWN = [_norm(os.path.join(os.path.dirname(_RUN_FILE), f)) for f in ("task.json", "transcript.jsonl", "runner_tools.jsonl")] if _RUN_FILE else []


def _tool_results():
    """Claude Code keeps long tool results under <config>/projects/<cwd with every non-alphanumeric as '-'>/: the run's own."""
    if not _SCRATCH:
        return []
    slug = "".join(c if c.isalnum() else "-" for c in os.path.dirname(_RUN_FILE) + os.sep + "scratch")
    bases = [os.environ.get("CLAUDE_CONFIG_DIR"), os.path.join(os.path.expanduser("~"), ".claude")]
    return [_norm(os.path.join(b, "projects", slug)) for b in bases if b]


def _site_dirs():
    try:
        import site
        dirs = list(site.getsitepackages()) + [site.getusersitepackages()]
    except Exception:  # an embedded interpreter without site: the prefixes below still cover the standard library
        dirs = []
    return [_norm(d) for d in dirs if d]


_SITE = _site_dirs()
_READ_OK = [_SRC, _norm(sys.prefix), _norm(sys.base_prefix), _norm(sys.exec_prefix), *_SITE, *_SCRATCH, *_OWN,
            *_tool_results()]
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_NET = ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto", "socket.bind")
_PROC = ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
         "_winapi.CreateProcess", "_winapi.OpenProcess", "_winapi.TerminateProcess")
_CHANGE = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate", "os.chmod", "shutil.rmtree",
           "shutil.move")
_RAW = ("_winapi.CreateJunction", "_winapi.CreateFile", "_winapi.CreateNamedPipe")
_CTYPES = {"ctypes.dlopen": "kernel32", "ctypes.dlsym": "GetLastError"}  # what ``import ctypes`` (numpy, uuid) does by itself
_NATIVE = {"pyarrow", "safetensors", "tokenizers", "torch", "hf_xet", "bitsandbytes", "psutil"}
_NATIVE_PART = {"tkinter", "_tkinter", "_fast_matrix_market", "_fmm_core"}  # at any place in the name: Tcl and scipy.io's .mtx code
_args = list(getattr(sys, "orig_argv", []))[1:]


def _real_implied():
    """F3-M2: does ``-m implied.method`` run the REAL package (under _SRC)? With ``-m`` Python puts the current folder first
    on sys.path (after this file runs) unless PYTHONSAFEPATH is set, so a shadow ``./implied/method/__main__.py`` in the
    agent's folder would win. Look the package up as Python will, without importing (running) anything."""
    try:
        path = list(sys.path)
        if any(_norm(p) == _norm(os.getcwd()) for p in path):
            return False
        from importlib.machinery import PathFinder
        for name in ("implied", "implied.method"):
            spec = PathFinder.find_spec(name, path)
            locs = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
            if not (spec and spec.origin and locs and all(_under(_norm(x), [_SRC]) for x in [spec.origin, *locs])):
                return False
            path = locs
        return True
    except Exception:
        return False


# exactly `python -m implied.method kalshi-tool|run-tool ...` (never a tail after -c code, M3-S2), and only when that
# resolves to the real package under _SRC, not a shadow package in the current folder (F3-M2)
_IS_TOOL = _args[:3] in (_TOOL, _RUN_TOOL) and getattr(sys.flags, "safe_path", False) and _real_implied()


def _path(x):
    if isinstance(x, bytes):
        x = x.decode("utf-8", "replace")
    return x if isinstance(x, str) else os.fspath(x) if hasattr(x, "__fspath__") else None


def _native(name, file):
    """Is this an import of a ``_NATIVE`` package, by name or by the file of its compiled module?"""
    parts = str(name).split(".")
    if parts[0] in _NATIVE or not _NATIVE_PART.isdisjoint(parts):
        return True
    p = _path(file) if file else None
    return bool(p) and _under(_norm(p), [os.path.join(d, n) for d in _SITE for n in _NATIVE])


def _hook(event, args):
    if event == "import":
        if _native(args[0], args[1] if len(args) > 1 else None):
            raise ImportError(f"{args[0]} is off limits in an agent run: it opens files outside this guard")
        return
    if event in _NET:
        raise PermissionError("no network from Python in an agent run: use WebFetch, WebSearch or the kalshi-tool command")
    if event in _PROC:
        raise PermissionError("no child processes from Python in an agent run")
    if event == "sqlite3.connect":
        raise PermissionError("off limits in an agent run: no database from Python (use the kalshi-tool command)")
    if event in _RAW:
        raise PermissionError(f"off limits in an agent run: {event}")
    if event in _CTYPES:
        lib = args[-1] if args else None
        shipped = event == "ctypes.dlopen" and isinstance(lib, str) and os.path.isabs(lib) and _under(_norm(lib), _SITE)
        if lib not in (None, _CTYPES[event]) and not (shipped and not _native("", lib)):
            raise PermissionError(f"off limits in an agent run: {event} {lib}")
        return
    if event == "_winapi.CopyFile2":                        # shutil.copy2 on Windows: no "open" event
        src, dst = _norm(_path(args[0])), _norm(_path(args[1]))
        if not _under(dst, _SCRATCH):
            raise PermissionError(f"off limits in an agent run (write outside your folder): {dst}")
        if not _under(src, _READ_OK):
            raise PermissionError(f"off limits in an agent run (not on the read allow list): {src}")
        return
    if event in _CHANGE:
        for a in args[:2]:
            p = _path(a)
            if p and not _under(_norm(p), _SCRATCH):
                raise PermissionError(f"off limits in an agent run (change outside your folder): {p}")
    elif event in ("open", "os.listdir", "os.scandir") and args:
        raw = _path(args[0])
        if not raw or raw.lower() in ("nul", "/dev/null", "con"):
            return
        p = _norm(raw)
        if event == "open":
            mode, flags = args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else 0
            writes = any(c in mode for c in "wax+") if isinstance(mode, str) else bool((flags or 0) & _WRITE_FLAGS)
            if writes and not _under(p, _SCRATCH):
                raise PermissionError(f"off limits in an agent run (write outside your folder): {raw}")
        if not _under(p, _READ_OK):
            raise PermissionError(f"off limits in an agent run (not on the read allow list): {raw}")


if not _IS_TOOL:
    sys.addaudithook(_hook)
