"""Sealing of the pilot's CONFIRM stream and the looks log (WS-7b; docs/method/SEALING.md is the plain-language version).

**What is sealed.** The pilot splits clusters 70/30 into explore and confirm with ``split.split_of`` (a hash of the
cluster id and the committed seed). The confirm stream is every cluster of a committed candidate file
(``config/seal.json``: ``candidate_dir``/``candidate_glob``; pinned files must exist with their SHA-256) whose
``split_of(cluster_id)`` is confirm. A candidate whose written ``split`` disagrees with ``split_of`` stops everything (the
file was edited or made with another seed). Sealed are the RECORDS, TARGETS and RESOLUTIONS of those clusters (``classify``);
task files (what an agent sees) are not.

**Where the guard sits.** ``guard(rows, ...)`` is called by the functions that open the data, on the parsed content:
``schema.iter_jsonl`` (every JSONL reader: scoring's records, targets and resolutions, ``check``, leak-scan, ablate, h1),
``bank.tasks.read_targets`` (``check_bank``) and ``leak.load_run`` / ``ablate`` for a ``record.json``. A row is confirm when
one of its ids (task id, record id prefix, ticker, market id, event, twin event, cluster id, a record's question ids, or
``split: confirm``) is a confirm key of the registry. So renaming a file, copying it, or mixing confirm lines into an explore
file changes nothing. Without a look the read raises ``SealedContentError``.

**A look.** ``python -m implied.method --look <name> <command> ...`` (or ``look run <name> -- <command> ...``) opens a look
for that one process. Every guarded read that meets confirm content appends one entry (kind ``look``) to the looks log
``<sealed_root>/looks.jsonl``, a ``chain.Chain`` hash chain: name, look id, who (user@host), when (UTC), the command line, the
code (git HEAD, dirty flag, this file's SHA-256), the files read with their SHA-256, the SHA-256 of the confirm rows opened,
their clusters. Refused: a name that an earlier look used; a cluster that ``max_looks_per_unit`` (default 1) earlier looks
already opened, whatever the new name; a look without a name.

**A damaged log refuses everything.** ``LOOKS_HEAD.json`` (the witness) holds the head (seq, hash) after every append and
``STORE.json`` marks the store. A log that fails ``Chain.verify``, is missing or shorter than the witness, has entries the
witness does not know, or lacks the committed ``looks_head_pin`` makes every guarded read of records/targets/resolutions and
every look fail with ``LogBrokenError`` until the owner restores the file or runs ``look recover`` (a new log generation that
carries the old looks forward; nothing is deleted).

Writers: ``write_sealed_bank`` (the pilot puts confirm tasks and targets there) and ``run_folder`` (the batch runner puts a
confirm task's run folder, with its record, under ``<sealed_root>/runs/<batch>/``).
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

from . import split as split_mod
from .chain import GENESIS, Chain

__all__ = ["SEAL_VERSION", "SealError", "SealedContentError", "LookRefused", "LogBrokenError", "load_config", "registry",
           "classify", "unit_of", "guard", "begin_look", "end_look", "pop_look_arg", "check_log", "sealed_root",
           "write_sealed_bank", "run_folder", "recover", "main"]

SEAL_VERSION = "seal-v1"
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(__file__).resolve().parent / "config" / "seal.json"
SEALED_ROOT: Optional[Path] = None  # tests point this at a temporary folder; None = REPO_ROOT / config sealed_root
LOOKS_FILE, WITNESS_FILE, STORE_FILE = "looks.jsonl", "LOOKS_HEAD.json", "STORE.json"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_VENUE = ("kalshi:", "polymarket:")


class SealError(RuntimeError):
    """A sealed read or a look was refused."""


class SealedContentError(SealError):
    """Confirm-stream content met without a look."""


class LookRefused(SealError):
    """A look that the rules do not allow (name used, data already looked at, no name)."""


class LogBrokenError(SealError):
    """The looks log is missing, cut, edited or out of step with its witness: everything is refused."""


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest().upper()


def _sha_file(p) -> str:
    return _sha_bytes(Path(p).read_bytes())


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------ config and registry
def load_config() -> dict:
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SealError(f"seal config {CONFIG_PATH} unreadable ({e}): sealed reads are refused") from None
    if cfg.get("split_version") != split_mod.SPLIT_VERSION:
        raise SealError(f"seal config split_version {cfg.get('split_version')!r} is not split.py's "
                        f"{split_mod.SPLIT_VERSION!r}: the split was changed after it was fixed")
    return cfg


def sealed_root(cfg: Optional[dict] = None) -> Path:
    if SEALED_ROOT is not None:
        return Path(SEALED_ROOT)
    return REPO_ROOT / (cfg or load_config()).get("sealed_root", "runs/method/sealed")


def _norm_ticker(s) -> str:
    s = str(s)
    for v in _VENUE:
        if s.startswith(v):
            return s[len(v):]
    return s


def _candidate_keys(c: dict) -> set:
    keys = {f"cl:{c['cluster_id']}"}
    if c.get("task_id"):
        keys.add(f"task:{c['task_id']}")
    for t in (c.get("ticker"), c.get("market_id")):
        if t:
            keys.add(f"tk:{_norm_ticker(t)}")
    for e in [c.get("event_ticker"), *(c.get("twin_events") or ())]:
        if e:
            keys.add(f"ev:{e}")
    for link in c.get("cluster_links") or ():
        if str(link).startswith("event:"):
            keys.add(f"ev:{str(link)[6:]}")
    return keys


_REG: dict = {}


def registry(cfg: Optional[dict] = None) -> dict:
    """{"keys": {key: cluster id}, "tasks": [confirm task ids], "files": {path: sha}, "sha": ...} of the confirm stream."""
    cfg = cfg or load_config()
    for rel, want in (cfg.get("pinned_candidates") or {}).items():
        p = REPO_ROOT / rel
        if not p.is_file():
            raise SealError(f"pinned candidate file {rel} is missing: sealed reads are refused until it is restored")
        if _sha_file(p) != str(want).upper():
            raise SealError(f"pinned candidate file {rel} changed (SHA-256 is not the one in config/seal.json)")
    # D-90.1: committed drop files (bank/pilot_drop.py) take whole clusters out of the pilot; only PINNED ones count
    drop_paths = []
    for rel, want in (cfg.get("drop_files") or {}).items():
        p = REPO_ROOT / rel
        if not p.is_file():
            raise SealError(f"pinned drop file {rel} is missing: sealed reads are refused until it is restored")
        if _sha_file(p) != str(want).upper():
            raise SealError(f"pinned drop file {rel} changed (SHA-256 is not the one in config/seal.json)")
        drop_paths.append(p)
    candidate_dir = REPO_ROOT / cfg['candidate_dir']
    pattern = cfg['candidate_glob']
    files = sorted(set(candidate_dir.glob(pattern)) | set((candidate_dir / 'live').glob(pattern)))
    stamp = (str(CONFIG_PATH), CONFIG_PATH.stat().st_mtime_ns,
             *((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files + drop_paths))
    if _REG.get("stamp") == stamp:
        return _REG["reg"]
    keys: dict = {}
    shas = {}
    dropped: set = set()  # (candidate file relative to candidate_dir, cluster id): a later packet reusing an id stays sealed
    for p in drop_paths:
        raw = p.read_bytes()
        shas[p.relative_to(REPO_ROOT).as_posix()] = _sha_bytes(raw)
        dropped |= {(x["pull_file"], x["cluster_id"]) for x in json.loads(raw.decode("utf-8")).get("dropped") or ()}
    for p in files:
        raw = p.read_bytes()
        shas[p.relative_to(REPO_ROOT).as_posix()] = _sha_bytes(raw)
        doc = json.loads(raw.decode("utf-8"))
        if doc.get("split_version") != split_mod.SPLIT_VERSION:
            raise SealError(f"{p.name}: split_version {doc.get('split_version')!r} is not {split_mod.SPLIT_VERSION!r}")
        for c in doc.get("candidates") or ():
            want = split_mod.split_of(c["cluster_id"])
            if c.get("split") != want:
                raise SealError(f"{p.name}: {c.get('task_id')} says split {c.get('split')!r} but split_of gives {want!r} "
                                "(edited file or another seed): sealed reads are refused")
            if want == split_mod.CONFIRM and (p.relative_to(candidate_dir).as_posix(), c["cluster_id"]) not in dropped:
                for k in _candidate_keys(c):
                    keys[k] = c["cluster_id"]
    reg = {"keys": keys, "tasks": sorted(k[5:] for k in keys if k.startswith("task:")), "files": shas,
           "dropped_clusters": sorted({c for _, c in dropped}), "sha": _sha_bytes(_canon(shas).encode())}
    _REG.update(stamp=stamp, reg=reg)
    return reg


# ------------------------------------------------------------------ content
def classify(row) -> Optional[str]:
    """"record", "target", "resolution" (sealed kinds) or None (a task view, a log line, anything else)."""
    if not isinstance(row, dict):
        return None
    if isinstance(row.get("prior_record"), dict):  # a mid-week update task carries an earlier record and its q (B-M1)
        return "record"
    if isinstance(row.get("payload"), dict) and "row_hash" in row:  # a hash-chain line
        return row["kind"] if row.get("kind") in ("record", "resolution") else None
    if "q" in row and ("question" in row or "log" in row or "record_id" in row):
        return "record"
    if 'state' in row and row.get('task_id') and 'outcome' in row:
        return 'run_status'
    if "record_id" in row and "question" in row:
        return "record"
    if isinstance(row.get("targets"), list) and "snapshot" in row:
        return "target"
    if row.get("kind") in ("price_t_plus_7", "outcome") and row.get("task_id"):
        return "resolution"
    return None


def unit_of(row: dict, reg: dict) -> Optional[str]:
    """The confirm cluster this row belongs to, or None (explore, or not pilot content)."""
    if isinstance(row.get("payload"), dict) and "row_hash" in row:
        row = row["payload"]
    keys = reg["keys"]
    q = row.get("question") if isinstance(row.get("question"), dict) else {}
    cand = [f"task:{row.get('task_id')}", f"task:{q.get('question_id')}", f"task:{row.get('record_id')}",
            f"cl:{row.get('cluster_id')}", f"ev:{row.get('event_ticker')}", f"ev:{q.get('event_ticker')}"]
    cand += [f"tk:{_norm_ticker(t)}" for t in (row.get("ticker"), row.get("market_id"), q.get("market_ticker")) if t]
    cand += [f"ev:{str(x)[6:]}" for x in row.get("cluster_links") or () if str(x).startswith("event:")]
    for k in cand:
        if k in keys:
            return keys[k]
    rid = str(row.get("record_id") or "")
    if rid:
        for t in reg["tasks"]:
            if rid.startswith(t):
                return keys[f"task:{t}"]
    if row.get("split") == split_mod.CONFIRM:
        return str(row.get("cluster_id") or f"row:{_sha_bytes(_canon(row).encode())[:16]}")
    return None


# ------------------------------------------------------------------ looks log
def _paths(cfg: dict) -> tuple:
    root = sealed_root(cfg)
    store = root / STORE_FILE
    log = LOOKS_FILE
    if store.is_file():
        try:
            log = json.loads(store.read_text(encoding="utf-8")).get("looks_log") or LOOKS_FILE
        except ValueError:
            pass
    return root, store, root / log, root / WITNESS_FILE


def _read_entries(log: Path) -> list:
    if not log.is_file():
        return []
    return [json.loads(x) for x in log.read_text(encoding="utf-8").split("\n") if x.strip()]


def check_log(cfg: Optional[dict] = None) -> dict:
    """The looks log's state; raises LogBrokenError when it cannot be trusted."""
    cfg = cfg or load_config()
    root, store, log, wit = _paths(cfg)
    pin = cfg.get("looks_head_pin") or None
    if not (store.exists() or log.exists() or wit.exists()):
        if pin:
            raise LogBrokenError(f"config/seal.json pins looks-log head {pin} but {root} holds no looks log (deleted?)")
        return {"root": str(root), "log": str(log), "entries": [], "head": (0, GENESIS), "fresh": True}
    problems = []
    if not store.is_file():
        problems.append(f"{STORE_FILE} is missing")
    if not wit.is_file():
        problems.append(f"{WITNESS_FILE} (the head witness) is missing")
    ver = Chain(log).verify() if log.is_file() else {"ok": True}
    entries: list = []
    if not ver.get("ok"):
        problems.append(f"chain verify failed at {ver.get('broken_at')}: {ver.get('why')}")
    else:
        try:
            entries = _read_entries(log)
        except ValueError as e:
            problems.append(f"log does not parse ({e})")
    head = (entries[-1]["seq"], entries[-1]["row_hash"]) if entries else (0, GENESIS)
    if wit.is_file():
        try:
            w = json.loads(wit.read_text(encoding="utf-8"))
            if (int(w["seq"]), str(w["hash"])) != head:
                problems.append(f"log head {head[0]}:{head[1][:12]} is not the witness {w['seq']}:{str(w['hash'])[:12]} "
                                "(log deleted, cut, or appended outside seal.py)")
        except (ValueError, KeyError, TypeError) as e:
            problems.append(f"witness unreadable ({e})")
    if pin:
        seq = int(pin['seq'])
        expected = GENESIS if seq == 0 else next((x['row_hash'] for x in entries if x['seq'] == seq), None)
        if expected is None or expected.upper() != str(pin.get('hash')).upper():
            problems.append(f"the committed looks_head_pin {seq}:{str(pin.get('hash'))[:12]} is not in the log")
    if problems:
        raise LogBrokenError(f"looks log {log} cannot be trusted: " + "; ".join(problems)
                             + ". Every sealed read and every look is refused until the owner restores the file or runs "
                             "`python -m implied.method look recover --owner --reason ...` (docs/method/SEALING.md).")
    return {"root": str(root), "log": str(log), "entries": entries, "head": head, "fresh": False}


def _write_witness(wit: Path, head: tuple) -> None:
    tmp = wit.with_suffix(".tmp")
    tmp.write_text(json.dumps({"seq": head[0], "hash": head[1], "written_utc": _utc()}), encoding="utf-8")
    os.replace(tmp, wit)


def _ensure_store(cfg: dict) -> None:
    root, store, log, wit = _paths(cfg)
    if store.exists() or log.exists() or wit.exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"seal_version": SEAL_VERSION, "split_version": split_mod.SPLIT_VERSION,
                                 "created_utc": _utc(), "looks_log": LOOKS_FILE}, indent=1), encoding="utf-8")
    _write_witness(wit, (0, GENESIS))


def _append(cfg: dict, payload: dict, key: str) -> dict:
    root, store, log, wit = _paths(cfg)
    e = Chain(log).append("look", payload, key=key)
    _write_witness(wit, (e["seq"], e["row_hash"]))
    return e


def _prior(entries: list, exclude_look_id: Optional[str]) -> tuple:
    """({look name: first seq}, {cluster: {look names}}) of earlier looks (recovery entries carry older ones)."""
    names: dict = {}
    units: dict = {}
    for e in entries:
        p = e.get("payload") or {}
        if p.get("event") == "recovery":
            for n, us in (p.get("carried_looks") or {}).items():
                names.setdefault(n, e["seq"])
                for u in us:
                    units.setdefault(u, set()).add(n)
        elif p.get("event") == "look" and p.get("look_id") != exclude_look_id:
            names.setdefault(p["name"], e["seq"])
            for u in p.get("units") or ():
                units.setdefault(u, set()).add(p["name"])
    return names, units


def _code() -> dict:
    out = {"seal_py_sha256": _sha_file(__file__), "git_head": None, "dirty": None}
    try:
        run = dict(capture_output=True, text=True, timeout=30)
        h = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], **run)
        if h.returncode == 0:
            out["git_head"] = h.stdout.strip()
            s = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"], **run)
            out["dirty"] = bool(s.stdout.strip()) if s.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def _who() -> str:
    try:
        user = getpass.getuser()
    except Exception:  # no login name (service account)
        user = "unknown"
    return f"{user}@{socket.gethostname()}"


# ------------------------------------------------------------------ the look session (one per process)
_SESSION: dict = {}


def check_name(name) -> str:
    if not name or not NAME_RE.match(str(name)):
        raise LookRefused(f"a look needs a name: 3-64 letters, digits, '.', '_' or '-' (got {name!r})")
    return str(name)


def begin_look(name, argv: Sequence[str] = ()) -> None:
    _SESSION.clear()
    _SESSION.update(name=check_name(name), look_id=uuid.uuid4().hex, argv=list(argv), parts=0)


def end_look() -> dict:
    out = dict(_SESSION)
    _SESSION.clear()
    return out


def pop_look_arg(args: Sequence[str]) -> tuple:
    """(args without ``--look NAME``, NAME or None). ``--look`` without a value raises LookRefused."""
    out, name, args, i = [], None, list(args), 0
    while i < len(args):
        a = args[i]
        if a == "--look" or a.startswith("--look="):
            if a.startswith("--look="):
                v = a[7:]
            else:
                v = args[i + 1] if i + 1 < len(args) else None
                i += 1
            if v is None or v.startswith("-"):
                raise LookRefused("--look needs a name")
            name = check_name(v)
        else:
            out.append(a)
        i += 1
    return out, name


def guard(rows: Iterable, what: str, sources: Iterable = ()) -> list:
    """Return ``rows`` unchanged, or refuse. Call it in the function that opens records, targets or resolutions."""
    rows = list(rows)
    kinds = [classify(r) for r in rows]
    if not any(kinds):
        return rows
    cfg = load_config()
    state = check_log(cfg)
    reg = registry(cfg)
    hits = [(r, u) for r, k in zip(rows, kinds) if k and (u := unit_of(r, reg))]
    if not hits:
        return rows
    units = sorted({u for _, u in hits})
    if not _SESSION.get("name"):
        by = {}
        for (r, _), k in zip(hits, (classify(r) for r, _ in hits)):
            by[k] = by.get(k, 0) + 1
        raise SealedContentError(
            f"{what}: {len(hits)} of {len(rows)} rows are SEALED confirm-stream content ({by}; {len(units)} clusters). "
            "They open only in a registered look: python -m implied.method --look <name> <command> ... "
            "(one look per name and per data; docs/method/SEALING.md).")
    name, lid = _SESSION["name"], _SESSION["look_id"]
    names, prior = _prior(state["entries"], lid)
    if name in names:
        raise LookRefused(f"a look named {name!r} already exists (looks log seq {names[name]}); a name is used once")
    allowed = int(cfg.get("max_looks_per_unit", 1) or 1)
    over = {u: sorted(prior[u]) for u in units if len(prior.get(u, ())) >= allowed}
    if over:
        seen = sorted({n for v in over.values() for n in v})
        raise LookRefused(f"{len(over)} of these {len(units)} confirm clusters were already opened by {allowed} look(s) "
                          f"{seen}; a further look on the same data needs a registered look count "
                          "(max_looks_per_unit in config/seal.json, committed and reviewed)")
    _ensure_store(cfg)
    _SESSION["parts"] = _SESSION.get("parts", 0) + 1
    srcs = {}
    for s in sources:
        try:
            srcs[str(s)] = _sha_file(s)
        except OSError:
            srcs[str(s)] = None
    payload = {"event": "look", "name": name, "look_id": lid, "part": _SESSION["parts"], "who": _who(),
               "when_utc": _utc(), "command": _SESSION.get("argv") or list(sys.argv), "code": _code(), "what": what,
               "sources": srcs, "n_rows": len(hits),
               "data_sha256": _sha_bytes("\n".join(sorted(_sha_bytes(_canon(r).encode()) for r, _ in hits)).encode()),
               "units": units, "seal_version": SEAL_VERSION, "split_version": split_mod.SPLIT_VERSION,
               "registry_sha256": reg["sha"]}
    _append(cfg, payload, key=name)
    return rows


# ------------------------------------------------------------------ writers
def is_confirm(row: dict) -> bool:
    """True for any row (task view included) of a confirm cluster."""
    return isinstance(row, dict) and unit_of(row, registry()) is not None


def require_batch_access(path: Path) -> None:
    """Block an unopened sealed batch before its status files are loaded."""
    if path.resolve().is_relative_to(sealed_root().resolve()) and not _SESSION.get('name'):
        raise SealedContentError('sealed batch status requires a registered look')


def write_sealed_bank(pull_id: str, tasks: list, targets: list) -> dict:
    """The confirm tasks and targets of one pilot pull, as a bank under ``<sealed_root>/banks/<pull_id>``."""
    from .bank.tasks import write_bank
    cfg = load_config()
    _ensure_store(cfg)
    out = sealed_root(cfg) / "banks" / str(pull_id)
    files = write_bank(out, tasks, targets)
    (out / "manifest.json").write_text(json.dumps({"files": files, "seal_version": SEAL_VERSION}, indent=1,
                                                  sort_keys=True), encoding="utf-8")
    return {"bank": out.as_posix(), "files": files, "n_tasks": len(tasks), "n_targets": len(targets)}


def run_folder(batch_dir: Path, task: dict) -> Path:
    """Where a task's run folder goes: the batch folder, or ``<sealed_root>/runs/<batch>`` for a confirm task."""
    if not is_confirm(task):
        return Path(batch_dir)
    cfg = load_config()
    if Path(batch_dir).resolve().is_relative_to(sealed_root(cfg).resolve()):
        return Path(batch_dir)
    _ensure_store(cfg)
    return sealed_root(cfg) / "runs" / Path(batch_dir).name


# ------------------------------------------------------------------ recovery and the command
def recover(reason: str, who: Optional[str] = None) -> dict:
    """Start a new looks-log generation after a damaged log; the old file stays where it is, untouched."""
    cfg = load_config()
    try:
        check_log(cfg)
        raise SealError("the looks log verifies: nothing to recover")
    except LogBrokenError as e:
        why = str(e)
    root, store, log, wit = _paths(cfg)
    carried: dict = {}
    if log.is_file():
        for line in log.read_text(encoding="utf-8", errors="replace").split("\n"):
            try:
                p = (json.loads(line).get("payload") or {})
            except ValueError:
                continue
            if p.get("event") == "look":
                carried.setdefault(p["name"], set()).update(p.get("units") or ())
            elif p.get("event") == "recovery":
                for n, us in (p.get("carried_looks") or {}).items():
                    carried.setdefault(n, set()).update(us)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    new = f"looks-{stamp}.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    old_wit = wit.read_text(encoding="utf-8") if wit.is_file() else None
    payload = {"event": "recovery", "reason": reason, "who": who or _who(), "when_utc": _utc(), "why_broken": why,
               "previous_log": log.name, "previous_log_sha256": _sha_file(log) if log.is_file() else "missing",
               "previous_witness": old_wit, "carried_looks": {n: sorted(u) for n, u in carried.items()},
               "seal_version": SEAL_VERSION}
    e = Chain(root / new).append("look", payload, key="recovery")
    meta = {"seal_version": SEAL_VERSION, "split_version": split_mod.SPLIT_VERSION, "created_utc": _utc(),
            "looks_log": new, "previous_logs": []}
    if store.is_file():
        try:
            old = json.loads(store.read_text(encoding="utf-8"))
            meta["created_utc"] = old.get("created_utc", meta["created_utc"])
            meta["previous_logs"] = list(old.get("previous_logs") or []) + [old.get("looks_log") or LOOKS_FILE]
        except ValueError:
            pass
    store.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    _write_witness(wit, (e["seq"], e["row_hash"]))
    return {"new_log": str(root / new), "carried_looks": payload["carried_looks"], "head": [e["seq"], e["row_hash"]]}


def _status() -> dict:
    cfg = load_config()
    st = check_log(cfg)
    reg = registry(cfg)
    looks: dict = {}
    for e in st["entries"]:
        p = e["payload"]
        if p.get("event") == "look":
            d = looks.setdefault(p["name"], {"name": p["name"], "who": p["who"], "first_utc": p["when_utc"], "parts": 0,
                                             "units": set(), "data_sha256": []})
            d["parts"] += 1
            d["units"].update(p.get("units") or ())
            d["data_sha256"].append(p["data_sha256"])
    return {"seal_version": SEAL_VERSION, "split_version": split_mod.SPLIT_VERSION, "log": st["log"],
            "log_ok": True, "head": list(st["head"]), "max_looks_per_unit": cfg.get("max_looks_per_unit", 1),
            "confirm_clusters": len({v for v in reg["keys"].values()}), "candidate_files": reg["files"],
            "looks": [{**d, "units": len(d["units"])} for d in looks.values()]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method look",
                                 description="Sealed confirm stream: status, verify, run a named look, owner recovery.")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status", help="the looks log and the sealed set (JSON)")
    sub.add_parser("verify", help="exit 0 if the looks log verifies, 1 if not")
    r = sub.add_parser("run", help="run NAME -- <command> [args]: one named look")
    r.add_argument("name", nargs="?")
    r.add_argument("rest", nargs=argparse.REMAINDER)
    rc = sub.add_parser("recover", help="OWNER ONLY: new log generation after a damaged log (nothing deleted)")
    rc.add_argument("--owner", action="store_true", required=True)
    rc.add_argument("--reason", required=True)
    a = ap.parse_args(list(argv or []) or ["status"])
    try:
        if a.cmd in (None, "status"):
            print(json.dumps(_status(), indent=1, default=sorted))
            return 0
        if a.cmd == "verify":
            try:
                st = check_log()
            except LogBrokenError as e:
                print(json.dumps({"ok": False, "why": str(e)}, indent=1))
                return 1
            print(json.dumps({"ok": True, "log": st["log"], "head": list(st["head"])}, indent=1))
            return 0
        if a.cmd == "recover":
            print(json.dumps(recover(a.reason), indent=1))
            return 0
        rest = list(a.rest or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        if not a.name or a.name == "--" or not rest:
            raise LookRefused("usage: look run <name> -- <command> [args]  (a look needs a name and a command)")
        from .cli import main as cli_main
        return cli_main(["--look", a.name, *rest])
    except SealError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
