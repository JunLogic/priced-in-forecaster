"""The safety checks of the travel kit: ``problems(root)`` lists everything that must not leave this PC, or that would not work on a Mac.

The former collaborator's name is not written anywhere in this project, so no file here can hold it. Two things stand in for it: every
text with the word itself ("collaborator") is refused, and ``IMPLIED_PRIVATE_WORDS`` (names separated by commas, set by hand for one run,
never stored) is searched for in every file. ``build_kit`` says in its result whether such words were given.
"""

from __future__ import annotations

import getpass
import gzip
import hashlib
import json
import os
import re
import socket
from pathlib import Path
from urllib.parse import unquote

BAD_NAME = re.compile(r"sealed|confirm|quarantin|holdout|test_locked|smoke74|launch74|transcript(?!\.py$)|credential|secret|cheatsheet|\.log$|\.log\.|"
                      r"^\.env|^\.git|^\.claude|^\.venv|^id_rsa|\.(pem|key|p12|db|db3|db-wal|db-shm|sqlite3?|parquet|duckdb|exe|bat|ps1|pyc)$", re.I)
# The price models C1 to C5, and everything that carries Claude Haiku's labels into them, stay on this PC (ARJUN_DECISIONS_dec24.md, 5.3).
# Refused by name, by content (hashes in private_files.json, so a renamed copy is found as well) and by the fields of their rows.
PRIVATE_NAME = re.compile(r"\.(safetensors|pt|pth|ckpt|gguf)$|^adapter_config\.json$|labels?_(haiku|merged|check|v1)|pairs_to_label|contexts?_(train|tune)|^contexts\.json$|^dataset.*\.jsonl?$|tune_truth|oof_", re.I)
PRIVATE_ROWS = re.compile(r'"(target_source|clue_strength|labels_sha256)"\s*:|"realised_t7"')
PRIVATE = {(x["bytes"], x["sha256"]) for x in json.loads((Path(__file__).resolve().parent / "private_files.json").read_text(encoding="utf-8"))["files"]}
PRIVATE_SIZES = {n for n, _ in PRIVATE}
SECRETS = {"API key (sk-)": r"\bsk-[A-Za-z0-9_-]{20,}", "GitHub token": r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})",
           "AWS key": r"\bAKIA[0-9A-Z]{16}\b", "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}", "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
           "Google key": r"\bAIza[0-9A-Za-z_-]{35}", "private key": r"BEGIN [A-Z ]*PRIVATE KEY",
           "password or token in clear": r"""(?i)\b(api[_-]?key|secret|passwd|password|auth[_-]?token|bearer)\b["']?\s*[:=]\s*["'][A-Za-z0-9/+_.-]{16,}["']"""}
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
HOME = re.compile(r"[A-Za-z]:[\\/]{1,4}Users[\\/]{1,4}\w|(?<![A-Za-z0-9.])/(Users|home)/[A-Za-z]\w", re.I)
DRIVE = re.compile(r"(?<![A-Za-z0-9])[A-Z]:[\\/]{1,4}[A-Za-z_]|file:/")
HELPER = re.compile(r"\bcollaborators?(?![A-Za-z])", re.I)
REF = re.compile(r"""\b(?:href|src|poster)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
OUTSIDE = re.compile(r"(https?:|data:|#|mailto:|javascript:)", re.I)
RESERVED = re.compile(r'[<>:"|?*\\]')
PACKAGES = ("numpy", "scipy", "scikit-learn", "pydantic")  # what the program loads; the others are what these four need
WHEEL = re.compile(r"(numpy|scipy|scikit_learn|pydantic|pydantic_core|joblib|threadpoolctl|narwhals|cloudpickle|annotated_types|typing_extensions|typing_inspection)-[\w.\-]+\.whl")
BIG = 200_000_000  # the model's file: its name is its SHA-256, which is checked instead


def private_words() -> list:
    return [w.strip() for w in (os.environ.get("IMPLIED_PRIVATE_WORDS") or "").split(",") if len(w.strip()) >= 3]


def _own_words() -> list:
    """This PC's user name and computer name, read when the check runs (so no file has to hold them)."""
    got = {getpass.getuser(), Path.home().name, socket.gethostname()}
    return [w for w in got if len(w) >= 4 and w.lower() not in ("user", "admin", "root", "runner", "localhost")]


def _word(words) -> re.Pattern | None:
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, words)) + r")(?![A-Za-z0-9])", re.I) if words else None


def _text(p: Path, raw: bytes) -> str | None:
    if p.suffix == ".gz":
        raw = gzip.decompress(raw)
    if b"\0" in raw[:4096]:
        return None
    return raw.decode("utf-8", "replace")


def text_problems(rel: str, text: str, code: bool = False) -> list:
    """``code``: the program's own Python files may name this PC's folders as defaults (the kit's settings replace them)."""
    out = [f"{rel}: {name}" for name, rx in SECRETS.items() if re.search(rx, text)]
    out += [f"{rel}: an e-mail address"] if EMAIL.search(text) else []
    out += [f"{rel}: a home folder path"] if HOME.search(text) else []
    own, given = _word(_own_words()), _word(private_words())
    out += [f"{rel}: this PC's user or computer name"] if own and own.search(text) else []
    out += [f"{rel}: a private word"] if given and given.search(text) else []
    out += [f"{rel}: speaks of a collaborator"] if HELPER.search(text) else []
    if not code:
        out += [f"{rel}: a path of this PC ({m.group()}...)"] if (m := DRIVE.search(text)) else []
        out += [f"{rel}: names the live experiment's folder"] if "priced-in-launch74" in text else []
    return out


def links(text: str) -> list:
    return [a or b for a, b in REF.findall(re.sub(r"<script\b.*?</script>", "", text, flags=re.S | re.I))]


def _exact(root: Path, target: Path) -> bool:
    """Does the file exist with exactly these upper and lower case letters? (Windows would open it anyway.)"""
    here = root
    for part in target.relative_to(root).parts:
        if not here.is_dir() or part not in {p.name for p in here.iterdir()}:
            return False
        here = here / part
    return here.is_file()


def link_problems(root: Path, page: Path, text: str) -> list:
    out, rel = [], page.relative_to(root).as_posix()
    for ref in links(text):
        if not ref or OUTSIDE.match(ref):
            continue
        path = unquote(ref.split("#")[0].split("?")[0])
        target = Path(os.path.normpath(page.parent / path))
        if re.match(r"[A-Za-z]:|/|\\|file:", path) or "\\" in path or root not in target.parents:
            out.append(f"{rel}: a link that leaves the kit ({ref[:80]})")
        elif not _exact(root, target):
            out.append(f"{rel}: a dead link, or wrong upper/lower case ({ref[:80]})")
    return out


def problems(root) -> list:
    root, out, seen = Path(os.path.abspath(root)), [], {}
    given, own = _word(private_words()), _word(_own_words())
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            out.append(f"{rel}: a link to another place")
            continue
        if BAD_NAME.search(p.name) or HELPER.search(p.name) or (given and given.search(p.name)) or (own and own.search(p.name)):
            out.append(f"{rel}: this kind of file or name must not travel")
        if RESERVED.search(p.name) or p.name.endswith((".", " ")):
            out.append(f"{rel}: a name that a USB stick (exFAT) cannot hold")
        if rel.lower() in seen:
            out.append(f"{rel}: differs from {seen[rel.lower()]} only in upper/lower case")
        seen[rel.lower()] = rel
        if not p.is_file():
            continue
        if PRIVATE_NAME.search(p.name):
            out.append(f"{rel}: a trained model, a label file or a training file must not travel")
        if p.stat().st_size in PRIVATE_SIZES and (p.stat().st_size, sha256(p)) in PRIVATE:
            out.append(f"{rel}: is a file of the private price models (C1 to C5), under whatever name")
        if p.stat().st_size > BIG:
            if not re.fullmatch(r"sha256-[0-9a-f]{64}", p.name):
                out.append(f"{rel}: a very large file that is not a model")
            continue
        raw = p.read_bytes()
        if raw.startswith(b"SQLite format 3\0"):
            out.append(f"{rel}: a database")
            continue
        if p.suffix == ".whl":
            if not (rel.startswith("APP/wheels/") and WHEEL.fullmatch(p.name)):
                out.append(f"{rel}: an unknown package")
            continue
        text = _text(p, raw)
        if text is None:
            blob = rel.startswith("MODEL/ollama/blobs/") and re.fullmatch(r"sha256-[0-9a-f]{64}", p.name)
            if not blob and p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".woff2", ".ico"):
                out.append(f"{rel}: a binary file of an unknown kind")
            continue
        if p.suffix != ".py" and PRIVATE_ROWS.search(text):
            out.append(f"{rel}: holds training rows of the private price models")
        out += text_problems(rel, text, code=rel.startswith("APP/code/") and p.suffix == ".py")
        if p.suffix == ".html":
            out += link_problems(root, p, text)
        if p.suffix == ".sh" and b"\r" in raw:
            out.append(f"{rel}: Windows line endings (a Mac cannot run it)")
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()
