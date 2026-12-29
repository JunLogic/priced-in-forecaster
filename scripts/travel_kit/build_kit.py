"""Build E:\\priced-in-pc\\TRAVEL_KIT: the demo pages, the app, a small data snapshot and the local model, to carry on a USB stick to a Mac.

    python scripts/travel_kit/build_kit.py                 build it again (one command; about two minutes, the model is taken over)
    python scripts/travel_kit/build_kit.py --verify DIR    check a kit, or a copy of it, against its MANIFEST and the safety checks

It builds beside the old kit, checks everything (``checks.py``), and only then takes the old kit's place. The old kit moves to
TRAVEL_KIT_old\\<time>; nothing is deleted. It only reads the demo pages, the skill data and ollama's model folder, and starts no model.
The code in the kit is the last COMMIT of this worktree (git archive), not the files as they lie there.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks as C  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = Path(r"E:\priced-in-pc")
MIN_FREE, MAX_KIT = 185 * 10 ** 9, 7 * 10 ** 9
MODEL = ("qwen3", "8b")
CODE = ["LICENSE", "eval/method_v1/base_rates/table.json", "src/implied",
        ":(exclude)src/implied/confirm", ":(exclude)src/implied/distill"]
NO_PAGES = ("traces/",)  # pages that hold whole conversations of a model: their links become plain text
RUN_FILES = ("record.json", "result.json", "pack.json", "judgement.json", "story.json", "report.html")
APP_LINE = "bash ~/PricedIn/app.sh"
OLD_INTRO = "<summary>How to start it on this PC</summary><p class=dim>Paste this line into PowerShell:</p>"  # scripts/start_page/build.py writes it
NEW_INTRO = "<summary>How to start it on a Mac</summary><p class=dim>Set it up once (<a href='../READ_ME_FIRST.html'>level 2 of the guide</a>), then start it with this line in Terminal:</p>"
OLD_LINE = re.compile(r"<pre>[^<]*implied\.method serve</pre>")
WHEEL_PYTHONS = ("3.10", "3.11", "3.12", "3.13", "3.14")


class KitError(RuntimeError):
    pass


def guard(p: Path) -> Path:
    """No source file may come from the live experiment or from anything sealed."""
    if re.search(r"launch74|smoke74|sealed|quarantin|holdout|test_locked", str(p), re.I):
        raise KitError(f"refused to read {p}")
    return p


def put(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(guard(src), dst)


# ------------------------------------------------------------------ 1. the pages
def mac_start(text: str) -> str:
    """START.html with the Mac's line in place of the PowerShell line."""
    if text.count(OLD_INTRO) != 1 or len(OLD_LINE.findall(text)) != 1:
        raise KitError("START.html no longer has the PowerShell sentence and line that the kit replaces: look at mac_start in build_kit.py")
    return OLD_LINE.sub(f"<pre>{APP_LINE}</pre>", text.replace(OLD_INTRO, NEW_INTRO))


def unlink(text: str) -> str:
    def cut(m):
        return f"{m.group(2)} (left out of the travel kit)" if any(html.unescape(m.group(1)).startswith(x) for x in NO_PAGES) else m.group()
    return re.sub(r"""<a\b[^>]*\bhref=["']([^"']+)["'][^>]*>(.*?)</a>""", cut, text, flags=re.S)


def demo(src: Path, out: Path, tracks: Path) -> list:
    """START.html and all that it reaches. A ``file:///...track_record/...`` link becomes a page inside the kit."""
    todo, done = [(src / "START.html", "START.html")] + [(p, p.name) for p in [src / "PHONE.html"] if p.is_file()], {}  # PHONE.html: everything in one file, nothing links to it
    while todo:
        page, rel = todo.pop()
        if rel in done:
            continue
        done[rel] = page
        dst = out / rel
        if page.suffix.lower() != ".html":
            put(page, dst)
            continue
        text = unlink(guard(page).read_text(encoding="utf-8"))
        if rel == "START.html":
            text = mac_start(text)
        for ref in dict.fromkeys(C.links(text)):
            if not ref or C.OUTSIDE.match(ref) or ref == "../READ_ME_FIRST.html":
                continue
            path = unquote(ref.split("#")[0].split("?")[0])
            if path.startswith("file:"):
                target = Path(path.removeprefix("file:///"))
                try:
                    new = "track_record/" + target.relative_to(tracks).as_posix()
                except ValueError:
                    raise KitError(f"{rel} links to {ref}, which is outside the pages and the track record") from None
                text = text.replace(ref, os.path.relpath(new, os.path.dirname(rel) or ".").replace("\\", "/"))
            else:
                target = Path(os.path.normpath(page.parent / path))
                if src not in target.parents:
                    raise KitError(f"{rel} links to {ref}, which is outside the pages")
                new = target.relative_to(src).as_posix()
            if not target.is_file():
                raise KitError(f"{rel} links to {ref}, which does not exist")
            todo.append((target, new))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8", newline="\n")
    return sorted(done)


# ------------------------------------------------------------------ 2. the code
def code(out: Path) -> str:
    """git archive of the last commit; returns its id."""
    git = lambda *a: subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(REPO), *a], capture_output=True, check=True).stdout  # noqa: E731
    with tempfile.TemporaryDirectory() as t:
        tar = Path(t) / "code.tar"
        tar.write_bytes(git("archive", "--format=tar", "HEAD", "--", *CODE))
        with tarfile.open(tar) as f:
            f.extractall(out, filter="data")
    return git("rev-parse", "HEAD").decode().strip()


def programs(out: Path) -> None:
    for p in sorted((HERE / "mac").glob("*.sh")):
        (out / p.name).write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))


def wheels(out: Path, old: Path) -> None:
    """The four packages the program loads (and what they need) for a Mac with an Apple chip and macOS 14 or newer, for each Python version: from
    the old kit, else from PyPI (pip checks the hash). Then pip has to find a complete set in this folder alone, as it must on the Mac."""
    out.mkdir(parents=True)
    pip = [sys.executable, "-m", "pip"]
    here = lambda v: ["--quiet", "--disable-pip-version-check", "--only-binary=:all:", "--python-version", v, "--implementation", "cp", "--platform", "macosx_14_0_arm64"]  # noqa: E731
    have = sorted(old.glob("*.whl")) if old.is_dir() else []
    full = all(sum(p.name.startswith(n.replace("-", "_") + "-") for p in have) >= len(WHEEL_PYTHONS) for n in (*C.PACKAGES[:3], "pydantic_core"))
    for p in have if full else []:
        put(p, out / p.name)
    for v in WHEEL_PYTHONS:
        if not full:
            subprocess.run([*pip, "download", *here(v), "-d", str(out), *C.PACKAGES], check=True)
        r = subprocess.run([*pip, "install", *here(v), "--dry-run", "--ignore-installed", "--no-index", "--find-links", str(out), "--target", str(out / "none"), *C.PACKAGES],
                           capture_output=True, text=True)
        if r.returncode:
            raise KitError(f"the packages for Python {v} are not complete: {r.stderr[-400:]}")


# ------------------------------------------------------------------ 3. the data
def lean(name: str, d: dict) -> dict:
    """A run's file without its search log and without this PC's paths. The page and the sums need neither."""
    if name == "record.json" and isinstance(d.get("log"), dict):
        d = {**d, "log": {**d["log"], "tool_calls": [], "retrieval_log": []}}

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return "(left out of the travel kit)" if isinstance(x, str) and re.match(r"[A-Za-z]:[\\/]", x) else x
    return walk(d)


def data(out: Path, snapshots: Path, same_kind: Path, pages: Path) -> dict:
    """The newest snapshot without the raw answers of the exchange, the one before it (it shows which prices moved), past cases, finished forecasts."""
    snaps = sorted(p for p in snapshots.iterdir() if (p / "snapshot.json").is_file() and (p / "rows.json.gz").is_file())[-2:]
    if not snaps:
        raise KitError(f"no snapshot in {snapshots}")
    for s in snaps:
        for f in ("snapshot.json", "rows.json.gz", "events.json.gz"):
            put(s / f, out / "snapshots" / s.name / f)
    put(same_kind, out / same_kind.name)
    runs = []
    for d in sorted(p for p in pages.iterdir() if p.is_dir() and not p.name.startswith("_") and (p / "record.json").is_file()):
        to = out / "webapp" / d.name
        for f in RUN_FILES:
            if not (d / f).is_file():
                continue
            if f.endswith(".html"):
                put(d / f, to / f)
            else:
                to.mkdir(parents=True, exist_ok=True)
                (to / f).write_text(json.dumps(lean(f, json.loads(guard(d / f).read_text(encoding="utf-8"))), ensure_ascii=False), encoding="utf-8", newline="\n")
        runs.append(d.name)
    return {"snapshot": snaps[-1].name, "forecasts": runs}


# ------------------------------------------------------------------ 4. the model
def model_files(ollama: Path) -> list:
    """[relative path] of everything that belongs to the model: its two manifests and the files they name. Read only."""
    name, tag = MODEL
    small = [p for p in (f"manifests/registry.ollama.ai/library/{name}/{tag}", f"manifests-v2/ollama.com/library/{name}/{tag}") if (ollama / p).is_file()]
    if not small:
        raise KitError(f"ollama has no {name}:{tag} in {ollama}")
    blobs = {}
    for m in small:
        d = json.loads((ollama / m).read_text(encoding="utf-8"))
        for x in [d["config"], *d["layers"]]:
            blobs[x["digest"].replace(":", "-")] = x["size"]
    for b, size in blobs.items():
        if (ollama / "blobs" / b).stat().st_size != size:
            raise KitError(f"ollama's file {b} has the wrong size")
    meta = [f"metadata/{b}.json" for b in blobs if (ollama / "metadata" / f"{b}.json").is_file()]
    return small + [f"blobs/{b}" for b in blobs] + meta


def modelfile(ollama: Path) -> str:
    """The second way in: ``ollama create qwen3:8b -f Modelfile`` makes the same model from its large file."""
    d = json.loads((ollama / f"manifests/registry.ollama.ai/library/{MODEL[0]}/{MODEL[1]}").read_text(encoding="utf-8"))
    blob = {x["mediaType"].rsplit(".", 1)[-1]: "blobs/" + x["digest"].replace(":", "-") for x in d["layers"]}
    out = [f"FROM ./{blob['model']}", f'TEMPLATE """{(ollama / blob["template"]).read_text(encoding="utf-8")}"""']
    for k, v in json.loads((ollama / blob["params"]).read_text(encoding="utf-8")).items():
        out += [f"PARAMETER {k} {json.dumps(x) if isinstance(x, str) else x}" for x in (v if isinstance(v, list) else [v])]
    return "\n".join(out) + "\n"


def model(out: Path, ollama: Path, old: Path, say=print) -> dict:
    """Copies the model; a file that the old kit already holds is MOVED from there. Every blob's SHA-256 is compared with its name."""
    hashes = {}
    for rel in model_files(ollama):
        dst, had = out / rel, old / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if had.is_file() and had.stat().st_size == (ollama / rel).stat().st_size and had.stat().st_size > C.BIG:
            os.replace(had, dst)
        else:
            say(f"copying {rel[:40]}... ({(ollama / rel).stat().st_size / 1e9:.2f} GB)")
            put(ollama / rel, dst)
        if rel.startswith("blobs/"):
            h = C.sha256(dst)
            if dst.name != f"sha256-{h}":
                raise KitError(f"{rel} is damaged: its SHA-256 is {h}")
            hashes[dst] = h
    (out / "Modelfile").write_text(modelfile(ollama), encoding="utf-8", newline="\n")
    return hashes


OWN_MODEL = """OUR OWN MODEL

This folder is empty on purpose.

We train small models of our own (on questions that have already been settled). None of them has passed its test yet: up to now a
counting rule without any AI does at least as well. So the kit uses qwen3:8b, a free model that somebody else made and that we did not change.

If one of our models passes its test, it goes into this folder, with its test result, and gets its own name in ollama. The kit is then built again.
"""


# ------------------------------------------------------------------ 5. the guide
def guide(out: Path, start: str, facts: dict) -> None:
    """READ_ME_FIRST.html (with START.html's own style) and the same words as .txt, both made from guide.html."""
    style = re.search(r"<style>(.*?)</style>", start, re.S).group(1)
    body = (HERE / "guide.html").read_text(encoding="utf-8")
    for k, v in facts.items():
        body = body.replace("{{" + k + "}}", html.escape(str(v)))
    if left := re.findall(r"\{\{\w+\}\}", body):
        raise KitError(f"guide.html has unknown fields {left}")
    page = body.replace("/*STYLE*/", style)
    (out / "READ_ME_FIRST.html").write_text(page, encoding="utf-8", newline="\n")
    (out / "READ_ME_FIRST.txt").write_text(as_text(page), encoding="utf-8", newline="\r\n")


def as_text(page: str) -> str:
    t = re.sub(r"<(style|title)\b.*?</\1>", "", page, flags=re.S)
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"<pre>(.*?)</pre>", r"\n\n    \1\n\n", t, flags=re.S)
    t = re.sub(r"<h([12])[^>]*>(.*?)</h\1>", lambda m: "\n\n\n" + m.group(2).upper() + "\n\n", t)
    t = re.sub(r"<h3[^>]*>(.*?)</h3>", r"\n\n\n-- \1\n\n", t)
    t = re.sub(r"</(p|li|tr|div|header|section)>", "\n", t)
    t = re.sub(r"<li[^>]*>", "\n  * ", t)
    t = re.sub(r"</t[dh]>", "   ", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    import textwrap
    lines = []
    for x in t.split("\n"):
        lines += [x.rstrip()] if x.startswith("    ") or not x.strip() else textwrap.wrap(x.strip(), 92, subsequent_indent="  " if x.strip().startswith("* ") else "")
    return re.sub(r"\n{4,}", "\n\n\n", "\n".join(lines)).strip() + "\n"


# ------------------------------------------------------------------ 6. the manifest
GROUPS = (("The guide", "READ_ME"), ("Demo pages", "DEMO/"), ("The app: code", "APP/code/"), ("The app: start scripts", "APP/*.sh"), ("Data: market prices", "APP/data/snapshots/"),
          ("Data: past cases", "APP/data/same_kind"), ("Data: finished forecasts", "APP/data/webapp/"), ("Python packages for the app", "APP/wheels/"),
          ("The AI model qwen3:8b", "MODEL/ollama/"), ("Place for our own model", "MODEL/OUR_OWN_MODEL/"))


def group(rel: str) -> str:
    return next(n for n, start in GROUPS if rel.startswith(start) or (start == "APP/*.sh" and re.fullmatch(r"APP/\w+\.sh", rel)))


def manifest(root: Path, known: dict) -> list:
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rows.append((p.relative_to(root).as_posix(), p.stat().st_size, known.get(p) or C.sha256(p)))
    return rows


def write_manifest(root: Path, rows: list, facts: dict) -> str:
    sums: dict = {n: [0, 0] for n, _ in GROUPS}
    for rel, size, _ in rows:
        s = sums[group(rel)]
        s[0], s[1] = s[0] + 1, s[1] + size
    total = sum(s for _, s, _ in rows)
    mb = lambda b: f"{b / 1e6:>10,.1f}"  # noqa: E731
    table = "\n".join([f"{'What':<32}{'Files':>7}{'MB':>11}", "-" * 50, *(f"{n:<32}{c:>7}{mb(b):>11}" for n, (c, b) in sums.items()), "-" * 50,
                       f"{'Everything':<32}{len(rows):>7}{mb(total):>11}"])
    head = f"Built {facts['BUILT']} from commit {facts['COMMIT']}. Prices of {facts['PRICES']}.\n\n"
    (root / "SIZES.txt").write_text(head + table + "\n", encoding="utf-8", newline="\r\n")
    (root / "MANIFEST.tsv").write_text("bytes\tsha256\tfile\n" + "".join(f"{s}\t{h}\t{r}\n" for r, s, h in rows), encoding="utf-8", newline="\n")
    (root / "MANIFEST.sha256").write_text("".join(f"{h}  {r}\n" for r, s, h in rows), encoding="utf-8", newline="\n")
    return table


LISTS = {"MANIFEST.tsv", "MANIFEST.sha256", "SIZES.txt"}


def verify(root: Path, hashes: bool = True) -> list:
    """Every file as the MANIFEST says, no file more, and the safety checks again."""
    want = {r: (int(s), h) for s, h, r in (x.split("\t") for x in (root / "MANIFEST.tsv").read_text(encoding="utf-8").splitlines()[1:])}
    have = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    out = [f"{r}: missing" for r in want if r not in have] + [f"{r}: not in the MANIFEST" for r in have if r not in want and r not in LISTS]
    out += [f"{r}: changed" for r, (s, h) in want.items() if r in have and (have[r].stat().st_size != s or (hashes and C.sha256(have[r]) != h))]
    return out + C.problems(root)


# ------------------------------------------------------------------ all together
def build(out: Path, demo_dir: Path, skill: Path, same_kind: Path, ollama: Path, say=print) -> dict:
    free = shutil.disk_usage(out.parent).free
    new = out.with_name(out.name + ".building")
    olds = out.with_name(out.name + "_old")
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    need = sum((ollama / f).stat().st_size for f in model_files(ollama) if not (out / "MODEL/ollama" / f).is_file())
    if free - need - 10 ** 9 < MIN_FREE:
        raise KitError(f"only {free / 1e9:.0f} GB free: a new kit would go below {MIN_FREE / 1e9:.0f} GB")
    if new.exists():
        olds.mkdir(exist_ok=True)
        os.replace(new, olds / f"unfinished-{stamp}")
    new.mkdir(parents=True)
    pages = demo(demo_dir, new / "DEMO", skill / "track_record")
    say(f"pages: {len(pages)}")
    app = new / "APP"
    commit = code(app / "code")
    programs(app)
    wheels(app / "wheels", out / "APP/wheels")
    got = data(app / "data", skill / "snapshots", same_kind, demo_dir / "forecasts_v04")
    (new / "MODEL/OUR_OWN_MODEL").mkdir(parents=True)
    (new / "MODEL/OUR_OWN_MODEL/README.txt").write_text(OWN_MODEL, encoding="utf-8", newline="\r\n")
    sn = got["snapshot"]
    facts = {"BUILT": f"{datetime.now():%d %B %Y, %H:%M}".lstrip("0"), "COMMIT": commit[:7], "PRICES": f"{datetime.strptime(sn[:8], '%Y%m%d'):%d %B %Y}".lstrip("0")}
    guide(new, (demo_dir / "START.html").read_text(encoding="utf-8"), facts)
    bad = C.problems(new)  # before the 5 GB, and before the old kit is touched
    if bad:
        raise KitError(f"{len(bad)} problem(s); the new kit stays unfinished in {new}:\n  " + "\n  ".join(bad[:40]))
    hashes = model(new / "MODEL/ollama", ollama, out / "MODEL/ollama", say)
    rows = manifest(new, hashes)
    table = write_manifest(new, rows, facts)
    if (total := sum(r[1] for r in rows)) > MAX_KIT:
        raise KitError(f"the kit is {total / 1e9:.2f} GB, more than {MAX_KIT / 1e9:.0f} GB")
    if bad := C.problems(new):
        raise KitError("problems after the model was added:\n  " + "\n  ".join(bad[:40]))
    if out.exists():
        olds.mkdir(exist_ok=True)
        os.replace(out, olds / stamp)
        say(f"moved the old kit to {olds / stamp} (without the model's large file)")
    os.replace(new, out)
    return {"kit": str(out), "bytes": total, "files": len(rows), "table": table, "private_words_given": len(C.private_words()), **got}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=BASE / "TRAVEL_KIT")
    ap.add_argument("--demo", type=Path, default=BASE / "DEMO")
    ap.add_argument("--skill-data", type=Path, default=BASE / "skill_data")
    ap.add_argument("--same-kind", type=Path, default=BASE / "skill_index" / "same_kind-v1.json.gz")
    ap.add_argument("--ollama", type=Path, default=BASE / "ollama-models", help="ollama's model folder (read only)")
    ap.add_argument("--verify", type=Path, metavar="DIR", help="only check this kit")
    a = ap.parse_args(argv)
    t0 = time.time()
    try:
        if a.verify:
            bad = verify(a.verify)
            print("\n".join(bad) or f"{a.verify}: every file is as the MANIFEST says, and the safety checks pass")
            return 1 if bad else 0
        got = build(a.out, a.demo, a.skill_data, a.same_kind, a.ollama)
    except KitError as e:
        print(f"NOT BUILT: {e}", file=sys.stderr)
        return 1
    print(got.pop("table"))
    print(json.dumps({**got, "seconds": round(time.time() - t0)}, indent=1))
    if not got["private_words_given"]:
        print("NOTE: no names were given in IMPLIED_PRIVATE_WORDS, so no search for a person's name was made; only the word itself was searched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
