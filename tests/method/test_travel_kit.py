"""The travel kit's builder and its safety checks (scripts/travel_kit). Every rule is tested by planting a bad file. No model, no network."""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[2] / "scripts" / "travel_kit"
sys.path.insert(0, str(KIT))
import build_kit as B  # noqa: E402
import checks as C  # noqa: E402

FAKE_KEY = "sk-" + "a1B2" * 8  # put together here, so that no scanner takes this file for a leak


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "TRAVEL_KIT"
    for rel, text in {"DEMO/START.html": '<a href="a%20b.html#x">b</a> <a href="https://example.com/x">w</a> <img src="data:image/png;base64,AA=="><script>const s=\'<a href="no.html">\'</script>',
                      "DEMO/a b.html": '<a href="START.html">back</a>', "APP/code/src/implied/x.py": 'P = r"E:\\priced-in-pc\\pm.db"\n', "APP/app.sh": "#!/bin/bash\n"}.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_bytes(text.encode())
    assert C.problems(r) == []
    return r


@pytest.mark.parametrize("name,body,said", [
    ("APP/data/note.txt", FAKE_KEY, "API key"),
    ("APP/data/note.json", json.dumps({"api_key": "Zz9" * 8}), "password or token"),
    ("APP/data/k.txt", "-----BEGIN RSA PRIVATE KEY-----", "private key"),
    ("APP/data/note.json", '{"t": "' + "gh" + "p_" + "a1" * 15 + '"}', "GitHub token"),
    ("APP/.env", "A=1", "must not travel"),
    ("APP/code/.git", "gitdir: x", "must not travel"),
    ("APP/data/x.txt", "write to some.body" + "@" + "mail.example.org", "e-mail"),
    ("APP/data/x.json", json.dumps({"p": "C:\\Users\\Somebody\\x"}), "home folder"),
    ("APP/code/src/implied/y.py", "P = 'C:/Users/Somebody/x'", "home folder"),
    ("DEMO/c.html", "<p>/Users/somebody/Desktop</p>", "home folder"),
    ("DEMO/c.html", "<p>E:\\priced-in-pc\\DEMO</p>", "a path of this PC"),
    ("DEMO/c.html", '<a href="file:///E:/x.html">x</a>', "a path of this PC"),
    ("DEMO/c.html", '<a href="nowhere.html">x</a>', "dead link"),
    ("DEMO/c.html", '<a href="start.html">x</a>', "upper/lower case"),
    ("DEMO/c.html", '<a href="../../out.html">x</a>', "leaves the kit"),
    ("APP/data/pm.db", "x", "must not travel"),
    ("APP/data/harmless.txt", b"SQLite format 3\0" + b"x" * 90, "a database"),
    ("APP/data/index.sqlite", "x", "must not travel"),
    ("APP/data/sealed_targets.json", "{}", "must not travel"),
    ("APP/data/confirm_cohort.json", "{}", "must not travel"),
    ("APP/data/quarantine/a.json", "{}", "must not travel"),
    ("APP/data/holdout.json", "{}", "must not travel"),
    ("APP/data/test_LOCKED.jsonl", "{}", "must not travel"),
    ("APP/data/smoke74-x/a.json", "{}", "must not travel"),
    ("APP/data/r/transcript.jsonl", "{}", "must not travel"),
    ("APP/data/run.log", "x", "must not travel"),
    ("APP/data/x.json", '{"from": "priced-in-launch74/runs"}', "live experiment"),
    ("DEMO/c.html", "<p>our former collaborator says</p>", "speaks of a collaborator"),
    ("APP/data/x.bin", b"\0\1\2\3", "unknown kind"),
    ("APP/wheels/other-1.0-py3-none-any.whl", b"PK\0", "unknown package"),
    ("APP/x.sh", b"#!/bin/bash\r\necho\r\n", "Windows line endings"),
    ("APP/data/t.json.gz", gzip.compress(FAKE_KEY.encode()), "API key"),
])
def test_a_planted_bad_file_is_found(root, name, body, said):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body if isinstance(body, bytes) else body.encode())
    assert any(said in x for x in C.problems(root)), C.problems(root)


def test_private_words_and_this_pcs_own_name(root, monkeypatch):
    (root / "DEMO/c.html").write_text("<p>Thanks to Zorblax, and to pcowner7.</p>", encoding="utf-8")
    monkeypatch.setattr(C, "_own_words", lambda: [])
    assert C.problems(root) == []
    monkeypatch.setenv("IMPLIED_PRIVATE_WORDS", "Quux, zorblax")
    assert any("a private word" in x for x in C.problems(root)) and "orblax" not in " ".join(C.problems(root)).replace("Zorblax", "")
    monkeypatch.delenv("IMPLIED_PRIVATE_WORDS")
    monkeypatch.setattr(C, "_own_words", lambda: ["PCowner7"])
    assert any("user or computer name" in x for x in C.problems(root))


def test_ordinary_words_are_no_alarm(root):
    (root / "DEMO/c.html").write_text("<p>Researchers collaborated; https://x.example/en/home/news. A ratio of A:b. 5 PM: yes</p>", encoding="utf-8")
    assert C.problems(root) == []


# ------------------------------------------------------------------ the builder, on a small made-up PC
START = ("<html><style>b{}</style><p>" + B.OLD_INTRO + "</p><pre>$env:PYTHONPATH=\"E:\\x\\src\"; &amp; E:\\x\\python.exe -m implied.method serve</pre>"
         '<a href="forecasts_v04/one/report.html">1</a><a href="board.html">b</a></html>')


@pytest.fixture
def pc(tmp_path):
    d, sk, ol = tmp_path / "DEMO", tmp_path / "skill_data", tmp_path / "ollama"
    one = d / "forecasts_v04/one"
    one.mkdir(parents=True)
    (d / "traces").mkdir()
    (d / "START.html").write_text(START, encoding="utf-8")
    rep = sk / "track_record/b/claude/K-1/report.html"
    rep.parent.mkdir(parents=True)
    rep.write_text("<p>r</p>", encoding="utf-8")
    (d / "board.html").write_text(f'<a href="file:///{rep.as_posix()}">r</a> <a href="traces/t.html">step by step</a>', encoding="utf-8")
    (d / "traces/t.html").write_text("whole conversation", encoding="utf-8")
    (d / "not_linked.html").write_text("x", encoding="utf-8")
    (one / "report.html").write_text("<p>one</p>", encoding="utf-8")
    (one / "record.json").write_text(json.dumps({"q": 0.1, "log": {"model": "m", "tool_calls": [1], "retrieval_log": [2], "file": "E:\\a\\b"}}), encoding="utf-8")
    (one / "result.json").write_text("{}", encoding="utf-8")
    (one / "prompt.txt").write_text("p", encoding="utf-8")
    for s in ("20261220T000000Z", "20261221T000000Z", "20261222T000000Z"):
        f = sk / "snapshots" / s
        (f / "raw").mkdir(parents=True)
        (f / "raw/a.json").write_text("{}", encoding="utf-8")
        (f / "snapshot.json").write_text("{}", encoding="utf-8")
        for n in ("rows", "events"):
            (f / f"{n}.json.gz").write_bytes(gzip.compress(b"[]"))
    sk1 = tmp_path / "same_kind-v1.json.gz"
    sk1.write_bytes(gzip.compress(b"{}"))
    layers = {"model": b"\0GGUF" * 9, "template": b"{{ .Prompt }}", "params": b'{"top_k": 20, "stop": ["<|a|>"]}'}
    dig = {k: "sha256:" + hashlib.sha256(v).hexdigest() for k, v in {**layers, "config": b"{}"}.items()}
    (ol / "blobs").mkdir(parents=True)
    for k, v in {**layers, "config": b"{}"}.items():
        (ol / "blobs" / dig[k].replace(":", "-")).write_bytes(v)
    (ol / "blobs/sha256-other").write_bytes(b"another model")
    m = ol / "manifests/registry.ollama.ai/library/qwen3/8b"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"config": {"digest": dig["config"], "size": 2, "mediaType": "x.json"},
                             "layers": [{"digest": dig[k], "size": len(v), "mediaType": f"application/vnd.ollama.image.{k}"} for k, v in layers.items()]}), encoding="utf-8")
    return {"demo_dir": d, "skill": sk, "same_kind": sk1, "ollama": ol, "tmp": tmp_path}


def test_only_what_start_reaches_is_copied_and_links_are_repaired(pc):
    out = pc["tmp"] / "kit" / "DEMO"
    got = B.demo(pc["demo_dir"], out, pc["skill"] / "track_record")
    assert got == ["START.html", "board.html", "forecasts_v04/one/report.html", "track_record/b/claude/K-1/report.html"]
    start, board = (out / "START.html").read_text(encoding="utf-8"), (out / "board.html").read_text(encoding="utf-8")
    assert B.APP_LINE in start and "PowerShell" not in start and "E:" not in start
    assert 'href="track_record/b/claude/K-1/report.html"' in board and "step by step (left out" in board and "traces/" not in board
    (pc["demo_dir"] / "board.html").write_text('<a href="gone.html">x</a>', encoding="utf-8")
    with pytest.raises(B.KitError, match="does not exist"):
        B.demo(pc["demo_dir"], out, pc["skill"] / "track_record")


def test_a_changed_start_page_stops_the_builder():
    with pytest.raises(B.KitError, match="PowerShell"):
        B.mac_start("<p>something new</p>")


def test_the_data_is_small_and_clean(pc):
    out = pc["tmp"] / "data"
    got = B.data(out, pc["skill"] / "snapshots", pc["same_kind"], pc["demo_dir"] / "forecasts_v04")
    assert got == {"snapshot": "20261222T000000Z", "forecasts": ["one"]}
    assert sorted(p.name for p in (out / "snapshots").iterdir()) == ["20261221T000000Z", "20261222T000000Z"] and not list(out.rglob("raw"))
    rec = json.loads((out / "webapp/one/record.json").read_text(encoding="utf-8"))
    assert rec == {"q": 0.1, "log": {"model": "m", "tool_calls": [], "retrieval_log": [], "file": "(left out of the travel kit)"}}
    assert not (out / "webapp/one/prompt.txt").exists()


def test_only_this_model_is_copied_and_a_damaged_file_is_refused(pc):
    out = pc["tmp"] / "m"
    B.model(out, pc["ollama"], pc["tmp"] / "none", say=lambda m: None)
    assert len(list((out / "blobs").iterdir())) == 4 and not (out / "blobs/sha256-other").exists()
    mf = (out / "Modelfile").read_text(encoding="utf-8")
    assert mf.startswith("FROM ./blobs/sha256-") and 'PARAMETER stop "<|a|>"' in mf and "PARAMETER top_k 20" in mf
    big = next(p for p in (pc["ollama"] / "blobs").iterdir() if p.read_bytes().startswith(b"\0GGUF"))
    big.write_bytes(big.read_bytes()[:-1] + b"x")
    with pytest.raises(B.KitError, match="damaged"):
        B.model(pc["tmp"] / "m2", pc["ollama"], pc["tmp"] / "none", say=lambda m: None)


def test_whole_build_rebuild_and_verify(pc, monkeypatch):
    monkeypatch.setattr(B, "wheels", lambda out, old: out.mkdir(parents=True))
    monkeypatch.setattr(B, "code", lambda out: (out.mkdir(parents=True), "c0ffee12")[1])
    monkeypatch.setattr(B, "MIN_FREE", 0)
    kit = pc["tmp"] / "TRAVEL_KIT"
    args = (kit, pc["demo_dir"], pc["skill"], pc["same_kind"], pc["ollama"])
    B.build(*args, say=lambda m: None)
    assert B.verify(kit) == []
    txt = (kit / "READ_ME_FIRST.txt").read_text(encoding="utf-8")
    assert "bash ~/PricedIn/app.sh" in txt and "<" not in txt.replace("<|", "") and "22 December 2026" in txt
    (kit / "DEMO/board.html").write_text("changed", encoding="utf-8")
    (kit / "DEMO/more.txt").write_text("x", encoding="utf-8")
    assert {"DEMO/board.html: changed", "DEMO/more.txt: not in the MANIFEST"} <= set(B.verify(kit))
    B.build(*args, say=lambda m: None)  # the old kit is moved, not deleted
    assert B.verify(kit) == [] and len(list((pc["tmp"] / "TRAVEL_KIT_old").iterdir())) == 1
    # a planted secret stops the build, and the good kit stays where it is
    (pc["demo_dir"] / "board.html").write_text(FAKE_KEY, encoding="utf-8")
    with pytest.raises(B.KitError, match="API key"):
        B.build(*args, say=lambda m: None)
    assert B.verify(kit) == []


@pytest.mark.parametrize("bad", ["E:/priced-in-pc/priced-in-launch74/runs/x.json", "E:/x/smoke74-1/a", "E:/x/sealed/a", "E:/x/test_LOCKED/a"])
def test_forbidden_sources_are_not_even_read(bad):
    with pytest.raises(B.KitError, match="refused"):
        B.guard(Path(bad))


def test_the_disk_limit_stops_it(pc, monkeypatch):
    monkeypatch.setattr(B, "MIN_FREE", 10 ** 18)
    with pytest.raises(B.KitError, match="free"):
        B.build(pc["tmp"] / "K", pc["demo_dir"], pc["skill"], pc["same_kind"], pc["ollama"], say=lambda m: None)
    assert not (pc["tmp"] / "K.building").exists()


def test_the_guides_commands_are_single_lines_and_its_scripts_exist():
    import re
    page = (KIT / "guide.html").read_text(encoding="utf-8")
    lines = re.findall(r"<pre>(.*?)</pre>", page, re.S)
    assert len(lines) >= 12 and all("\n" not in x and "!" not in x for x in lines)
    for name in re.findall(r"~/PricedIn/(\w+\.sh)", page):
        assert (KIT / "mac" / name).is_file()
    for p in (KIT / "mac").glob("*.sh"):
        assert b"\r" not in p.read_bytes()


def test_the_exported_code_holds_what_the_app_needs():
    listed = subprocess.run(["git", "-C", str(B.REPO), "ls-files", "--", *B.CODE], capture_output=True, text=True).stdout.split("\n")
    if not any(listed):
        pytest.skip("not a git checkout")
    assert "src/implied/method/webapp.py" in listed and "eval/method_v1/base_rates/table.json" in listed
    assert not [x for x in listed if x.startswith(("src/implied/confirm", "src/implied/distill", "tests", "docs"))]


# ------------------------------------------------------------------ the private price models C1 to C5 (ARJUN_DECISIONS_dec24.md, 5.3)
@pytest.mark.parametrize("name", ["adapter_model.safetensors", "head.pt", "adapter_config.json", "labels_haiku.jsonl", "labels_haiku.w0.jsonl", "labels_merged.json", "pairs_to_label.json",
                                  "contexts_train.json", "pm_contexts_train.json", "contexts_tune.json", "dataset.jsonl", "dataset_pm.jsonl", "dataset_kpm.jsonl", "own-model.gguf"])
def test_a_private_model_or_label_file_is_refused_by_name(root, name):
    (root / "MODEL" / "OUR_OWN_MODEL").mkdir(parents=True)
    (root / "MODEL" / "OUR_OWN_MODEL" / name).write_text("{}")
    assert any("must not travel" in x for x in C.problems(root))


def test_a_renamed_private_file_is_found_by_its_content(root, monkeypatch):
    body = b"a planted adapter"
    monkeypatch.setattr(C, "PRIVATE", {(len(body), hashlib.sha256(body).hexdigest())})
    monkeypatch.setattr(C, "PRIVATE_SIZES", {len(body)})
    (root / "APP" / "notes.txt").write_bytes(body)
    assert any("private price models" in x for x in C.problems(root))
    (root / "APP" / "notes.txt").write_bytes(body[::-1])  # the same size, other content
    assert C.problems(root) == []


def test_training_rows_under_a_harmless_name_are_refused(root):
    (root / "APP" / "notes.json").write_text(json.dumps([{"task_id": "x", "target_source": "realised_t7"}]))
    assert any("training rows" in x for x in C.problems(root))


def test_the_list_holds_all_five_models_and_their_data():
    """The starts of the hashes in HAIKU_LABELS_TRACE.md."""
    have = {h[:8] for _, h in C.PRIVATE}
    assert {"67248fe4", "e803d600", "beb0ce9b", "cc8b7baa", "2146765f"} <= have                  # the adapters C1 to C5
    assert {"0ca1d486", "6ecdc4c4", "35dbc72b", "cc5ca0b0", "700b891a", "f9efc3a4", "93a954fa", "1b173404"} <= have  # labels, contexts, datasets


def test_the_kit_takes_no_code_folder_with_labels():
    assert ":(exclude)src/implied/distill" in B.CODE and not any(x.startswith("eval") and "base_rates" not in x for x in B.CODE)
