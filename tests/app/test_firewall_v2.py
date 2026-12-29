"""Firewall v2 (review item 1, concern 2): untracked source marks a run dirty, and held-out runs refuse a
sealed database inside the code checkout. No scoring or evaluator logic is involved."""

import os
import subprocess

import pytest

from implied.app import provenance
from implied.app.provenance import commit_at, inside_checkout


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "checkout"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "mod.py").write_text("x = 1\n")
    (root / ".gitignore").write_text("__pycache__/\n*.db\n")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "test")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def test_clean_checkout_is_not_dirty(repo):
    assert not commit_at(repo).endswith("-dirty") and commit_at(repo) != "unknown"


def test_untracked_file_under_src_is_dirty(repo):
    (repo / "src" / "pkg" / "extra.py").write_text("SECRET_PATH = 'sealed.db'\n")
    assert commit_at(repo).endswith("-dirty")


def test_untracked_file_in_new_src_subdirectory_is_dirty(repo):
    (repo / "src" / "newpkg").mkdir()
    (repo / "src" / "newpkg" / "__init__.py").write_text("")
    assert commit_at(repo).endswith("-dirty")


def test_untracked_files_outside_src_and_ignored_files_are_not_dirty(repo):
    (repo / "notes.md").write_text("scratch\n")
    (repo / "src" / "pkg" / "__pycache__").mkdir()
    (repo / "src" / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\0")
    assert not commit_at(repo).endswith("-dirty")


def test_modified_tracked_file_is_dirty(repo):
    (repo / "src" / "pkg" / "mod.py").write_text("x = 2\n")
    assert commit_at(repo).endswith("-dirty")


def test_inside_checkout(repo, tmp_path):
    inside = repo / "data" / "sealed.db"
    inside.parent.mkdir()
    inside.write_bytes(b"")
    outside = tmp_path / "sealed" / "sealed.db"
    outside.parent.mkdir()
    outside.write_bytes(b"")
    assert inside_checkout(inside, repo)
    assert not inside_checkout(outside, repo)
    link = tmp_path / "link.db"
    try:
        os.symlink(inside, link)
    except OSError as e:
        if getattr(e, "winerror", None) != 1314:
            raise
        pytest.skip("Windows lets only administrators make a symlink; GitHub's test runs this part")
    # a symlink from outside that points inside still counts as inside
    assert inside_checkout(link, repo)


@pytest.mark.parametrize("split", ["fresh", "test"])
def test_heldout_cli_refuses_a_database_inside_the_checkout(repo, monkeypatch, split):
    from implied.cli import main

    monkeypatch.setattr(provenance, "repo_root", lambda start=None: repo.resolve())
    db = repo / "data" / "pm-20261129.db"
    db.parent.mkdir()
    db.write_bytes(b"")
    with pytest.raises(SystemExit, match="inside the code checkout"):
        main(["evaluate", "--split", split, "--db", str(db), "--out", str(repo / "eval" / "results")])
    assert not (repo / "eval").exists()  # refused before anything was logged


def test_fresh_cli_outside_checkout_still_needs_the_registered_command(repo, tmp_path, monkeypatch):
    from implied.cli import main

    monkeypatch.setattr(provenance, "repo_root", lambda start=None: repo.resolve())
    db = tmp_path / "sealed" / "pm-20261129.db"
    db.parent.mkdir()
    db.write_bytes(b"")
    with pytest.raises(SystemExit, match="registered offline fresh command"):
        main(["evaluate", "--split", "fresh", "--db", str(db), "--out", str(tmp_path / "eval" / "results")])
