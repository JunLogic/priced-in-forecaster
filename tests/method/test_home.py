"""A fresh clone must not depend on the author's folders (harness/home.py)."""

from implied.method.harness import home


def test_runs_inside_the_checkout_when_nothing_lies_beside_it(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    assert home.project_path("no_such_folder", repo) == repo / "runs" / "no_such_folder"


def test_a_folder_beside_the_checkout_is_shared(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "DEMO").mkdir()
    assert home.project_path("DEMO", repo) == tmp_path / "DEMO"


def test_a_worktree_inside_another_checkout_still_finds_the_shared_folder(tmp_path):
    repo = tmp_path / "repo" / ".claude" / "worktrees" / "job"
    repo.mkdir(parents=True)
    (tmp_path / "skill_data").mkdir()
    assert home.project_path("skill_data", repo) == tmp_path / "skill_data"
