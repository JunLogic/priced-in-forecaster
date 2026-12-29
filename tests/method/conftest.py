"""The runner tests use banks with a fixed as_of (2026-12-12 06:00 UTC): the as_of age limit (M3-S3) would refuse their tasks
once the wall clock is 12 h past it. It is switched off here; tests of the limit set it explicitly."""

import pytest

from implied.method import seal
from implied.method.runners import batch


@pytest.fixture(autouse=True)
def _no_as_of_age_limit(monkeypatch):
    monkeypatch.setattr(batch, "DEFAULT_MAX_AGE_H", None, raising=False)


@pytest.fixture(autouse=True)
def _sealed_store_in_tmp(monkeypatch, tmp_path_factory):
    """WS-7b: no test writes to the worktree's real sealed store or looks log."""
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path_factory.mktemp("sealed"))


@pytest.fixture(autouse=True)
def _skill_data_in_tmp(monkeypatch, tmp_path_factory):
    """No test reads or writes the live skill_data folder (its forecast log is real data; tests wrote into it on 23 Dec)."""
    from implied.method.harness import skill_data
    folder = tmp_path_factory.mktemp("skill_data")
    monkeypatch.setattr(skill_data, "DEFAULT_ROOT", folder)
    monkeypatch.setenv("IMPLIED_SKILL_DATA", str(folder))  # for programs a test starts
