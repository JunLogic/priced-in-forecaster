from implied.tools.check_env import check


def test_missing_environment_reports_fixes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("IMPLIED_PM_DB", str(tmp_path / "absent.db"))
    assert check(tmp_path / "absent-demo") == 1
    out = capsys.readouterr().out
    for term in ("OS", "Python", "RAM", "Disk", "Offline", "down", "qwen3:4b", "nomic-embed-text",
                 "pm.db", "live.db", "ollama serve", "IMPLIED_PM_DB", "implied sync", "demo-pack"):
        assert term in out
