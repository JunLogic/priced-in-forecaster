import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """Every app test gets its own IMPLIED_HOME: tests never touch ~/.implied."""
    home = tmp_path / "implied_home"
    monkeypatch.setenv("IMPLIED_HOME", str(home))
    monkeypatch.delenv("IMPLIED_OFFLINE", raising=False)
    monkeypatch.delenv("IMPLIED_LLM_MODEL", raising=False)
    monkeypatch.delenv("IMPLIED_NO_LLM", raising=False)
    monkeypatch.setenv("IMPLIED_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens: Ollama is "down"
    yield home
