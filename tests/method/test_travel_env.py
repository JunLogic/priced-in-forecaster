"""The settings that let the forecaster and the web app run on another computer (scripts/travel_kit). Each case runs in a new
process, because the settings are read when the modules load. No network, no model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from implied.method.harness.home import project_path

SRC = Path(__file__).resolve().parents[2] / "src"
KEYS = ("IMPLIED_SKILL_DATA", "IMPLIED_NEWS_INDEX", "IMPLIED_OLLAMA_URL", "IMPLIED_LOCAL_ONLY", "IMPLIED_SAME_KIND")


def ask(code: str, **env) -> dict:
    e = {k: v for k, v in os.environ.items() if k not in KEYS} | {"PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8"} | env
    r = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-2000:]
    return json.loads(r.stdout.decode("utf-8"))


APP = """
import json, sys
from pathlib import Path

from implied.method.harness.home import project_path
from implied.method import webapp as W
from implied.method.harness import local, skill_data as K
a = W.App(Path(sys.argv[1] if len(sys.argv) > 1 else '.') / 'runs')
print(json.dumps({'data': a.skill_data.as_posix(), 'ollama': a.ollama, 'models': list(W.CLAUDE_MODELS), 'about': W.ABOUT, 'judge': local.OllamaJudge('x').host, 'K': K.DEFAULT_ROOT.as_posix()}))
"""


def test_the_app_finds_its_data_and_models_by_the_settings(tmp_path):
    got = ask(APP, IMPLIED_SKILL_DATA=str(tmp_path / "data"), IMPLIED_OLLAMA_URL="http://127.0.0.1:9", IMPLIED_LOCAL_ONLY="1")
    assert got["data"] == got["K"] == (tmp_path / "data").as_posix() and got["ollama"] == got["judge"] == "http://127.0.0.1:9"
    assert got["models"] == [] and "Claude" not in got["about"] and "no news" in got["about"]


def test_without_the_settings_nothing_changes():
    got = ask(APP)
    shared = "E:/priced-in-pc/skill_data"  # on the author's PC it must stay exactly this folder; elsewhere home.py chooses
    assert got["data"] == got["K"] == (shared if Path(shared).is_dir() else project_path("skill_data").as_posix()) and got["ollama"] == got["judge"] == "http://127.0.0.1:11434"
    assert got["models"] == ["claude:sonnet", "claude:opus", "claude:haiku"] and "Claude plan" in got["about"]


NEWS = """
import json
from implied.method.harness import pack as P
class Snap: snapshot_id = 's'
got = P.news_for(['a b', 'c'], '2026-12-22T00:00:00Z', index=P.news_source(Snap())['index'])
own = P.news_for(['a b'], '2026-12-22T00:00:00Z', index=None, search=lambda q, as_of: [{'url': 'https://x.example/1', 'title': 'T', 'snippet': 'T (x.example, first seen 2026-12-01T00:00:00Z)'}])
print(json.dumps({'src': P.news_source(Snap()), 'items': got[0], 'errors': [c.get('error') for c in got[1]], 'own': len(own[0])}))
"""


def test_no_news_index_means_no_news_and_says_so():
    got = ask(NEWS, IMPLIED_NEWS_INDEX="none")
    assert got["src"] == {"index": None, "snapshot": None, "covered_until": None}
    assert got["items"] == [] and got["errors"] == ["no news index on this computer"] * 2 and got["own"] == 1


def test_the_report_says_that_no_news_was_read():
    from implied.method.harness import explain, report
    base = {"label": None, "made_at": "2026-12-24T00:00:00Z", "as_of": "2026-12-22T17:30:06Z"}
    assert "without any news" in report._dateline({**base, "expert": {"news": {"source": "gkg", "no_index": True}}})
    assert "with news and prices up to" in report._dateline({**base, "expert": {"news": {"source": "gkg", "covered_until": "2026-12-22T00:00:00Z"}}})
    assert "with news and prices up to" in report._dateline(base) and explain.VIEW_VERSION
