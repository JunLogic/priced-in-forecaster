# Settings of this copy. The other scripts read this file; there is nothing to run here.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
[ -x "$PY" ] || PY="$HERE/.venv/Scripts/python.exe"
export PYTHONPATH="$HERE/code/src" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export IMPLIED_SKILL_DATA="$HERE/data" IMPLIED_SAME_KIND="$HERE/data/same_kind-v1.json.gz" IMPLIED_HARNESS_ROOT="$HERE/data/harness"
export IMPLIED_DEMO_DIR="$HERE/data/demo"
export IMPLIED_NEWS_INDEX=none IMPLIED_LOCAL_ONLY=1
MODEL="${MODEL:-ollama:qwen3:8b}"
OLLAMA_AT="${IMPLIED_OLLAMA_URL:-http://127.0.0.1:11434}"
unset PYTHONHOME
ready() { "$PY" -c "import numpy, scipy, sklearn, pydantic" >/dev/null 2>&1 || { echo "Not set up yet. Run this first:  bash $HERE/setup.sh"; exit 1; }; }
