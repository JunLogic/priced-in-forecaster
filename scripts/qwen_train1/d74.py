"""Moved to implied.distill.d74 (review_qwen item 1); the rule is unchanged. Kept as a re-export."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.distill.d74 import *  # noqa: E402,F401,F403
from implied.distill.d74 import FED_SERIES, d74_pair, excluded, excluded_tasks, is_fed, quantities  # noqa: E402,F401
