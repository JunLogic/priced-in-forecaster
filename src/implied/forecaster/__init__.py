"""The superforecaster: a parent model that writes forecasting models.

Pipeline: tasks (masked / forecast / resolve) -> context -> policy proposes a
model spec -> leak-proof executor runs it -> reward vs baseline -> best-of-N gate
-> GRPO fine-tuning of an open model. See docs/Superforecaster_Spec.pdf.
"""

from .bestofn import TaskResult, format_summary, run_bestofn, summarise
from .executor import ExecError, Executor
from .ladder import fit_date_ladder, fit_threshold_ladder, ladder_dimension, parse_key
from .policies import HeuristicPolicy, LLMPolicy, Proposal, RandomPolicy, parse_completion
from .reward import baseline, kl, reward_from_prediction
from .spec import SpecError, validate_spec
from .tasks import Context, ForecastTask, TaskBuilder, build_context, load_tasks, save_tasks
from .world import LeakError, View, World

__all__ = [
    "Context", "ExecError", "Executor", "ForecastTask", "HeuristicPolicy", "LLMPolicy", "LeakError", "Proposal",
    "RandomPolicy", "SpecError", "TaskBuilder", "TaskResult", "View", "World", "baseline", "build_context",
    "fit_date_ladder", "fit_threshold_ladder", "format_summary", "kl", "ladder_dimension", "load_tasks",
    "parse_completion", "parse_key", "reward_from_prediction", "run_bestofn", "save_tasks", "summarise",
    "validate_spec",
]
