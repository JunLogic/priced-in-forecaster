"""Natural-language layer: retrieval, LLM providers, planning and validation."""

from .llm import LLM, AnthropicLLM, LLMError, OpenAICompatibleLLM, ScriptedLLM, llm_from_env
from .planner import AtomSpec, ConstraintSpec, Plan, PlanError, Planner, extract_json, validate_plan
from .retrieval import EmbeddingRetriever, Hit, HybridRetriever, TfidfRetriever, retrieve_as_of

__all__ = [
    "LLM", "AnthropicLLM", "LLMError", "OpenAICompatibleLLM", "ScriptedLLM", "llm_from_env",
    "AtomSpec", "ConstraintSpec", "Plan", "PlanError", "Planner", "extract_json", "validate_plan",
    "EmbeddingRetriever", "Hit", "HybridRetriever", "TfidfRetriever", "retrieve_as_of",
]
