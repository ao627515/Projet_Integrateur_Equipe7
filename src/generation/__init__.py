"""Génération sourcée et deuxième filtre contextuel par LLM."""

from src.generation.audit import JsonlLLMAuditLogger, configure_llm_file_logging
from src.generation.base import LLMAuditLogger, LLMBackend, LLMBackendError
from src.generation.cascade import CascadeAssistant
from src.generation.config import load_llm_config
from src.generation.litellm_backend import LiteLLMBackend
from src.generation.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_VERSION,
    build_verification_user_prompt,
)
from src.generation.schemas import (
    ActionType,
    CascadeDecisionDTO,
    DecisionSourceType,
    GenerationRequestDTO,
    GroundedVerificationDTO,
    LLMAttemptDTO,
    LLMAuditRecordDTO,
    LLMCompletionDTO,
    LLMConfigDTO,
    ReasoningEffortType,
    RoutingStrategyType,
)
from src.generation.verifier import LLMRefusalVerifier

__all__ = [
    "ActionType",
    "CascadeAssistant",
    "CascadeDecisionDTO",
    "DecisionSourceType",
    "GenerationRequestDTO",
    "GroundedVerificationDTO",
    "JsonlLLMAuditLogger",
    "LLMAttemptDTO",
    "LLMAuditLogger",
    "LLMAuditRecordDTO",
    "LLMBackend",
    "LLMBackendError",
    "LLMCompletionDTO",
    "LLMConfigDTO",
    "LLMRefusalVerifier",
    "LiteLLMBackend",
    "ReasoningEffortType",
    "RoutingStrategyType",
    "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_VERSION",
    "build_verification_user_prompt",
    "configure_llm_file_logging",
    "load_llm_config",
]
