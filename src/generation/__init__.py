"""Génération sourcée et deuxième filtre contextuel par LLM."""

from src.generation.audit import JsonlLLMAuditLogger, configure_llm_file_logging
from src.generation.base import LLMAuditLogger, LLMBackend, LLMBackendError
from src.generation.cascade import CascadeAssistant
from src.generation.config import load_llm_config
from src.generation.factory import (
    CascadeInitResult,
    has_provider_api_key,
    try_build_cascade_assistant,
)
from src.generation.litellm_backend import LiteLLMBackend
from src.generation.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_VERSION,
    build_verification_user_prompt,
)
from src.generation.safety import (
    OutputSanitizationResult,
    PiiCheckResult,
    SafetyDecision,
    check_illicit_request,
    check_prompt_injection,
    detect_and_redact_pii,
    sanitize_input_text,
    sanitize_model_output,
    validate_question_text,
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
    "CascadeInitResult",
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
    "OutputSanitizationResult",
    "PiiCheckResult",
    "ReasoningEffortType",
    "RoutingStrategyType",
    "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_VERSION",
    "SafetyDecision",
    "build_verification_user_prompt",
    "check_illicit_request",
    "check_prompt_injection",
    "configure_llm_file_logging",
    "detect_and_redact_pii",
    "has_provider_api_key",
    "load_llm_config",
    "sanitize_input_text",
    "sanitize_model_output",
    "try_build_cascade_assistant",
    "validate_question_text",
]
