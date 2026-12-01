"""Construction sécurisée de CascadeAssistant avec contrôle des modèles et clés API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from dotenv import dotenv_values
from pydantic import ValidationError

from src.common.paths import DEFAULT_LLM_AUDIT_PATH, DEFAULT_LLM_LOG_PATH, PROJECT_ROOT
from src.generation.audit import JsonlLLMAuditLogger, configure_llm_file_logging
from src.generation.base import LLMBackend
from src.generation.cascade import CascadeAssistant
from src.generation.config import load_llm_config
from src.generation.litellm_backend import LiteLLMBackend
from src.generation.schemas import LLMConfigDTO
from src.generation.verifier import LLMRefusalVerifier

_PROVIDER_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "cohere": ("COHERE_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "together_ai": ("TOGETHERAI_API_KEY", "TOGETHER_API_KEY"),
    "ollama": (),
    "ollama_chat": (),
}


@dataclass(frozen=True, slots=True)
class CascadeInitResult:
    """Résultat non bloquant de l'initialisation du 2e filtre LLM."""

    assistant: CascadeAssistant | None
    config: LLMConfigDTO | None
    models: tuple[str, ...]
    ready: bool
    reason: str


def _resolve_env_map(
    env_path: Path | None,
    environ: Mapping[str, str] | None,
) -> dict[str, str]:
    if environ is not None:
        return dict(environ)
    merged = dict(os.environ)
    target_env = env_path if env_path is not None else (PROJECT_ROOT / ".env")
    if target_env.exists():
        for key, val in dotenv_values(dotenv_path=target_env).items():
            if val is not None:
                if env_path is not None:
                    merged[key] = val
                else:
                    merged.setdefault(key, val)
    return merged


def has_provider_api_key(
    config: LLMConfigDTO,
    environ: Mapping[str, str] | None = None,
    *,
    env_path: Path | None = None,
) -> tuple[bool, str]:
    """Vérifie qu'au moins un modèle configuré dispose d'une clé API (ou tourne en local)."""
    if config.api_key is not None and config.api_key.get_secret_value().strip():
        return True, "OK"

    env_map = _resolve_env_map(env_path, environ)
    missing_hints: list[str] = []

    models_to_check = (
        (config.models[0],) if config.routing_strategy == "single" else config.models
    )
    for model_name in models_to_check:
        prefix = model_name.split("/", 1)[0].strip().lower() if "/" in model_name else "openai"
        if prefix in ("ollama", "ollama_chat"):
            return True, "OK"
        expected_vars = _PROVIDER_KEY_ENV_VARS.get(prefix, ("LLM_API_KEY",))
        if any(env_map.get(var, "").strip() for var in expected_vars):
            return True, "OK"
        vars_hint = " ou ".join(expected_vars)
        missing_hints.append(f"{model_name} ({vars_hint})")

    return False, "Clé API manquante pour : " + ", ".join(missing_hints)


def try_build_cascade_assistant(
    env_path: Path | None = None,
    *,
    audit_path: Path = DEFAULT_LLM_AUDIT_PATH,
    log_path: Path = DEFAULT_LLM_LOG_PATH,
    environ: Mapping[str, str] | None = None,
    backend_factory: Callable[[LLMConfigDTO], LLMBackend] | None = None,
    **load_kwargs: Any,
) -> CascadeInitResult:
    """Initialise CascadeAssistant sans planter si .env, modèle ou clé API manquent."""
    try:
        cfg = load_llm_config(env_path=env_path, environ=environ, **load_kwargs)
    except (ValueError, ValidationError, OSError) as exc:
        return CascadeInitResult(
            assistant=None,
            config=None,
            models=(),
            ready=False,
            reason=f"Configuration LLM absente ou invalide : {exc}",
        )

    key_ok, key_msg = has_provider_api_key(cfg, environ=environ, env_path=env_path)
    if not key_ok:
        return CascadeInitResult(
            assistant=None,
            config=cfg,
            models=cfg.models,
            ready=False,
            reason=key_msg,
        )

    try:
        configure_llm_file_logging(log_path)
        audit_logger = JsonlLLMAuditLogger(audit_path)
        backend = (
            backend_factory(cfg) if backend_factory is not None else LiteLLMBackend(cfg)
        )
        verifier = LLMRefusalVerifier(backend)
        assistant = CascadeAssistant(verifier=verifier, audit_logger=audit_logger)
    except Exception as exc:
        return CascadeInitResult(
            assistant=None,
            config=cfg,
            models=cfg.models,
            ready=False,
            reason=f"Échec d'initialisation du backend LLM : {exc}",
        )

    return CascadeInitResult(
        assistant=assistant,
        config=cfg,
        models=cfg.models,
        ready=True,
        reason="OK",
    )


__all__ = [
    "CascadeInitResult",
    "has_provider_api_key",
    "try_build_cascade_assistant",
]
