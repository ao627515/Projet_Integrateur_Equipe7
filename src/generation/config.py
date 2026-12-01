"""Chargement et validation de la configuration LLM depuis .env et l'environnement."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Sequence

from dotenv import dotenv_values, load_dotenv
from pydantic import SecretStr

from src.common.paths import PROJECT_ROOT
from src.generation.schemas import LLMConfigDTO, ReasoningEffortType, RoutingStrategyType


def _split_models(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part and part.strip())


def load_llm_config(
    env_path: Path | None = None,
    *,
    model: str | None = None,
    models: Sequence[str] | None = None,
    routing_strategy: RoutingStrategyType | None = None,
    reasoning_effort: ReasoningEffortType | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMConfigDTO:
    """Construit un LLMConfigDTO à partir de .env avec surcharges optionnelles."""
    if environ is not None:
        env_map: dict[str, str] = dict(environ)
    else:
        target_env = env_path if env_path is not None else (PROJECT_ROOT / ".env")
        env_map = dict(os.environ)
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=False)
            file_values = {
                k: v for k, v in dotenv_values(dotenv_path=target_env).items() if v is not None
            }
            if env_path is not None:
                env_map.update(file_values)
            else:
                for k, v in file_values.items():
                    env_map.setdefault(k, v)

    if models is not None:
        resolved_models = tuple(m.strip() for m in models if m and m.strip())
    elif model is not None:
        resolved_models = (model.strip(),) if model.strip() else ()
    else:
        resolved_models = _split_models(env_map.get("LLM_MODELS")) or _split_models(
            env_map.get("LLM_MODEL")
        )

    if not resolved_models:
        raise ValueError(
            "Aucun modèle LLM configuré : renseigner LLM_MODELS ou LLM_MODEL dans .env."
        )

    raw_strategy = (
        routing_strategy
        if routing_strategy is not None
        else env_map.get("LLM_ROUTING_STRATEGY", "").strip()
    )
    if not raw_strategy:
        strategy: RoutingStrategyType = "single" if len(resolved_models) == 1 else "fallback"
    else:
        strategy = raw_strategy  # type: ignore[assignment]

    raw_key = env_map.get("LLM_API_KEY", "").strip()
    api_key = SecretStr(raw_key) if raw_key else None
    raw_base = env_map.get("LLM_API_BASE", "").strip() or None

    temperature = float(env_map.get("LLM_TEMPERATURE", "0.0") or "0.0")
    timeout_s = float(env_map.get("LLM_TIMEOUT_S", "15.0") or "15.0")
    max_tokens = int(env_map.get("LLM_MAX_TOKENS", "600") or "600")
    call_delay_s = float(env_map.get("LLM_CALL_DELAY_S", "0.0") or "0.0")
    max_retries_429 = int(env_map.get("LLM_MAX_RETRIES_429", "0") or "0")
    retry_backoff_s = float(env_map.get("LLM_RETRY_BACKOFF_S", "2.0") or "2.0")
    raw_effort = (
        reasoning_effort
        if reasoning_effort is not None
        else env_map.get("LLM_REASONING_EFFORT", "").strip().lower()
    )
    resolved_effort: ReasoningEffortType | None = raw_effort or None  # type: ignore[assignment]

    return LLMConfigDTO(
        models=resolved_models,
        routing_strategy=strategy,
        temperature=temperature,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        call_delay_s=call_delay_s,
        max_retries_429=max_retries_429,
        retry_backoff_s=retry_backoff_s,
        reasoning_effort=resolved_effort,
        api_key=api_key,
        api_base=raw_base,
    )


__all__ = ["load_llm_config"]
