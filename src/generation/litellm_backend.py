"""Client LiteLLM multi-modèles (single, fallback, round_robin)."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from src.common.paths import DEFAULT_LLM_LOG_PATH
from src.generation.audit import configure_llm_file_logging
from src.generation.base import LLMBackendError
from src.generation.schemas import LLMAttemptDTO, LLMCompletionDTO, LLMConfigDTO

logger = logging.getLogger(__name__)
_KEY_PATTERN = re.compile(r"\b(?:sk-|AIza|gsk_|hf_)[A-Za-z0-9_-]{6,}")


def _extract_choice_content(response: Any) -> str:
    choices = response["choices"] if isinstance(response, Mapping) else getattr(response, "choices", None)
    if not choices:
        raise ValueError("Réponse LLM sans champ 'choices'.")
    first = choices[0]
    message = first["message"] if isinstance(first, Mapping) else getattr(first, "message", None)
    if message is None:
        raise ValueError("Réponse LLM sans champ 'message'.")
    content = message["content"] if isinstance(message, Mapping) else getattr(message, "content", None)
    if content is None:
        return ""
    return str(content)


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = response.get("usage") if isinstance(response, Mapping) else getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    prompt_tok = (
        usage.get("prompt_tokens", 0)
        if isinstance(usage, Mapping)
        else getattr(usage, "prompt_tokens", 0)
    )
    comp_tok = (
        usage.get("completion_tokens", 0)
        if isinstance(usage, Mapping)
        else getattr(usage, "completion_tokens", 0)
    )
    return int(prompt_tok or 0), int(comp_tok or 0)


def _sanitize_error_snippet(exc: Exception, secret: str | None = None) -> tuple[int | None, str]:
    raw_status = getattr(exc, "status_code", None)
    status_code = raw_status if isinstance(raw_status, int) else None
    raw = " ".join(str(exc).split())
    if secret:
        raw = raw.replace(secret, "***")
    raw = _KEY_PATTERN.sub("***", raw)
    snippet = raw[:200] + ("..." if len(raw) > 200 else "")
    return status_code, snippet


def _format_safe_error(model_id: str, exc: Exception, secret: str | None = None) -> str:
    status_code, snippet = _sanitize_error_snippet(exc, secret=secret)
    prefix = f"{model_id}: {type(exc).__name__}"
    if status_code is not None:
        prefix += f" (HTTP {status_code})"
    return f"{prefix} - {snippet}" if snippet else prefix


def _is_rate_limit_error(exc: Exception, status_code: int | None) -> bool:
    if status_code in (429, 503, 529):
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "too many requests" in msg
        or "overloaded" in msg
        or "service unavailable" in msg
    )


class LiteLLMBackend:
    """Implémentation de LLMBackend adossée à LiteLLM avec routage single, fallback ou round_robin."""

    def __init__(
        self,
        config: LLMConfigDTO,
        completion_fn: Callable[..., Any] | None = None,
        *,
        log_file: Path | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._completion_fn = completion_fn
        self._sleep_fn = sleep_fn
        self._rr_index = 0
        if log_file is not None:
            configure_llm_file_logging(log_file)
        elif completion_fn is None:
            configure_llm_file_logging(DEFAULT_LLM_LOG_PATH)

    @property
    def config(self) -> LLMConfigDTO:
        return self._config

    @property
    def model_name(self) -> str:
        return self._config.models[0]

    @property
    def models(self) -> tuple[str, ...]:
        return self._config.models

    def _get_completion_fn(self) -> Callable[..., Any]:
        if self._completion_fn is not None:
            return self._completion_fn
        import litellm

        litellm.drop_params = True
        return litellm.completion

    def _ordered_models(self) -> tuple[str, ...]:
        models = self._config.models
        if self._config.routing_strategy == "single":
            return (models[0],)
        if self._config.routing_strategy == "round_robin" and len(models) > 1:
            start = self._rr_index % len(models)
            self._rr_index = (start + 1) % len(models)
            return models[start:] + models[:start]
        return models

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletionDTO:
        """Appelle LiteLLM selon la stratégie configurée et retourne un LLMCompletionDTO."""
        fn = self._get_completion_fn()
        ordered = self._ordered_models()
        temp = self._config.temperature if temperature is None else float(temperature)
        tok_limit = self._config.max_tokens if max_tokens is None else int(max_tokens)

        errors: list[str] = []
        attempts: list[LLMAttemptDTO] = []
        secret = self._config.api_key.get_secret_value() if self._config.api_key else None

        for model_id in ordered:
            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temp,
                "max_tokens": tok_limit,
                "timeout": self._config.timeout_s,
                "drop_params": True,
            }
            if secret is not None:
                kwargs["api_key"] = secret
            if self._config.api_base is not None:
                kwargs["api_base"] = self._config.api_base
            if self._config.reasoning_effort is not None:
                kwargs["reasoning_effort"] = self._config.reasoning_effort
            if response_format is not None:
                kwargs["response_format"] = response_format

            max_attempts = 1 + max(0, int(self._config.max_retries_429))
            for retry_idx in range(max_attempts):
                t0 = time.perf_counter()
                try:
                    resp = fn(**kwargs)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    content = _extract_choice_content(resp)
                    prompt_tok, comp_tok = _extract_usage(resp)
                    attempts.append(
                        LLMAttemptDTO(model=model_id, success=True, latency_ms=latency_ms)
                    )
                    if len(attempts) > 1:
                        logger.info(
                            "Bascule LLM réussie sur %s après %d échec(s).",
                            model_id,
                            len(attempts) - 1,
                        )
                    return LLMCompletionDTO(
                        content=content,
                        model_used=model_id,
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tok,
                        completion_tokens=comp_tok,
                        attempts=tuple(attempts),
                    )
                except Exception as exc:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    status_code, snippet = _sanitize_error_snippet(exc, secret=secret)
                    formatted = _format_safe_error(model_id, exc, secret=secret)
                    errors.append(formatted)
                    attempts.append(
                        LLMAttemptDTO(
                            model=model_id,
                            success=False,
                            latency_ms=latency_ms,
                            error_type=type(exc).__name__,
                            status_code=status_code,
                            error_message=snippet or None,
                        )
                    )
                    logger.warning("Échec appel LLM (%s, %.1f ms)", formatted, latency_ms)
                    if (
                        retry_idx + 1 < max_attempts
                        and _is_rate_limit_error(exc, status_code)
                    ):
                        wait_s = float(self._config.retry_backoff_s) * (2**retry_idx)
                        if wait_s > 0.0:
                            self._sleep_fn(wait_s)
                        continue
                    break

        full_error = (
            f"Échec de tous les modèles LLM ({self._config.routing_strategy}) : "
            + " ; ".join(errors)
        )
        logger.error(full_error)
        raise LLMBackendError(full_error, attempts=tuple(attempts))


__all__ = ["LiteLLMBackend"]
