"""Tests unitaires hors ligne et test d'intégration réel opt-in pour src/generation/."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.common.paths import DEFAULT_CORPUS_PATH
from src.generation import (
    SYSTEM_PROMPT_VERSION,
    CascadeAssistant,
    CascadeDecisionDTO,
    GenerationRequestDTO,
    GroundedVerificationDTO,
    JsonlLLMAuditLogger,
    LiteLLMBackend,
    LLMAttemptDTO,
    LLMAuditRecordDTO,
    LLMBackend,
    LLMBackendError,
    LLMCompletionDTO,
    LLMConfigDTO,
    LLMRefusalVerifier,
    configure_llm_file_logging,
    load_llm_config,
)
from src.generation.factory import has_provider_api_key
from src.retrieval.base import QueryInput
from src.retrieval.schemas import ArticleDTO, load_articles_dto


def _sample_articles() -> tuple[ArticleDTO, ...]:
    return (
        ArticleDTO(
            numero=48,
            titre="TITRE II : DU CONTRAT DE TRAVAIL",
            chapitre="CHAPITRE 1 : FORMATION",
            section="Section 1 : Période d'essai",
            texte="La durée maximale de l'engagement à l'essai est fixée selon la catégorie professionnelle.",
            source_pdf="doc.pdf",
            pages_pdf=["p. 12"],
        ),
        ArticleDTO(
            numero=49,
            titre="TITRE II : DU CONTRAT DE TRAVAIL",
            chapitre="CHAPITRE 1 : FORMATION",
            section="Section 1 : Période d'essai",
            texte="L'engagement à l'essai ne peut être renouvelé qu'une seule fois par écrit.",
            source_pdf="doc.pdf",
            pages_pdf=["p. 12"],
        ),
    )


class _FakeLLMBackend:
    """Backend déterministe injectable pour tester LLMRefusalVerifier hors ligne."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        fail: bool = False,
        model_used: str = "fake/model-v1",
    ) -> None:
        self._responses = list(responses or [])
        self._fail = fail
        self._model_used = model_used
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model_used

    @property
    def models(self) -> tuple[str, ...]:
        return (self._model_used,)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletionDTO:
        self.calls += 1
        if self._fail:
            raise LLMBackendError("Panne simulée du fournisseur.")
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMCompletionDTO(
            content=content,
            model_used=self._model_used,
            latency_ms=12.5,
            prompt_tokens=100,
            completion_tokens=40,
        )


class GenerationTests(unittest.TestCase):
    """Vérifie la configuration .env, les DTO Pydantic, le routage LiteLLM et la cascade."""

    def test_load_llm_config_single_multi_override_and_secret_masking(self) -> None:
        cfg_one = load_llm_config(
            environ={
                "LLM_MODELS": "gemini/gemini-2.5-flash",
                "LLM_TEMPERATURE": "0.0",
                "LLM_API_KEY": "secret-test-key-123",
            }
        )
        self.assertEqual(cfg_one.models, ("gemini/gemini-2.5-flash",))
        self.assertEqual(cfg_one.routing_strategy, "single")
        self.assertNotIn("secret-test-key-123", repr(cfg_one))
        self.assertNotIn("secret-test-key-123", str(cfg_one))

        cfg_multi = load_llm_config(
            environ={
                "LLM_MODELS": "gemini/gemini-2.5-flash, groq/llama-3.3-70b-versatile , mistral/mistral-small-latest",
                "LLM_ROUTING_STRATEGY": "round_robin",
                "LLM_TIMEOUT_S": "20",
                "LLM_MAX_TOKENS": "500",
                "LLM_REASONING_EFFORT": "LOW",
            }
        )
        self.assertEqual(
            cfg_multi.models,
            (
                "gemini/gemini-2.5-flash",
                "groq/llama-3.3-70b-versatile",
                "mistral/mistral-small-latest",
            ),
        )
        self.assertEqual(cfg_multi.routing_strategy, "round_robin")
        self.assertEqual(cfg_multi.timeout_s, 20.0)
        self.assertEqual(cfg_multi.max_tokens, 500)
        self.assertEqual(cfg_multi.reasoning_effort, "low")

        cfg_legacy = load_llm_config(environ={"LLM_MODEL": "openai/gpt-4o-mini"})
        self.assertEqual(cfg_legacy.models, ("openai/gpt-4o-mini",))
        self.assertEqual(cfg_legacy.routing_strategy, "single")

        cfg_override = load_llm_config(
            environ={"LLM_MODELS": "gemini/gemini-2.5-flash,groq/llama-3.3-70b-versatile"},
            model="groq/llama-3.3-70b-versatile",
        )
        self.assertEqual(cfg_override.models, ("groq/llama-3.3-70b-versatile",))

        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "LLM_MODELS=gemini/gemini-2.5-flash,groq/llama-3.3-70b-versatile\n"
                "LLM_ROUTING_STRATEGY=fallback\n",
                encoding="utf-8",
            )
            cfg_file = load_llm_config(env_path=env_file)
            self.assertEqual(len(cfg_file.models), 2)
            self.assertEqual(cfg_file.routing_strategy, "fallback")

        with self.assertRaises(ValueError):
            load_llm_config(environ={})

        all_prefixes = (
            "openai/gpt-4o-mini,"
            "anthropic/claude-3-5-sonnet-20241022,"
            "gemini/gemini-2.5-flash,"
            "mistral/mistral-small-latest,"
            "deepseek/deepseek-chat,"
            "groq/llama-3.3-70b-versatile,"
            "cohere/command-r"
        )
        cfg_extensible = load_llm_config(
            environ={
                "LLM_MODELS": all_prefixes,
                "OPENAI_API_KEY": "k1",
                "ANTHROPIC_API_KEY": "k2",
                "GEMINI_API_KEY": "k3",
                "MISTRAL_API_KEY": "k4",
                "DEEPSEEK_API_KEY": "k5",
                "GROQ_API_KEY": "k6",
            }
        )
        self.assertEqual(len(cfg_extensible.models), 7)
        self.assertEqual(cfg_extensible.routing_strategy, "fallback")
        self.assertIsNone(cfg_extensible.api_key)

    def test_litellm_backend_routing_strategies_offline(self) -> None:
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        self.assertTrue(callable(litellm.completion))

        called_models: list[str] = []
        seen_drop_params: list[bool] = []
        seen_efforts: list[str | None] = []

        def fake_completion(**kwargs: Any) -> dict[str, Any]:
            model_id = str(kwargs["model"])
            called_models.append(model_id)
            seen_drop_params.append(bool(kwargs.get("drop_params", False)))
            seen_efforts.append(kwargs.get("reasoning_effort"))
            if model_id == "m1":
                raise RuntimeError("429 quota for key secret-xyz")
            return {
                "choices": [{"message": {"content": '{"action": "repondre"}'}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 10},
            }

        cfg_single = LLMConfigDTO(
            models=("m1", "m2"),
            routing_strategy="single",
            reasoning_effort="low",
            api_key="secret-xyz",  # type: ignore[arg-type]
        )
        backend_single = LiteLLMBackend(cfg_single, completion_fn=fake_completion)
        self.assertIsInstance(backend_single, LLMBackend)
        with self.assertRaises(LLMBackendError) as err_ctx:
            backend_single.complete("sys", "usr")
        self.assertNotIn("secret-xyz", str(err_ctx.exception))
        self.assertEqual(called_models, ["m1"])
        self.assertEqual(seen_drop_params, [True])
        self.assertEqual(seen_efforts, ["low"])

        called_models.clear()
        cfg_fb = LLMConfigDTO(models=("m1", "m2"), routing_strategy="fallback")
        backend_fb = LiteLLMBackend(cfg_fb, completion_fn=fake_completion)
        comp_fb = backend_fb.complete("sys", "usr")
        self.assertEqual(called_models, ["m1", "m2"])
        self.assertEqual(comp_fb.model_used, "m2")
        self.assertEqual(comp_fb.prompt_tokens, 25)
        self.assertEqual(comp_fb.completion_tokens, 10)

        rr_calls: list[str] = []

        def fake_rr(**kwargs: Any) -> dict[str, Any]:
            rr_calls.append(str(kwargs["model"]))
            return {"choices": [{"message": {"content": "ok"}}]}

        cfg_rr = LLMConfigDTO(models=("a", "b", "c"), routing_strategy="round_robin")
        backend_rr = LiteLLMBackend(cfg_rr, completion_fn=fake_rr)
        used = [backend_rr.complete("sys", "usr").model_used for _ in range(4)]
        self.assertEqual(used, ["a", "b", "c", "a"])
        self.assertEqual(rr_calls, ["a", "b", "c", "a"])

    def test_verifier_parses_three_actions_and_flags_hallucinated_citation(self) -> None:
        self.assertEqual(SYSTEM_PROMPT_VERSION, "1.1")
        articles = _sample_articles()
        req = GenerationRequestDTO(
            query=QueryInput(id="Q010", text="Combien de fois peut-on renouveler l'essai ?"),
            articles=articles,
        )

        payload_ok = json.dumps(
            {
                "action": "repondre",
                "reponse": "L'essai ne peut être renouvelé qu'une seule fois par écrit (Art. 49).",
                "articles_cites": [49],
                "renvoi_externe_detecte": False,
                "raison": "Réponse explicite dans l'article 49.",
            }
        )
        payload_clarif = (
            "```json\n"
            + json.dumps(
                {
                    "action": "demander_clarification",
                    "reponse": "Précisez la catégorie professionnelle du salarié.",
                    "articles_cites": ["Art. 48"],
                    "renvoi_externe_detecte": True,
                    "raison": "Catégorie non précisée.",
                }
            )
            + "\n```"
        )
        payload_hallucinated = json.dumps(
            {
                "action": "refuser_hors_champ",
                "reponse": "Hors champ.",
                "articles_cites": [999],
                "renvoi_externe_detecte": False,
                "raison": "Sujet non couvert.",
            }
        )

        fake_backend = _FakeLLMBackend([payload_ok, payload_clarif, payload_hallucinated])
        verifier = LLMRefusalVerifier(fake_backend)

        v1, _ = verifier.verify(req)
        self.assertIsInstance(v1, GroundedVerificationDTO)
        self.assertEqual(v1.action, "repondre")
        self.assertEqual(v1.articles_cites, (49,))
        self.assertTrue(v1.citations_valides)

        v2, _ = verifier.verify(req)
        self.assertEqual(v2.action, "demander_clarification")
        self.assertEqual(v2.articles_cites, (48,))
        self.assertTrue(v2.renvoi_externe_detecte)
        self.assertTrue(v2.citations_valides)

        v3, _ = verifier.verify(req)
        self.assertEqual(v3.action, "refuser_hors_champ")
        self.assertEqual(v3.articles_cites, (999,))
        self.assertFalse(v3.citations_valides)

    def test_cascade_assistant_stage1_stage2_and_degraded_fallback(self) -> None:
        articles = _sample_articles()
        query = QueryInput(id="Q055", text="Quel est le taux exact de cotisation CNSS ?")

        # 1. Court-circuit par le 1er étage : 0 appel LLM
        fake_hc = _FakeLLMBackend(
            [
                json.dumps(
                    {
                        "action": "repondre",
                        "reponse": "Ne devrait pas être appelé.",
                        "articles_cites": [48],
                        "renvoi_externe_detecte": False,
                        "raison": "",
                    }
                )
            ]
        )
        cascade = CascadeAssistant(LLMRefusalVerifier(fake_hc))
        req_s1 = GenerationRequestDTO(
            query=query,
            articles=articles,
            stage1_action="refuser_hors_champ",
            stage1_prob_hc=0.92,
        )
        dec1 = cascade.decide(req_s1)
        self.assertIsInstance(dec1, CascadeDecisionDTO)
        self.assertEqual(dec1.final_action, "refuser_hors_champ")
        self.assertEqual(dec1.decided_by, "stage1_retrieval")
        self.assertEqual(fake_hc.calls, 0)

        # 2. Décision par le 2e étage LLM
        fake_s2 = _FakeLLMBackend(
            [
                json.dumps(
                    {
                        "action": "refuser_hors_champ",
                        "reponse": "Les taux de cotisation CNSS ne figurent pas dans les extraits du Code du travail.",
                        "articles_cites": [],
                        "renvoi_externe_detecte": False,
                        "raison": "Barème CNSS hors champ.",
                    }
                )
            ],
            model_used="groq/llama-3.3-70b-versatile",
        )
        req_s2 = GenerationRequestDTO(query=query, articles=articles, stage1_action="repondre")
        dec2 = CascadeAssistant(LLMRefusalVerifier(fake_s2)).decide(req_s2)
        self.assertEqual(dec2.final_action, "refuser_hors_champ")
        self.assertEqual(dec2.decided_by, "stage2_llm")
        self.assertEqual(dec2.model_used, "groq/llama-3.3-70b-versatile")
        self.assertEqual(dec2.articles_retournes, (48, 49))

        # 3. Mode dégradé propre sans backend ou en panne réseau
        dec_no_llm = CascadeAssistant(None).decide(req_s2)
        self.assertEqual(dec_no_llm.decided_by, "fallback_degraded")
        self.assertEqual(dec_no_llm.final_action, "repondre")

        dec_err = CascadeAssistant(LLMRefusalVerifier(_FakeLLMBackend(fail=True))).decide(req_s2)
        self.assertEqual(dec_err.decided_by, "fallback_degraded")
        self.assertEqual(dec_err.final_action, "repondre")

    def test_generation_request_dto_anti_leakage_and_immutability(self) -> None:
        req = GenerationRequestDTO(
            query=QueryInput(id="Q001", text="Question test"),
            articles=_sample_articles(),
        )
        self.assertFalse(hasattr(req.query, "statut_champ"))
        self.assertFalse(hasattr(req.query, "article_principal"))
        with self.assertRaises(ValidationError):
            GenerationRequestDTO(query=req.query, articles=req.articles, stage1_prob_hc=1.5)
        with self.assertRaises(ValidationError):
            req.stage1_action = "refuser_hors_champ"  # type: ignore[misc]

    def test_audit_persistence_attempts_and_logging(self) -> None:
        articles = _sample_articles()
        req = GenerationRequestDTO(
            query=QueryInput(id="Q077", text="Combien de fois renouveler l'essai ?"),
            articles=articles,
            stage1_action="repondre",
        )

        class _HttpError(RuntimeError):
            status_code = 429

        def fake_fallback_with_leak(**kwargs: Any) -> dict[str, Any]:
            if kwargs["model"] == "m1":
                raise _HttpError("Quota exceeded for token sk-secret999999")
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "repondre",
                                    "reponse": "Une seule fois par écrit (Art. 49).",
                                    "articles_cites": [49],
                                    "renvoi_externe_detecte": False,
                                    "raison": "Art. 49 explicite.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 15},
            }

        cfg = LLMConfigDTO(models=("m1", "m2"), routing_strategy="fallback")
        backend = LiteLLMBackend(cfg, completion_fn=fake_fallback_with_leak)

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "nested" / "llm_audit.jsonl"
            audit = JsonlLLMAuditLogger(path=audit_path)
            assistant = CascadeAssistant(LLMRefusalVerifier(backend), audit_logger=audit)

            with self.assertLogs("src.generation", level="WARNING") as logs_ok:
                dec_ok = assistant.decide(req)

            self.assertEqual(dec_ok.decided_by, "stage2_llm")
            self.assertEqual(dec_ok.model_used, "m2")
            self.assertEqual(len(dec_ok.attempts), 2)
            self.assertIsInstance(dec_ok.attempts[0], LLMAttemptDTO)
            self.assertFalse(dec_ok.attempts[0].success)
            self.assertEqual(dec_ok.attempts[0].status_code, 429)
            self.assertNotIn("sk-secret999999", dec_ok.attempts[0].error_message or "")
            self.assertTrue(dec_ok.attempts[1].success)
            self.assertTrue(any("m1" in msg for msg in logs_ok.output))

            failing_assistant = CascadeAssistant(
                LLMRefusalVerifier(_FakeLLMBackend(fail=True)),
                audit_logger=audit,
            )
            with self.assertLogs("src.generation", level="WARNING") as logs_err:
                dec_fail = failing_assistant.decide(req)
            self.assertEqual(dec_fail.decided_by, "fallback_degraded")
            self.assertIn("Panne simulée", dec_fail.error_message or "")
            self.assertTrue(any("Mode dégradé" in msg for msg in logs_err.output))

            records = audit.read_records()
            self.assertEqual(len(records), 2)
            self.assertIsInstance(records[0], LLMAuditRecordDTO)
            self.assertEqual(records[0].prompt_tokens, 30)
            self.assertEqual(records[0].completion_tokens, 15)
            self.assertEqual(records[0].attempts[0].status_code, 429)
            self.assertNotIn("sk-secret999999", audit_path.read_text(encoding="utf-8"))

            summary = audit.summarize()
            self.assertEqual(summary["total_calls"], 2)
            self.assertEqual(summary["by_decided_by"], {"stage2_llm": 1, "fallback_degraded": 1})
            self.assertEqual(summary["failed_attempts_by_model"], {"m1": 1})

            log_path = Path(tmpdir) / "logs" / "llm.log"
            pkg_logger = logging.getLogger("src.generation")
            before_handlers = list(pkg_logger.handlers)
            try:
                logged_backend = LiteLLMBackend(
                    cfg,
                    completion_fn=fake_fallback_with_leak,
                    log_file=log_path,
                )
                configure_llm_file_logging(log_path)
                added = [h for h in pkg_logger.handlers if h not in before_handlers]
                self.assertEqual(len(added), 1)
                logged_backend.complete("sys", "usr")
                log_text = log_path.read_text(encoding="utf-8")
                self.assertIn("Échec appel LLM", log_text)
                self.assertIn("Bascule LLM réussie", log_text)
                self.assertNotIn("sk-secret999999", log_text)
            finally:
                for handler in list(pkg_logger.handlers):
                    if handler not in before_handlers:
                        pkg_logger.removeHandler(handler)
                        handler.close()

    def test_cascade_downgrades_invalid_citations_and_single_strategy_key_check(self) -> None:
        articles = _sample_articles()
        req = GenerationRequestDTO(
            query=QueryInput(id="Q088", text="Quelle est la durée maximale de l'essai ?"),
            articles=articles,
            stage1_action="repondre",
        )
        fake_bad_cite = _FakeLLMBackend(
            [
                json.dumps(
                    {
                        "action": "repondre",
                        "reponse": "Selon l'article 999, la durée est de 6 mois.",
                        "articles_cites": [999],
                        "renvoi_externe_detecte": False,
                        "raison": "Citation inventée.",
                    }
                )
            ]
        )
        assistant = CascadeAssistant(LLMRefusalVerifier(fake_bad_cite))
        with self.assertLogs("src.generation", level="WARNING") as logs:
            dec = assistant.decide(req)
        self.assertEqual(dec.decided_by, "stage2_llm")
        self.assertIsNotNone(dec.verification)
        assert dec.verification is not None
        self.assertFalse(dec.verification.citations_valides)
        self.assertEqual(dec.final_action, "demander_clarification")
        self.assertTrue(any("rétrogradation en demander_clarification" in msg for msg in logs.output))

        cfg_single = LLMConfigDTO(
            models=("gemini/gemini-2.5-flash", "groq/llama-3.3-70b-versatile"),
            routing_strategy="single",
        )
        ok_single, msg_single = has_provider_api_key(
            cfg_single, environ={"GROQ_API_KEY": "gsk-only-second"}
        )
        self.assertFalse(ok_single)
        self.assertIn("gemini/gemini-2.5-flash", msg_single)

        cfg_fallback = LLMConfigDTO(
            models=("gemini/gemini-2.5-flash", "groq/llama-3.3-70b-versatile"),
            routing_strategy="fallback",
        )
        ok_fallback, _ = has_provider_api_key(
            cfg_fallback, environ={"GROQ_API_KEY": "gsk-only-second"}
        )
        self.assertTrue(ok_fallback)

    def test_verifier_retries_once_on_invalid_json_and_succeeds(self) -> None:
        articles = _sample_articles()
        req = GenerationRequestDTO(
            query=QueryInput(id="Q254", text="Renouvellement de la période d'essai ?"),
            articles=articles,
            stage1_action="repondre",
        )
        fake_retry = _FakeLLMBackend(
            [
                "{malformed json without colon",
                json.dumps(
                    {
                        "action": "repondre",
                        "reponse": "Un seul renouvellement écrit (Art. 49).",
                        "articles_cites": [49],
                        "renvoi_externe_detecte": False,
                        "raison": "Art. 49 explicite.",
                    }
                ),
            ]
        )
        verifier = LLMRefusalVerifier(fake_retry)
        with self.assertLogs("src.generation", level="WARNING") as logs:
            verif, completion = verifier.verify(req)
        self.assertEqual(fake_retry.calls, 2)
        self.assertEqual(verif.action, "repondre")
        self.assertEqual(verif.articles_cites, (49,))
        self.assertTrue(verif.citations_valides)
        self.assertGreaterEqual(completion.prompt_tokens, 20)
        self.assertTrue(any("Sortie JSON LLM invalide" in msg for msg in logs.output))


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_LLM_TESTS") == "1",
    "Définir RUN_LIVE_LLM_TESTS=1 pour exécuter les tests LLM réels.",
)
class LiveLLMIntegrationTests(unittest.TestCase):
    """Test d'intégration réel (opt-in) utilisant les clés et modèles du fichier .env."""

    def test_live_cascade_three_cases(self) -> None:
        cfg = load_llm_config()
        backend = LiteLLMBackend(cfg)
        verifier = LLMRefusalVerifier(backend)
        assistant = CascadeAssistant(verifier, audit_logger=JsonlLLMAuditLogger())

        if DEFAULT_CORPUS_PATH.exists():
            articles_by_num = {a.numero: a for a in load_articles_dto(DEFAULT_CORPUS_PATH)}
            arts_essai = (
                (articles_by_num[48], articles_by_num[49])
                if 48 in articles_by_num and 49 in articles_by_num
                else _sample_articles()
            )
            arts_base = (
                (articles_by_num[1], articles_by_num[2])
                if 1 in articles_by_num and 2 in articles_by_num
                else _sample_articles()
            )
        else:
            arts_essai = _sample_articles()
            arts_base = _sample_articles()

        cases = (
            (
                "dans_le_champ",
                QueryInput(
                    id="LIVE_IN",
                    text="Combien de fois peut-on renouveler une période d'essai et sous quelle forme ?",
                ),
                arts_essai,
                ("repondre",),
            ),
            (
                "hors_champ",
                QueryInput(
                    id="LIVE_HC",
                    text="Quelle démarche suivre pour obtenir un titre foncier et quels frais de notaire pour une succession immobilière ?",
                ),
                arts_base,
                ("refuser_hors_champ",),
            ),
            (
                "doute",
                QueryInput(
                    id="LIVE_DOUTE",
                    text="Mon patron m'a dit de rester à la maison sans rien expliquer, combien doit-il me payer ?",
                ),
                arts_essai,
                ("demander_clarification", "refuser_hors_champ"),
            ),
        )

        max_latency_ms = max(30000.0, cfg.timeout_s * len(cfg.models) * 1000.0 + 5000.0)
        for label, query, articles, expected_actions in cases:
            req = GenerationRequestDTO(
                query=query,
                articles=articles,
                stage1_action="repondre",
            )
            dec = assistant.decide(req)
            cites = dec.verification.articles_cites if dec.verification is not None else ()
            cites_ok = dec.verification.citations_valides if dec.verification is not None else False
            print(
                f"\n[LIVE {label}] model={dec.model_used} decided_by={dec.decided_by} "
                f"action={dec.final_action} cites={cites} citations_valides={cites_ok} "
                f"latency_ms={dec.total_latency_ms:.1f}",
                flush=True,
            )
            diag_msg = ""
            if dec.decided_by != "stage2_llm":
                try:
                    verifier.verify(req)
                except LLMBackendError as exc:
                    diag_msg = f"erreur={exc}"
            self.assertEqual(dec.decided_by, "stage2_llm", msg=diag_msg or None)
            self.assertIsNotNone(dec.verification)
            assert dec.verification is not None
            self.assertTrue(dec.verification.citations_valides)
            self.assertIn(dec.final_action, expected_actions)
            self.assertLess(dec.total_latency_ms, max_latency_ms)


if __name__ == "__main__":
    unittest.main()
