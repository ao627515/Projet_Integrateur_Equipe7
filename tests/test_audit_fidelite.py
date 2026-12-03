"""Tests unitaires hors ligne pour l'audit manuel de fidélité (src/evaluation/audit_fidelite.py)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from src.common.paths import DEFAULT_TEST_PATH
from src.evaluation.audit_fidelite import (
    AuditCandidate,
    AuditFideliteConfig,
    AuditGenerationError,
    CustomJsonSource,
    FidelityAuditCache,
    FidelityAuditRunner,
    assign_review_flags,
    select_stratified_sample,
)
from src.evaluation.audit_html import export_audit_html
from src.generation.schemas import CascadeDecisionDTO, GenerationRequestDTO, GroundedVerificationDTO
from src.retrieval.base import QueryInput
from src.retrieval.schemas import ArticleDTO


def _make_articles() -> dict[int, ArticleDTO]:
    return {
        i: ArticleDTO(
            numero=i,
            titre=f"Titre {i}",
            chapitre=f"Chapitre {i}",
            section=f"Section {i}",
            texte=f"Texte officiel de l'article {i}.",
            source_pdf="decret_2026.pdf",
            pages_pdf=["1"],
        )
        for i in range(1, 10)
    }


def _make_pool(n_total: int = 45) -> list[AuditCandidate]:
    pool: list[AuditCandidate] = []
    for i in range(1, n_total + 1):
        is_renvoi = i <= 8
        is_multi = (i % 2 == 0)
        origine = "aveugle" if i <= 36 else "equipe"
        pool.append(
            AuditCandidate(
                split="validation",
                qid=f"Q{i:03d}",
                question=f"Question juridique {i} ?",
                origine=origine,
                strate="dans_le_champ__renvoi" if is_renvoi else "dans_le_champ__sans_renvoi",
                type_question="multi_articles" if is_multi else "factuelle_simple",
                renvoi_externe="oui" if is_renvoi else "non",
                famille_id=f"FAM_{(i - 1) // 2:02d}" if i > 10 else f"FAM_U_{i:02d}",
                article_principal=1,
                articles_complementaires=(2, 3) if is_multi else (),
                top5_numeros=(1, 2, 3, 4, 5),
                stage1_action="repondre",
                stage1_prob_hc=0.1,
                final_action="repondre",
            )
        )
    return pool


class _FakeAssistant:
    def __init__(self, *, fail_on_qid: str | None = None) -> None:
        self.calls: list[str] = []
        self.fail_on_qid = fail_on_qid

    def decide(self, request: GenerationRequestDTO) -> CascadeDecisionDTO:
        qid = request.query.id
        self.calls.append(qid)
        if request.stage1_action == "refuser_hors_champ":
            return CascadeDecisionDTO(
                question_id=qid,
                final_action="refuser_hors_champ",
                decided_by="stage1_retrieval",
                articles_retournes=tuple(a.numero for a in request.articles),
                total_latency_ms=12.0,
            )
        if self.fail_on_qid == qid:
            return CascadeDecisionDTO(
                question_id=qid,
                final_action=request.stage1_action,
                decided_by="fallback_degraded",
                articles_retournes=tuple(a.numero for a in request.articles),
                total_latency_ms=50.0,
                error_message="Timeout simulé",
            )
        verif = GroundedVerificationDTO(
            action="repondre",
            reponse=f"Réponse synthétique pour {qid} selon l'article 1.",
            articles_cites=(1,),
            renvoi_externe_detecte=False,
            raison="Conforme aux extraits",
            citations_valides=True,
        )
        return CascadeDecisionDTO(
            question_id=qid,
            final_action="repondre",
            decided_by="stage2_llm",
            articles_retournes=tuple(a.numero for a in request.articles),
            verification=verif,
            model_used="fake/haiku-test",
            total_latency_ms=120.0,
        )


@dataclass(frozen=True)
class _FakeRetrievalResult:
    top5_numeros: tuple[int, ...]
    stage1_action: str
    stage1_prob_hc: float
    stage1_tau_refus: float
    retrieval_latency_ms: float


class _FakeRetrievalPipeline:
    def __init__(self, refuse_qid: str | None = None) -> None:
        self.refuse_qid = refuse_qid
        self.calls: list[str] = []

    def evaluate_query(self, query_input: QueryInput, articles_by_num: dict[int, ArticleDTO]) -> _FakeRetrievalResult:
        self.calls.append(query_input.id)
        if self.refuse_qid == query_input.id:
            return _FakeRetrievalResult((1, 2), "refuser_hors_champ", 0.92, 0.70, 25.0)
        return _FakeRetrievalResult((1, 2, 3), "repondre", 0.12, 0.70, 35.0)


class AuditFideliteTests(unittest.TestCase):
    def test_stratified_sample_and_review_flags(self) -> None:
        pool = _make_pool(45)
        sample = select_stratified_sample(pool, n=30, seed=42)
        self.assertEqual(len(sample), 30)
        self.assertGreaterEqual(sum(1 for c in sample if c.is_renvoi), 6)
        self.assertGreater(sum(1 for c in sample if c.origine == "aveugle"), 15)
        self.assertGreaterEqual(sum(1 for c in sample if c.is_multi_articles), 10)

        double_ids, juriste_ids = assign_review_flags(sample)
        self.assertEqual(len(double_ids), 10)
        self.assertEqual(len(juriste_ids), 10)

    def test_custom_json_source_blocks_test_dataset_and_loads_minimal_questions(self) -> None:
        with self.assertRaises(PermissionError):
            CustomJsonSource(DEFAULT_TEST_PATH).load()

        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "vraies_questions.json"
            custom_path.write_text(
                json.dumps(
                    [
                        {"question": "Combien de jours de congés payés par mois ?"},
                        {"id": "B7_02", "question": "Quel est le préavis en CDI ?", "origine": "aveugle"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            items = CustomJsonSource(custom_path).load()
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0].qid, "Q001")
            self.assertIsNone(items[0].article_principal)
            self.assertTrue(items[0].needs_retrieval)
            self.assertEqual(items[1].qid, "B7_02")

    def test_cache_invalidates_on_prompt_version_or_model_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.jsonl"
            c1 = FidelityAuditCache(cache_path, prompt_version="1.1", expected_models=("fake/m1",))
            c1.put(
                {
                    "id": "Q001",
                    "prompt_version": "1.1",
                    "modele_llm": "fake/m1",
                    "decided_by": "stage2_llm",
                    "reponse_llm": "OK v1.1",
                }
            )
            c1.put(
                {
                    "id": "Q002",
                    "prompt_version": "1.1",
                    "modele_llm": "fake/m1",
                    "decided_by": "fallback_degraded",
                    "reponse_llm": "",
                }
            )
            self.assertIsNotNone(c1.get("Q001"))
            self.assertIsNone(c1.get("Q002"))

            c_prompt_changed = FidelityAuditCache(cache_path, prompt_version="1.2", expected_models=("fake/m1",))
            self.assertIsNone(c_prompt_changed.get("Q001"))

            c_model_changed = FidelityAuditCache(cache_path, prompt_version="1.1", expected_models=("fake/m2",))
            self.assertIsNone(c_model_changed.get("Q001"))

            c_same = FidelityAuditCache(cache_path, prompt_version="1.1", expected_models=("fake/m1",))
            self.assertIsNotNone(c_same.get("Q001"))

    def test_runner_exports_atomic_csv_uses_cache_and_recovers_after_error(self) -> None:
        articles = _make_articles()
        pool = _make_pool(6)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_json = tmp / "mini.json"
            src_json.write_text(
                json.dumps(
                    [
                        {
                            "id": c.qid,
                            "question": c.question,
                            "origine": c.origine,
                            "strate": c.strate,
                            "type_question": c.type_question,
                            "renvoi_externe": c.renvoi_externe,
                            "article_principal": c.article_principal,
                        }
                        for c in pool
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            source = CustomJsonSource(src_json)
            out_csv = tmp / "out.csv"

            cfg = AuditFideliteConfig(
                scratch_dir=tmp / "scratch",
                reports_dir=tmp,
                prompt_version="1.1",
                expected_models=("fake/haiku-test",),
                show_progress=False,
            )

            # 1. Échec simulé sur Q003 : les 2 premières réponses doivent rester en cache
            failing_assistant = _FakeAssistant(fail_on_qid="Q003")
            runner_fail = FidelityAuditRunner(
                cfg,
                articles,
                assistant=failing_assistant,
                retrieval_pipeline=_FakeRetrievalPipeline(),
            )
            with self.assertRaises(AuditGenerationError) as ctx:
                runner_fail.run(source, out_csv, stratify=False)
            self.assertEqual(ctx.exception.question_id, "Q003")
            self.assertEqual(ctx.exception.n_cached, 2)
            self.assertFalse(out_csv.exists())

            # 2. Reprise avec assistant sain : ne rappelle que Q003..Q006 (4 appels live + 2 cache)
            ok_assistant = _FakeAssistant()
            runner_ok = FidelityAuditRunner(
                cfg,
                articles,
                assistant=ok_assistant,
                retrieval_pipeline=_FakeRetrievalPipeline(refuse_qid="Q005"),
            )
            summary = runner_ok.run(source, out_csv, stratify=False)
            self.assertEqual(summary.total, 6)
            self.assertEqual(summary.from_cache, 2)
            self.assertEqual(summary.live_calls, 4)
            self.assertEqual(ok_assistant.calls, ["Q003", "Q004", "Q005", "Q006"])
            self.assertTrue(out_csv.exists())

            with out_csv.open(encoding="utf-8-sig") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["prompt_version"], "1.1")
            self.assertEqual(rows[4]["decided_by"], "stage1_retrieval")
            self.assertEqual(rows[4]["action_llm"], "refuser_hors_champ")

            # 3. Re-exécution complète : 100 % cache (0 appel live)
            re_assistant = _FakeAssistant()
            summary2 = FidelityAuditRunner(
                cfg,
                articles,
                assistant=re_assistant,
                retrieval_pipeline=_FakeRetrievalPipeline(),
            ).run(source, out_csv, stratify=False)
            self.assertEqual(summary2.from_cache, 6)
            self.assertEqual(summary2.live_calls, 0)
            self.assertEqual(re_assistant.calls, [])

            # 4. Mode dégradé autorisé explicite sans assistant
            cfg_deg = AuditFideliteConfig(
                scratch_dir=tmp / "scratch",
                reports_dir=tmp,
                use_cache=False,
                allow_degraded=True,
                show_progress=False,
            )
            summary_deg = FidelityAuditRunner(
                cfg_deg,
                articles,
                assistant=None,
                retrieval_pipeline=_FakeRetrievalPipeline(),
            ).run(source, tmp / "deg.csv", stratify=False)
            self.assertEqual(summary_deg.degraded_count, 6)

    def test_export_audit_html_generates_self_contained_interface(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "sample_audit.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=["id", "question", "reponse_llm", "extraits_articles_attendus", "double_annotation", "relecture_juriste"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "id": "Q001",
                        "question": "Quel est le délai </script> ?",
                        "reponse_llm": "Le délai est de 72 heures.",
                        "extraits_articles_attendus": "[Art. 185] Soixante-douze heures.",
                        "double_annotation": "oui",
                        "relecture_juriste": "non",
                    }
                )
            html_out = export_audit_html(
                csv_path,
                system_prompt="PROMPT TEST PERSONNALISE",
                prompt_version="9.9",
            )
            self.assertTrue(html_out.exists())
            content = html_out.read_text(encoding="utf-8")
            self.assertIn("sample_audit.csv", content)
            self.assertIn("Alexis (annot1)", content)
            self.assertIn("Faridatou (annot2)", content)
            self.assertIn("Juriste (avis_juriste)", content)
            self.assertIn("PROMPT TEST PERSONNALISE", content)
            self.assertIn("9.9", content)
            self.assertIn(r"<\/script>", content)
            self.assertNotIn("Quel est le délai </script>", content)


if __name__ == "__main__":
    unittest.main()
