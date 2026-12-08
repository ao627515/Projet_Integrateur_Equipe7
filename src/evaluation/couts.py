"""Mesure des coûts d'inférence, mémoire et latence de la chaîne retenue sur validation.

Ce module évalue la faisabilité opérationnelle en mesurant :
- la taille des modèles sur disque ;
- la mémoire vive utilisée ;
- la latence (moyenne, médiane, P95, part au-delà de 10 s) ;
- le coût de l'API LLM pour 100 questions ;
- le fonctionnement hors ligne ;
- les licences des composants.

Le jeu de test n'est jamais chargé ici.

Lancement depuis la racine du dépôt :
    uv run python -m src.evaluation.couts --nb-questions 189
    uv run python -m src.evaluation.couts --nb-questions 189 --hors-ligne
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.common.constants import (
    DEFAULT_CPU_REF_POWER_W,
    DEFAULT_LATENCY_ALERT_MS,
    NOTE_PUISSANCE_REFERENCE,
)

# Tarifs publics Anthropic en dollars par million de jetons (prompts < 100 000 jetons).
PRIX_HAIKU_ENTREE_PAR_MILLION: float = 0.10
PRIX_HAIKU_SORTIE_PAR_MILLION: float = 0.50

SEUIL_LATENCE_MS: float = DEFAULT_LATENCY_ALERT_MS
PUISSANCE_CPU_REF_W: float = DEFAULT_CPU_REF_POWER_W

# Licences relevées sur les fiches Hugging Face et PyPI (vérifiées le 03/12/2026).
LICENCES: list[dict[str, str]] = [
    {
        "composant": "intfloat/multilingual-e5-large (embeddings)",
        "licence": "MIT",
        "usage_commercial": "oui",
        "execution": "locale",
    },
    {
        "composant": "jinaai/jina-reranker-v2-base-multilingual (Cross-Encoder)",
        "licence": "CC-BY-NC-4.0",
        "usage_commercial": "non (usage non commercial seulement)",
        "execution": "locale",
    },
    {
        "composant": "BM25 enrichi (code du dépôt)",
        "licence": "interne (dépôt)",
        "usage_commercial": "oui",
        "execution": "locale",
    },
    {
        "composant": "fastembed / onnxruntime",
        "licence": "Apache-2.0 / MIT",
        "usage_commercial": "oui",
        "execution": "locale",
    },
    {
        "composant": "anthropic/claude-haiku-5-5 (2e filtre de refus)",
        "licence": "API payante, conditions d'utilisation Anthropic",
        "usage_commercial": "oui, payant",
        "execution": "service hébergé à l'étranger (réseau obligatoire)",
    },
]


def taille_dossier_mo(dossier: Path) -> float:
    """Additionne la taille de tous les fichiers d'un dossier, en mégaoctets."""
    dossier = Path(dossier)
    if not dossier.exists():
        return 0.0
    total_octets = 0
    for fichier in dossier.rglob("*"):
        if fichier.is_file():
            total_octets = total_octets + fichier.stat().st_size
    return round(total_octets / (1024 * 1024), 1)


def memoire_processus_mo() -> dict[str, float]:
    """Renvoie la mémoire vive du programme : actuelle et maximale (pic), en mégaoctets."""
    import psutil

    infos = psutil.Process().memory_info()
    actuelle = infos.rss
    # Sous Windows, psutil donne aussi le pic de mémoire (peak_wset).
    if hasattr(infos, "peak_wset"):
        pic = infos.peak_wset
    else:
        pic = infos.rss
    return {
        "ram_actuelle_mo": round(actuelle / (1024 * 1024), 1),
        "ram_pic_mo": round(pic / (1024 * 1024), 1),
    }


def resumer_latences(latences_ms: list[float], seuil_ms: float = SEUIL_LATENCE_MS) -> dict[str, float]:
    """Calcule la moyenne, la médiane, le P95 et la part des réponses au-delà du seuil."""
    if len(latences_ms) == 0:
        raise ValueError("La liste des latences est vide.")

    nb_lentes = 0
    for latence in latences_ms:
        if latence > seuil_ms:
            nb_lentes = nb_lentes + 1

    valeurs = np.asarray(latences_ms, dtype=float)
    return {
        "n": len(latences_ms),
        "moyenne_s": round(float(np.mean(valeurs)) / 1000, 2),
        "mediane_s": round(float(np.median(valeurs)) / 1000, 2),
        "p95_s": round(float(np.percentile(valeurs, 95)) / 1000, 2),
        "max_s": round(float(np.max(valeurs)) / 1000, 2),
        "part_au_dela_seuil_pct": round(100 * nb_lentes / len(latences_ms), 1),
    }


def cout_appel(
    jetons_entree: int,
    jetons_sortie: int,
    prix_entree_par_million: float = PRIX_HAIKU_ENTREE_PAR_MILLION,
    prix_sortie_par_million: float = PRIX_HAIKU_SORTIE_PAR_MILLION,
) -> float:
    """Coût en dollars d'un appel LLM, d'après ses jetons d'entrée et de sortie."""
    cout_entree = jetons_entree * prix_entree_par_million / 1_000_000
    cout_sortie = jetons_sortie * prix_sortie_par_million / 1_000_000
    return cout_entree + cout_sortie


def cout_pour_n_questions(
    jetons_par_question: list[tuple[int, int]],
    n: int = 100,
    prix_entree_par_million: float = PRIX_HAIKU_ENTREE_PAR_MILLION,
    prix_sortie_par_million: float = PRIX_HAIKU_SORTIE_PAR_MILLION,
) -> dict[str, float]:
    """Estime le coût de n questions à partir des jetons observés question par question.

    Chaque élément est un couple (jetons_entree, jetons_sortie). Une question tranchée
    par le 1er filtre, sans appel au LLM, vaut (0, 0) : elle ne coûte rien.
    """
    if len(jetons_par_question) == 0:
        raise ValueError("Aucune question fournie.")

    cout_total = 0.0
    nb_appels = 0
    total_entree = 0
    total_sortie = 0
    for jetons_entree, jetons_sortie in jetons_par_question:
        if jetons_entree > 0 or jetons_sortie > 0:
            nb_appels = nb_appels + 1
            total_entree = total_entree + jetons_entree
            total_sortie = total_sortie + jetons_sortie
            cout_total = cout_total + cout_appel(
                jetons_entree, jetons_sortie, prix_entree_par_million, prix_sortie_par_million
            )

    nb_questions = len(jetons_par_question)
    return {
        "nb_questions_observees": nb_questions,
        "nb_appels_llm": nb_appels,
        "part_questions_envoyees_llm_pct": round(100 * nb_appels / nb_questions, 1),
        "jetons_entree_moyens_par_appel": round(total_entree / nb_appels, 0) if nb_appels else 0.0,
        "jetons_sortie_moyens_par_appel": round(total_sortie / nb_appels, 0) if nb_appels else 0.0,
        "cout_observe_dollars": round(cout_total, 4),
        f"cout_pour_{n}_questions_dollars": round(cout_total / nb_questions * n, 4),
    }


def lire_jetons_jsonl(chemin: Path) -> list[tuple[int, int]]:
    """Lit les jetons LLM de chaque question dans un cache JSONL de la cascade (validation)."""
    chemin = Path(chemin)
    if chemin.name.lower().startswith("test"):
        raise PermissionError("Ce module ne lit pas les fichiers issus du jeu de test.")

    jetons = []
    with chemin.open(encoding="utf-8") as fichier:
        for ligne in fichier:
            ligne = ligne.strip()
            if ligne == "":
                continue
            resultat = json.loads(ligne)
            entree = resultat.get("llm_prompt_tokens") or 0
            sortie = resultat.get("llm_completion_tokens") or 0
            jetons.append((int(entree), int(sortie)))
    return jetons


def lire_latences_llm_jsonl(chemin: Path) -> dict[str, float]:
    """Renvoie, pour chaque question, la part de latence due au LLM (total - recherche), en ms."""
    latences = {}
    with Path(chemin).open(encoding="utf-8") as fichier:
        for ligne in fichier:
            ligne = ligne.strip()
            if ligne == "":
                continue
            resultat = json.loads(ligne)
            part_llm = resultat["total_latency_ms"] - resultat["retrieval_latency_ms"]
            if part_llm < 0:
                part_llm = 0.0
            latences[resultat["question_id"]] = part_llm
    return latences


def decrire_materiel() -> dict[str, object]:
    """Décrit la machine de mesure (processeur, cœurs, mémoire, système)."""
    import psutil

    return {
        "processeur": platform.processor(),
        "coeurs_physiques": psutil.cpu_count(logical=False),
        "coeurs_logiques": psutil.cpu_count(logical=True),
        "ram_totale_go": round(psutil.virtual_memory().total / 1e9, 1),
        "systeme": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def estimer_energie_wh(duree_s: float, puissance_w: float = PUISSANCE_CPU_REF_W) -> float:
    """Estime la consommation électrique locale en Wh (puissance en W * durée en s / 3600)."""
    if puissance_w < 0:
        raise ValueError("La puissance électrique doit être positive ou nulle.")
    return max(0.0, float(duree_s)) * float(puissance_w) / 3600.0


def construire_estimation_energie(
    duree_indexation_s: float,
    latence_hybride_moy_s: float,
    latence_complete_moy_s: float,
    *,
    puissance_w: float = PUISSANCE_CPU_REF_W,
) -> dict[str, object]:
    """Résume la consommation énergétique locale (indexation unique et recherche) sans inventer le coût serveur."""
    idx_wh = estimer_energie_wh(duree_indexation_s, puissance_w)
    hyb_1_wh = estimer_energie_wh(latence_hybride_moy_s, puissance_w)
    comp_1_wh = estimer_energie_wh(latence_complete_moy_s, puissance_w)
    ratio = (
        round(latence_complete_moy_s / latence_hybride_moy_s, 1)
        if latence_hybride_moy_s > 0
        else None
    )
    return {
        "puissance_reference_w": float(puissance_w),
        "note_puissance": NOTE_PUISSANCE_REFERENCE,
        "indexation_unique_wh": round(idx_wh, 2),
        "hybride_sans_cross_encoder_mwh_par_question": round(hyb_1_wh * 1000.0, 2),
        "hybride_sans_cross_encoder_wh_pour_100_questions": round(hyb_1_wh * 100.0, 2),
        "chaine_complete_recherche_mwh_par_question": round(comp_1_wh * 1000.0, 2),
        "chaine_complete_recherche_wh_pour_100_questions": round(comp_1_wh * 100.0, 2),
        "ratio_chaine_vs_hybride": ratio,
        "energie_serveur_llm_wh": None,
        "note_serveur_llm": (
            "Non mesurable localement pour un modèle hébergé à distance ; "
            "les estimations ci-dessus couvrent uniquement l'exécution locale (indexation unique et recherche CPU)."
        ),
    }


def mesurer_une_recherche(chaine, texte_question: str) -> tuple[float, float]:
    """Chronomètre une question, en ms : (hybride seul, chaîne complète avec Cross-Encoder).

    Ce sont les mêmes appels que ``SelectedRetrievalPipeline.evaluate_query`` :
    dense (E5), BM25, fusion hybride puis reclassement Cross-Encoder.
    """
    debut = time.perf_counter()
    chaine.dense_retriever.score_all(texte_question)
    chaine.bm25_retriever.score_all(texte_question)
    chaine.hybrid_retriever.score_all(texte_question)
    fin_hybride = time.perf_counter()
    chaine.rerank_retriever.score_all(texte_question)
    fin_complete = time.perf_counter()
    return (fin_hybride - debut) * 1000.0, (fin_complete - debut) * 1000.0


def mesurer_sur_validation(nb_questions: int, hors_ligne: bool, chemin_cache_llm: Path | None) -> dict:
    """Charge la chaîne retenue, l'exécute sur des questions de validation et relève les coûts."""
    if hors_ligne:
        # Interdit tout téléchargement : les modèles doivent déjà être sur le disque.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # Imports tardifs : les variables hors ligne doivent être posées avant.
    from src.common.paths import (
        DEFAULT_CORPUS_PATH,
        DEFAULT_VALIDATION_PATH,
        EMBEDDING_CACHE_DIR,
        assert_not_test_dataset,
    )
    from src.retrieval.schemas import load_articles_dto, load_validation_questions_dto
    from src.retrieval.selected_pipeline import build_selected_retrieval_pipeline

    assert_not_test_dataset(DEFAULT_VALIDATION_PATH)
    articles = load_articles_dto(DEFAULT_CORPUS_PATH)
    questions = load_validation_questions_dto(DEFAULT_VALIDATION_PATH)
    questions = questions[:nb_questions]
    ram_depart = memoire_processus_mo()

    # Chargement des modèles et indexation des 441 articles.
    debut = time.perf_counter()
    chaine = build_selected_retrieval_pipeline(cascade_assistant=None)
    chaine.index(articles)
    duree_indexation_s = round(time.perf_counter() - debut, 1)

    # Une requête « à blanc », hors validation, pour ne pas compter le premier appel, plus lent.
    mesurer_une_recherche(chaine, "Question de chauffe sur le contrat de travail.")

    # Chaque question est chronométrée à son PREMIER passage : les moteurs gardent ensuite
    # les scores en mémoire, et un 2e passage ne mesurerait plus rien (0,01 s).
    # Le filtre amont (régression logistique sur 6 nombres) n'est pas recalibré ici :
    # son temps de calcul est négligeable devant celui des modèles.
    latences_hybride = []
    latences_recherche = []
    identifiants = []
    for question in questions:
        latence_hybride, latence_complete = mesurer_une_recherche(chaine, question.question.strip())
        latences_hybride.append(latence_hybride)
        latences_recherche.append(latence_complete)
        identifiants.append(question.id)

    resume_hybride = resumer_latences(latences_hybride)
    resume_recherche = resumer_latences(latences_recherche)
    resultats = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "jeu": "validation.json",
        "materiel": decrire_materiel(),
        "mode_hors_ligne": hors_ligne,
        "duree_chargement_et_indexation_s": duree_indexation_s,
        "taille_modeles_disque_mo": taille_dossier_mo(EMBEDDING_CACHE_DIR),
        "ram_avant_chargement": ram_depart,
        "ram_apres_mesure": memoire_processus_mo(),
        "latence_recherche_hybride_sans_cross_encoder": resume_hybride,
        "latence_recherche_seule": resume_recherche,
        "estimation_energie_locale": construire_estimation_energie(
            duree_indexation_s,
            resume_hybride["moyenne_s"],
            resume_recherche["moyenne_s"],
        ),
        "licences": LICENCES,
    }

    # Si le cache de la cascade sur validation existe, on ajoute la part du LLM et son coût.
    if chemin_cache_llm is not None and Path(chemin_cache_llm).exists():
        latences_llm = lire_latences_llm_jsonl(chemin_cache_llm)
        latences_totales = []
        for identifiant, latence in zip(identifiants, latences_recherche):
            latences_totales.append(latence + latences_llm.get(identifiant, 0.0))
        resultats["latence_avec_llm_estimee"] = resumer_latences(latences_totales)
        resultats["cout_api_validation_au_tarif_haiku"] = cout_pour_n_questions(
            lire_jetons_jsonl(chemin_cache_llm), n=100
        )

    return resultats


def main() -> None:
    """Point d'entrée en ligne de commande."""
    from src.common.paths import REPORTS_DIR

    parseur = argparse.ArgumentParser(description="Mesure des coûts de la chaîne retenue (validation).")
    parseur.add_argument("--nb-questions", type=int, default=189)
    parseur.add_argument("--hors-ligne", action="store_true")
    parseur.add_argument("--cache-llm", type=Path, default=REPORTS_DIR / "stage2_validation_cache.jsonl")
    parseur.add_argument("--sortie", type=Path, default=None)
    arguments = parseur.parse_args()

    # Les chemins partent de la racine du dépôt, quel que soit le dossier d'où l'on lance.
    sortie = arguments.sortie
    if sortie is None:
        if arguments.hors_ligne:
            sortie = REPORTS_DIR / "couts_mesures_hors_ligne.json"
        else:
            sortie = REPORTS_DIR / "couts_mesures.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    if not Path(arguments.cache_llm).exists():
        print(f"[AVERTISSEMENT] Cache LLM introuvable : {arguments.cache_llm} (part LLM non calculée).")

    resultats = mesurer_sur_validation(arguments.nb_questions, arguments.hors_ligne, arguments.cache_llm)

    sortie.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultats, ensure_ascii=False, indent=2))
    print(f"Résultats enregistrés dans {sortie}")


if __name__ == "__main__":
    main()
