# Contrat technique de modélisation et de recherche documentaire

Ce document fixe les règles techniques partagées pour que le notebook `notebooks/02_modelisation.ipynb` et le code source dans `src/retrieval/` et `src/generation/` restent cohérents entre eux. Nous validons ensemble toute évolution de ce contrat avant de l'appliquer dans le dépôt.

L'assistant porte sur la *loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso* (**441 articles**, promulguée par décret n° 2026-0613/PF du **25 mai 2026**, publiée au Journal Officiel Spécial N°23 du **29 mai 2026**). La chaîne de modélisation est centralisée dans `src/retrieval/` avec une validation croisée stratifiée par groupes (`StratifiedGroupKFold`) et un suivi détaillé des essais.

## 1. Données

| Fichier | Contenu | Usage pendant la modélisation et les réglages |
| :--- | :--- | :--- |
| `data/processed/code_travail_2026_articles_verifies.json` | 441 articles | Corpus officiel dans lequel les moteurs cherchent les réponses |
| `data/processed/validation.json` | 189 questions | Jeu de travail pour mesurer et régler les moteurs et les seuils |
| `data/processed/test.json` | 81 questions | **Verrouillé pendant les réglages** (réservé à l'évaluation finale unique) ; la fonction `assert_not_test_dataset` (`src/common/paths.py`) bloque son chargement |

## 2. Chargement et format des questions

- **Articles :** `load_articles_dto(DEFAULT_CORPUS_PATH)` renvoie des objets `ArticleDTO` (`numero`, `titre`, `chapitre`, `section`, `texte`, `source_pdf`, `pages_pdf`).
- **Questions :** `load_validation_questions_dto(DEFAULT_VALIDATION_PATH)` renvoie des objets `ValidationQuestionDTO` qui conservent les noms exacts du fichier JSON : `id`, `question`, `article_principal`, `articles_complementaires`, `statut_champ`, `strate`, `origine`, `famille_id`.
- Ces deux fonctions sont définies dans `src/retrieval/schemas.py` et contrôlent automatiquement les types et valeurs à la lecture avec `Pydantic` (bibliothèque de validation stricte des données).
- **Effectifs de `validation.json` :** 140 questions `dans_le_champ` (105 `aveugle` et 35 `equipe`), 35 questions `hors_champ` et 14 questions `doute` (toutes réétiquetées `generee_ia_relue` dans `data/processed/origine_questions.csv`).

## 3. Interface des moteurs de recherche

Chaque moteur de recherche respecte le contrat `BaseRetriever` défini dans `src/retrieval/base.py` :

```python
systeme.index(articles)                     # construit l'index sur les 441 articles
systeme.search(question, top_k=5)           # renvoie un SearchResult ; .top_numeros donne les numéros
systeme.score_all(question)                 # renvoie les scores de tous les articles (utilisé pour le refus)
```

| Fichier | Rôle dans les modules `src/retrieval/` et `src/generation/` |
| :--- | :--- |
| `src/retrieval/representations.py` | Préparation du texte sans fuite d'information (métadonnées structurelles, retrait des mots vides, racinisation et conversion des nombres en lettres) |
| `src/retrieval/bm25.py`, `tfidf.py` | Moteurs lexicaux classiques fondés sur la fréquence et la rareté des mots |
| `src/retrieval/semantic.py`, `embeddings.py` | Moteur sémantique utilisant des vecteurs numériques denses (`embeddings`) exécutés en format `ONNX` (moteur d'inférence portable CPU/GPU) via `fastembed` |
| `src/retrieval/hybrid.py`, `fusion.py` | Fusion de classements par rangs réciproques (`RRF`) ou par somme pondérée normalisée |
| `src/retrieval/reranker.py` | Reclassement par `Cross-Encoder` (modèle qui lit ensemble la question et chaque article candidat pour affiner l'ordre final) |
| `src/retrieval/evaluation.py`, `tuning.py`, `refusal.py`, `refusal_benchmark.py` | Calcul des métriques, validation croisée, réglage hors-pli des hyperparamètres, seuils de refus (dont `effective_false_refusal_cap` à marge binomiale adaptative) et comparaison des stratégies de filtrage hors champ en 3 zones (`decide_prob_action`, matrice `3 × 3` et seuils médians dans `RefusalBenchmarkRow`) |
| `src/retrieval/plotting.py` | Génération des figures de comparaison, de sensibilité, d'ablation ROC et des 3 zones (`plot_refusal_3zones`) |
| `src/retrieval/journal.py` | Écriture atomique du journal des expériences |
| `src/generation/schemas.py`, `config.py` | DTO Pydantic immuables (`LLMConfigDTO`, `GenerationRequestDTO`, `LLMCompletionDTO`, `GroundedVerificationDTO`, `CascadeDecisionDTO`) et chargement `.env` multi-clés / multi-modèles (`load_llm_config`) |
| `src/generation/base.py`, `litellm_backend.py` | Contrat abstrait `LLMBackend(Protocol)` et client `LiteLLMBackend` avec stratégies `single`, `fallback` et `round_robin` |
| `src/generation/prompts.py`, `safety.py`, `verifier.py`, `cascade.py`, `audit.py` | Prompt système versionné (`SYSTEM_PROMPT_VERSION`), garde-fou anti-demandes illicites et masquage des données personnelles (`safety.py`), vérificateur contextuel avec contrôle strict des citations (`LLMRefusalVerifier`), cascade 2 étages avec mode dégradé (`CascadeAssistant`) et journalisation JSONL (`JsonlLLMAuditLogger` dans `reports/llm_audit.jsonl`) |

## 4. Évaluation et validation croisée

- **`Succès@5` :** vaut `1` si l'article principal attendu figure parmi les 5 premiers résultats, et `0` sinon.
- **`Rappel@5` :** part des articles attendus (principal et complémentaires) retrouvés dans les 5 premiers résultats.
- Ces deux métriques sont calculées **sur les questions dans le champ** et présentées séparément pour `aveugle` (indicateur principal) et `equipe` (indicateur secondaire).
- **Validation croisée :** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` sur les 189 questions de `validation.json`. Ce découpage conserve la même proportion de `(strate, origine)` dans chaque pli et regroupe les reformulations partageant un même `famille_id` (avec un identifiant individuel `INDIV_<id>` lorsque `famille_id` est vide). Les plis sont générés par `get_validation_folds` et **sont identiques pour tous les systèmes comparés**.
- Les 16 familles de paraphrases (32 questions) ont toutes été placées dans `test.json` lors du découpage initial : en validation, chaque question forme donc son propre groupe (189 groupes pour 189 questions).
- **Graine aléatoire :** fixée à `42` partout (`DEFAULT_RANDOM_STATE` dans `src/common/constants.py`).

## 5. Journal des expériences

Toutes les expériences sont enregistrées dans `reports/journal_experiences.csv` à raison d'une ligne par essai, y compris lorsque le résultat n'apporte pas de gain. Les lignes sont ajoutées par `ExperienceJournal.record` (`src/retrieval/journal.py`), jamais éditées à la main.

| Colonne | Contenu |
| :--- | :--- |
| `date_auteur` | Date, heure et auteur de l'exécution |
| `commit` | Identifiant court du commit Git (suffixé par `-dirty` si des fichiers locaux ne sont pas encore commités) |
| `modele` | Nom du moteur évalué |
| `variables` | Représentation textuelle utilisée |
| `reglages_protocole` | Hyperparamètres et protocole de validation |
| `succes5_aveugle_moy_std`, `rappel5_aveugle_moy_std` | Scores `aveugle`, moyenne (± écart-type) sur les 5 plis |
| `succes5_equipe_moy_std`, `rappel5_equipe_moy_std` | Scores `equipe`, moyenne (± écart-type) sur les 5 plis |
| `succes5_global_moy_std`, `rappel5_global_moy_std` | Scores sur l'ensemble des 140 questions dans le champ |
| `couverture_insuffisante_pct` | Part des questions où `Succès@5 = 1` mais `Rappel@5 ≤ 0,40` |
| `refus_hors_champ_oof_pct`, `faux_refus_oof_pct` | Taux de refus hors champ et de faux refus mesurés hors-pli |
| `graine` | Graine aléatoire utilisée |
| `commentaire` | Remarques et observations sur l'essai |

## 6. Règles Git

- Aucun travail direct sur `main`. Chaque tâche passe par une branche dédiée (`<type>/<sujet>`, par exemple `feat/evaluation-test` ou `docs/mise-a-jour-readme`).
- Avant de démarrer une tâche : exécuter `git fetch origin`, puis `git switch -c <branche> origin/main`.
- Sur GitHub, la branche par défaut du dépôt est `az` : vérifier systématiquement que chaque pull request cible bien **`main`**.
- Chaque pull request doit être relue et approuvée sur GitHub avant sa fusion dans `main`.
- Sur les notebooks, chaque contributeur modifie uniquement sa section après avoir exécuté `git fetch`.
- Fichiers interdits dans le dépôt : `.docx`, `.pdf`, `~$*`, `.env`, clés d'API, données personnelles et plongements précalculés (`models/*.npy`).
- Messages de commit courts, explicites et rédigés en français.

## 7. Environnement Python

- L'environnement Python est géré avec `uv` (outil rapide de gestion de paquets et d'environnements virtuels).
- Pour installer ou mettre à jour l'environnement local : exécuter `uv sync` (crée `.venv`, non versionné), puis sélectionner `.venv\Scripts\python.exe` comme noyau des notebooks dans VS Code.
- Pour ajouter une bibliothèque : utiliser `uv add <nom>`, jamais `pip install` (afin de garder `pyproject.toml` et `uv.lock` à jour), et prévenir les autres contributeurs car `pyproject.toml` est partagé.
- Le fichier `requirements.txt` est généré automatiquement par `uv export`, jamais modifié à la main.
- Sur Google Colab, la première cellule des notebooks clone le dépôt et installe automatiquement les dépendances manquantes.
