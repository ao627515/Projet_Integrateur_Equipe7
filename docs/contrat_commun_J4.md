# Contrat commun du jalon J4 (Equipe 7)

Ce contrat fixe ce que chaque membre doit respecter pour que le notebook `notebooks/02_modelisation.ipynb` et le code de `src/` restent cohérents. Toute modification est annoncée à l'équipe avant d'être appliquée.

Répartition des tâches : C1 à C4 (Alexis), F1 à F4 (Faridatou), A1 à A3 (Aziz).

> **Révision du 29/11/2026.** La première version prévoyait des fichiers `src/variables.py`, `src/entrainement.py`, etc., un `GroupKFold` par article principal et un journal à 9 colonnes. La chaîne de modélisation fusionnée dans `main` (PR n° 12) a été construite dans `src/retrieval/` avec `StratifiedGroupKFold` et un journal plus détaillé. Ce contrat décrit désormais ce qui est réellement en place.

## 1. Données

| Fichier | Contenu | Usage au J4 |
| :--- | :--- | :--- |
| `data/processed/code_travail_2026_articles_verifies.json` | 441 articles | corpus dans lequel on cherche |
| `data/processed/validation.json` | 189 questions | mesurer et régler les systèmes |
| `data/processed/test.json` | 81 questions | **interdit au J4** (servira au J5) ; le garde-fou `assert_not_test_dataset` bloque son chargement |

## 2. Chargement et format des questions

- Articles : `load_articles_dto(DEFAULT_CORPUS_PATH)` renvoie des objets `ArticleDTO` (`numero`, `titre`, `chapitre`, `section`, `texte`…).
- Questions : `load_validation_questions_dto(DEFAULT_VALIDATION_PATH)` renvoie des objets `ValidationQuestionDTO` qui gardent **les noms du fichier JSON** : `id`, `question`, `article_principal`, `articles_complementaires`, `statut_champ`, `strate`, `origine`, `famille_id`…
- Les deux fonctions sont dans `src/retrieval/schemas.py` et vérifient le format à la lecture (Pydantic).
- Effectifs : 140 questions `dans_le_champ` (105 `aveugle`, 35 `equipe`), 35 `hors_champ`, 14 `doute`.

## 3. Interface des systèmes

Chaque système respecte le protocole `BaseRetriever` (`src/retrieval/base.py`) :

```python
systeme.index(articles)                     # construit l'index sur les 441 articles
systeme.search(question, top_k=5)           # renvoie un SearchResult ; .top_numeros() donne les numéros
systeme.score_all(question)                 # scores de tous les articles (utilisé par le refus)
```

| Fichier | Contenu |
| :--- | :--- |
| `src/retrieval/representations.py` | préparation du texte (métadonnées, mots vides, racinisation, nombres en lettres) |
| `src/retrieval/bm25.py`, `tfidf.py` | systèmes lexicaux |
| `src/retrieval/semantic.py`, `embeddings.py` | système sémantique (plongements ONNX via `fastembed`) |
| `src/retrieval/hybrid.py`, `fusion.py` | fusion RRF ou pondérée |
| `src/retrieval/reranker.py` | reclassement Cross-Encoder |
| `src/retrieval/evaluation.py`, `tuning.py`, `refusal.py` | métriques, validation croisée, réglage hors-pli, refus |
| `src/retrieval/journal.py` | écriture du journal |

## 4. Évaluation

- **`Succès@5`** = 1 si l'article principal est dans les 5 premiers résultats, 0 sinon.
- **`Rappel@5`** = part des articles attendus (principal + complémentaires) présents dans les 5 premiers résultats.
- Les deux sont calculés **sur les questions dans le champ** et présentés séparément pour `aveugle` (indicateur principal) et `equipe`.
- **Validation croisée** : `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` sur les 189 questions de validation, stratifié par `strate × origine`, groupé par `famille_id` (identifiant individuel `INDIV_<id>` quand il est vide). Les plis sont construits par `get_validation_folds` et **sont les mêmes pour tous les systèmes**.
- Les 16 familles de paraphrases (32 questions) sont toutes dans `test.json` : en validation, chaque question forme son propre groupe.
- **Graine** : `42` partout (`DEFAULT_RANDOM_STATE` dans `src/common/constants.py`).

## 5. Journal des expériences

Fichier : `reports/journal_experiences.csv`, une ligne par expérience, y compris celles qui ne donnent rien. Les lignes sont ajoutées par `ExperienceJournal.record` (`src/retrieval/journal.py`), jamais à la main.

| Colonne | Contenu |
| :--- | :--- |
| `date_auteur` | date, heure et auteur |
| `commit` | identifiant court du commit (suffixe `-dirty` si des fichiers n'étaient pas commités) |
| `modele` | nom du système |
| `variables` | représentation du texte utilisée |
| `reglages_protocole` | hyperparamètres et protocole |
| `succes5_aveugle_moy_std`, `rappel5_aveugle_moy_std` | scores `aveugle`, moyenne (± écart-type) sur les 5 plis |
| `succes5_equipe_moy_std`, `rappel5_equipe_moy_std` | scores `equipe` |
| `succes5_global_moy_std`, `rappel5_global_moy_std` | scores sur toutes les questions dans le champ |
| `couverture_insuffisante_pct` | part des questions avec `Succès@5 = 1` mais `Rappel@5 ≤ 0,40` |
| `refus_hors_champ_oof_pct`, `faux_refus_oof_pct` | refus mesurés hors-pli |
| `graine` | graine aléatoire |
| `commentaire` | remarques |

## 6. Règles Git

- Jamais de travail directement sur `main`. Une branche par tâche : `j4/<code>-<sujet>` (par exemple `j4/c2-complements-notebook`).
- Pour commencer une tâche : `git fetch origin`, puis `git switch -c <branche> origin/main`.
- La branche par défaut sur GitHub est `az` : vérifier que chaque pull request vise bien **`main`**.
- Une pull request par tâche, **approuvée sur GitHub** par le relecteur indiqué dans la répartition avant fusion.
- Notebook : chacun ne modifie que sa partie et fait `git fetch` juste avant d'y toucher.
- Interdit dans le dépôt : fichiers `.docx`, `.pdf`, `~$*`, `.env`, clés d'API, données personnelles, plongements calculés (`models/*.npy`).
- Messages de commit courts, explicites, en français.

## 7. Environnement Python

- L'environnement du projet est géré avec **uv** (installation : https://docs.astral.sh/uv/getting-started/installation/).
- Installer ou mettre à jour l'environnement : `uv sync` (crée `.venv`, non versionné). Dans VS Code, choisir `.venv\Scripts\python.exe` comme noyau du notebook.
- Ajouter une bibliothèque : `uv add <nom>`, jamais `pip install` (sinon `pyproject.toml` n'en garde pas la trace). Prévenir l'équipe, car `pyproject.toml` est partagé.
- `requirements.txt` est produit par uv (`uv export`), jamais écrit à la main.
- Sur Colab : la première cellule du notebook clone le dépôt et installe ce qui manque.
