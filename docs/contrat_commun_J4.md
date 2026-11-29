# Contrat commun du jalon J4 (Equipe 7)

Ce contrat fixe ce que chaque membre doit respecter pour que les parties du notebook `notebooks/02_modelisation.ipynb` s'assemblent sans retouche. Toute modification est annoncée à l'équipe avant d'être appliquée.

Répartition des tâches : C1 à C4 (Alexis), F1 à F4 (Faridatou), A1 à A3 (Aziz).

## 1. Données

| Fichier | Contenu | Usage au J4 |
| :--- | :--- | :--- |
| `data/processed/code_travail_2026_articles_verifies.json` | 441 articles | corpus dans lequel on cherche |
| `data/processed/validation.json` | 189 questions | mesurer et régler les systèmes |
| `data/processed/test.json` | 81 questions | **interdit au J4** (servira au J5) |

## 2. Format des questions

`charger_questions` (F1, `src/variables.py`) renvoie une liste de dictionnaires avec les champs suivants :

| Champ du contrat | Origine dans `validation.json` | Valeur |
| :--- | :--- | :--- |
| `id_question` | `id` | texte, par exemple `"Q132"` |
| `question` | `question` | texte de la question |
| `article_principal` | `article_principal` | entier, ou `None` si hors champ |
| `articles_complementaires` | `articles_complementaires` | liste d'entiers (écrits `48 ; 49` en cas d'export CSV) |
| `hors_champ` | `statut_champ` | `1` si `hors_champ` ou `doute`, sinon `0` |
| `source` | `origine` | `"exterieur"` si `aveugle`, `"equipe"` si `equipe` |

Effectifs attendus : 140 questions dans le champ, 49 hors champ (35 `hors_champ` + 14 `doute`), 144 `exterieur` et 45 `equipe`.

Les questions `doute` sont comptées comme hors champ : elles n'ont pas d'article principal.

## 3. Interface des systèmes

Chaque système est une classe qui offre deux méthodes :

```python
systeme.indexer(articles)   # articles : liste renvoyée par charger_articles
systeme.rechercher(question, k=5) # renvoie par exemple [361, 362, 48, 12, 7]
```

- `rechercher` renvoie **k numéros d'articles** (entiers), sans doublon, le plus pertinent en premier.
- Exception : la référence « popularité » a besoin des questions de réglage : `indexer(articles, questions=questions_reglage)`.

| Fichier | Contenu | Tâche |
| :--- | :--- | :--- |
| `src/variables.py` | `charger_articles`, `charger_questions`, `preparer_texte`, `texte_article` | F1 |
| `src/entrainement.py` | métriques, `evaluer`, `ecrire_journal`, références popularité et BM25 par défaut | A1 |
| `src/systemes_lexicaux.py` | BM25 avec `preparer_texte`, TF-IDF + cosinus (Pipeline scikit-learn) | F2 |
| `src/systeme_semantique.py` | plongements multilingues | A2 |

## 4. Évaluation

- **Métrique principale : `Rappel@5`** = part des articles attendus (principal + complémentaires) présents dans les 5 premiers résultats.
- **Métrique secondaire : `Succès@5`** = 1 si l'article principal est dans les 5 premiers résultats, 0 sinon.
- Les deux sont calculées **uniquement sur les 140 questions dans le champ**. Les questions hors champ sont gardées pour le seuil de refus (J5).
- **Validation croisée** : `GroupKFold(n_splits=5)`, groupe = `article_principal`, sur les 140 questions dans le champ. Les plis sont construits dans la partie 4 du notebook et sont **les mêmes pour tous les systèmes**.
- **Graine** : `42` partout où quelque chose est tiré au hasard.

## 5. Journal des expériences

Fichier : `reports/journal_experiences.csv`, une ligne par expérience, y compris celles qui ne donnent rien.

| Colonne | Contenu |
| :--- | :--- |
| `date` | date de l'expérience (AAAA-MM-JJ) |
| `auteur` | prénom |
| `commit` | identifiant court du commit (`git rev-parse --short HEAD`) |
| `modele` | nom du système |
| `variables` | représentation du texte utilisée |
| `reglages_protocole` | hyperparamètres et protocole (par exemple `k1=1.5, b=0.75 ; GroupKFold 5 plis`) |
| `score` | `Rappel@5` moyen sur les 5 plis |
| `ecart_type` | écart-type de `Rappel@5` sur les 5 plis |
| `commentaire` | `Succès@5` moyen et remarques |

Les lignes sont ajoutées par `ecrire_journal` (A1), jamais à la main.

## 6. Règles Git

- Jamais de travail directement sur `main`. Une branche par tâche : `j4/<code>-<sujet>` (par exemple `j4/f1-variables`).
- Avant de commencer : `git switch main`, puis `git pull`.
- La branche par défaut sur GitHub est `az` : vérifier que chaque pull request vise bien **`main`**.
- Une pull request par tâche, relue par le relecteur indiqué dans la répartition avant fusion.
- Notebook : chacun ne modifie que sa partie, fait `git pull` juste avant d'y toucher et vide les sorties avant le commit.
- Interdit dans le dépôt : fichiers `.docx`, `.pdf`, `~$*`, `.env`, clés d'API, données personnelles, plongements calculés (`models/*.npy`).
- Messages de commit courts, explicites, en français.

## 7. Environnement Python

- L'environnement du projet est géré avec **uv** (installation : https://docs.astral.sh/uv/getting-started/installation/).
- Installer ou mettre à jour l'environnement : `uv sync` (crée `.venv`, non versionné). Dans VS Code, choisir `.venv\Scripts\python.exe` comme noyau du notebook.
- Ajouter une bibliothèque : `uv add <nom>`, jamais `pip install` (sinon `pyproject.toml` n'en garde pas la trace). Prévenir l'équipe, car `pyproject.toml` est partagé.
- `requirements.txt` est produit par uv, jamais écrit à la main. Après chaque `uv add` :
  `uv export --format requirements-txt --no-hashes --no-emit-project --no-group gpu -o requirements.txt`
- Sur Colab : `pip install -r requirements.txt`.


