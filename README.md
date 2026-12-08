# Assistant de consultation du Code du travail burkinabè

## Objet du produit
Nous concevons et évaluons un assistant d'aide à la consultation de la **loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso** (441 articles), à destination des gérants de PME, responsables RH, salariés et délégués du personnel :
1. **Recherche d'articles pertinents** (comparaison entre la baseline lexicale **BM25**, classement par correspondance de mots, des plongements sémantiques et une approche hybride) ;
2. **Détection et refus hors champ** par seuil de confiance ;
3. **Synthèse explicative sourcée** accompagnée de l'extrait officiel exact et d'un avertissement documentaire.

## Contributeurs
- **COMPAORE Alexis Awossonoyi** : Chef de produit et référent éthique *(suppléant Données & Qualité)*
- **TAPSOBA Faridatou** : Responsable données et qualité *(suppléante Chef de produit)*
- **OUEDRAOGO Abdoul Aziz** : Responsable modélisation et intégration *(suppléant Éthique & Déploiement)*

## Structure du dépôt 

```text
Projet_Integrateur_Equipe7/
├── README.md                 # Présentation, installation et suivi des documents
├── pyproject.toml            # Dépendances Python (uv)
├── .gitignore                # Exclusions (.venv/, .env, données brutes lourdes, modèles, secrets)
├── .env.example              # Modèle de configuration pour l'API LLM
├── config/
│   └── prototype_config.json # Profils configurables (standard GPU / cpu MIT / light, poids et seuils Stage 1)
├── data/
│   ├── raw/                  # Données brutes officielles (jamais modifiées)
│   ├── overrides_articles.json # Correctifs vérifiés sur images de pages PDF
│   └── processed/            # Corpus structuré (441 articles CSV/JSON), jeu d'évaluation et splits validation/test
├── scripts/                  # Scripts CLI (extraction OCR, QA/split, expériences, embeddings, affinage, recalibrage, audit fidélité, export DOCX)
├── notebooks/                # Exploration (01), modélisation (02), évaluation finale (03) et coûts/comparaison (04)
├── src/                      # Code Python réutilisable (common, ingestion, retrieval, generation, evaluation, app)
├── models/                   # Artefacts auto-générés sans pickle (.npz, stage1_refusal.json, fiche_modele.json)
├── reports/                  # Figures, graphiques et tableaux de résultats
├── docs/                     # Contrats techniques, protocole d'évaluation, guide LLM et surveillance modèle
└── tests/                    # Tests automatisés (141 tests hors ligne/API + 4 tests LLM opt-in, 145 au total)
```

## Documentation clé
- [docs/contrat_technique_modelisation.md](docs/contrat_technique_modelisation.md) : contrat d'interface `BaseRetriever`, schémas Pydantic, validation croisée, journal CSV, règles Git et environnement `uv`.
- [docs/protocole_evaluation.md](docs/protocole_evaluation.md) : métriques (`Succès@5`, `Rappel@5`, matrice 6 cas), découpage `Validation` / `Test`, bootstrap apparié 95 %, seuils de refus/doute et grille de fidélité LLM.
- [docs/consignes_etiquetage.md](docs/consignes_etiquetage.md) : règles d'étiquetage multi-articles, frontière `dans_le_champ` / `hors_champ` / `doute`, renvois externes, traçabilité `origine` et schéma JSON à 26 champs.
- [docs/architecture_pipeline.md](docs/architecture_pipeline.md) : choix de `RapidOCR`, alternatives/contreparties et guide d'extension modulaire (remplacement d'OCR ou d'étape sans casser le reste).
- [docs/methode_exploration_donnees.md](docs/methode_exploration_donnees.md) : grille d'exploration textuelle, contrôle qualité post-OCR et critères de conformité légale.
- [notebooks/01_exploration.ipynb](notebooks/01_exploration.ipynb) et [reports/rapport_exploration.md](reports/rapport_exploration.md) : exploration exécutable des 441 articles et 270 questions, audit avant/après nettoyage et conséquences pour la recherche documentaire.
- [notebooks/02_modelisation.ipynb](notebooks/02_modelisation.ipynb) et [reports/journal_experiences.csv](reports/journal_experiences.csv) : comparaison complète sur `validation.json` (TF-IDF, BM25, 3 modèles d'embeddings, hybrides, Cross-Encoder, réglage hors-pli et ablation du refus).
- [docs/modeles_recherche.md](docs/modeles_recherche.md) : fiche détaillée de tous les modèles évalués (fonctionnement, pertinence sur le corpus et résultats comparés).
- [docs/guide_llm.md](docs/guide_llm.md) : configuration `.env` multi-clés et multi-modèles (`LiteLLM`), contrat `LLMBackend`, DTO et ajout/retrait de fournisseurs.
- [notebooks/03_evaluation_test.ipynb](notebooks/03_evaluation_test.ipynb) et `src/evaluation/` : passage unique verrouillé sur `test.json`, bootstrap apparié 95 %, métriques de refus (`resume_refus`) et analyse d'erreurs.
- [notebooks/04_comparaison_couts.ipynb](notebooks/04_comparaison_couts.ipynb) : synthèse comparative des embeddings, recalibrage du filtre amont (`alpha = 0,04`) et coûts temps/mémoire CPU/GPU.
- [docs/surveillance_modele.md](docs/surveillance_modele.md) : suivi opérationnel en production (`logs/app.jsonl` sans PII), seuils d'alerte, veille réglementaire et procédure de mise à jour (`v1.1`).

## Sources et licences des données

- **Corpus juridique :** *Loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso* (**441 articles**), promulguée par **décret n° 2026-0613/PF du 25 mai 2026** et publiée au **Journal Officiel Spécial N°23 du 29 mai 2026** (Assemblée législative du Peuple / Présidence du Faso). Texte législatif officiel public burkinabè, librement réutilisable.
- **Fichiers bruts locaux (`data/raw/`, conservés intacts) :**
  - `LOI_2026_decret_2026_0613 pf_promulguant_loi_n°013-2026_alp_code_travail_Burkina_Faso_cp.pdf` (127 pages, scan officiel du Journal Officiel) ;
  - `decret_no2026-0613_code_du_travail_new.pdf` (128 pages, copie scannée avec couche OCR préalable auditée et corrigée via `src/ingestion/parser.py` et 30 correctifs visuels dans `data/overrides_articles.json`).
- **Jeu d'évaluation (`data/processed/jeu_evaluation_270.json`) :** 270 questions (206 étiquetées « aveugle » et 64 « equipe »), sans donnée personnelle. Le formulaire anonyme initial n'ayant donné aucune question exploitable, l'ensemble des 270 questions provient d'une génération synthétique (Google Gemini) en étapes séparées, suivie d'une relecture par nos contributeurs (`data/processed/origine_questions.csv` les réétiquette `generee_ia_relue`, et les retours datés dans `data/processed/revue_juriste_270.csv` restent en cours de consolidation avec la juriste ; méthode : `docs/conception_jeu_evaluation.md` et `docs/origine_questions_evaluation.md`). Les étiquettes historiques « aveugle » et « equipe » ne désignent donc pas de vraies questions d'usagers (voir `reports/rapport_evaluation.md`).
- **Outils d'extraction, d'analyse et licences :** `RapidOCR` (licence Apache-2.0), `PyMuPDF`, `spaCy`, `nltk` (`SnowballStemmer`), `scikit-learn`, `matplotlib` et `seaborn` ; aucune donnée personnelle ni clé API stockée sur le dépôt.


## Installation (environnement Python)

```bash
# Par défaut (CPU : Windows, Linux, macOS) :
uv sync

# Optionnel (PC équipé d'un GPU NVIDIA CUDA) :
uv sync --group gpu --config-file uv.gpu.toml

cp .env.example .env   # puis renseigner vos clés fournisseur et LLM_MODELS (voir docs/guide_llm.md)
```

**Note matériel et premier téléchargement :**
- **GPU multi-constructeurs / repli CPU :** le code détecte automatiquement CUDA (NVIDIA), ROCm (AMD Linux), DirectML (AMD/Intel sous Windows) et CoreML (Apple Silicon), avec repli automatique sur CPU. Pour activer l'accélération hors NVIDIA, installez `onnxruntime-directml` (Windows) ou `onnxruntime-rocm` (Linux).
- **Modèles pré-entraînés (`.cache/fastembed/`) :** au premier lancement complet avec embeddings et Cross-Encoder, environ **4,6 Go** sont téléchargés automatiquement depuis HuggingFace avec barres de progression (prévoir ~5 Go d'espace disque libre et une connexion internet). Les exécutions suivantes utilisent le cache local sans réseau. Les tests unitaires (`unittest`) et l'option `--no-semantic` fonctionnent immédiatement hors ligne.

## Démarrage rapide du prototype (<= 15 min, sans clé API requise)

Toutes les commandes ci-dessous s'exécutent depuis le dossier `Projet_Integrateur_Equipe7/`.

```bash
# 1. Installer les dépendances (ou : pip install -r requirements.txt)
uv sync

# 2. Construire ou régénérer l'index (.npz), le filtre Stage 1 et models/fiche_modele.json (profil standard GPU)
uv run python -m src.app.build_index

# Variante sans GPU / licence commerciale MIT (hybride sans Cross-Encoder) :
uv run python -m src.app.build_index --profile cpu

# Variante légère recommandée sur connexion lente (~0,22 Go) :
uv run python -m src.app.build_index --profile light

# 3. Vérifier la suite hors ligne complète (aucune clé API requise)
uv run python -m unittest discover -s tests -v

# 4a. Lancer l'interface web Streamlit (accessible sur http://localhost:8501)
uv run streamlit run src/app/interface.py

# 4b. Ou lancer l'API REST FastAPI (documentation interactive sur http://127.0.0.1:8000/docs)
uv run uvicorn src.app.api:app --reload
```

**Fonctionnement sans clé API et connexion interface / API :**
- Si l'API FastAPI (`uvicorn src.app.api:app --reload`) est active sur `http://127.0.0.1:8000` (ou via `API_BASE_URL`), l'interface Streamlit s'y connecte automatiquement ; sinon elle bascule sur le service local embarqué.
- Si `.env` est absent ou qu'aucune clé LLM n'est renseignée, l'interface sélectionne automatiquement le mode **Hors connexion (articles officiels uniquement)** ; en mode `Complet`, toute panne ou absence de clé déclenche une bascule propre vers les extraits classés (`bascule_degradee = true`).
- Pour activer le profil `light` comme profil par défaut dans l'API et l'interface, modifiez `"default_profile": "light"` dans [config/prototype_config.json](config/prototype_config.json) (ou définissez `PROTOTYPE_PROFILE=light`) après avoir exécuté `--profile light`.
- Changer de modèle d'embeddings, de poids ou de seuil dans [config/prototype_config.json](config/prototype_config.json) puis relancer `uv run python -m src.app.build_index` met à jour `models/` sans modifier le code Python.

### Exécution sur Google Colab (CPU ou GPU)

Les notebooks [notebooks/01_exploration.ipynb](notebooks/01_exploration.ipynb) et [notebooks/02_modelisation.ipynb](notebooks/02_modelisation.ipynb) s'exécutent directement sur Google Colab sans modification :
1. Ouvrez `notebooks/02_modelisation.ipynb` sur Colab (onglet GitHub) en environnement **CPU** ou **GPU T4**.
2. Cliquez sur **Exécution → Tout exécuter** : la première cellule clone automatiquement le dépôt (si absent), détecte le mode CPU/GPU, installe les dépendances manquantes (`requirements-colab.txt` / `onnxruntime-gpu` si GPU) et lance toute la chaîne de modélisation.

## Utilisation des scripts (`scripts/`)

Toutes les commandes ci-dessous s'exécutent depuis le dossier `Projet_Integrateur_Equipe7/` (auto-détection GPU CUDA avec repli automatique sur CPU).

### 1. Extraction PDF & OCR local (`scripts/extract_code_pdf_ocr.py`)

Extrait les 441 articles depuis les deux PDF officiels placés dans `data/raw/`, applique les correctifs vérifiés (`data/overrides_articles.json`) et exporte `data/processed/code_travail_2026_articles_verifies.{json,csv}` :

```bash
# Extraction OCR complète des deux PDF (auto GPU CUDA ou CPU parallèle)
uv run python scripts/extract_code_pdf_ocr.py --run-adobe-ocr --run-scan-ocr

# Forcer l'exécution CPU (ou --force pour recalculer le cache OCR)
uv run python scripts/extract_code_pdf_ocr.py --run-adobe-ocr --run-scan-ocr --device cpu

# Exporter des pages isolées en PNG pour contrôle visuel (sans écraser le corpus)
uv run python scripts/extract_code_pdf_ocr.py --render-pages 5,55,127 --render-source adobe --render-only
```

### 2. Contrôle qualité & split 70/30 (`scripts/qa_and_split_dataset.py`)

Vérifie le schéma, les quotas (`270` questions, `aveugle` vs `equipe`, multi-articles), les fuites lexicales, les doublons TF-IDF, les PII, le benchmark BM25, l'accord inter-annotateurs et le découpage stratifié groupé par `famille_id` (`random_state = 42`) :

```bash
# Audit complet + export CSV juriste + simulation du split 70/30 (sans gel)
uv run python scripts/qa_and_split_dataset.py \
  --input data/processed/jeu_evaluation_270.json \
  --corpus data/processed/code_travail_2026_articles_verifies.json \
  --mode full --run-bm25 --dry-run-split \
  --export-jurist-csv data/processed/revue_juriste_270.csv \
  --report reports/rapport_qa.md

# Gel définitif de validation.json (189) et test.json (81)
uv run python scripts/qa_and_split_dataset.py \
  --input data/processed/jeu_evaluation_270.json \
  --corpus data/processed/code_travail_2026_articles_verifies.json \
  --mode full --split --out-dir data/processed \
  --report reports/rapport_qa_split.md
```

### 3. Comparaison des moteurs de recherche sur `validation.json` (`scripts/run_retrieval_experiments.py`)

Nous comparons les références (`TF-IDF brut`, `BM25 brut`), les variantes lexicales enrichies, les 3 modèles d'embeddings denses et les fusions hybrides réglées hors-pli sur `validation.json` uniquement (`test.json` reste verrouillé), puis ajoutons les résultats horodatés dans `reports/journal_experiences.csv` *(le reclassement par Cross-Encoder et l'ablation du filtre de refus amont sont exécutés dans `notebooks/02_modelisation.ipynb`)* :

```bash
# Suite complète (embeddings GPU/CPU auto-détecté) + génération des figures :
uv run python scripts/run_retrieval_experiments.py --generate-plots

# Exécution rapide 100 % hors ligne (modèles lexicaux seuls, sans embeddings) :
uv run python scripts/run_retrieval_experiments.py --no-semantic

# Forcer un périphérique précis (cpu, cuda, dml, rocm, coreml) :
uv run python scripts/run_retrieval_experiments.py --device cpu
```

### 4. Autres scripts d'évaluation et d'export (`scripts/`)

```bash
# Comparaison des modèles d'embeddings pré-entraînés contre BM25 (validation uniquement)
uv run python scripts/run_comparaison_embeddings.py

# Expérience d'affinage progressif E0-E3 sur multilingual-e5-small
uv run python scripts/run_affinage.py

# Recalibrage hors-pli du filtre amont Stage 1 sur validation
uv run python scripts/run_recalibrage_refus.py

# Export de l'audit manuel de fidélité (CSV + interface HTML hors ligne)
uv run python scripts/export_audit_fidelite.py

# Conversion d'un rapport Markdown vers DOCX / PDF
uv run python scripts/export_rapport_docx.py --entree reports/rapport_evaluation.md
```

### 5. Tests automatisés (`tests/`)

```bash
# Exécution complète (141 tests réussis, dont 5 API ; 4 tests LLM réels ignorés par défaut) :
uv run python -m unittest discover -s tests -v
```

Pour exécuter les tests d'intégration LLM réels avec les clés de `.env` (PowerShell) :

```powershell
$env:RUN_LIVE_LLM_TESTS="1"; uv run python -m unittest tests/test_generation.py tests/test_safety.py tests/test_security_suite.py -v
```

## Licence

- **Code du dépôt :** licence **MIT** (voir [LICENSE](LICENSE)).
- **Modèles pré-entraînés :** `intfloat/multilingual-e5-large` (`MIT`) et `jinaai/jina-reranker-v2-base-multilingual` (`CC-BY-NC-4.0`, usage non commercial uniquement ; pour un déploiement commercial, utiliser le profil hybride sans Cross-Encoder).
- **Bibliothèques :** `rank-bm25` pour BM25 et `RapidOCR` pour l'OCR (`Apache-2.0` toutes les deux).

## Règles Git
- Aucun travail direct sur `main` : toute tâche passe par une branche dédiée et une **Pull Request relue** par au moins un autre membre.
- Aucune donnée personnelle ni clé d'API ne doit être commitée sur ce dépôt.
- `data/raw/` n'est jamais modifié manuellement : toute préparation passe par un script dans `src/ingestion/` écrivant vers `data/processed/`.
