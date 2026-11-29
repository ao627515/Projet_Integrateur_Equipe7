# Journal de bord : Assistant Code du travail burkinabè

Ce journal consigne l'avancement technique, les décisions prises à l'issue des contrôles qualité et les évolutions actées par rapport au plan initial ([docs/plan_projet.md](plan_projet.md)), sans modifier ce dernier.

---

## Journal des sessions (19/11 au 29/11/2026)

| Date | Activités réalisées | Décisions et résultats vérifiés | Référents |
| :--- | :--- | :--- | :--- |
| **19/11 – 22/11** | Initialisation technique, structuration du dépôt et rédaction de la documentation de référence (`README.md`, `docs/plan_projet.md`, `docs/protocole_evaluation.md`, `docs/architecture_pipeline.md`). | Premier commit poussé sur GitHub, tableau Kanban activé, `≥ 1` Pull Request relue fusionnée par chacun des `3` contributeurs ; `.gitignore` configuré hors `.env` et `scratch/`. | OUEDRAOGO A. Aziz, COMPAORE Alexis, Tous |
| **23/11** | Extraction locale PDF + **OCR** (reconnaissance optique de caractères) via `RapidOCR` sur les deux PDF officiels (`127` et `128` pages) avec `scripts/extract_code_pdf_ocr.py`, et rédaction de `docs/consignes_etiquetage.md`. | Rejet de la couche OCR préalable bruitée (`96` articles avec `U+FFFD`) ; production de `441` articles (`1..441`) dans `data/processed/code_travail_2026_articles_verifies.{json,csv}` avec `6` premiers correctifs visuels dans `data/overrides_articles.json`. | TAPSOBA Faridatou |
| **24/11 (matin)** | Constitution, contrôle qualité et gel du découpage stratifié groupé `70/30` sur `data/processed/jeu_evaluation_270.json` (`270` questions validées, `206 aveugle` / `64 equipe`) via `scripts/qa_and_split_dataset.py`. | `0` erreur, `0` fuite lexicale, `0` PII ; `validation.json` (`189` fiches, `sha256=b6bc2935e429557e3bd0df3f8888b4bf108916b81b09d31b9cafa3ea2ca9d775`) et `test.json` (`81` fiches verrouillées, `sha256=8eb33c71a1651a2f966826550712082030298c178e51cd1d548edfea304c28f2`) gelés sans fuite de `famille_id` (`reports/rapport_qa_split.md`). | TAPSOBA Faridatou, COMPAORE Alexis |
| **24/11 (après-midi)** | Exploration complète dans `notebooks/01_exploration.ipynb` (articles, questions, croisement), audit qualité sur 6 dimensions et nettoyage correctif à la source. | Découverte de `61` articles avec anomalies post-OCR résiduelles ; correction via `src/ingestion/parser.py` (tampons marginaux, en-têtes `Section` multi-lignes, `CHAPITRE 5`) et passage de `6` à `30` entrées vérifiées sur PNG dans `data/overrides_articles.json`. Régénération (`61 -> 0` anomalie), ajout de `tests/test_corpus_quality.py` (5 tests OK) et mise à jour de `reports/rapport_exploration.md`. | Tous (3 contributeurs) |
| **28/11** | Mise en place du module de recherche (`src/retrieval/` avec contrat `BaseRetriever`, `representations.py`, `bm25.py`, `tfidf.py`, `hybrid.py`, `refusal.py`, `evaluation.py`), du script `scripts/run_retrieval_experiments.py`, des tests `tests/test_retrieval.py`, du notebook `notebooks/02_modelisation.ipynb` et de `requirements.txt`. | `test.json` (`81` q.) maintenu verrouillé (`assert_not_test_dataset`). Sur `validation.json` (`StratifiedGroupKFold`, `k=5`, `seed=42`), `TF-IDF brut` devance `BM25 brut` (`20,2 %` contre `13,3 %` en `Succès@5 aveugle`), `BM25 enrichi` atteint `29,8 %` (`+16,5` pts sur `BM25 brut`) et `Hybride RRF (BM25 enrichi + TF-IDF char 3-5)` atteint `34,6 % (± 10,7)` en `Succès@5 aveugle` et `34,2 % (± 7,5)` en `Rappel@5 aveugle`. Limite observée : refus hors champ hors-pli à `22,9 %` en lexical pur. | OUEDRAOGO A. Aziz, Tous |
| **29/11** | Découpe modulaire SOLID (`catalog.py`, `journal.py`, `tuning.py`), ajout des embeddings ONNX multi-GPU/CPU (`embeddings.py`, `semantic.py` sur 3 modèles contrastés : `MiniLM-L12-v2`, `mpnet-base-v2`, `multilingual-e5-large`), élargissement de la grille hybride (`w_bm25 = 0,1..0,6`), ajout du Cross-Encoder (`reranker.py`, `jina-reranker-v2-base-multilingual`), ablation hors-pli du refus (`refusal_benchmark.py`), `5` graphiques de modélisation, `docs/modeles_recherche.md` et indicateurs de chargement (`tqdm`). | `Reglage OOF : Hybride (BM25 0,1 + E5-large)` atteint `64,7 % / 61,3 %`. Le reclassement par Cross-Encoder (`150,6 ms/q` sur GPU CUDA) porte les performances à **`75,1 % (± 7,3)` en `Succès@5 aveugle`** et **`70,2 % (± 7,7)` en `Rappel@5 aveugle`** (`79/140` acceptations complètes, `+61,8` pts sur `BM25 brut`). L'ablation hors-pli du refus (`A..D`) double le rejet hors champ (`31,4 % -> 60,0 %`, `AUC-ROC 0,780`), confirmant la nécessité du 2e filtre aval via le LLM ; `14` tests unitaires verts (`test.json` verrouillé). | OUEDRAOGO A. Aziz, Tous |

---

## Évolutions par rapport au plan initial (`docs/plan_projet.md`)

1. **Sorties conservées dans les notebooks (`notebooks/01_exploration.ipynb` et `notebooks/02_modelisation.ipynb`) :**
   - *Plan initial :* `docs/plan_projet_synthese.md` indiquait de vider les sorties des notebooks avant commit.
   - *Décision retenue :* nous conservons les sorties et les graphiques intégrés (`13` figures d'exploration et `5` figures de modélisation) afin que les analyses restent directement lisibles sur GitHub, tout en maintenant les fichiers PNG exportés à jour dans `reports/figures/`.
2. **Avancement des risques `R1` et `R2` :**
   - **Risque `R1` (jeu d'évaluation) :** le statut *« attente juriste »* noté dans `docs/plan_projet.md` est levé (`270/270` fiches validées) ; `scripts/qa_and_split_dataset.py --mode full --split` a gelé `validation.json` (`189`) et `test.json` (`81`) avec `Erreurs=0`, `Fuites=0` et `0` fuite de `famille_id` (`reports/rapport_qa_split.md`).
   - **Risque `R2` (qualité OCR du corpus) :** l'audit exploratoire a complété le contrôle initial (`441/441` présents) en éliminant `61` défauts résiduels de découpage et de marge (`17` débuts tronqués, `23` fins sans ponctuation, `20` caractères parasites, `4` mots collés), verrouillés par `tests/test_corpus_quality.py` (`5/5` tests passés).

---

## Rétrospective de la semaine et prochaines actions

- **Ce qui a bien fonctionné :** la séparation entre données brutes immuables (`data/raw/`), cache OCR reproductible et correctifs explicites (`data/overrides_articles.json`) a permis de corriger et régénérer les `441` articles en quelques secondes sans ré-exécuter l'OCR sur les `255` pages.
- **Actions immédiates :**
  1. Implémenter la génération par modèle de langage (`src/generation/`) avec le prompt système versionné agissant en 2e filtre de refus sur les 5 articles retenus par le Cross-Encoder.
  2. Déverrouiller une seule fois `data/processed/test.json` (`81` questions) pour l'évaluation finale : intervalles de confiance **bootstrap** apparié à 95 % ($B=10\,000$ tirages), mesure combinée du refus hors champ (`≥ 80 %`), relecture manuelle d'au moins 30 réponses et essai métier (`≥ 10` testeurs).
