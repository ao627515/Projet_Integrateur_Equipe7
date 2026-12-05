# Compte rendu n° 01 : Initialisation, corpus OCR et jeu d'évaluation

- **Date :** 24 novembre 2026 (synthèse de la phase du 19/11 au 24/11)
- **Participants :** COMPAORE Alexis Awossonoyi, TAPSOBA Faridatou, OUEDRAOGO Abdoul Aziz
- **Objet :** Mise en ligne du dépôt GitHub, extraction OCR du corpus juridique et constitution du jeu d'évaluation.

---

## 1. Décisions actées et livrables vérifiés

- **Gouvernance et confidentialité :** la charte signée (23/11/2026) et l'accord avec la juriste (`SOULAMA Grace Hope`) restent conservés hors du dépôt public, tout comme `.env` et `scratch/` ignorés par `.gitignore`.
- **Plan et protocole (`04b3c29`) :** publication de `docs/plan_projet.md`, `docs/protocole_evaluation.md` et `docs/consignes_etiquetage.md` pour l'assistant sur la loi n° 013-2026/ALP (`441` articles, décret n° 2026-0613/PF du 25 mai 2026).
- **Corpus juridique (`f0b675b`, `1596124`) :** rejet de la couche OCR Adobe bruitée (`96` articles avec `U+FFFD`), extraction locale via `PyMuPDF` et `RapidOCR` (`scripts/extract_code_pdf_ocr.py`, `src/ingestion/`), résolution des `61` anomalies détectées (`30` correctifs PNG persistants dans `data/overrides_articles.json`) et verrouillage par `tests/test_corpus_quality.py` (`5/5` tests verts).
- **Jeu d'évaluation et découpage (`fcd1edc`) :** gel de `data/processed/validation.json` (`189` questions) et `data/processed/test.json` (`81` questions) via `scripts/qa_and_split_dataset.py` (stratification `(strate, origine)`, groupement par `famille_id`, `random_state = 42`, `0` fuite lexicale, `0` donnée personnelle).
- **Exploration (`911eb59`) :** exécution de `notebooks/01_exploration.ipynb`, génération des `13` figures et rédaction de `reports/rapport_exploration.md` (recouvrement lexical de `8,7 %` hors mots vides justifiant la recherche hybride et l'indexation à l'article entier sous `512` tokens).

## 2. Répartition des contributions

- **COMPAORE Alexis :** coordination générale, conformité juridique et suivi du planning.
- **TAPSOBA Faridatou :** qualité du corpus, consignes d'étiquetage et contrôles OCR.
- **OUEDRAOGO Abdoul Aziz :** structuration du dépôt et publication des commits initiaux sur `main` (`a89b32e` à `521be53`).
- **Règle de travail :** ouvrir systématiquement des branches dédiées et des Pull Requests relues entre les trois comptes GitHub à partir de la phase de modélisation.

## 3. Prochaines actions

1. Développer le module de recherche (`src/retrieval/`) et le notebook `notebooks/02_modelisation.ipynb` via des Pull Requests croisées.
2. Consolider les preuves datées de validation juridique dans `data/processed/revue_juriste_270.csv`.
