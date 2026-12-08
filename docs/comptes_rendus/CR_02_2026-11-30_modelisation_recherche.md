# Compte rendu n° 02 : Modélisation comparative et calibration du refus

- **Date :** 30 novembre 2026 (sessions du 28/11 au 30/11)
- **Participants :** COMPAORE Alexis Awossonoyi, TAPSOBA Faridatou, OUEDRAOGO Abdoul Aziz
- **Objet :** Comparaison des moteurs de recherche (lexicaux, denses, hybrides, reclassement), calibration du filtre de refus amont et préparation de la couche LLM.

---

## 1. Décisions actées et livrables vérifiés

- **Contrat technique et environnement (`022b701`, `f0664a6`, `f3ed34d`, `6eeba59`, `120470e`) :** formalisation de `docs/contrat_technique_modelisation.md`, mise à jour des dépendances `uv` et `requirements.txt`, portabilité Google Colab CPU/GPU.
- **Verrou du jeu de test (`179f74d`, `assert_not_test_dataset`) :** toute la modélisation et la sélection d'hyperparamètres s'exécutent exclusivement sur `validation.json` (`189` questions, `StratifiedGroupKFold`, `k = 5`, `seed = 42`).
- **Comparaison des moteurs (`7cf2117` à `6173211`) :**
  - Références lexicales : `BM25 brut` (`13,3 %` de `Succès@5 aveugle`), `TF-IDF brut` (`20,2 %`), `BM25 enrichi` (`29,8 %`), `Hybride RRF lexical` (`34,6 %`).
  - Recherche dense et hybride : parmi `MiniLM-L12-v2`, `mpnet-base-v2` et `multilingual-e5-large`, `E5-large` domine (`63,8 %`), passe à `64,7 %` en hybride (`BM25 0,1 + E5 0,9`) et atteint **`75,1 % (± 7,3)`** avec le reclasseur Cross-Encoder (`jina-reranker-v2-base-multilingual`).
- **Refus amont et analyse d'erreurs (`e1e4fdf`, `a39ec89`) :** refonte de `Stage1RefusalFilter` (calibration hors-pli `cross_val_predict`, marge binomiale, `6` signaux non colinéaires `C = 0,1`, vue en `3` zones) ramenant les faux refus hors-pli sous `10 %` (`6,4 %` pour la variante D, `37,1 %` de rejet hors champ, confirmant la nécessité d'un second filtre LLM) ; ajout du module d'analyse d'erreurs (`a39ec89`) et du client `LiteLLM` (`324a78a`).

## 2. Répartition des contributions (Git et PR)

- **OUEDRAOGO Abdoul Aziz :** architecture `src/retrieval/`, embeddings ONNX, Cross-Encoder, calibration hors-pli, client `LiteLLM`, fusion `PR #14`.
- **COMPAORE Alexis :** structure et parties 1, 2 et 4 de `notebooks/02_modelisation.ipynb`, `requirements.txt`, contrat technique, contrôle SHA-256 (`50a8ec4` à `8553419`).
- **TAPSOBA Faridatou :** module d'analyse d'erreurs (`a39ec89`), relecture et fusion des `PR #1` et `#13`.

## 3. Prochaines actions

1. Finaliser la cascade LLM (`src/generation/`), le bootstrap apparié par famille (`src/evaluation/`) et valider le prompt système sur `validation.json`.
2. Exécuter le passage unique sur `test.json` et rédiger le rapport d'évaluation.
3. Assainir `reports/journal_experiences.csv` (commits propres) et comparer systématiquement à `BM25 enrichi`.
