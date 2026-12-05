# Compte rendu n° 04 : Coûts, recalibrage, fidélité et prototype applicatif

- **Date :** 4 décembre 2026 (sessions du 03/12 au 04/12)
- **Participants :** COMPAORE Alexis Awossonoyi, TAPSOBA Faridatou, OUEDRAOGO Abdoul Aziz
- **Objet :** Audit de fidélité, transparence sur les données, comparaison coûts/latences, recalibrage du refus et livraison du prototype web et API.

---

## 1. Décisions actées et livrables vérifiés

### A. Hygiène, transparence des données et audit de fidélité (03–04/12)
- **Reproductibilité (`7112ba6`, `PR #22`) :** `uv.lock` suivi dans Git (`!uv.lock` dans `.gitignore`), déduplication de `reports/journal_experiences.csv` et avertissement sur les commits non propres.
- **Origine des 270 questions (`b0f5d75`, `0f52e8e`, `PR #33`, `#35`) :** le formulaire anonyme initial n'ayant donné aucune question exploitable, nous avons documenté la génération synthétique via Google Gemini dans `docs/reconstitution_generation_questions.md`, `docs/origine_questions_evaluation.md` et `README.md`, puis réétiqueté les `270` questions en `generee_ia_relue` dans `data/processed/origine_questions.csv` sans modifier `validation.json` ni `test.json`.
- **Audit de fidélité (`60d3f03`, `d53a328`, `af4af2a`, `a348130`, `3319554`, `PR #23`, `#24`, `#29`) :** double annotation sur `30` réponses de validation et `30` réponses de test (`kappa = 1,0` sur les verdicts). Résultats : `63,3 %` (validation) et `60,0 %` (test) fidèles (sous la cible `≥ 85 %` principalement faute d'articles complémentaires dans le top-5), **`0 %` d'erreur numérique** et **`93,3 %` de respect du prompt**.
- **Rapport d'évaluation révisé (`256cf68`, `29a67c9`, `PR #28`) :** ajout de la référence `BM25 enrichi` (`15,6 %` en test), publication de la part au-delà de `10 s` (`12,3 %`) et section sur la limite de construction du jeu.

### B. Comparaison coûts/performances et recalibrage (`v0.6-j6`)
- **Recalibrage Stage 1 (`e9d1c0e`, `9226c54`, `c6fab55`, `55c040b`, `PR #25`) :** choix de `alpha = 0,04` en validation croisée groupée sur `validation.json`, réduisant les faux refus amont hors-pli de `6,4 %` à `1,4 %` `[0,0 ; 3,6]`.
- **Embeddings et transfert progressif (`edb096a`, `041f675`, `6345e3b`, `PR #26`, `#37`) :** benchmark de modèles pré-entraînés, fiches modèles et transfert progressif sur `multilingual-e5-small` (`63,8 %` sur validation, `0,47 Go`, licence `MIT`, surapprentissage après l'époque `2` noté avec transparence).
- **Coûts hors ligne et arbitrage (`a99eb52`, `5ea5f2a`, `PR #27`, `#31`, `#32`, `#34`) :** dans `notebooks/04_comparaison_couts.ipynb` et `reports/conclusion_j6.md`, maintien de la chaîne complète avec Cross-Encoder (`CC-BY-NC-4.0`) sur GPU, et bascule sur **hybride `BM25 + e5-large` sans Cross-Encoder** sur CPU (`0,64 s` en moyenne, `0 % > 10 s`, licence `MIT`).

### C. Application web et API (`v0.7-j7`) et nettoyage documentaire
- **Sécurité, service, API et interface (`5195796` à `36a50dc`, `PR #36`) :** garde-fou contre les demandes illicites (`src/generation/safety.py`, prompt `1.2`), détection des données personnelles avant envoi, index précalculé (`models/articles_index.npz`), fiche modèle (`models/fiche_modele.json`), API FastAPI (`src/app/api.py`), interface Streamlit adaptable PC/smartphone avec mode dégradé local « articles seulement » (`src/app/interface.py`), télémétrie sans donnée personnelle (`logs/app.jsonl`) et guide de surveillance (`docs/surveillance_modele.md`).
- **Nettoyage (`41e5e67`) :** suppression des fichiers doublons `*_synthese.md`.

## 2. Répartition des contributions (Git et PR)

- **TAPSOBA Faridatou (`biabkaahfa`) :** tests et script de recalibrage Stage 1 (`e9d1c0e`, `9226c54`, `c6fab55`, `55c040b`), fusions `PR #23`, `#24`, `#27`.
- **COMPAORE Alexis (`AlexZoldick`) :** mesures de coûts CPU (`a99eb52`), audit fidélité et accord (`a348130`, `3319554`), rapport d'évaluation révisé (`256cf68`, `29a67c9`), protocole de collecte terrain (`fceafd4`, `c97bc0e`), conclusion coûts/architecture, réétiquetage `origine_questions.csv` (`0f52e8e`), fusions `PR #22`, `#26`, `#28` à `#37`.
- **OUEDRAOGO Abdoul Aziz (`ao627515`) :** hygiène journal/`uv.lock`, outillage d'audit fidélité, benchmark et transfert embeddings (`edb096a`, `041f675`), notebook 04 final, sécurité/index/API/UI/surveillance (`5195796` à `36a50dc`), fusion `PR #25`.

## 3. Actions restantes avant mise en production (`v1.0`)

1. Finaliser les preuves de relecture juriste (`data/processed/revue_juriste_270.csv`, colonne `avis_juriste` sur l'audit fidélité) et publier les métriques de double annotation des `81` fiches.
2. Ouvrir puis clôturer la collecte de vraies questions d'usagers (`docs/collecte_questions_reelles_J7.md`), réaliser l'essai utilisateurs (`≥ 10` testeurs) et comparer notre chaîne à `BM25 enrichi` sur ces vraies questions.
3. Valider l'installation sur une machine tierce, enregistrer une vidéo de démonstration (`≤ 2 min`) et poser le tag `v1.0`.
