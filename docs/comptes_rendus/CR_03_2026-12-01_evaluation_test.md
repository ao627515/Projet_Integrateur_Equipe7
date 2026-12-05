# Compte rendu n° 03 : Passage unique sur le jeu de test

- **Date :** 1er décembre 2026 (mise en forme complétée le 02 décembre)
- **Participants :** COMPAORE Alexis Awossonoyi, TAPSOBA Faridatou, OUEDRAOGO Abdoul Aziz
- **Objet :** Validation finale avant test, passage unique sur `data/processed/test.json` (`81` questions) et synthèse des résultats.

---

## 1. Décisions actées et livrables vérifiés

- **Calibration du prompt sur validation (`f7c6377`, `89e1294`) :** itération du prompt système (`1.0` vers `1.1`) sur les `189` questions de `validation.json` (refus hors champ `91,4 %`, faux refus `17,1 %`, `0` citation inventée).
- **Bootstrap et métriques de refus (`47290d7`, `a0e6554`, `e165afe`) :** implémentation du bootstrap apparié tiré par `famille_id` ($B = 10\,000$ tirages avec remise), des intervalles de confiance sur le refus, les faux refus et l'AUC, ainsi que des graphiques d'intervalles.
- **Passage unique sur `test.json` (`commit 89e1294`, archivé dans `344e1a9`) :**
  - Exécution dans `notebooks/03_evaluation_test.ipynb` (`779,8 s`, coût API `0,0621 $`, verrou `RUN_UNIQUE_TEST_PASS = False` remis en place).
  - **Résultats clés :** `Succès@5 aveugle = 68,9 %` (`+55,6 pts` contre `BM25 brut`, `+53,3 pts` contre `BM25 enrichi` à `15,6 %`), `Rappel@5 aveugle = 57,0 %`, refus hors champ `86,7 %` (`13/15`), `0/68` citation inventée, prudence `doute = 83,3 %` (`5/6`).
  - **Points ouverts identifiés :** faux refus global à `13,3 %` (`8/60`, au-dessus de la cible `≤ 10 %`, dont `4` issus du filtre amont), `12,3 %` (`10/81`) des réponses au-dessus de `10 s` (`P95 = 20,9 s`, moyenne `7,98 s`), et audit manuel de fidélité (`≥ 30` réponses) à réaliser.
- **Rapport synthétique (`ef718e4`, `PR #21` le 02/12) :** condensation de `reports/rapport_evaluation.md` avec export Word et renvoi des détails vers `reports/analyse_erreurs_test.md`.

## 2. Répartition des contributions (Git et PR)

- **OUEDRAOGO Abdoul Aziz :** cascade LLM (`src/generation/`), passage unique `test.json`, archivage brut, fusions `PR #15`, `#16`, `#20`, `#21`.
- **COMPAORE Alexis :** bootstrap apparié et intervalles de confiance (`47290d7`, `e165afe`), tracé d'intervalles (`a0e6554`), édition courte du rapport (`ef718e4`), fusion `PR #19`.
- **TAPSOBA Faridatou :** relecture et fusion des `PR #17` et `#18`.

## 3. Prochaines actions

1. Dédupliquer `reports/journal_experiences.csv` et versionner `uv.lock`.
2. Exécuter l'audit manuel de fidélité en double annotation (`30` réponses de validation et `30` réponses de test).
3. Recalibrer `Stage1RefusalFilter` sur `validation.json` uniquement pour réduire les faux refus amont.
4. Documenter l'origine réelle des `270` questions et lancer une collecte de vraies questions d'usagers.
