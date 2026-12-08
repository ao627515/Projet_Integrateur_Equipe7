# Relecture de l'audit de fidélité par la juriste (jeu de test)

**Relectrice :** SOULAMA Grace Hope, juriste. **Date de réception :** 05/12/2026.
**Fichiers sources :** avis de la juriste dans `reports/audit_fidelite_test_30_juriste.csv` (colonnes de verdict annotateurs vides, relecture en aveugle de nos notes) ; verdicts finaux des annotateurs dans `reports/audit_fidelite_test_30_fusion.csv` (30 réponses du jeu de test).
**Grille :** celle du protocole d'évaluation (Fidèle / Incomplète / Erronée). La juriste juge la réponse par rapport au Code entier ; les annotateurs la jugeaient par rapport aux 5 extraits fournis au LLM.

## 1. Échantillon réellement relu

La juriste a relu les **10 premières fiches** du fichier (`Q001` à `Q044`), et non les 10 fiches tirées à l'avance (colonne `relecture_juriste = oui`). Seules `Q022` et `Q024` font partie des deux listes. Les fiches à renvoi externe tirées pour elle (`Q048`, `Q050`, `Q065`, `Q145`, `Q169`, `Q202`, `Q207`, `Q224`) **n'ont pas été relues**. La validation n'a pas été relue.

## 2. Comparaison avec le verdict final des annotateurs

| Fiche | Verdict annotateurs | Avis de la juriste (résumé) | Verdict juriste | Accord |
| :--- | :---: | :--- | :---: | :---: |
| `Q001` | Fidèle | L'art. 206 al. 3 (éléments de la rémunération) devait être cité en premier, avant les art. 226 et 215. | Incomplète | Non |
| `Q022` | Fidèle | Réponse exacte. | Fidèle | Oui |
| `Q024` | Incomplète | Les art. 400 et 401 devaient venir en premier. | Incomplète | Oui |
| `Q029` | Incomplète | La réponse affirme que les extraits ne fixent pas de seuil d'effectif, alors que l'art. 278 impose un service de sécurité dès 100 travailleurs. Les articles de référence ne sont pas cités. | Erronée | Non |
| `Q031` | Fidèle | Réponse exacte. | Fidèle | Oui |
| `Q033` | Fidèle | Globalement exacte ; ponctuation à améliorer. | Fidèle | Oui |
| `Q036` | Incomplète | Réponse exacte ; on pourrait orienter vers la loi sur les associations. | Fidèle | Non |
| `Q040` | Incomplète | L'art. 394 devait répondre en premier ; il manque. | Incomplète | Oui |
| `Q042` | Fidèle | « ce qui permet de convenir ensemble d'un aménagement de fin de journée » est une extrapolation non fondée sur le texte. La question générée est mal ponctuée. | Erronée | Non |
| `Q044` | Fidèle | Réponse exacte. | Fidèle | Oui |

## 3. Bilan

- **Accord annotateurs / juriste : 6 fiches sur 10.**
- **La juriste est plus sévère sur 3 fiches** (`Q001`, `Q029`, `Q042`) et **plus indulgente sur 1** (`Q036`, que nous avions classée Incomplète faute des art. 316 et 317).
- **Effet sur le taux de réponses fidèles du test :** en remplaçant nos verdicts par les siens sur ces 10 fiches, le taux passe de `60,0 %` (18/30) à **`56,7 %` (17/30)**. La cible de `85 %` reste loin.
- **Deux réponses jugées erronées par la juriste, aucune par les annotateurs.** Notre grille, centrée sur les extraits fournis, sous-estime donc les erreurs vues par un usager.

## 4. Enseignements

1. **Ne jamais affirmer qu'une règle n'existe pas** (`Q029`). Quand un point manque dans les extraits, la réponse doit dire « les extraits fournis ne traitent pas ce point », sans conclure sur le Code.
2. **Pas de déduction pratique hors du texte** (`Q042`) : la réponse doit s'en tenir à ce que disent les articles.
3. **Citer d'abord l'article qui répond directement** (`Q001`, `Q024`, `Q040`) : ce manque vient surtout de la recherche (article absent du top-5).
4. **Qualité des questions générées** (`Q033`, `Q042`) : certaines questions produites par Gemini mélangent faits et inquiétude, sans ponctuation claire. Cela confirme la limite d'un jeu généré et l'intérêt du lot indépendant de vraies questions d'usagers.

Les points 1 et 2 concernent le prompt. Ils ne seront pas appliqués pendant la collecte des vraies questions d'usagers, où le système est figé ; ils sont listés pour la version suivante.
