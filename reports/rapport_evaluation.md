# Rapport d'évaluation finale sur le jeu de test

Ce rapport présente les résultats officiels du passage unique de notre assistant documentaire, dédié à la *loi n° 013-2026/ALP portant Code du travail au Burkina Faso* (`441` articles), sur le jeu de test (`81` questions). Les seuils fixés avant le test dans `docs/protocole_evaluation.md` sont conservés tels quels. Le détail complet figure dans `reports/analyse_erreurs_test.md`.

## 1. Système évalué et protocole

Le système a été entièrement figé sur `validation.json` (`189` questions) avant d'ouvrir `test.json`. La **recherche en deux étages** présélectionne `15` articles par fusion pondérée (`BM25 enrichi` `0,1` et `multilingual-e5-large` `0,9`), puis un **Cross-Encoder** (`jina-reranker-v2-base-multilingual`) les reclasse pour garder le top-5. Le **refus en cascade** combine un filtre logistique amont (`6` signaux de scores) et le modèle de langage `claude-haiku-5-5` (prompt `v1.1`, température `0`), qui répond, refuse ou demande une précision.

Le jeu de test compte `60` questions dans le champ (`45` rédigées à l'aveugle, indicateur principal, et `15` par l'équipe), `15` hors champ, `6` en zone de doute et `16` paires de reformulations. Le passage unique a eu lieu le `01/12/2026` (`commit 89e1294`, `779,8 s`, `0,0621 $`, `0` réponse dégradée). Les intervalles de confiance à `95 %` (IC 95 %) proviennent d'un bootstrap apparié tiré par familles de questions (`10 000` tirages) : un écart est significatif si son IC exclut `0`.

## 2. Résultats de recherche (`n = 60`)

`Succès@5` mesure la présence de l'article principal dans le top-5 et `Rappel@5` la part des articles attendus retrouvés.

| Système | `Succès@5` aveugle (`n = 45`) | `Rappel@5` aveugle | `Succès@5` global (`n = 60`) | `Rappel@5` global |
| :--- | :---: | :---: | :---: | :---: |
| BM25 brut *(référence)* | `13,3 %` | `12,2 %` | `15,0 %` | `14,2 %` |
| TF-IDF brut | `13,3 %` | `13,3 %` | `15,0 %` | `15,0 %` |
| BM25 enrichi | `15,6 %` | `13,3 %` | `16,7 %` | `15,6 %` |
| Hybride (`BM25` + `E5`) | `57,8 %` | `51,1 %` | `61,7 %` | `53,3 %` |
| **Chaîne retenue** (Hybride + Cross-Encoder) | **`68,9 %`** | **`57,0 %`** | **`66,7 %`** | **`55,3 %`** |

| Comparaison (aveugle, `n = 45`) | Écart `Succès@5` [IC 95 %] | Écart `Rappel@5` [IC 95 %] | Verdict |
| :--- | :---: | :---: | :--- |
| Chaîne retenue vs BM25 brut | **`+55,6 pts`** `[+36,7 ; +74,4]` | **`+44,8 pts`** `[+34,1 ; +56,4]` | Significatif |
| Hybride vs BM25 brut | `+44,4 pts` `[+27,3 ; +62,2]` | `+38,9 pts` `[+25,8 ; +52,6]` | Significatif |
| Chaîne retenue vs Hybride | `+11,1 pts` `[+0,0 ; +22,7]` | `+5,9 pts` `[-4,9 ; +17,1]` | Non significatif |

La cible du protocole (`≥ +10 pts` sur BM25 avec un IC strictement positif) est largement atteinte, sur les `45` questions aveugles comme sur les `60` questions (`+51,7 pts` `[+36,7 ; +67,2]`). Les gains face à TF-IDF et BM25 enrichi sont du même ordre (`+53` à `+56 pts`, IC `> 0`). L'essentiel du gain vient du passage à la recherche hybride : l'apport du Cross-Encoder n'est pas statistiquement établi sur le test.

*Figure associée : `reports/figures/fig_bootstrap_gains_test.png`.*

## 3. Refus hors champ, faux refus et zone de doute (`n = 81`)

Toute décision autre que `repondre` compte comme un refus.

| Étape évaluée | Refus hors champ (`n = 15`, cible `≥ 80 %`) | Faux refus (`n = 60`, cible `≤ 10 %`) | Prudence doute (`n = 6`) | `AUC-ROC` amont |
| :--- | :---: | :---: | :---: | :---: |
| Filtre amont seul | `46,7 %` `[20,0 ; 73,3]` | `6,7 %` `[1,5 ; 13,7]` | `33,3 %` | `0,739` `[0,568 ; 0,888]` |
| **Cascade complète** | **`86,7 %`** `[66,7 ; 100]` | **`13,3 %`** `[5,4 ; 22,4]` | **`83,3 %`** | `0,739` `[0,568 ; 0,888]` |

Le vérificateur LLM fait passer le refus des questions hors champ de `7/15` à `13/15`. Avec seulement `15` questions, le dépassement de la cible de `80 %` n'est toutefois pas statistiquement établi. Les faux refus (`8/60`) dépassent le seuil de `10 %`, sans que l'écart soit significatif ; ils se répartissent en `4` refus du filtre amont alors que le bon article était trouvé (rang 1 pour `3` d'entre eux) et `4` refus du LLM sur des questions dont l'article principal manquait dans le top-15. Le LLM ne refuse jamais à tort quand l'article principal lui est fourni (`0` sur `36` questions). Deux questions hors champ passent (`Q108`, agent public, et `Q171`, indemnisation CNSS) et `5` questions de doute sur `6` évitent une réponse directe (`1` clarification, `4` refus).

*Figure associée : `reports/figures/fig_test_refus_cascade.png`.*

## 4. Analyse des erreurs (synthèse)

- **Registre de langue :** le registre soutenu reste le plus difficile (`Succès@5 = 50,0 %`, `n = 14`) contre `76,9 %` pour le registre populaire.
- **Étages de recherche :** `13/60` articles principaux sont absents du top-15 initial, principal frein ; le Cross-Encoder apporte `7` gains et `4` régressions.
- **Reformulations :** sur les `16` paires, `7` réussissent sur les deux versions, `5` sont instables et `4` échouent deux fois.

## 5. Bilan face aux critères du protocole

| Critère | Objectif | Résultat officiel | Statut |
| :--- | :--- | :--- | :--- |
| Recherche (aveugle, `n = 45`) | `≥ +10 pts` vs BM25, IC `> 0` | `+55,6 pts` `[+36,7 ; +74,4]` en `Succès@5` | **Atteint** |
| Refus hors champ (`n = 15`) | `≥ 80 %` | `86,7 %` `[66,7 ; 100]` | **Atteint** (non établi, `n = 15`) |
| Faux refus (`n = 60`) | `≤ 10 %` | `13,3 %` `[5,4 ; 22,4]` | **Non atteint** (écart non significatif) |
| Zone de doute (`n = 6`) | Prudence | `83,3 %` (`5/6`) | **Partiel** |
| Citations inventées (`68` appels LLM) | `0 %` | `0,0 %` | **Atteint** |
| Latence moyenne | `< 10 s` | `7,98 s` (médiane `7,00 s`, P95 `20,9 s`) | **Atteint** |

Les principales limites sont la couverture de recherche (registre soutenu, articles absents du top-15), les faux refus du filtre amont et la faible taille des strates hors champ et doute. Les prochaines étapes sont l'audit manuel de fidélité sur au moins `30` réponses, le prototype web léger et l'essai auprès d'au moins `10` testeurs.
