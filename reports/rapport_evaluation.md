# Rapport d'évaluation intermédiaire sur le jeu de test

Ce rapport présente le passage unique de notre assistant documentaire sur le jeu de test (`81` questions). L'assistant porte sur la *loi n° 013-2026/ALP portant Code du travail au Burkina Faso* (`441` articles). Les seuils fixés avant le test dans `docs/protocole_evaluation.md` sont conservés. Le détail figure dans `reports/analyse_erreurs_test.md`.

**Ce qui évolue par rapport à la première lecture :**
- le titre devient « évaluation intermédiaire » ;
- le gain est aussi mesuré contre la **meilleure référence lexicale** (`BM25 enrichi`), pas seulement contre la plus faible ;
- une section décrit la **limite liée à la construction du jeu** ;
- la part des réponses au-delà de `10 s` est ajoutée.

Le test **n'a pas été relancé** : tous les chiffres nouveaux sont recalculés à partir de `reports/resultats_test_par_question.csv`.

## 1. Système évalué et protocole

Le système a été figé sur `validation.json` (`189` questions) avant l'ouverture de `test.json`.

- **Recherche en deux étages.** Une fusion pondérée (`BM25 enrichi` `0,1` + `multilingual-e5-large` `0,9`) présélectionne `15` articles. Un Cross-Encoder (`jina-reranker-v2-base-multilingual`) garde ensuite les `5` meilleurs.
- **Refus en cascade.** Un filtre logistique amont (`6` signaux de scores) précède le modèle `claude-haiku-5-5` (prompt `1.1`, température `0`), qui répond, refuse ou demande une précision.

Le test compte :
- `60` questions dans le champ, dont `45` étiquetées « aveugle » et `15` « équipe » ;
- `15` questions hors champ ;
- `6` questions en zone de doute ;
- `16` paires de reformulations.

Passage unique le `01/12/2026` : `commit 89e1294`, `779,8 s`, `0,0621 $`, `0` réponse dégradée.

Les intervalles de confiance à `95 %` (IC 95 %) viennent d'un bootstrap apparié tiré par familles de questions (`10 000` tirages, graine `42`). Un écart est significatif si son IC exclut `0`.

## 2. Résultats de recherche

`Succès@5` vaut 1 si l'article principal est dans le top-5. `Rappel@5` est la part des articles attendus retrouvés dans le top-5.

| Système | `Succès@5` aveugle (`n = 45`) | `Rappel@5` aveugle | `Succès@5` global (`n = 60`) | `Rappel@5` global |
| :--- | :---: | :---: | :---: | :---: |
| BM25 brut | `13,3 %` | `12,2 %` | `15,0 %` | `14,2 %` |
| TF-IDF brut | `13,3 %` | `13,3 %` | `15,0 %` | `15,0 %` |
| BM25 enrichi *(meilleure référence lexicale)* | `15,6 %` | `13,3 %` | `16,7 %` | `15,6 %` |
| Hybride (`BM25` + `E5`) | `57,8 %` | `51,1 %` | `61,7 %` | `53,3 %` |
| **Chaîne retenue** (Hybride + Cross-Encoder) | **`68,9 %`** | **`57,0 %`** | **`66,7 %`** | **`55,3 %`** |

**Choix de la référence.** `BM25 enrichi` est la meilleure méthode lexicale en validation croisée (`Succès@5` aveugle `29,8 % ± 9,1`, journal du `01/12/2026`). C'est donc la référence la plus exigeante pour juger le gain. Le BM25 brut reste affiché comme référence officielle du protocole.

| Comparaison | Écart `Succès@5` [IC 95 %] | Écart `Rappel@5` [IC 95 %] | Verdict |
| :--- | :---: | :---: | :--- |
| **Chaîne vs BM25 enrichi**, aveugle (`n = 45`) | **`+53,3 pts`** `[+34,1 ; +71,4]` | **`+43,7 pts`** `[+31,5 ; +55,7]` | Significatif |
| Chaîne vs BM25 enrichi, global (`n = 60`) | `+50,0 pts` `[+33,9 ; +65,5]` | `+39,7 pts` `[+29,2 ; +50,5]` | Significatif |
| Hybride vs BM25 enrichi, aveugle | `+42,2 pts` `[+25,0 ; +59,2]` | `+37,8 pts` `[+22,9 ; +52,8]` | Significatif |
| Chaîne vs BM25 brut, aveugle | `+55,6 pts` `[+36,7 ; +74,4]` | `+44,8 pts` `[+34,1 ; +56,4]` | Significatif |
| Chaîne vs Hybride, aveugle | `+11,1 pts` `[+0,0 ; +22,7]` | `+5,9 pts` `[-4,9 ; +17,1]` | Non significatif |

Face à la meilleure référence lexicale, l'écart reste large et son IC exclut nettement `0`. La part principale du gain provient de la recherche sémantique (hybride). L'apport du Cross-Encoder n'est pas établi sur le test.

**Prudence sur l'ampleur du gain.** Deux éléments invitent à lire ces écarts comme un **maximum** plutôt que comme une mesure exacte :
- `BM25 enrichi` passe de `29,8 %` en validation à `15,6 %` sur le test, une chute liée à l'écart lexical entre questions et articles ;
- la construction du jeu défavorise les méthodes lexicales (section 3).

*Figure associée : `reports/figures/fig_bootstrap_gains_test.png`.*

## 3. Limite liée à la construction du jeu de questions

> Les questions étiquetées « aveugle » devaient venir d'un formulaire anonyme rempli par des personnes n'ayant pas lu la loi. Le formulaire n'a donné aucune question utilisable. Pour tenir les délais, **les 270 questions ont été produites par une chaîne de sessions IA (Google Gemini)** : des fiches de faits sans vocabulaire juridique construites à partir des articles visés, une rédaction par des sessions séparées qui ne voyaient pas le Code, un contrôle de naturel et des contrôles anti-fuite lexicale. Les 64 questions « equipe » ont été réécrites par la même chaîne. L'annotation et la double annotation (accord de `87,65 %` sur l'article principal) ont été faites par deux sessions IA distinctes, et non par deux personnes. Les validations humaines sont la relecture interne de toutes les questions et la validation des 270 fiches par la juriste. La méthode est décrite dans `docs/conception_jeu_evaluation.md` et `docs/reconstitution_generation_questions.md` ; les échanges bruts avec Gemini n'ont pas été archivés. L'étiquette d'origine est corrigée dans `data/processed/origine_questions.csv`.

Conséquences pour la lecture des résultats :
- **L'indicateur « aveugle » n'est pas démontré.** Certaines questions reprennent la formulation de leur article : `Q014`, `Q106`, `Q145` et `Q244` reprennent les articles `318`, `326`, `312` et `185`. Les fiches de faits étant tirées des articles visés, le lien avec la loi reste indirect mais réel. L'indicateur mesure donc des questions générées à partir de la loi, pas de vraies questions d'usagers.
- **Le biais joue contre le lexical.** Le jeu a été construit pour limiter les reprises de mots de la loi : au plus `30 %` de mots communs avec les articles attendus, et durcissement des consignes si BM25 dépassait `65 %` de `Succès@5` sur le pilote (`docs/conception_jeu_evaluation.md`, section 2.2). BM25 ne trouvait aucune bonne réponse sur le pilote hors registre soutenu (`0 %`) et `14,5 %` sur le jeu final (`docs/reconstitution_generation_questions.md`, sections 4 et 5). Cela pénalise BM25 et TF-IDF par construction et gonfle l'écart avec les méthodes sémantiques.
- **Vérification prévue sur le terrain.** Nous constituons un petit lot de **vraies questions d'usagers**, recueillies auprès de personnes extérieures et jamais consultées avant l'évaluation finale (`docs/collecte_questions_usagers.md`). C'est sur ce lot que le gain sera confirmé ou corrigé.

## 4. Refus hors champ, faux refus et zone de doute (`n = 81`)

Toute décision autre que `repondre` compte comme un refus.

| Étape évaluée | Refus hors champ (`n = 15`, cible `≥ 80 %`) | Faux refus (`n = 60`, cible `≤ 10 %`) | Prudence doute (`n = 6`) | `AUC-ROC` amont |
| :--- | :---: | :---: | :---: | :---: |
| Filtre amont seul | `46,7 %` `[20,0 ; 73,3]` | `6,7 %` `[1,5 ; 13,7]` | `33,3 %` | `0,739` `[0,568 ; 0,888]` |
| **Cascade complète** | **`86,7 %`** `[66,7 ; 100]` | **`13,3 %`** `[5,4 ; 22,4]` | **`83,3 %`** | `0,739` |

**Refus hors champ.** Le vérificateur LLM fait passer les refus hors champ de `7/15` à `13/15`. Avec `15` questions, le dépassement de la cible n'est pas établi statistiquement. Deux questions hors champ passent quand même : `Q108` (agent public) et `Q171` (indemnisation CNSS).

**Faux refus.** Les faux refus (`8/60`, soit `13,3 %`) **dépassent la cible de `10 %`**. Ils ont deux causes, à parts égales :
- `4` refus du filtre amont alors que le bon article était trouvé ;
- `4` refus du LLM sur des questions dont l'article principal manquait dans le top-15.

Le LLM ne refuse jamais à tort quand l'article principal lui est fourni (`0/36`). Le filtre amont a depuis été recalibré en validation croisée sur la validation avec `alpha = 0,04` : ses faux refus passent de `6,4 %` à `1,4 %` `[0,0 ; 3,6]` (`-5,0 pts` `[-8,9 ; -1,5]`). Ces chiffres sont mesurés sur les données de réglage, donc optimistes ; ils seront confirmés sur le lot de vraies questions d'usagers.

*Figure associée : `reports/figures/fig_test_refus_cascade.png`.*

## 5. Fidélité des réponses, latence et coût

**Fidélité.** Le contrôle automatique ne trouve **aucune citation inventée** : sur les `68` appels LLM, tous les articles cités font partie du top-5 fourni. Ce contrôle ne dit pas si la réponse est juste sur le fond. L'**audit manuel** porte sur `30` réponses du test et `30` de la validation (`reports/audit_fidelite_test_30.csv`), dont `10` en double annotation (accord sur les verdicts : `100 %`, kappa `1,0` ; sur le test, `nombres_exacts` atteint `90,0 %`, kappa `0,80`, et `renvoi_respecte` `70,0 %`, kappa `0,444`, contre `0,81` en validation avant arbitrage). Sur le test, **`60,0 %`** des réponses sont fidèles (`18/30`), pour une cible de `85 %` ; aucun nombre n'est faux et le prompt est entièrement respecté dans `93,3 %` des cas. La validation donne `63,3 %` (`19/30`). La cause principale est la recherche : la plupart des réponses incomplètes manquent un article attendu absent des 5 articles fournis (`reports/audit_fidelite_test_30_bilan.json`). La juriste a relu `10` fiches du test : elle est d'accord avec nous sur `6` fiches, plus sévère sur `3` (`Q001` jugée incomplète, `Q029` et `Q042` jugées erronées) et plus favorable sur `1` (`Q036`). Avec son avis, le taux de réponses fidèles du test descend à `56,7 %` (`17/30`) (`reports/audit_fidelite_test_30_juriste.csv`, `reports/audit_fidelite_juriste_bilan.md` ; validation et renvois externes non encore relus).

**Latence de bout en bout** (`n = 81`, avec LLM) :

| Moyenne | Médiane | P95 | Réponses `> 10 s` |
| :---: | :---: | :---: | :---: |
| `7,98 s` | `7,00 s` | `20,9 s` | **`12,3 %`** (`10/81`) |

La moyenne respecte la cible de `10 s`, mais une réponse sur huit la dépasse. La recherche seule prend en moyenne `2,1 s`. Le reste vient de l'appel au LLM.

**Coût de l'API.** Le test a utilisé `68` appels LLM : `162 104` jetons en entrée et `91 799` en sortie, soit `0,0621 $`. Cela fait environ **`0,077 $` pour `100` questions**. La mesure détaillée sur machine locale est dans `src/evaluation/couts.py`.

## 6. Analyse des erreurs (synthèse)

- **Registre de langue :** le registre soutenu reste le plus difficile (`Succès@5 = 50,0 %`, `n = 14`), contre `76,9 %` pour le registre populaire.
- **Étages de recherche :** `13/60` articles principaux sont absents du top-15 initial, ce qui est le principal frein. Le Cross-Encoder apporte `7` gains et `4` régressions.
- **Reformulations :** sur les `16` paires, `7` réussissent sur les deux versions, `5` sont instables et `4` échouent deux fois.

## 7. Bilan face aux critères du protocole

| Critère | Objectif | Résultat | Statut |
| :--- | :--- | :--- | :--- |
| Recherche vs BM25 brut (aveugle) | `≥ +10 pts`, IC `> 0` | `+55,6 pts` `[+36,7 ; +74,4]` | **Atteint** |
| Recherche vs BM25 enrichi (aveugle) | `≥ +10 pts`, IC `> 0` | `+53,3 pts` `[+34,1 ; +71,4]` | **Atteint**, ampleur probablement surestimée (section 3) |
| Refus hors champ (`n = 15`) | `≥ 80 %` | `86,7 %` `[66,7 ; 100]` | **Atteint**, non établi statistiquement |
| Faux refus (`n = 60`) | `≤ 10 %` | `13,3 %` `[5,4 ; 22,4]` | **Non atteint** sur le test ; filtre recalibré depuis, à confirmer sur de vraies questions |
| Zone de doute (`n = 6`) | Prudence | `83,3 %` (`5/6`) | **Partiel** |
| Citations inventées (`68` appels) | `0 %` | `0,0 %` | **Atteint** |
| Réponses fidèles (audit manuel, `n = 30`) | `≥ 85 %` | `60,0 %` (`18/30`), `56,7 %` avec l'avis de la juriste ; `0 %` d'erreur sur les nombres | **Non atteint** |
| Latence | moyenne `< 10 s` | `7,98 s` ; `12,3 %` des réponses `> 10 s` | **Atteint en moyenne**, queue lente |

**Conclusion intermédiaire.** La chaîne retenue dépasse nettement toutes les références lexicales, mais le jeu de questions surestime probablement l'écart. Le gain sera vérifié sur de vraies questions d'usagers. Restent ouverts : les faux refus au-dessus de `10 %` (filtre recalibré, à confirmer), la fidélité de fond des réponses (`60,0 %` selon nos annotateurs et `56,7 %` avec l'avis de la juriste, contre `85 %` visés, surtout faute d'articles complémentaires dans le top-5) et la latence des réponses les plus lentes.
