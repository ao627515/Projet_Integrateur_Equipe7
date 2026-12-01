# Rapport d'évaluation finale sur le jeu de test

Ce rapport présente les résultats officiels du passage unique de notre assistant documentaire sur le jeu de test (`data/processed/test.json`, `81` questions), dédié à la *loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso* (`441` articles, promulguée par décret n° 2026-0613/PF du `25 mai 2026`, publiée au Journal Officiel Spécial N°23 du `29 mai 2026`). Il synthétise les sorties enregistrées dans `notebooks/03_evaluation_test.ipynb`, `reports/resultats_bruts_test.json` et `reports/journal_experiences.csv` sans modifier aucun critère fixé avant le test dans `docs/protocole_evaluation.md`.

---

## 1. Contexte et périmètre du passage unique

Avant toute ouverture de `data/processed/test.json`, l'intégralité du système a été figée sur `data/processed/validation.json` (`189` questions) :

- **Recherche en deux étages :** présélection de `15` articles candidats par fusion pondérée (`BM25 enrichi` poids `0,1` + `intfloat/multilingual-e5-large` poids `0,9`), suivie d'un reclassement dans le top-5 par **Cross-Encoder** (`jinaai/jina-reranker-v2-base-multilingual`), un modèle neuronal qui note conjointement la question et chaque article candidat.
- **Refus et génération en cascade (`CascadeAssistant`) :** un premier filtre logistique hors-pli (`Stage1RefusalFilter`, basé sur `6` signaux de scores et de marge) rejette les questions nettement éloignées du Code, puis le modèle de langage `anthropic/claude-haiku-5-5` (prompt système `v1.1`, `temperature = 0,0`, sortie JSON contrôlée) rédige la réponse ou déclenche un refus/une clarification.
- **Composition de `test.json` (`n = 81`) :** `60` questions `dans_le_champ` (`45` `aveugle` formulées sans accès au Code, `15` `equipe`, `9` avec `renvoi_externe`, `45` multi-articles soit `75,0 %`), `15` `hors_champ`, `6` en zone de `doute`, et `16` paires de reformulations (`FAM_01` à `FAM_16`).
- **Exécution unique :** lancée le `01/12/2026` sur le `commit 89e1294` (`779,8 s` au total, `0` réponse dégradée, `0` citation inventée sur `68` appels au LLM, coût API de `0,0621 $`). Le verrou `RUN_UNIQUE_TEST_PASS = False` a été rétabli juste après l'exécution.

---

## 2. Résultats de recherche (`dans_le_champ`, `n = 60`)

Nous mesurons deux indicateurs complémentaires sur les `5` premiers articles retournés (`top-5`) : `Succès@5` (présence de l'article principal attendu dans le top-5) et `Rappel@5` (part moyenne des articles attendus retrouvés dans le top-5).

### 2.1 Comparaison des cinq systèmes

| Modèle évalué | `Succès@5` `aveugle` (`n = 45`) | `Rappel@5` `aveugle` (`n = 45`) | `Succès@5` `equipe` (`n = 15`) | `Rappel@5` `equipe` (`n = 15`) | `Succès@5` global (`n = 60`) | `Rappel@5` global (`n = 60`) | `renvoi_externe` (`n = 9`) `S@5` / `R@5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ref 2 : BM25 brut** *(référence officielle)* | `13,3 %` | `12,2 %` | `20,0 %` | `20,0 %` | `15,0 %` | `14,2 %` | `11,1 %` / `5,6 %` |
| **Ref 1 : TF-IDF brut** | `13,3 %` | `13,3 %` | `20,0 %` | `20,0 %` | `15,0 %` | `15,0 %` | `33,3 %` / `20,4 %` |
| **Modele 1 : BM25 enrichi** | `15,6 %` | `13,3 %` | `20,0 %` | `22,2 %` | `16,7 %` | `15,6 %` | `22,2 %` / `14,8 %` |
| **Hybride (`BM25 0,1 + E5-large`)** | `57,8 %` | `51,1 %` | `73,3 %` | `60,0 %` | `61,7 %` | `53,3 %` | `88,9 %` / `63,0 %` |
| **Chaîne retenue (`Hybride + Cross-Encoder`)** | **`68,9 %`** | **`57,0 %`** | `60,0 %` | `50,0 %` | **`66,7 %`** | **`55,3 %`** | **`100,0 %`** / **`70,4 %`** |

*Figure associée : `reports/figures/fig_test_comparaison_modeles.png`.*

Sur la grille à `6` cas de la chaîne retenue (`n = 60`) : `19` acceptations complètes (`31,7 %`, article principal présent et `Rappel@5 ≥ 0,80`), `15` succès partiels (`25,0 %`), `6` couvertures insuffisantes (`10,0 %`, `Succès@5 = 1` mais `Rappel@5 ≤ 0,40`), `0` inversion (`0,0 %`), `4` ambiguïtés critiques (`6,7 %`) et `16` échecs francs (`26,7 %`).

### 2.2 Bootstrap apparié à 95 % (`B = 10 000` tirages par blocs `famille_id`)

Le **bootstrap** est une méthode statistique de rééchantillonnage avec remise qui estime l'incertitude d'un écart de performance à `95 %` (`IC 95 %`). L'écart est solide lorsque toute la fourchette reste strictement positive (`> 0`).

| Comparaison (`Chaîne retenue` vs référence) | Périmètre | Écart `Succès@5` (`IC 95 %`) | Écart `Rappel@5` (`IC 95 %`) | Verdict statistique |
| :--- | :--- | :---: | :---: | :--- |
| vs **BM25 brut** | `aveugle` (`n = 45`) | **`+55,6 pts`** `[+36,7 ; +74,4]` | **`+44,8 pts`** `[+34,1 ; +56,4]` | **Solide** (cible `≥ +10 pts` dépassée) |
| vs **BM25 brut** | `toutes` (`n = 60`) | `+51,7 pts` `[+36,7 ; +67,2]` | `+41,1 pts` `[+31,4 ; +51,2]` | **Solide** |
| vs **TF-IDF brut** | `aveugle` (`n = 45`) | `+55,6 pts` `[+37,2 ; +72,9]` | `+43,7 pts` `[+32,9 ; +54,9]` | **Solide** |
| vs **BM25 enrichi** | `aveugle` (`n = 45`) | `+53,3 pts` `[+34,1 ; +71,4]` | `+43,7 pts` `[+31,5 ; +55,7]` | **Solide** |
| vs **Hybride (`BM25 + E5`)** | `aveugle` (`n = 45`) | `+11,1 pts` `[+0,0 ; +22,7]` | `+5,9 pts` `[-4,9 ; +17,1]` | Tendance positive non significative à `95 %` |
| vs **Hybride (`BM25 + E5`)** | `toutes` (`n = 60`) | `+5,0 pts` `[-4,8 ; +14,8]` | `+1,9 pts` `[-8,0 ; +11,6]` | Non significatif à `95 %` |
| *Hybride (`BM25 + E5`) vs **BM25 brut*** | `aveugle` (`n = 45`) | `+44,4 pts` `[+27,3 ; +62,2]` | `+38,9 pts` `[+25,8 ; +52,6]` | **Solide** |

L'essentiel du gain vient donc du passage à la recherche hybride : contre l'Hybride, l'apport du Cross-Encoder n'est pas statistiquement établi sur `test.json` (borne basse à `+0,0 pt` en `Succès@5` `aveugle`).

*Figure associée : `reports/figures/fig_bootstrap_gains_test.png`.*

---

## 3. Refus hors champ, faux refus dans le champ et zone de doute (`n = 81`)

Selon la convention unifiée du protocole, toute décision différente de `repondre` (`refuser_hors_champ` ou `demander_clarification`) compte comme un refus ou une non-réponse.

Les intervalles entre crochets sont des IC 95 % par bootstrap tiré par familles (`B = 10 000`, `bootstrap_refus`).

| Étape évaluée | Refus `hors_champ` (`n = 15`, cible `≥ 80 %`) | Faux refus `dans_le_champ` (`n = 60`, cible `≤ 10 %`) | Prudence `doute` (`n = 6`) | Clarification directe `doute` (`n = 6`) | `AUC-ROC` amont |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Selected_FiltreAmont`** *(1er étage seul)* | `46,7 %` (`7/15`) `[20,0 ; 73,3]` | `6,7 %` (`4/60`) `[1,5 ; 13,7]` | `33,3 %` (`2/6`) | `0,0 %` (`0/6`) | `0,739` `[0,568 ; 0,888]` |
| **`Selected_CascadeLLM`** *(cascade complète)* | **`86,7 %`** (`13/15`) `[66,7 ; 100]` | **`13,3 %`** (`8/60`) `[5,4 ; 22,4]` | **`83,3 %`** (`5/6`) | `16,7 %` (`1/6`) | `0,739` `[0,568 ; 0,888]` *(signal amont)* |

Avec `15` questions `hors_champ`, l'IC du refus de la cascade descend à `66,7 %` : le résultat observé dépasse la cible de `80 %` sans que cela soit statistiquement établi. L'IC des faux refus contient le seuil de `10 %` : le dépassement observé n'est pas non plus statistiquement établi.

*Figure associée : `reports/figures/fig_test_refus_cascade.png`.*

### 3.1 Décomposition des `8/60` refus `dans_le_champ` (`13,3 %`)

Toutes les non-réponses `dans_le_champ` sont des `refuser_hors_champ` (`faux_refus_strict = 13,3 %` ; `clarif_dans_le_champ = 0,0 %`). Leur analyse individuelle sépare deux comportements distincts :

| Étape responsable | Volume | Questions (`article_principal`) | Présence dans le top-5 | Interprétation |
| :--- | :---: | :--- | :--- | :--- |
| **Filtre amont (`stage1_retrieval`)** | `4/60` (`6,7 %`) | `Q038` (art. 89), `Q183` (art. 313), `Q148` (art. 431), `Q199` (art. 58) | `4/4` présents (rang 1 et `Rappel@5 = 100 %` pour `Q183`, `Q148`, `Q199` ; rang 3 pour `Q038`) | **Vrais faux refus** : le classifieur logistique bloque (`prob_hc` de `0,699` à `0,845`) alors que le moteur de recherche avait trouvé le bon article. |
| **Vérificateur LLM (`stage2_llm`)** | `4/60` (`6,7 %`) | `Q023` (art. 401), `Q051` (art. 83), `Q006` (art. 111), `Q089` (art. 152) | Article principal absent du top-5 et du top-15 initial pour `4/4` (`Succès@5 = 0`) ; pour `Q023`, un article secondaire attendu figurait dans le top-5 (`Rappel@5 = 0,5`) | **Refus protecteurs** : `0 %` de sur-refus LLM quand l'article attendu est fourni ; la cause est l'échec de recherche en amont et le refus évite une réponse erronée. |

La ventilation par origine (éclairage complémentaire : la cible de `10 %` porte sur les `60` questions `dans_le_champ`) :
- sur **`aveugle` (`n = 45`)**, `8,9 %` (`4/45`) ;
- sur **`equipe` (`n = 15`)**, `4` questions sont refusées (`26,7 %` : `Q148` et `Q199` bloquées par le filtre amont, `Q006` et `Q089` refusées par le LLM faute d'article pertinent dans le contexte).

### 3.2 Analyse des cas `hors_champ` et `doute`

- **Questions `hors_champ` non bloquées (`2/15`) :** `Q108` (infirmière recrutée par concours de l'État, donc agent public relevant d'un autre statut, `prob_s1 = 0,479`) et `Q171` (indemnisation CNSS après accident de chantier avec meuleuse, `prob_s1 = 0,241`).
- **Zone de `doute` (`n = 6`) :** `5/6` (`83,3 %`) évitent une réponse directe erronée (`1` `demander_clarification`, `4` `refuser_hors_champ`), tandis que `1/6` obtient une réponse directe (`repondre`).

---

## 4. Analyse des erreurs de recherche et stabilité

L'audit détaillé des `60` questions `dans_le_champ` (`reports/figures/fig_analyse_erreurs_test_selected.png`) met en évidence les sources d'erreurs suivantes :

- **Écart selon le registre de langue :** le registre `populaire` obtient `Succès@5 = 76,9 %` (`n = 26`, `Rappel@5 = 64,1 %`), le registre `courant` atteint `65,0 %` (`n = 20`, `51,7 %`), alors que le registre `soutenu` recule à `50,0 %` (`n = 14`, `44,0 %`, `42,9 %` d'échecs francs).
- **1er étage (`top-15`) contre 2e étage (`Cross-Encoder` `top-5`) :** le 1er étage atteint `Succès@5 = 61,7 %` et place l'article principal dans ses `15` premiers candidats pour **`78,3 %`** des questions (`47/60`). Le Cross-Encoder progresse à `66,7 %` (`33` succès conservés, `7` gains dont un gain de `+25,0 pts` en registre `courant`), mais provoque `4` régressions (`Q029`, `Q158`, `Q161` et un cas sur `equipe`) et ne promeut pas `3` cas présents dans le top-15 (`Q036`, `Q021` et `1` autre). Le principal frein reste les **`13/60` articles absents du top-15 initial**.
- **Stabilité sur les `16` paires `FAM` :** `7` paires réussissent sur les deux formulations (`2/2`), `5` sont instables (`1/2` : `FAM_01`, `FAM_02`, `FAM_04`, `FAM_05`, `FAM_10`, souvent liées à un changement de registre `soutenu` / `populaire`), et `4` échouent sur les deux versions (`0/2` : `FAM_03`, `FAM_06`, `FAM_09`, `FAM_15`). L'indice de Jaccard moyen entre les deux top-5 d'une même paire vaut `0,231` et l'accord au rang 1 vaut `18,8 %`.

---

## 5. Bilan face aux critères du protocole et acceptation opérationnelle

### 5.1 Tableau de synthèse face aux objectifs initiaux

| Critère | Objectif du protocole | Résultat officiel (`test.json`) | Statut |
| :--- | :--- | :--- | :--- |
| **Recherche (`aveugle`, `n = 45`)** | Gain `≥ +10 pts` vs `BM25 brut` (`IC 95 % > 0`), sans régression `R@5` | `S@5 = 68,9 %` (`+55,6 pts`, IC `[+36,7 ; +74,4]`), `R@5 = 57,0 %` (`+44,8 pts`, IC `[+34,1 ; +56,4]`) | **Atteint** |
| **Refus `hors_champ` (`n = 15`)** | `≥ 80 %` | `86,7 %` (`13/15`), IC 95 % `[66,7 ; 100]` | **Atteint** (non établi statistiquement, `n = 15`) |
| **Faux refus `dans_le_champ` (`n = 60`)** | `≤ 10 %` | `13,3 %` (`8/60`), IC 95 % `[5,4 ; 22,4]` (`8,9 %` sur `aveugle`, `4/60` refus protecteurs) | **Non atteint** (écart non significatif) |
| **Zone `doute` (`n = 6`)** | Prudence sans réponse péremptoire erronée | `83,3 %` de prudence (`5/6` : `1` clarif., `4` refus, `1` rép.) | **Partiel** |
| **Citations inventées (`n = 68` appels LLM)** | `0 %` | **`0,0 %`** (`0/68`, `0` dégradé) | **Atteint** |
| **Latence** | `< 10 s` en moyenne (vs PDF 127 à 128 p.) | Moyenne **`7,98 s`**, médiane **`7,00 s`** (`P95 = 20,9 s`) | **Atteint (moyenne / médiane)** |
| **Audit manuel de fidélité** | `≥ 30` réponses : `≥ 85 %` fidèles, `0 %` erreur num. (`≤ 5 %` toléré), `≥ 90 %` prompt | À réaliser sur `reports/resultats_bruts_test.json` | **À faire** |
| **Essai utilisateurs** | `≥ 10` testeurs, `≥ 80 %` d'avis positifs | Prévu avec le prototype web léger | **À faire** |

### 5.2 Lecture du faux refus sans modifier le seuil du protocole

Le seuil pré-test de `≤ 10 %` reste intact dans `docs/protocole_evaluation.md` et porte sur les `60` questions `dans_le_champ` : le résultat officiel (`13,3 %`, `8/60`) ne l'atteint pas. Le dépassement (`3,3` points, soit `2` questions) n'est cependant pas statistiquement établi (IC 95 % `[5,4 ; 22,4]`). Deux constats orientent la suite des travaux :

1. **Absence de sur-refus injustifié du LLM :** dès que l'article principal figure dans les `5` extraits transmis, le vérificateur LLM ne refuse jamais à tort (`0 %` de faux refus). Les `4` refus LLM (`Q023`, `Q051`, `Q006`, `Q089`) évitent au contraire une réponse inexacte lorsque l'article attendu manque.
2. **Marge d'amélioration identifiée sur le filtre amont :** `3` des `4` vrais faux refus amont (`Q183`, `Q148`, `Q199`) avaient pourtant placé le bon article au rang 1 avec `Rappel@5 = 100 %`.

### 5.3 Limites et suite des travaux

1. **Limites principales :** couverture de recherche en registre `soutenu` (`50,0 %`), `13/60` articles absents du top-15 initial, tendance de la zone `doute` à refuser plutôt qu'à demander une précision (`1/6`), latence extrême (`P95 = 20,9 s`) liée au temps de réflexion adaptatif du LLM, et forte sensibilité des pourcentages sur les petites strates (`n = 6`, `9`, `15`).
2. **Prochaines étapes :**
   - **Audit manuel de fidélité :** évaluation sur au moins `30` réponses stratifiées tirées de `reports/resultats_bruts_test.json` (incluant `≥ 5` renvois externes et `≥ 10` doubles évaluations).
   - **Prototype web léger et essai utilisateurs :** déploiement de l'interface adaptée PC et smartphone (avec mode dégradé local sans LLM) puis essai auprès d'au moins `10` testeurs externes.
