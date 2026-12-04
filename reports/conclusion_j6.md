# Conclusion J6 : modèle retenu pour le prototype

*Rédigée sur les résultats figés du J5 (test, `commit 89e1294`) et des tâches A2, A3, A4 et B4 (validation, et test pour B4).*

## 1. Le gain est-il solide ?

**Oui pour la recherche sémantique, non démontré pour le Cross-Encoder.**

- **Recherche sémantique.** Sur les `45` questions aveugles du test, la chaîne retenue dépasse la meilleure référence lexicale (`BM25 enrichi`) de **`+53,3 pts`** de `Succès@5` `[+34,1 ; +71,4]`. La recherche hybride seule (`BM25` + `E5`) apporte déjà `+42,2 pts` `[+25,0 ; +59,2]`.
- **Cross-Encoder.** Son apport sur l'hybride (`+11,1 pts` `[+0,0 ; +22,7]`) n'est pas significatif.
- **Une limite à garder en tête.** Ces écarts sont probablement surestimés, car le jeu de questions défavorise les méthodes lexicales (rapport J5 v2, section 3). Ils seront vérifiés au J7 sur de vraies questions d'usagers.
- **Alternative légère avec affinage (A3).** Sur la validation (`105` questions aveugles), les modèles légers **gelés** restent loin derrière `multilingual-e5-large` (`63,8 %`) : `mpnet-base-v2` atteint `40,0 %` (`1,0 Go`), `multilingual-e5-small` gelé `39,0 %` (`0,47 Go`) et l'hybride `BM25` + `MiniLM-L12-v2` `39,0 %` (`0,22 Go`). En revanche, l'expérience d'affinage progressif sur `multilingual-e5-small` (`reports/affinage_embeddings.md`, perte `MultipleNegativesRankingLoss`, `lr = 2e-5`, 5 plis J4) montre que l'affinage complet (`E3_complet`, `131 s` sur GPU) fait passer le modèle léger de `39,0 %` à **`63,8 %`** `[54,3 ; 72,4]` (`+24,8 pts` `[+14,3 ; +35,2]`, gain établi), égalant `e5-large` gelé avec un modèle **5× plus petit** (`0,47 Go`, licence `MIT`). Les courbes train/validation révèlent toutefois un début de surapprentissage après l'époque `2` (validation `67,5 % → 63,7 %` pendant que le train monte de `80,0 %` à `97,5 %`). Quant au Cross-Encoder sur `e5-large`, son apport en validation est de `+7,6 pts` `[+1,0 ; +14,3]` (`75,2 %` contre `67,6 %` pour l'hybride) ; sur les `45` questions du test, l'intervalle touchait zéro faute d'effectif (PR n° 26, `reports/comparaison_embeddings.md`).

## 2. Le gain vaut-il son coût ?

| Coût (mesuré sur validation) | Chaîne complète | Sans Cross-Encoder (hybride) |
| :--- | :---: | :---: |
| `Succès@5` aveugle (test) | `68,9 %` | `57,8 %` |
| Taille des modèles sur disque | `3,2 Go` | `2,1 Go` |
| RAM (processus, après mesure) | `7,0` à `7,5 Go` | non mesurée à part |
| Latence recherche, PC sans GPU (4 cœurs, `n = 60`) | `8,4` à `13,9 s` en moyenne ; `18 %` à `60 %` au-delà de `10 s` | **`0,64 s`** en moyenne (P95 `1,3 s`) ; `0 %` au-delà de `10 s` |
| Latence avec LLM, PC sans GPU (estimée) | `15,7` à `21,3 s` en moyenne ; `85` à `95 %` au-delà de `10 s` | `≈ 8 s` en moyenne (`0,6 s` + `7,3 s` de LLM) |
| `Succès@5` aveugle (validation, A3) | `75,2 %` `[66,7 ; 82,9]` | `67,6 %` `[58,1 ; 76,2]` |
| Latence recherche, GPU | `2,1 s` en moyenne sur le test (J5) ; P95 `0,26 s` en mesure isolée (A3) | P95 `0,02 s` (A3) |
| Chargement et indexation au démarrage (CPU) | `11` à `13 min` | identique (seul `E5` indexe les articles) |
| Licence | `CC-BY-NC-4.0` (reranker, non commercial) | `MIT` |
| Coût API (2e filtre Haiku) | `≈ 0,077 $` / 100 questions (test) ; `≈ 0,028 $` (validation) | idem |
| Fonctionne hors ligne | Oui, sans le LLM (vérifié) | Oui, sans le LLM |

*Mesures A4 des `03` et `04/12/2026` : PC Intel 4 cœurs, 21 Go de RAM, sans GPU, mode hors ligne, `60` questions de validation, deux passages. La fourchette de la chaîne complète vient de ces deux passages ; le second, plus lent, a probablement été ralenti par d'autres programmes ouverts. La latence hybride vient du second passage, mesurée sur les mêmes questions et au même moment que la chaîne complète (`reports/couts_mesures_hors_ligne.json`). La latence avec LLM additionne la recherche mesurée et la durée des appels LLM enregistrée en validation : c'est une estimation.*

**Lecture.**
- **Avec GPU,** la chaîne complète tient la cible de `10 s` en moyenne (`7,98 s` de bout en bout sur le test). Mais `12,3 %` des réponses dépassent `10 s`.
- **Sur un ordinateur sans GPU,** presque tout le temps de recherche vient du Cross-Encoder : `13,9 s` avec lui contre `0,64 s` sans lui, mesurés dans le même passage, soit environ `20` fois plus lent. Avec le LLM, la chaîne complète ne tient plus la cible (`15,7` à `21,3 s`), alors que l'hybride reste autour de `8 s`.
- **Le coût de l'API est faible.** Moins d'un dollar pour `1 000` questions.

## 3. Décision pour le prototype

- **Avec GPU :** on garde la **chaîne complète** (Hybride `BM25 enrichi` + `multilingual-e5-large`, Cross-Encoder `jina-reranker-v2`, refus en cascade avec `claude-haiku-5-5`). C'est la plus performante et son coût reste acceptable.
- **Sans GPU :** on retire le Cross-Encoder et on garde la **recherche hybride seule** (`BM25 + e5-large`, `67,6 %`). C'est une vraie perte : environ `8 pts` de `Succès@5` sur la validation (`-7,6 pts` `[-14,3 ; -1,0]`). Nous l'acceptons parce que la recherche passe d'environ `14 s` à `0,6 s` sur CPU et que la licence `MIT` permet un usage commercial sans réentraînement lorsque le Code évolue. Sous forte contrainte de taille disque (`< 500 Mo`), `multilingual-e5-small` affiné (`63,8 %`, `0,47 Go`, `MIT`, arrêt précoce à 2–3 époques) constitue une option sobre validée, à confirmer au J7 sur les vraies questions d'usagers (lot B7).
- **Filtre de refus amont :** recalibré en validation croisée sur les plis du J4 (A2, PR n° 25), avec `alpha = 0,04`. Les faux refus du premier filtre passent de `6,4 %` à `1,4 %` `[0,0 ; 3,6]` (`-5,0 pts` `[-8,9 ; -1,5]`), et le refus hors champ de ce filtre passe de `37,1 %` à `31,4 %`. La règle automatique retenait `0,05` : `0,04` a été choisi après lecture des intervalles de confiance. Ces chiffres sont mesurés sur les données qui ont servi au réglage, donc optimistes ; ils seront confirmés au J7 sur de vraies questions d'usagers.
- **Hors périmètre du prototype :** le reranker `jina-reranker-v2` est sous licence non commerciale. Un passage en production demanderait un autre reranker ou une licence commerciale.

## 4. Mode dégradé « articles seulement »

Ce mode s'active quand l'API LLM est indisponible (pas de réseau, quota dépassé, erreur) ou quand l'utilisateur refuse l'envoi de sa question à un service hébergé à l'étranger.

**Ce que fait le mode dégradé :**
- il affiche les **5 articles** trouvés, avec leur numéro et leur texte officiel, sans réponse rédigée ;
- il garde seulement le filtre amont pour refuser les questions hors champ ;
- il fonctionne **entièrement en local**, sans aucun envoi de données, ce qui a été vérifié hors ligne (A4) ;
- il coûte `0 $` ;
- il affiche toujours l'avertissement : « Aide documentaire : ces articles ne remplacent pas l'avis d'un professionnel du droit. »

| Indicateur (test) | Cascade complète | Articles seulement |
| :--- | :---: | :---: |
| `Succès@5` aveugle | `68,9 %` | `68,9 %` (même recherche) |
| Refus hors champ (`n = 15`) | `86,7 %` | `46,7 %` |
| Faux refus (`n = 60`) | `13,3 %` | `6,7 %` |

**Son prix :** le mode dégradé refuse moins bien les questions hors champ (`7/15` au lieu de `13/15`). Il doit donc signaler clairement que les articles affichés **peuvent ne pas répondre à la question**.

## 5. Les réponses sont-elles fidèles au Code ? (audit manuel B4)

Deux annotateurs (Alexis et Faridatou) ont jugé chacun 30 réponses de validation et 30 réponses de test avec la grille du protocole (section 4.3). Ils étaient d'accord sur tous les verdicts, avec un kappa de `1,0` sur les 10 fiches doubles. Le kappa sur le respect des renvois était de `0,81` avant arbitrage de trois fiches (Q054, Q097, Q107).

| Indicateur | Cible | Validation | Test |
| :--- | :---: | :---: | :---: |
| Réponses fidèles | ≥ `85 %` | `63,3 %` (19/30) | `60,0 %` (18/30) |
| Erreurs sur les nombres | ≤ `5 %` | `0 %` | `0 %` |
| Renvoi externe signalé | — | `87,5 %` (7/8) | `100 %` (8/8) |
| Prompt entièrement respecté | ≥ `90 %` | `93,3 %` | `93,3 %` |

**Lecture.**
- **La cible de fidélité n'est pas atteinte.** En revanche, aucun nombre n'est faux et le prompt est bien respecté.
- **La cause principale est la recherche, pas le LLM.** Sur les 23 réponses non fidèles, environ 19 ratent un article attendu qui n'était pas dans les 5 articles fournis. Le LLM le signale au lieu d'inventer.
- **Trois erreurs viennent du LLM lui-même :** une règle inversée (Q217, art. 413), un article fourni mais ignoré (Q244, art. 185) et un article coupé par l'OCR (Q107, art. 138).
- **Le rappel « aide documentaire » manque dans 4 réponses sur 60.** C'est à corriger, par exemple en l'ajoutant dans le code quand il est absent.

**Conséquence pour le prototype :** améliorer d'abord le rappel des articles complémentaires (fournir plus de 5 articles au LLM, ou ajouter les articles cités en renvoi), avant de toucher au prompt.

*Fichiers : `reports/audit_fidelite_{validation,test}_30_bilan.json` (branche `j6/b4-accord-fidelite`). La relecture par la juriste (10 fiches) reste à faire.*
