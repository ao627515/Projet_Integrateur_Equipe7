# Choix d'architecture retenu pour le prototype

Ce document consolide les résultats figés sur le jeu de test (`commit 89e1294`) et les mesures menées sur le jeu de validation (comparaison d'embeddings, transfert progressif, recalibrage du filtre de refus, mesures de coûts hors ligne et audit manuel de fidélité).

## 1. Le gain est-il solide ?

**Oui pour la recherche sémantique, non démontré pour le Cross-Encoder sur le jeu de test.**

- **Recherche sémantique.** Sur les `45` questions aveugles du jeu de test, la chaîne complète dépasse la meilleure référence lexicale (`BM25 enrichi`) de **`+53,3 pts`** de `Succès@5` `[+34,1 ; +71,4]`. La recherche hybride seule (`BM25` + `E5`) apporte déjà `+42,2 pts` `[+25,0 ; +59,2]`.
- **Cross-Encoder.** Sur le jeu de test, son apport sur l'hybride (`+11,1 pts` `[+0,0 ; +22,7]`) n'est pas statistiquement établi (l'intervalle touche zéro).
- **Limite liée à la construction du jeu.** Ces écarts sont probablement surestimés, car le jeu de questions pénalise les méthodes lexicales (voir `reports/rapport_evaluation.md`). Ils devront être confirmés sur un lot indépendant de vraies questions d'usagers jamais consulté.
- **Alternative légère avec affinage.** Sur la validation (`105` questions aveugles), les modèles légers **gelés** restent loin derrière `multilingual-e5-large` (`63,8 %`) : `mpnet-base-v2` atteint `40,0 %` (`1,0 Go`), `multilingual-e5-small` gelé `39,0 %` (`0,47 Go`) et l'hybride `BM25` + `MiniLM-L12-v2` `39,0 %` (`0,22 Go`). En revanche, notre expérience de transfert progressif sur `multilingual-e5-small` (`reports/affinage_embeddings.md`, perte `MultipleNegativesRankingLoss`, `lr = 2e-5`, 5 plis groupés par famille) montre que l'affinage complet (`E3_complet`, `131 s` sur GPU) fait passer ce modèle léger de `39,0 %` à **`63,8 %`** `[54,3 ; 72,4]` (`+24,8 pts` `[+14,3 ; +35,2]`, gain établi), égalant `e5-large` gelé avec un modèle **5× plus petit** (`0,47 Go`, licence `MIT`). Les courbes train/validation révèlent toutefois un début de surapprentissage après l'époque `2` (validation `67,5 %` puis `63,7 %` pendant que l'entraînement monte de `80,0 %` à `97,5 %`). Ce gain est optimiste : l'époque retenue est choisie sur le pli évalué, et les questions d'entraînement viennent du même générateur (Gemini) que les questions évaluées. Il doit être confirmé sur le lot indépendant de vraies questions d'usagers avant de remplacer `e5-large`. Quant au Cross-Encoder sur `e5-large`, son apport en validation est de `+7,6 pts` `[+1,0 ; +14,3]` (`75,2 %` contre `67,6 %` pour l'hybride) : sur `105` questions, son gain est établi, contrairement aux `45` questions du jeu de test faute d'effectif suffisant (`reports/comparaison_embeddings.md`).

## 2. Le gain vaut-il son coût ?

| Coût (mesuré sur validation) | Chaîne complète | Sans Cross-Encoder (hybride) |
| :--- | :---: | :---: |
| `Succès@5` aveugle (test) | `68,9 %` | `57,8 %` |
| Taille des modèles sur disque | `3,2 Go` | `2,1 Go` |
| RAM (processus, après mesure) | `7,0` à `7,5 Go` | non mesurée à part |
| Latence recherche, PC sans GPU (4 cœurs, `n = 60`) | `8,4` à `13,9 s` en moyenne ; `18 %` à `60 %` au-delà de `10 s` | **`0,64 s`** en moyenne (P95 `1,3 s`) ; `0 %` au-delà de `10 s` |
| Latence avec LLM, PC sans GPU (estimée) | `15,7` à `21,3 s` en moyenne ; `85` à `95 %` au-delà de `10 s` | environ `8 s` en moyenne (`0,6 s` + `7,3 s` de LLM) |
| `Succès@5` aveugle (validation) | `75,2 %` `[66,7 ; 82,9]` | `67,6 %` `[58,1 ; 76,2]` |
| Latence recherche, GPU | `2,1 s` en moyenne sur le test ; P95 `0,26 s` en mesure isolée | P95 `0,02 s` |
| Chargement et indexation au démarrage (CPU) | `11` à `13 min` | identique (seul `E5` indexe les articles) |
| Licence | `CC-BY-NC-4.0` (reranker, non commercial) | `MIT` |
| Coût API (2e filtre Haiku) | environ `0,077 $` / 100 questions (test) ; `0,074 $` (validation, `158` appels) | idem |
| Fonctionne hors ligne | Oui, sans le LLM (vérifié) | Oui, sans le LLM |

*Mesures de coûts hors ligne (`reports/couts_mesures_hors_ligne.json`) : PC Intel 4 cœurs, 21 Go de RAM, sans GPU, `60` questions de validation, deux passages. La fourchette de la chaîne complète vient de ces deux passages ; le second, plus lent, a probablement été ralenti par d'autres programmes ouverts. La latence hybride vient du second passage, mesurée sur les mêmes questions et au même moment que la chaîne complète. La latence avec LLM additionne la recherche mesurée et la durée des appels LLM enregistrée en validation : c'est une estimation.*

**Lecture.**
- **Avec GPU,** la chaîne complète tient la cible de `10 s` en moyenne (`7,98 s` de bout en bout sur le test), mais `12,3 %` des réponses dépassent `10 s`.
- **Sur un ordinateur sans GPU,** presque tout le temps de recherche vient du Cross-Encoder : `13,9 s` avec lui contre `0,64 s` sans lui dans le même passage, soit environ `20` fois plus lent. Avec le LLM, la chaîne complète dépasse la cible (`15,7` à `21,3 s`), alors que l'hybride reste autour de `8 s`.
- **Le coût de l'API est faible :** moins d'un dollar pour `1 000` questions.

## 3. Décision pour le prototype

- **Avec GPU :** nous gardons la **chaîne complète** (Hybride `BM25 enrichi` + `multilingual-e5-large`, Cross-Encoder `jina-reranker-v2-base-multilingual`, refus en cascade avec `claude-haiku-5-5`). C'est la configuration la plus performante et son coût reste acceptable.
- **Sans GPU :** nous retirons le Cross-Encoder et gardons la **recherche hybride seule** (`BM25 + e5-large`, `67,6 %`). C'est une vraie perte : environ `8 pts` de `Succès@5` sur la validation (`-7,6 pts` `[-14,3 ; -1,0]`). Nous l'acceptons parce que la recherche passe d'environ `14 s` à `0,6 s` sur CPU et que la licence `MIT` autorise un usage commercial sans réentraînement lorsque le Code du travail évolue. Sous forte contrainte de taille disque (`< 500 Mo`), `multilingual-e5-small` affiné (`63,8 %`, `0,47 Go`, `MIT`, arrêt précoce à 2 ou 3 époques) offre une option sobre validée, à confirmer sur le lot indépendant de vraies questions d'usagers.
- **Filtre de refus amont :** recalibré en validation croisée sur 5 plis groupés par famille (`src/evaluation/recalibrage_refus.py`), avec `alpha = 0,04`. Les faux refus du premier filtre passent de `6,4 %` à `1,4 %` `[0,0 ; 3,6]` (`-5,0 pts` `[-8,9 ; -1,5]`), et le refus hors champ passe de `37,1 %` à `31,4 %`. La règle automatique retenait `0,05` : `0,04` a été choisi après lecture des intervalles de confiance. Ces chiffres restent mesurés sur les données de réglage et devront être confirmés sur de vraies questions d'usagers.
- **Hors périmètre commercial :** le reranker `jina-reranker-v2-base-multilingual` est sous licence non commerciale (`CC-BY-NC-4.0`). Un passage en production commerciale demanderait un autre reranker ou une licence commerciale.

## 4. Mode dégradé « articles seulement »

Ce mode s'active quand l'API LLM est indisponible (pas de réseau, quota dépassé, erreur) ou quand l'utilisateur refuse l'envoi de sa question à un service hébergé à l'étranger.

**Ce que fait le mode dégradé :**
- il affiche les **5 articles** trouvés, avec leur numéro et leur texte officiel, sans réponse rédigée ;
- il garde seulement le filtre amont pour refuser les questions hors champ ;
- il fonctionne **entièrement en local**, sans aucun envoi de données, ce qui a été vérifié hors ligne ;
- il coûte `0 $` ;
- il affiche toujours l'avertissement : « Aide documentaire : ces articles ne remplacent pas l'avis d'un professionnel du droit. »

| Indicateur (test) | Cascade complète | Articles seulement |
| :--- | :---: | :---: |
| `Succès@5` aveugle | `68,9 %` | `68,9 %` (même recherche) |
| Refus hors champ (`n = 15`) | `86,7 %` | `46,7 %` |
| Faux refus (`n = 60`) | `13,3 %` | `6,7 %` |

**Sa limite :** le mode dégradé refuse moins bien les questions hors champ (`7/15` au lieu de `13/15`). Il doit donc signaler clairement que les articles affichés **peuvent ne pas répondre à la question**.

## 5. Les réponses sont-elles fidèles au Code ? (audit manuel)

Deux annotateurs ont jugé chacun 30 réponses de validation et 30 réponses de test selon la grille du protocole d'évaluation. L'accord sur tous les verdicts atteint un kappa de `1,0` sur les 10 fiches doubles (validation et test). Sur la validation, le kappa sur le respect des renvois était de `0,81` avant arbitrage de trois fiches (`Q054`, `Q097`, `Q107`). Sur le test, les nombres exacts obtiennent `90,0 %` (`kappa = 0,80`) et le respect des renvois `70,0 %` (`kappa = 0,444`, accord modéré).

| Indicateur | Cible | Validation | Test |
| :--- | :---: | :---: | :---: |
| Réponses fidèles | ≥ `85 %` | `63,3 %` (19/30) | `60,0 %` (18/30) ; `56,7 %` (17/30) avec l'avis de la juriste |
| Erreurs sur les nombres | ≤ `5 %` | `0 %` | `0 %` |
| Renvoi externe signalé | N/A | `87,5 %` (7/8) | `100 %` (8/8) |
| Prompt entièrement respecté | ≥ `90 %` | `93,3 %` | `93,3 %` |

**Lecture.**
- **La cible de fidélité n'est pas atteinte.** En revanche, aucun nombre n'est faux et le prompt est bien respecté.
- **La cause principale vient de la recherche, pas du LLM.** Sur les 23 réponses non fidèles, environ 19 ratent un article attendu qui n'était pas dans les 5 articles fournis. Le LLM le signale au lieu d'inventer.
- **Trois erreurs viennent du LLM lui-même :** une règle inversée (`Q217`, art. 413), un article fourni mais ignoré (`Q244`, art. 185) et un article coupé par l'OCR (`Q107`, art. 138).
- **La juriste est plus sévère que nous.** Sur les 10 fiches de test qu'elle a relues, elle est d'accord avec nous sur 6, plus sévère sur 3 (`Q001` jugée incomplète ; `Q029`, déjà classée incomplète par nous, jugée erronée car la réponse affirme qu'aucun seuil d'effectif n'existe alors que l'art. 278 en fixe un ; `Q042` jugée erronée pour une déduction pratique absente du texte) et plus favorable sur 1 (`Q036`). Notre grille, centrée sur les 5 extraits fournis, sous-estime donc les erreurs vues par un usager (`reports/audit_fidelite_juriste_bilan.md`).
- **Le rappel « aide documentaire » manque dans 4 réponses sur 60.** Il doit être ajouté systématiquement côté code lorsqu'il est absent.

**Conséquence pour le prototype :** améliorer d'abord le rappel des articles complémentaires (fournir plus de 5 articles au LLM, ou ajouter les articles cités en renvoi), avant de toucher au prompt. Pour la version suivante, le prompt devra aussi interdire d'affirmer qu'une règle n'existe pas quand elle manque seulement dans les extraits (remarque de la juriste sur `Q029`).

*Fichiers de référence : `reports/audit_fidelite_validation_30_bilan.json`, `reports/audit_fidelite_test_30_bilan.json`, `reports/audit_fidelite_test_30_juriste.csv` et `reports/audit_fidelite_juriste_bilan.md` (10 premières fiches du test relues par la juriste ; fiches à renvoi externe et validation non encore relues).*
