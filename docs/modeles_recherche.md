# Modèles de recherche documentaire : fonctionnement, justification et résultats

> **État actif du prototype (`config/prototype_config.json`, `models/fiche_modele.json`) :**
> - **Référence lexicale officielle :** `BM25 enrichi` (`29,5 %` / `29,8 %` de `Succès@5` aveugle en validation, `15,6 %` en test).
> - **Chaîne de recherche active :** `Hybride (BM25 enrichi 0,1 + intfloat/multilingual-e5-large 0,9, top-15)` + `Cross-Encoder jinaai/jina-reranker-v2-base-multilingual (top-5)` (ou hybride sans Cross-Encoder sur CPU ou pour un usage commercial ; voir `reports/conclusion_j6.md`).
> - **Filtre amont recalibré (`Stage1RefusalFilter`, `alpha = 0,04`) :** seuils `tau_doute = 0,779` et `tau_refus = 0,800`, ramenant les faux refus hors-pli de `6,4 %` à **`1,4 %`** `[0,0 ; 3,6]` pour `31,4 %` de rejet hors champ sur `validation.json` *(mesures optimistes sur données de réglage, à confirmer sur de vraies questions d'usagers)*.
>
> Les sections 2 à 7 ci-dessous détaillent la modélisation et les **mesures initiales avant recalibrage Stage 1**, figées lors du passage unique sur `test.json`.

**Corpus évalué :** *Loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso* (441 articles, promulguée par décret n° 2026-0613/PF du 25 mai 2026, publiée au Journal Officiel Spécial N°23 du 29 mai 2026).  
**Périmètre des mesures :** jeu `data/processed/validation.json` (189 questions : 140 `dans_le_champ` dont 105 `aveugle` et 35 `equipe`, 35 `hors_champ`, 14 `doute`), en validation croisée `StratifiedGroupKFold` (`k=5`, `random_state=42`). Le jeu `data/processed/test.json` (81 questions) reste strictement verrouillé.

---

## 1. Problème posé et logique d'ablation

L'analyse exploratoire (`reports/rapport_exploration.md`) a établi deux contraintes fortes sur ce corpus :
1. **Faible recouvrement lexical :** les questions rédigées `aveugle` (sans accès à la loi) ne partagent en moyenne que **8,7 %** de mots bruts avec l'article attendu (13,3 % après retrait des mots vides et racinisation).
2. **Formes numériques variées :** **19,7 %** des articles écrivent des nombres en toutes lettres (*quarante-huit*, *quinze jours*), alors que les utilisateurs tapent plus souvent des chiffres (`48h`, `15 jours`).

Pour démontrer chaque gain causalement sans multiplier aveuglément les essais sur 189 questions, les modèles sont organisés en **cinq étapes** avec trois candidats contrastés dans les deux grandes approches (vectorielle et sémantique) :
1. **Références brutes :** plancher sans prétraitement (`Ref 1`, `Ref 2`).
2. **Modèles lexicaux vectoriels (`TF-IDF`) et probabilistes (`BM25`) enrichis :** mesure de l'apport du prétraitement français, des métadonnées et des n-grammes (`M1` à `M3`).
3. **Modèles sémantiques denses (`Embeddings`) :** comparaison de trois tailles contrastées (`M6a`, `M6b`, `M6c`) pour franchir le plafond lexical.
4. **Modèles hybrides et stratégies de fusion :** combinaison du classement lexical et du classement sémantique (`M4`, `M5`, `M7`) avec réglage automatique hors-pli des poids (`tune_candidates_oof`).
5. **Reclassement Cross-Encoder et ablation du refus (`Modele 8`, `A` à `D`) :** relecture conjointe `(question, article)` sur les 15 meilleurs candidats de l'hybride et comparaison hors-pli de quatre filtres de refus hors champ.

---

## 2. Famille 1 : Modèles vectoriels lexicaux (TF-IDF)

**Implémentation :** `TfidfRetriever` (`src/retrieval/tfidf.py`) adossé à `RepresentationConfig` (`src/retrieval/representations.py`).

### Fonctionnement mathématique
Chaque article et chaque question sont projetés dans un espace creux où chaque dimension représente un terme (ou n-gramme) $t$. Le poids d'un terme $t$ dans le document $d$ vaut :
$$\text{tfidf}(t, d) = \text{tf}(t, d) \times \log\!\left(\frac{1 + N_{\text{docs}}}{1 + \text{df}(t)}\right)$$
Avec `sublinear_tf=True`, $\text{tf}(t, d)$ est remplacé par $1 + \ln(\text{tf}(t, d))$, ce qui évite qu'un mot répété 10 fois dans un long article écrase les autres termes. Les articles sont classés par **similarité cosinus** ($\in [0, 1]$), bornée et indépendante de la longueur brute du texte.

### Variantes évaluées et pertinence pour le projet

| Modèle | Représentation et réglages | Rôle dans le projet | `Succès@5 aveugle` | `Rappel@5 aveugle` |
| :--- | :--- | :--- | :---: | :---: |
| **`Ref 1 : TF-IDF brut`** | `texte` seul, unigrammes `(1, 1)`, mots bruts | Première référence lexicale simple. Sensible aux mots vides (*quel*, *est*, *le*) et aux variations morphologiques. | `20,2 % (± 6,1)` | `20,5 % (± 5,9)` |
| **`Modele 2 : TF-IDF n-grammes enrichi`** | `titre+chapitre+section+texte`, stopwords FR retirés, `SnowballStemmer`, nombres normalisés, `word (1,2)`, `sublinear_tf=True` | Capture les expressions composées fréquentes en droit du travail (*contrat essai*, *durée maximale*, *préavis licenciement*). | `31,6 % (± 9,8)` | `29,6 % (± 7,9)` |
| **`Modele 3 : TF-IDF caracteres (3-5)`** | Métadonnées + nombres normalisés, `char_wb (3,5)`, sans stopwords ni stemming, `sublinear_tf=True` | Découpe chaque mot en sous-chaînes de 3 à 5 caractères. Tolère les fautes d'orthographe, accents manquants et familles morphologiques (*licencier* / *licenciement*), très utile sur les questions avec renvoi (`39,0 %` sur `renvoi`). | `31,6 % (± 6,5)` | `28,8 % (± 5,9)` |

**Limite commune :** même enrichis, ces modèles exigent un recouvrement de chaînes de caractères. Dès qu'un salarié décrit une situation avec ses propres mots (*« mon patron me renvoie du jour au lendemain sans papier »* vs *« rupture abusive sans préavis écrit »*), la similarité cosinus lexicale chute.

---

## 3. Famille 2 : Modèles probabilistes lexicaux (BM25Okapi)

**Implémentation :** `BM25Retriever` (`src/retrieval/bm25.py`) basé sur `rank_bm25.BM25Okapi`.

### Fonctionnement mathématique
Pour une requête $Q$ découpée en termes $q_i$, BM25 somme la pertinence de chaque terme dans le document $d$ :
$$\text{score}(Q, d) = \sum_{q_i \in Q} \text{IDF}(q_i) \cdot \frac{f(q_i, d)\cdot(k_1 + 1)}{f(q_i, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
- **`k1` (saturation de fréquence) :** limite le poids d'un mot qui apparaît très souvent dans le même article.
- **`b` (normalisation de longueur) :** pénalise plus ou moins les articles longs par rapport à la longueur moyenne `avgdl` du corpus (dans le Code, les articles vont de 9 à 378 mots).

### Variantes évaluées et pertinence pour le projet

| Modèle | Représentation et réglages | Pertinence et enseignement mesuré | `Succès@5 aveugle` | `Rappel@5 aveugle` |
| :--- | :--- | :--- | :---: | :---: |
| **`Ref 2 : BM25 brut`** | `texte` seul, tokenisation simple avec mots vides (`k1=1.5, b=0.75`) | **Baseline officielle** du protocole. Pénalisée par les mots vides très fréquents qui perturbent l'IDF (`13,3 %`), en dessous de `TF-IDF brut` (`20,2 %`). | `13,3 % (± 3,6)` | `13,5 % (± 2,7)` |
| **`Modele 1 : BM25 enrichi`** | `titre+chapitre+section+texte`, stopwords FR retirés, `SnowballStemmer`, nombres normalisés (`k1=1.5, b=0.75`) | Démontre l'apport direct du prétraitement sans fuite : **`+16,5` points** sur `Succès@5 aveugle` et seulement `0,7 %` de couverture insuffisante. Indispensable dès que la requête contient un terme juridique ou numérique exact (*art.*, *48*, *SMIG*, *CDI*). | `29,8 % (± 9,1)` | `30,1 % (± 5,9)` |
| **`Reglage OOF : BM25 enrichi`** | Grille 20 comb. (`k1 ∈ [0.9..2.1]`, `b ∈ [0.4..0.9]`), sélection hors-pli (`dominant=k1=1.8, b=0.6`) | Vérifie automatiquement si le réglage de `(k1, b)` débloque un gain. Résultat négatif (`29,1 %` vs `30,1 %`), prouvant que le plafond lexical ne vient pas des hyperparamètres BM25 mais de l'écart sémantique. | `28,8 % (± 8,9)` | `29,1 % (± 6,0)` |

**Limite pour la détection du hors champ :** le score BM25 n'est pas borné (`[0, +∞[`) et augmente mécaniquement avec le nombre de mots de la question. Il sépare mal une longue question hors champ d'une question légitime (`5,7 %` à `20,0 %` de refus hors champ OOF en lexical pur).

---

## 4. Famille 3 : Modèles sémantiques denses (Embeddings ONNX GPU/CPU)

**Implémentation :** `SemanticRetriever` (`src/retrieval/semantic.py`) et `FastEmbedBackend` (`src/retrieval/embeddings.py`).

### Fonctionnement mathématique et exécution matérielle
Chaque article entier (≤ 510 unités lexicales, donc sans découpage destructif) et chaque question sont encodés par un transformeur multilingue en un vecteur dense normalisé L2 ($\|v\|_2 = 1$, en `float32`). Le classement repose sur le produit scalaire (identique à la similarité cosinus bornée dans `[-1, 1]`) :
$$s(q, a) = \langle \vec{v}_q, \vec{v}_a \rangle$$
Le backend sélectionne automatiquement l'accélérateur matériel disponible via ONNX Runtime (`CUDAExecutionProvider` NVIDIA, `ROCMExecutionProvider` AMD Linux, `DmlExecutionProvider` Windows AMD/Intel/NVIDIA, `CoreMLExecutionProvider` Apple Silicon) et bascule sans erreur sur `CPUExecutionProvider` sur toute machine sans GPU compatible.

### Comparaison de trois modèles contrastés

Comparer trois modèles de tailles et d'architectures différentes évite un choix arbitraire dans la famille sémantique :

| Modèle | Architecture / Taille / Dim | Fonctionnement spécifique | Pertinence mesurée | `Succès@5 aveugle` | `Rappel@5 aveugle` |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **`Modele 6a : paraphrase-multilingual-MiniLM-L12-v2`** | 12 couches légères, **0,22 Go**, **384 dim** | Entraîné sur des paires de paraphrases courtes multilingues (modèle symétrique sans préfixe). | Très rapide mais capacité sémantique insuffisante sur des articles juridiques détaillés (`22,5 %`, en dessous de `BM25 enrichi`). | `23,8 % (± 6,7)` | `22,5 % (± 7,2)` |
| **`Modele 6b : paraphrase-multilingual-mpnet-base-v2`** | Base MPNet, **1,0 Go**, **768 dim** | Représentation symétrique plus riche, meilleure compréhension des synonymes français. | Double la performance de MiniLM (`39,8 %`) et dépasse le meilleur hybride lexical (`35,0 %`), tout en restant 21 points sous E5-large. | `40,0 % (± 8,9)` | `39,8 % (± 6,6)` |
| **`Modele 6c : intfloat/multilingual-e5-large`** | XLM-RoBERTa Large, **2,24 Go**, **1024 dim** | Entraîné par apprentissage contrastif asymétrique pour la recherche : préfixe `"query: "` pour la question courte et `"passage: "` pour l'article complet. | Très adapté à l'asymétrie question populaire courte / article juridique structuré : **`69/140` (`49,3 %`) acceptations complètes**, `57,2 %` sur `renvoi` et dispersion réduite (`± 5,9`). **Meilleur modèle unique.** | **`63,8 % (± 5,9)`** | **`60,9 % (± 6,3)`** |

---

## 5. Famille 4 : Modèles hybrides et stratégies de fusion

**Implémentation :** `HybridRetriever` (`src/retrieval/hybrid.py`) avec stratégies injectables `RRFFusion` et `WeightedMinMaxFusion` (`src/retrieval/fusion.py`).

### Fonctionnement des deux stratégies de fusion
1. **`RRFFusion` (Reciprocal Rank Fusion) :** ne dépend pas des échelles de scores, mais uniquement des rangs $r_j(a)$ retournés par chaque moteur $j$ :
   $$\text{RRF}(a) = \sum_{j} \frac{w_j}{k_{\text{rrf}} + r_j(a)}$$
   Un article classé 1er reçoit beaucoup de poids ; `k_rrf` (`20`, `40` ou `60`) lisse la décroissance selon le rang.
2. **`WeightedMinMaxFusion` :** normalise chaque vecteur de scores par question sur `[0, 1]` via min-max puis combine linéairement selon `w_bm25` et `1 - w_bm25`. Contrairement à RRF, elle conserve l'amplitude des écarts de certitude.

### Gestion du signal de refus (`confidence_retriever_idx`)
Conformément à `docs/protocole_evaluation.md` (Section 3.1), une fusion par rangs ne reflète plus la proximité absolue avec le corpus. Chaque hybride utilise donc `confidence_retriever_idx=1` pour calculer `(s1, delta_12)` à partir du cosinus du moteur vectoriel/sémantique associé, tout en classant les articles par le score fusionné.

### Variantes hybrides évaluées et apport mesuré

| Modèle | Moteurs combinés | Comportement observé et pertinence | `Succès@5 aveugle` | `Rappel@5 aveugle` |
| :--- | :--- | :--- | :---: | :---: |
| **`Modele 4 : Hybride RRF (BM25 + TF-IDF ngram)`** | `BM25 enrichi` + `TF-IDF word (1,2)` (`w=0.5/0.5`, `rrf_k=60`) | Deux moteurs lexicaux de mots : redondance partielle, gain limité (`31,4 %` vs `30,1 %`). | `30,7 % (± 10,8)` | `31,4 % (± 7,1)` |
| **`Modele 5 : Hybride RRF (BM25 + TF-IDF char)`** | `BM25 enrichi` + `TF-IDF char (3-5)` (`w=0.5/0.5`, `rrf_k=60`) | Complémentarité entre mots racinisés et tolérance orthographique (`34,2 %`, `0,7 %` couv. insuffisante). | `34,6 % (± 10,7)` | `34,2 % (± 7,5)` |
| **`Reglage OOF : Hybride (BM25 + TF-IDF char)`** | Grille 16 comb. (`rrf`/`weighted`, `w_bm25 ∈ 0.1..0.6`), `dominant=weighted, w=0.4` | Sommet des approches purement lexicales (`35,0 %`), utile pour prouver la limite des approches sans embeddings. | `35,5 % (± 10,3)` | `35,0 % (± 8,0)` |
| **`Modele 7 : Hybride RRF (BM25 + Embeddings)`** | `BM25 enrichi` + `multilingual-e5-large` (`w=0.5/0.5`, `rrf_k=60`) | À poids égal (`0,5 / 0,5`), BM25 ramène du bruit lexical et dégrade le classement dense (`51,5 %` contre `60,9 %`). | `54,2 % (± 7,7)` | `51,5 % (± 7,5)` |
| **`Reglage OOF : Hybride (BM25 + Embeddings)`** | Grille 24 comb. (`rrf` + `weighted`, `w_bm25 ∈ 0.1..0.6`), `dominant=weighted, w_bm25=0.1` | Avec un faible appui lexical (`10 %` BM25 + `90 %` E5-large), `BM25` départage les articles contenant des termes techniques exacts sans gêner la sémantique : **meilleur système de 1er étage (avant Cross-Encoder)** (`+44,5` / `+40,8` pts sur `TF-IDF brut`, `70/140` acceptations complètes, variance réduite à `± 5,4 / ± 5,3`). | **`64,7 % (± 5,4)`** | **`61,3 % (± 5,3)`** |

---

## 6. Synthèse comparative globale sur `validation.json`

| Système | `Succès@5 aveugle` | `Rappel@5 aveugle` | `Rappel@5 equipe` | Refus hors champ OOF | Faux refus OOF |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ref 1 : TF-IDF brut` | `20,2 % (± 6,1)` | `20,5 % (± 5,9)` | `14,8 %` | `5,7 %` | `4,3 %` |
| `Ref 2 : BM25 brut (baseline)` | `13,3 % (± 3,6)` | `13,5 % (± 2,7)` | `14,8 %` | `11,4 %` | `5,7 %` |
| `Modele 1 : BM25 enrichi` | `29,8 % (± 9,1)` | `30,1 % (± 5,9)` | `27,1 %` | `20,0 %` | `6,4 %` |
| `Modele 2 : TF-IDF n-grammes` | `31,6 % (± 9,8)` | `29,6 % (± 7,9)` | `20,0 %` | `14,3 %` | `6,4 %` |
| `Modele 3 : TF-IDF caracteres` | `31,6 % (± 6,5)` | `28,8 % (± 5,9)` | `22,9 %` | `14,3 %` | `9,3 %` |
| `Modele 4 : Hyb. (BM25 + ngram)` | `30,7 % (± 10,8)` | `31,4 % (± 7,1)` | `23,3 %` | `14,3 %` | `6,4 %` |
| `Modele 5 : Hyb. (BM25 + char)` | `34,6 % (± 10,7)` | `34,2 % (± 7,5)` | `22,9 %` | `14,3 %` | `9,3 %` |
| `Reglage OOF : Hyb. lexical` | `35,5 % (± 10,3)` | `35,0 % (± 8,0)` | `22,9 %` | `14,3 %` | `9,3 %` |
| `Modele 6a : MiniLM-L12-v2` | `23,8 % (± 6,7)` | `22,5 % (± 7,2)` | `25,2 %` | `42,9 %` | `8,6 %` |
| `Modele 6b : mpnet-base-v2` | `40,0 % (± 8,9)` | `39,8 % (± 6,6)` | `41,0 %` | `34,3 %` | `5,7 %` |
| `Modele 6c : multilingual-e5-large` | `63,8 % (± 5,9)` | `60,9 % (± 6,3)` | `48,6 %` | `31,4 %` | `5,7 %` |
| `Modele 7 : Hyb. RRF (50/50)` | `54,2 % (± 7,7)` | `51,5 % (± 7,5)` | `37,6 %` | `31,4 %` | `5,7 %` |
| **`Reglage OOF : Hyb. (BM25 0,1 + E5)`** | **`64,7 % (± 5,4)`** | **`61,3 % (± 5,3)`** | **`51,0 %`** | `31,4 %` | `5,7 %` |
| **`Modele 8 : Hyb. + Cross-Encoder`** | **`75,1 % (± 7,3)`** | **`70,2 % (± 7,7)`** | **`54,3 %`** | `37,1 %` | `7,1 %` *(C)* / `6,4 %` *(D)* |

---

## 7. Reclassement Cross-Encoder et ablation scientifique du hors champ (`A` vs `B` vs `C` vs `D`)

**Implémentation :** `RerankRetriever` / `FastEmbedRerankerBackend` (`src/retrieval/reranker.py`), `effective_false_refusal_cap` (`src/retrieval/refusal.py`), `run_refusal_ablation_oof` (`src/retrieval/refusal_benchmark.py`) et `plot_refusal_3zones` (`src/retrieval/plotting.py`).

### Fonctionnement et choix du Cross-Encoder (`jinaai/jina-reranker-v2-base-multilingual`)
Contrairement au bi-encodeur qui encode la question et chaque article séparément, un **Cross-Encoder** lit conjointement la paire `(question, article)` par attention croisée puis produit un logit converti par fonction sigmoïde dans `]0, 1[`. Il intervient en second étage sur les `15` meilleurs articles présélectionnés par `Hybride (BM25 0,1 + E5-large)` :
- **Choix technique démontré :** une variante quantifiée (`BAAI/bge-reranker-v2-m3-int8`) provoque `342` transferts `Memcpy` CPU/GPU sous ONNX CUDA (`~1,68 s/requête` GPU et `~1,47 s/requête` CPU). Le modèle natif FP32 **`jinaai/jina-reranker-v2-base-multilingual`** (1,11 Go) s'exécute sans transfert parasite sur GPU CUDA en **`150,1 ms/question`** (bien en dessous de la contrainte métier `< 10 s`).
- **Gain sur le classement :** `Succès@5 aveugle` passe de `64,7 %` à **`75,1 % (± 7,3)`** (`+10,4` pts sur l'hybride, **`+61,8` pts** sur `BM25 brut`), `Rappel@5 aveugle` passe de `61,3 %` à **`70,2 % (± 7,7)`**, et les acceptations complètes montent de `70/140` (`50,0 %`) à **`79/140` (`56,4 %`)**.

### Justification méthodologique du filtrage amont sans spécialisation
Pour garantir le respect strict du plafond `faux refus ≤ 10 %` sans sur-ajuster au contenu ni à la taille du jeu de validation :
1. **Calibration interne hors-pli (`cross_val_predict`) :** dans `B` et `D`, les seuils `(tau_doute, tau_refus)` ne sont jamais ajustés sur les prédictions *in-sample* de la régression logistique, mais sur ses probabilités hors-pli internes (`StratifiedKFold`).
2. **Marge de sécurité binomiale adaptative (`effective_false_refusal_cap`) :** en calibration d'entraînement, le plafond effectif vaut $\max\!\left(0{,} \; \alpha - \sqrt{\frac{\alpha(1-\alpha)}{n}}\right)$ selon le nombre $n$ de questions `dans_le_champ` disponibles dans le pli d'entraînement (sans constante fixe liée à la taille actuelle du jeu), et `0.0` est inclus dans `tau_marge_grid` afin d'éviter les faux refus liés à `Δ12` sur les questions multi-articles.
3. **Signaux généraux non colinéaires et logits bruts :** passage de `17` à `6` variables orthogonales (`s1`, `z_s1` dense, `z_s1` BM25 et logits décompressés du Cross-Encoder `l1`, `l1 - l2`, moyenne top-5) avec régularisation L2 (`C=0,1`), sans aucune liste de mots-clés ni prototypes thématiques.
4. **Séparation explicite en 3 zones (`decide_prob_action`) :** distinction entre `"repondre"`, `"demander_clarification"` et `"refuser_hors_champ"` avec suivi de la matrice `3 × 3` et visualisation dans `reports/figures/fig_modelisation_refus_3zones.png`.

### Mesures antérieures : ablation initiale avant recalibrage Stage 1 (`faux refus ≤ 10 %`, figée pour `test.json`)

| Stratégie comparée (5 plis `StratifiedGroupKFold`) | Refus `hors_champ` OOF | Faux refus OOF | Prudence `doute` OOF | Clarif. `doute` OOF | `AUC-ROC` hors-pli | Latence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A`. Seuillage cosinus bi-encodeur (`s1`, `Δ12`)** *(réf.)* | `31,4 %` | **`5,7 %`** | `21,4 %` | `0,0 %` | `0,708` | `0,3 ms` |
| **`B`. Filtre multi-signaux OOF sans Cross-Encoder** | `34,3 %` | **`7,9 %`** | **`35,7 %`** | `0,0 %` | `0,735` | `0,3 ms` |
| **`C`. Cross-Encoder seul (`s1`, `Δ12`)** | **`37,1 %`** | **`7,1 %`** | `7,1 %` | `0,0 %` | **`0,780`** | `150,1 ms` |
| **`D`. Cross-Encoder + Multi-signaux OOF`** | **`37,1 %`** | **`6,4 %`** | `28,6 %` | `0,0 %` | **`0,780`** | `150,1 ms` |

**Matrice 3 × 3 antérieure hors-pli pour `D` (`tau_doute = 0,675`, `tau_refus = 0,675`, avant recalibrage à `alpha = 0,04`, `fig_modelisation_refus_3zones.png`) :**

| Statut réel | `repondre` | `demander_clarification` | `refuser_hors_champ` |
| :--- | :---: | :---: | :---: |
| `dans_le_champ` (`140`) | `131` *(93,6 %)* | `0` *(0,0 %)* | `9` *(6,4 % faux refus)* |
| `doute` (`14`) | `10` *(71,4 %)* | `0` *(0,0 %)* | `4` *(28,6 %)* |
| `hors_champ` (`35`) | `22` *(62,9 %)* | `0` *(0,0 %)* | `13` *(37,1 %)* |

**Ce que démontrent ces mesures face à `docs/protocole_evaluation.md` :**
- En recherche (Partie 1 du protocole), l'objectif de gain (`≥ +10 pts` vs BM25) est très largement dépassé (`+61,8` / `+56,7` pts avec `Modele 8`), avec réduction nette des échecs francs (`35/140` soit `25,0 %`).
- En détection du refus (Partie 2 du protocole), les corrections statistiques garantissent un taux de faux refus nettement sous `10 %` sur toutes les méthodes (`5,7 %` à `7,9 %`) tout en améliorant la capacité de séparation (`AUC-ROC` de `0,719` → `0,735` sur `B` et de `0,760` → `0,780` sur `D`). En contrepartie, avec un filtre numérique pur plafonnant à `0,780` d'`AUC-ROC`, le rejet amont se stabilise à **`37,1 %`** et les questions `doute` ne forment pas une bande intermédiaire séparée sur `P(hors_champ)`. La protection complète (`≥ 80 %` hors champ et clarification pertinente) repose donc sur le **double filet** : ce 1er filtre amont conservateur (`6,4 %` de faux refus) suivi de la règle 4 du prompt système du modèle de langage.
