# Comparaison des modèles de plongements pré-entraînés contre BM25

Nous évaluons ici la recherche d'articles sur la loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso (441 articles, promulguée par décret n° 2026-0613/PF du 25 mai 2026, publiée au Journal Officiel Spécial N°23 du 29 mai 2026). L'objectif est de comparer plusieurs modèles de plongements (embeddings, vecteurs numériques qui représentent le sens des phrases) face à BM25 (recherche statistique par mots-clés) et à notre chaîne hybride avec Cross-Encoder (modèle qui relit conjointement la question et chaque article candidat pour en affiner l'ordre).

- **Jeu évalué** : `validation.json` uniquement (189 questions dont 140 `dans_le_champ` et 105 `aveugle`, contre 441 articles ; zéro accès à `test.json`).
- **Protocole et métriques** : validation croisée `StratifiedGroupKFold` à 5 plis (80 % / 20 %, groupés par `famille_id`, graine `42`). `Succès@5` mesure la part de questions dont l'article principal figure dans les 5 premiers résultats, et `Rappel@5` mesure la part moyenne de tous les articles attendus présents dans ces 5 résultats. Les scores ci-dessous sont calculés par agrégation hors-pli globale sur les `105` questions `aveugle` (ce qui explique un écart de `0,1` à `0,3 pt` par rapport aux moyennes arithmétiques des 5 plis de `reports/journal_experiences.csv`). Les intervalles de confiance (IC 95 %) sont obtenus par bootstrap apparié tiré par famille (10000 rééchantillonnages aléatoires avec remise de familles entières).
- **Matériel** : Windows AMD64 (AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD) ; GPU : NVIDIA GeForce RTX 5060 Laptop GPU (ONNX CUDA).

## 1. Tableau comparatif (performance ± IC 95 % et coûts)

| Système | Succès@5 aveugle (IC 95 %) | Rappel@5 aveugle (IC 95 %) | Écart vs BM25 enrichi (IC 95 %) | Taille réf. (cache) | Indexation | Latence moy / P95 | Licence (commercial) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ref 2 : BM25 brut | 13.3 % [7.6 ; 20.0] | 13.5 % [7.8 ; 19.7] | -16.2 pts [-23.8 ; -8.6] (perte établie) | < 1 Mo | 0.02 s | 4.2 / 7.2 ms | Apache-2.0 (Oui) |
| Modele 1 : BM25 enrichi | 29.5 % [21.0 ; 39.0] | 29.9 % [21.9 ; 38.4] | Référence | < 1 Mo | 0.27 s | 2.5 / 4.4 ms | Apache-2.0 (Oui) |
| Embeddings : paraphrase-multilingual-MiniLM-L12-v2 | 23.8 % [16.2 ; 32.4] | 22.5 % [15.2 ; 30.2] | -5.7 pts [-16.2 ; +4.8] (non établi) | 0.22 Go (240 Mo) | 20.58 s | 3.1 / 4.8 ms | Apache-2.0 (Oui) |
| Hybride léger (BM25 enrichi + MiniLM-L12-v2) | 39.0 % [29.5 ; 48.6] | 37.9 % [29.2 ; 47.0] | +9.5 pts [+1.0 ; +19.0] (gain établi) | 0.22 Go (240 Mo) | 20.80 s | 5.9 / 10.1 ms | Apache-2.0 (Oui) |
| Embeddings : paraphrase-multilingual-mpnet-base-v2 | 40.0 % [30.5 ; 49.5] | 39.7 % [31.0 ; 48.7] | +10.5 pts [+0.0 ; +21.0] (non établi) | 1.00 Go (1075 Mo) | 5.57 s | 5.6 / 6.8 ms | Apache-2.0 (Oui) |
| Embeddings : multilingual-e5-large | 63.8 % [54.3 ; 73.3] | 61.0 % [52.2 ; 69.5] | +34.3 pts [+23.8 ; +44.8] (gain établi) | 2.24 Go (2149 Mo) | 10.56 s | 12.0 / 14.2 ms | MIT (Oui) |
| Hybride sans Cross-Encoder (BM25 enrichi + e5-large) | 67.6 % [58.1 ; 76.2] | 63.9 % [55.2 ; 72.4] | +38.1 pts [+27.6 ; +48.6] (gain établi) | 2.24 Go (2149 Mo) | 10.83 s | 14.4 / 18.3 ms | MIT (Oui) |
| Chaîne complète (Hybride BM25+e5-large + Cross-Encoder jina) | 75.2 % [66.7 ; 82.9] | 70.2 % [62.1 ; 78.2] | +45.7 pts [+35.2 ; +56.2] (gain établi) | 3.34 Go (3227 Mo) | 14.13 s | 146.2 / 262.9 ms | CC-BY-NC-4.0 (jina) / MIT (e5-large) (**Non**) |

- **Apport du Cross-Encoder (Chaîne complète – Hybride sans Cross-Encoder)** : Succès@5 aveugle : +7.6 pts [+1.0 ; +14.3] (gain établi) ; Rappel@5 aveugle : +6.3 pts [+0.6 ; +12.4] (gain établi).

## 2. Fiches des modèles pré-entraînés

| Système | Modèle exact | Dim. | Prétraitement attendu | Citation / Source | Remarque |
| :--- | :--- | :---: | :--- | :--- | :--- |
| Ref 2 : BM25 brut | `rank-bm25 (BM25Okapi)` | Sans objet | Texte seul, tokenisation simple sans stopwords ni stemming | Robertson & Zaragoza (2009), BM25 | Référence lexicale initiale sans prétraitement |
| Modele 1 : BM25 enrichi | `rank-bm25 (BM25Okapi enrichi)` | Sans objet | Titre+chapitre+section+texte, stopwords FR, SnowballStemmer, nombres normalisés | Robertson & Zaragoza (2009), BM25 + prétraitement FR | Meilleure référence lexicale réglée (référence principale pour le calcul des écarts) |
| Embeddings : paraphrase-multilingual-MiniLM-L12-v2 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Titre+chapitre+section+texte, encodage ONNX quantifié, normalisation L2 | Reimers & Gurevych (2020), Making Monolingual Sentence Embeddings Multilingual | Modèle multilingue très léger (10x plus petit que e5-large) |
| Hybride léger (BM25 enrichi + MiniLM-L12-v2) | `BM25 enrichi + sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Fusion pondérée Min-Max (0.1 BM25 + 0.9 MiniLM-L12-v2) | BM25 + Reimers & Gurevych (2020) | Variante hybride ultra-légère et 100 % commerciale pour mode contraint |
| Embeddings : paraphrase-multilingual-mpnet-base-v2 | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 | Titre+chapitre+section+texte, encodage ONNX, normalisation L2 | Reimers & Gurevych (2020), Sentence-Transformers | Modèle multilingue intermédiaire (compromis taille/capacité) |
| Embeddings : multilingual-e5-large | `intfloat/multilingual-e5-large` | 1024 | Titre+chapitre+section+texte, préfixes asymétriques query:/passage:, normalisation L2 | Wang et al. (2024), Multilingual E5 Text Embeddings | Modèle dense lourd actuel, entraîné pour la recherche asymétrique |
| Hybride sans Cross-Encoder (BM25 enrichi + e5-large) | `BM25 enrichi + intfloat/multilingual-e5-large` | 1024 | Fusion pondérée Min-Max (0.1 BM25 + 0.9 e5-large) | BM25 + Wang et al. (2024) | Chaîne hybride sans jina : licence 100 % commerciale, latence réduite |
| Chaîne complète (Hybride BM25+e5-large + Cross-Encoder jina) | `BM25 enrichi + intfloat/multilingual-e5-large + jinaai/jina-reranker-v2-base-multilingual` | 1024 | Hybride top-15 puis reclassement conjoint Cross-Encoder (sigmoïde) | Wang et al. (2024) + Jina AI (2024), jina-reranker-v2 | Chaîne complète avec reclassement : licence non commerciale due à jina-reranker-v2 |

### Fiches détaillées par modèle

#### Ref 2 : BM25 brut (`rank-bm25 (BM25Okapi)`)
- **Données d'entraînement** : Aucun pré-entraînement externe (statistiques IDF calculées uniquement sur les 441 articles du Code).
- **Licence (usage commercial)** : Apache-2.0 (Oui).
- **Taille** : 0 paramètre neuronal (< 1 Mo en mémoire) ; référence disque : < 1 Mo.
- **Temps sur notre machine** : indexation 0.02 s ; latence moy 4.2 ms / P95 7.2 ms (`cpu`).
- **Prétraitement attendu** : Texte seul, tokenisation simple sans stopwords ni stemming.
- **Version plus légère / alternative** : Déjà minimal (< 1 Mo, CPU uniquement).
- **Source et fiche officielle (model card)** : [Robertson & Zaragoza (2009), BM25](https://github.com/dorianbrown/rank_bm25).

#### Modele 1 : BM25 enrichi (`rank-bm25 (BM25Okapi enrichi)`)
- **Données d'entraînement** : Aucun pré-entraînement externe (statistiques IDF sur les 441 articles + règles linguistiques FR).
- **Licence (usage commercial)** : Apache-2.0 (Oui).
- **Taille** : 0 paramètre neuronal (< 1 Mo en mémoire) ; référence disque : < 1 Mo.
- **Temps sur notre machine** : indexation 0.27 s ; latence moy 2.5 ms / P95 4.4 ms (`cpu`).
- **Prétraitement attendu** : Titre+chapitre+section+texte, stopwords FR, SnowballStemmer, nombres normalisés.
- **Version plus légère / alternative** : Déjà minimal (< 1 Mo, CPU uniquement).
- **Source et fiche officielle (model card)** : [Robertson & Zaragoza (2009), BM25 + prétraitement FR](https://github.com/dorianbrown/rank_bm25).

#### Embeddings : paraphrase-multilingual-MiniLM-L12-v2 (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
- **Données d'entraînement** : Distillation multilingue sur données parallèles et paires de paraphrases (~50 langues dont le français).
- **Licence (usage commercial)** : Apache-2.0 (Oui).
- **Taille** : 118 M paramètres (encodeur MiniLM 12 couches, dim. 384) ; référence disque : 0.22 Go ; dim. 384 ; cache mesuré : 240.5 Mo.
- **Temps sur notre machine** : indexation 20.58 s ; latence moy 3.1 ms / P95 4.8 ms (`cuda`).
- **Prétraitement attendu** : Titre+chapitre+section+texte, encodage ONNX quantifié, normalisation L2.
- **Version plus légère / alternative** : Version ONNX quantifiée (int8) via FastEmbed (~240 Mo en cache).
- **Source et fiche officielle (model card)** : [Reimers & Gurevych (2020), Making Monolingual Sentence Embeddings Multilingual](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).

#### Hybride léger (BM25 enrichi + MiniLM-L12-v2) (`BM25 enrichi + sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
- **Données d'entraînement** : Identique à MiniLM-L12-v2 (~50 langues parallèles/paraphrases) + statistiques lexicales locales.
- **Licence (usage commercial)** : Apache-2.0 (Oui).
- **Taille** : 118 M paramètres (MiniLM-L12-v2) + index BM25 (< 1 Mo) ; référence disque : 0.22 Go ; dim. 384 ; cache mesuré : 240.5 Mo.
- **Temps sur notre machine** : indexation 20.80 s ; latence moy 5.9 ms / P95 10.1 ms (`cuda`).
- **Prétraitement attendu** : Fusion pondérée Min-Max (0.1 BM25 + 0.9 MiniLM-L12-v2).
- **Version plus légère / alternative** : Déjà basé sur MiniLM-L12-v2 quantifié ONNX (~240 Mo).
- **Source et fiche officielle (model card)** : [BM25 + Reimers & Gurevych (2020)](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).

#### Embeddings : paraphrase-multilingual-mpnet-base-v2 (`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`)
- **Données d'entraînement** : Distillation multilingue sur données parallèles et paires de paraphrases (~50 langues dont le français).
- **Licence (usage commercial)** : Apache-2.0 (Oui).
- **Taille** : 278 M paramètres (XLM-RoBERTa base distillé depuis MPNet, dim. 768) ; référence disque : 1.00 Go ; dim. 768 ; cache mesuré : 1074.9 Mo.
- **Temps sur notre machine** : indexation 5.57 s ; latence moy 5.6 ms / P95 6.8 ms (`cuda`).
- **Prétraitement attendu** : Titre+chapitre+section+texte, encodage ONNX, normalisation L2.
- **Version plus légère / alternative** : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (118 M, dim. 384).
- **Source et fiche officielle (model card)** : [Reimers & Gurevych (2020), Sentence-Transformers](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2).

#### Embeddings : multilingual-e5-large (`intfloat/multilingual-e5-large`)
- **Données d'entraînement** : Pré-entraînement contrastif sur ~1 milliard de paires multilingues + affinage supervisé NLI/QA/recherche (~100 langues dont le français).
- **Licence (usage commercial)** : MIT (Oui).
- **Taille** : 560 M paramètres (XLM-RoBERTa large, dim. 1024) ; référence disque : 2.24 Go ; dim. 1024 ; cache mesuré : 2148.6 Mo.
- **Temps sur notre machine** : indexation 10.56 s ; latence moy 12.0 ms / P95 14.2 ms (`cuda`).
- **Prétraitement attendu** : Titre+chapitre+section+texte, préfixes asymétriques query:/passage:, normalisation L2.
- **Version plus légère / alternative** : intfloat/multilingual-e5-small (118 M, dim. 384) ou intfloat/multilingual-e5-base (278 M, dim. 768).
- **Source et fiche officielle (model card)** : [Wang et al. (2024), Multilingual E5 Text Embeddings](https://huggingface.co/intfloat/multilingual-e5-large).

#### Hybride sans Cross-Encoder (BM25 enrichi + e5-large) (`BM25 enrichi + intfloat/multilingual-e5-large`)
- **Données d'entraînement** : Identique à multilingual-e5-large (~1 milliard de paires multilingues) + statistiques lexicales locales.
- **Licence (usage commercial)** : MIT (Oui).
- **Taille** : 560 M paramètres (e5-large) + index BM25 (< 1 Mo) ; référence disque : 2.24 Go ; dim. 1024 ; cache mesuré : 2148.6 Mo.
- **Temps sur notre machine** : indexation 10.83 s ; latence moy 14.4 ms / P95 18.3 ms (`cuda`).
- **Prétraitement attendu** : Fusion pondérée Min-Max (0.1 BM25 + 0.9 e5-large).
- **Version plus légère / alternative** : Hybride léger BM25 enrichi + paraphrase-multilingual-MiniLM-L12-v2 (ou multilingual-e5-small).
- **Source et fiche officielle (model card)** : [BM25 + Wang et al. (2024)](https://huggingface.co/intfloat/multilingual-e5-large).

#### Chaîne complète (Hybride BM25+e5-large + Cross-Encoder jina) (`BM25 enrichi + intfloat/multilingual-e5-large + jinaai/jina-reranker-v2-base-multilingual`)
- **Données d'entraînement** : e5-large (~1 milliard de paires) + jina-reranker-v2 entraîné sur MS MARCO, paires QA multilingues et données synthétiques (~100 langues).
- **Licence (usage commercial)** : CC-BY-NC-4.0 (jina) / MIT (e5-large) (Non).
- **Taille** : 560 M (e5-large) + 278 M (jina-reranker-v2-base-multilingual) = 838 M paramètres ; référence disque : 3.34 Go ; dim. 1024 ; cache mesuré : 3227.4 Mo.
- **Temps sur notre machine** : indexation 14.13 s ; latence moy 146.2 ms / P95 262.9 ms (`cuda`).
- **Prétraitement attendu** : Hybride top-15 puis reclassement conjoint Cross-Encoder (sigmoïde).
- **Version plus légère / alternative** : Hybride sans Cross-Encoder (BM25 + e5-large) ou Hybride léger (BM25 + MiniLM-L12-v2) ; sinon BAAI/bge-reranker-v2-m3 (Apache-2.0/MIT).
- **Source et fiche officielle (model card)** : [Wang et al. (2024) + Jina AI (2024), jina-reranker-v2](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual).

## 3. Justification méthodologique

- **Transfert progressif et affinage** : Nous conservons d'abord les bi-encodeurs pré-entraînés gelés pour une comparaison directe en performance, coût et latence, puis évaluons scientifiquement le transfert progressif (extracteur gelé, tête légère seule, affinage partiel des 2 dernières couches et affinage complet) dans src/retrieval/affinage.py (reports/affinage_embeddings.md) sur les 5 plis groupés par famille (environ 112 questions dans_le_champ par pli d'entraînement contre 441 articles) afin de mesurer le compromis réel entre gain bootstrap et risque de surapprentissage. Les scores affinés sont optimistes : l'époque retenue est choisie sur le pli évalué, et les questions d'entraînement viennent du même générateur que les questions évaluées (limites détaillées dans `reports/affinage_embeddings.md`).
- **Exclusion de `camembert-base` brut** : Nous avons écarté camembert-base brut (pré-entraîné pour prédire des mots masqués) en extracteur gelé, car son espace vectoriel n'est pas adapté à la recherche asymétrique (question courte vers article long) sans des milliers de paires d'entraînement, à la différence des modèles de plongements multilingues entraînés par apprentissage contrastif.
- **Strict respect du protocole** : Toutes les mesures de qualité et de latence sont réalisées exclusivement sur validation.json (5 plis StratifiedGroupKFold groupés par famille_id, graine 42), sans aucun accès à test.json. Les intervalles de confiance à 95 % sont estimés par bootstrap apparié tiré par famille (10 000 tirages) face à BM25 enrichi.
