# Comparaison des modèles de plongements pré-entraînés contre BM25

Nous évaluons ici la recherche d'articles sur la loi n° 013-2026/ALP du 6 mai 2026 portant Code du travail au Burkina Faso (441 articles, promulguée par décret n° 2026-0613/PF du 25 mai 2026, publiée au Journal Officiel Spécial N°23 du 29 mai 2026). L'objectif est de comparer plusieurs modèles de plongements (embeddings, vecteurs numériques qui représentent le sens des phrases) face à BM25 (recherche statistique par mots-clés) et à notre chaîne hybride avec Cross-Encoder (modèle qui relit conjointement la question et chaque article candidat pour en affiner l'ordre).

- **Jeu évalué** : `validation.json` uniquement (189 questions dont 140 `dans_le_champ` et 105 `aveugle`, contre 441 articles ; zéro accès à `test.json`).
- **Protocole et métriques** : validation croisée `StratifiedGroupKFold` à 5 plis (80 % / 20 %, groupés par `famille_id`, graine `42`). `Succès@5` mesure la part de questions dont l'article principal figure dans les 5 premiers résultats, et `Rappel@5` mesure la part moyenne de tous les articles attendus présents dans ces 5 résultats. Les intervalles de confiance (IC 95 %) sont obtenus par bootstrap apparié tiré par famille (10000 rééchantillonnages aléatoires avec remise de familles entières).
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

## 2. Fiche des modèles pré-entraînés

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

## 3. Justification méthodologique

- **Absence d'affinage profond** : Nous conservons les bi-encodeurs pré-entraînés sans réentraînement de leurs poids internes et privilégions une comparaison directe avec coûts et latences. Sur validation.json (140 questions dans_le_champ, soit environ 112 questions d'entraînement par pli pour 441 articles), le dégel d'un Transformer de 118M à 560M paramètres expose fortement au surapprentissage sans gain généralisable prouvé, tout en alourdissant l'infrastructure.
- **Exclusion de `camembert-base` brut** : Nous avons écarté camembert-base brut (pré-entraîné pour prédire des mots masqués) en extracteur gelé, car son espace vectoriel n'est pas adapté à la recherche asymétrique (question courte vers article long) sans des milliers de paires d'entraînement, à la différence des modèles de plongements multilingues entraînés par apprentissage contrastif.
- **Strict respect du protocole** : Toutes les mesures de qualité et de latence sont réalisées exclusivement sur validation.json (5 plis StratifiedGroupKFold groupés par famille_id, graine 42), sans aucun accès à test.json. Les intervalles de confiance à 95 % sont estimés par bootstrap apparié tiré par famille (10 000 tirages) face à BM25 enrichi.
