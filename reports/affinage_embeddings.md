# Expérience de transfert progressif : extracteur gelé vs affinage

- **Modèle léger évalué** : `intfloat/multilingual-e5-small` (licence `MIT`, usage commercial : Oui).
- **Jeu évalué** : `validation.json` uniquement (140 `dans_le_champ`, 105 `aveugle`, 441 articles ; zéro accès à `test.json`).
- **Protocole** : 5 plis `StratifiedGroupKFold` (graine `42`), bootstrap apparié par famille (10000 tirages), perte `MultipleNegativesRankingLoss`, arrêt précoce (patience 2). Les scores du tableau 1 sont calculés par agrégation hors-pli globale sur les `105` questions `aveugle` (expliquant un écart de `0,1` à `0,4 pt` avec les moyennes par pli de `reports/journal_experiences.csv` et du tableau 2).
- **Limites (à lire avant les résultats)** : dans chaque pli, l'époque retenue est celle où la perte du pli évalué est la plus basse ; ce même pli sert ensuite à mesurer le `Succès@5`. Les scores des régimes affinés (`E1` à `E3`) sont donc optimistes. Une mesure sans ce biais demanderait un nombre d'époques fixé à l'avance, ou un arrêt précoce sur une partie des plis d'entraînement. De plus, les questions d'entraînement et d'évaluation viennent du même générateur (Google Gemini) : une partie du gain peut venir de l'apprentissage de son style. Le lot indépendant de vraies questions d'usagers tranchera.
- **Matériel** : Windows AMD64 (cuda).

## 1. Comparaison hors-pli des 4 régimes

| Régime | Params entraînables | Époque méd. | Succès@5 aveugle (IC 95 %) | Rappel@5 aveugle (IC 95 %) | Écart vs E0 gelé (IC 95 %) | Écart vs BM25 enrichi (IC 95 %) | Temps entraîn. | Latence moy / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E0 : Extracteur pré-entraîné gelé (0 époque) | 0 (0.0 %) | 0.0 | 39.0 % [29.5 ; 48.6] | 37.3 % [28.9 ; 45.9] | Référence | +9.5 pts [-1.0 ; +20.0] (non établi) | 0.0 s | 21.9 / 30.4 ms |
| E1 : Extracteur gelé + tête résiduelle légère | 147,840 (0.1 %) | 5.0 | 44.8 % [35.2 ; 54.3] | 42.6 % [33.7 ; 51.4] | +5.7 pts [-2.9 ; +14.3] (non établi) | +15.2 pts [+2.9 ; +26.7] (gain établi) | 118.8 s | 22.9 / 29.3 ms |
| E2 : Affinage partiel (dernières couches Transformer) | 3,548,928 (3.0 %) | 5.0 | 48.6 % [39.0 ; 58.1] | 46.2 % [37.1 ; 55.4] | +9.5 pts [+2.9 ; +16.2] (gain établi) | +19.0 pts [+8.6 ; +29.5] (gain établi) | 139.8 s | 19.2 / 22.9 ms |
| E3 : Affinage complet (tout le réseau, petit taux d'apprentissage) | 117,653,760 (100.0 %) | 5.0 | 63.8 % [54.3 ; 72.4] | 61.3 % [52.5 ; 69.8] | +24.8 pts [+14.3 ; +35.2] (gain établi) | +34.3 pts [+22.9 ; +45.7] (gain établi) | 131.0 s | 13.2 / 18.9 ms |

## 2. Surveillance du surapprentissage (courbe moyenne par époque)

| Régime | Époque | Perte train moy | Perte val moy | Succès@5 train | Succès@5 val (aveugle) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| E0_gele | 0 | 2.3692 | 2.2374 | 36.4 % | 39.4 % |
| E1_tete_legere | 0 | 2.3692 | 2.2374 | 36.4 % | 39.4 % |
| E1_tete_legere | 1 | 1.8212 | 1.1421 | 72.9 % | 49.6 % |
| E1_tete_legere | 2 | 0.7942 | 1.1683 | 92.5 % | 43.9 % |
| E1_tete_legere | 3 | 0.3652 | 1.0886 | 98.6 % | 44.0 % |
| E1_tete_legere | 4 | 0.1776 | 0.9925 | 100.0 % | 52.7 % |
| E1_tete_legere | 5 | 0.0816 | 0.9409 | 100.0 % | 45.3 % |
| E2_partiel | 0 | 2.3692 | 2.2374 | 36.4 % | 39.4 % |
| E2_partiel | 1 | 2.4019 | 2.1345 | 43.2 % | 44.0 % |
| E2_partiel | 2 | 2.2831 | 2.0147 | 47.9 % | 45.0 % |
| E2_partiel | 3 | 2.1336 | 1.8727 | 52.0 % | 46.8 % |
| E2_partiel | 4 | 1.9634 | 1.7061 | 55.5 % | 48.7 % |
| E2_partiel | 5 | 1.7577 | 1.5222 | 58.2 % | 48.7 % |
| E3_complet | 0 | 2.3692 | 2.2374 | 36.4 % | 39.4 % |
| E3_complet | 1 | 2.2091 | 1.5748 | 69.3 % | 62.0 % |
| E3_complet | 2 | 1.4046 | 0.8702 | 80.0 % | 67.5 % |
| E3_complet | 3 | 0.6764 | 0.5484 | 84.8 % | 64.6 % |
| E3_complet | 4 | 0.3025 | 0.4735 | 92.9 % | 65.5 % |
| E3_complet | 5 | 0.1643 | 0.4561 | 97.5 % | 63.7 % |

## 3. Lecture scientifique et conclusion

- **Gain statistiquement établi sur le modèle léger** : `E3_complet` atteint 63.8 % contre 39.0 % pour `E0_gele` (+24.8 pts [+14.3 ; +35.2] (gain établi)).
- **Comparaison face au modèle dense lourd gelé (`multilingual-e5-large`)** : écart de +0.0 pts sur `Succès@5 aveugle`.
- **Arbitrage coût / performance** : tout gain éventuel doit être mis en balance avec le coût d'entraînement, le risque de mémorisation sur environ 112 questions par pli et la disponibilité du matériel.
