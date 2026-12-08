# Surveillance opérationnelle et mise à jour du modèle

Ce document décrit les règles de suivi en production de l'assistant documentaire sur la **loi n° 013-2026/ALP du 6 mai 2026 (Code du travail du Burkina Faso)**.

## 1. Télémétrie sans données personnelles (`logs/app.jsonl`)

Chaque appel traité par `AssistantService` (API ou interface) écrit une ligne JSONL complète dans `logs/app.jsonl` via `JsonlAppInteractionLogger`, sans jamais stocker le texte brut de la question ni aucune donnée identifiante (conformité loi n° 037-2026/ALP et ARCOD) :

- **Contexte d'exécution** : `timestamp_utc`, `question_id` (haché après masquage PII), `profile_name`, `prompt_version`, `git_commit` ;
- **Paramètres de requête et de configuration active** : `mode_demande`, `top_k`, `retrieval_mode`, `embedding_model`, `use_reranker`, `reranker_model`, `bm25_weight`, `dense_weight`, `feature_schema`, `tau_doute`, `tau_refus`, `stage1_max_false_refusal_rate` ;
- **Contrôles de sécurité amont** : `validation_status`, `pii_detectee` (booléen), `pii_types` (catégories sans valeur brute), `illicit_blocked`, `illicit_rule` ;
- **Décision, fidélité et performance** : `action`, `decided_by`, `mode_effectif`, `bascule_degradee`, `raison_degradee`, `confiance_documentaire`, `prob_hors_champ`, `articles_retournes`, `articles_cites`, `citations_valides`, `renvoi_externe_detecte`, `model_used`, `prompt_tokens`, `completion_tokens`, `latency_ms`.

## 2. Indicateurs surveillés et seuils d'alerte

Les seuils de référence sont comparés aux mesures enregistrées dans `models/fiche_modele.json` lors du dernier `build_index` :

| Indicateur (`logs/app.jsonl`) | Seuil d'alerte | Cause probable | Action corrective |
| :--- | :--- | :--- | :--- |
| Taux de `citations_valides == false` | `> 2 %` sur 7 jours | Dérive de génération ou prompt inadapté | Contrôler `llm_audit.jsonl`, durcir `src/generation/prompts.py`, basculer de modèle LLM |
| Taux de `bascule_degradee == true` | `> 15 %` sur 24 h | Quotas API (`429`), latence réseau ou clé expirée | Vérifier `.env` et le routage multi-fournisseurs dans `docs/guide_llm.md` |
| Dérive du taux de `refuser_hors_champ` | Écart `> +/- 15 pts` vs `fiche_modele.json` | Glissement des requêtes utilisateurs | Revoir le seuil `stage1_max_false_refusal_rate` et recalibrer sur de nouveaux cas validés |
| Latence locale P95 (`articles_seulement`) | `> 500 ms` | Saturation mémoire / bascule CPU inattendue | Contrôler `health()` (périphérique actif, profil) ou passer au profil `light` |
| Hausse de `pii_detectee == true` | Pic inhabituel | Saisie de dossiers individuels nominatifs | Renforcer le message d'avertissement d'accueil dans `src/app/interface.py` |

## 3. Veille juridique et intégrité du corpus

- Suivre les parutions du **Journal officiel du Burkina Faso** (décrets d'application, arrêtés ministériels, conventions collectives) modifiant ou complétant la loi n° 013-2026/ALP.
- Toute mise à jour réglementaire passe par les scripts d'ingestion et de contrôle (`src/ingestion/`, `scripts/qa_and_split_dataset.py`) sans jamais modifier manuellement les PDF source dans `data/raw/`.

## 4. Procédure de mise à jour (`v1.1` et suivantes)

Pour changer de modèle d'embeddings, activer/désactiver le reclassement ou intégrer de nouveaux articles :

1. Mettre à jour `config/prototype_config.json` (ou les données dans `data/processed/`).
2. Reconstruire l'index `.npz`, le filtre amont JSON et `models/fiche_modele.json` :
   ```bash
   uv run python -m src.app.build_index
   ```
3. Valider l'ensemble des tests automatiques avant fusion :
   ```bash
   uv run python -m unittest discover -s tests -v
   ```
4. Ouvrir une Pull Request relue, fusionner sur `main`, puis créer un tag versionné (`git tag v1.1 && git push origin v1.1`).
