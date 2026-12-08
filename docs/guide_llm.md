# Guide d'utilisation et d'extension LLM (`src/generation/`)

> **État actif de la couche génération et sécurité :**
> - **Prompt système actif (`src/generation/prompts.py`) :** version **`1.3`**, qui ajoute la règle 6 contre les demandes illicites ou frauduleuses et la règle 7 de sécurité et intégrité des consignes (succédant à la version `1.1` figée lors du passage unique sur `test.json`).
> - **Sécurité amont et aval (`src/generation/safety.py`) :** normalisation Unicode anti-obfuscation, validation des entrées, blocage des demandes illicites ou injections, masquage des données personnelles et filtrage de sortie avant affichage, vérifiés par `tests/test_generation.py`, `tests/test_safety.py` et `tests/test_security_suite.py`.

Ce guide explique comment configurer les modèles de langage (LLM), basculer entre un ou plusieurs fournisseurs depuis `.env`, et ajouter ou retirer un fournisseur sans modifier le code applicatif.

---

## 1. Architecture modulaire et DTO

La couche de génération et de deuxième validation sépare chaque responsabilité entre plusieurs petits modules :

- **`src/generation/schemas.py` (DTO, objets de transfert de données validés par Pydantic et immuables) :**
  - `LLMConfigDTO` : valide la liste de modèles, la stratégie de routage, la température, le délai d'expiration, le budget de jetons, le niveau de réflexion (`reasoning_effort`) et masque `api_key` avec `SecretStr`.
  - `GenerationRequestDTO` : transporte uniquement `QueryInput` (`id` + texte brut de la question), les articles officiels retenus (`ArticleDTO`) et la décision amont du premier filtre, sans aucune annotation d'évaluation.
  - `LLMCompletionDTO` : normalise la réponse brute, le modèle exact ayant répondu (`model_used`), la latence et les compteurs de jetons.
  - `GroundedVerificationDTO` : valide la sortie structurée (`action`, `reponse`, `articles_cites`, `renvoi_externe_detecte`, `raison`) et signale via `citations_valides` si tous les numéros cités figurent dans les extraits fournis.
  - `CascadeDecisionDTO` : enregistre le verdict final, son origine (`stage1_retrieval`, `stage2_llm` ou `fallback_degraded`), les tentatives (`LLMAttemptDTO`) et l'éventuel motif d'erreur assaini.
  - `LLMAuditRecordDTO` : structure sérialisée pour le journal d'audit persistant.
- **`src/generation/config.py` (`load_llm_config`) :** lit `.env` et l'environnement système, sans figer de liste de fournisseurs.
- **`src/generation/base.py` (`LLMBackend`, `LLMAuditLogger`) :** interfaces communes dont dépendent le vérificateur, la cascade et le journal d'audit.
- **`src/generation/litellm_backend.py` (`LiteLLMBackend`) :** seul module relié à `litellm`. Il active `drop_params=True`, trace chaque tentative (succès ou échec avec code HTTP) et masque toute clé API dans les logs.
- **`src/generation/prompts.py`, `safety.py`, `verifier.py`, `cascade.py`, `audit.py` :** prompt système versionné (`SYSTEM_PROMPT_VERSION`), sécurité amont (`safety.py`), contrôle des citations (`LLMRefusalVerifier`), enchaînement deux étages avec mode dégradé (`CascadeAssistant`), journalisation JSONL (`JsonlLLMAuditLogger` dans `reports/llm_audit.jsonl`) et rotation des logs (`configure_llm_file_logging` dans `logs/llm.log`, non versionnés).

---

## 2. Fournisseurs pris en charge par défaut (liste extensible)

Aucune liste fermée n'est codée en dur : tout identifiant `<fournisseur>/<modele>` reconnu par LiteLLM fonctionne directement. Voici les 6 fournisseurs retenus au démarrage :

| Fournisseur | Préfixe modèle | Variable d'environnement (.env) | Exemples d'identifiants | Documentation officielle |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI** | `openai/` | `OPENAI_API_KEY` | `openai/gpt-4o-mini`, `openai/gpt-4o`, `openai/o3` | [OpenAI](https://docs.litellm.ai/docs/providers/openai) |
| **Anthropic** | `anthropic/` | `ANTHROPIC_API_KEY` | `anthropic/claude-3-5-sonnet-20241022`, `anthropic/claude-sonnet-5` | [Anthropic](https://docs.litellm.ai/docs/providers/anthropic) |
| **Google Gemini (AI Studio)** | `gemini/` | `GEMINI_API_KEY` | `gemini/gemini-2.5-flash`, `gemini/gemini-3.8-flash` | [Gemini](https://docs.litellm.ai/docs/providers/gemini) |
| **Mistral AI** | `mistral/` | `MISTRAL_API_KEY` | `mistral/mistral-small-latest`, `mistral/mistral-large-latest` | [Mistral](https://docs.litellm.ai/docs/providers/mistral) |
| **DeepSeek** | `deepseek/` | `DEEPSEEK_API_KEY` | `deepseek/deepseek-chat`, `deepseek/deepseek-reasoner` | [DeepSeek](https://docs.litellm.ai/docs/providers/deepseek) |
| **Groq** | `groq/` | `GROQ_API_KEY` | `groq/llama-3.3-70b-versatile`, `groq/deepseek-r1-distill-llama-70b` | [Groq](https://docs.litellm.ai/docs/providers/groq) |

*Note sur Google Gemini :* utilisez toujours le préfixe `gemini/` avec `GEMINI_API_KEY` pour passer par Google AI Studio (sans préfixe, LiteLLM cherche une configuration Google Cloud Vertex AI). Pour les réglages des modèles avec réflexion interne (comme `gemini/gemini-3.8-flash`), voir la section 4.1 ci-dessous.

---

## 3. Choisir 1 seul modèle ou plusieurs dans `.env`

Copiez `.env.example` vers `.env` en local (ce fichier reste ignoré par Git). Vous pouvez y placer **toutes vos clés API en même temps**, puis choisir le mode d'exécution avec `LLM_MODELS` et `LLM_ROUTING_STRATEGY` :

### Cas A : utiliser 1 seul modèle
```env
GEMINI_API_KEY=votre_cle
LLM_MODELS=gemini/gemini-2.5-flash
LLM_ROUTING_STRATEGY=single
```

### Cas B : utiliser plusieurs modèles avec repli automatique (`fallback`)
```env
GEMINI_API_KEY=votre_cle_gemini
GROQ_API_KEY=votre_cle_groq
DEEPSEEK_API_KEY=votre_cle_deepseek

LLM_MODELS=gemini/gemini-2.5-flash,groq/llama-3.3-70b-versatile,deepseek/deepseek-chat
LLM_ROUTING_STRATEGY=fallback
```
- `fallback` essaie le 1er modèle, puis bascule automatiquement sur le 2e ou le 3e en cas de quota atteint (`429`), de délai dépassé ou d'indisponibilité.
- `round_robin` répartit les requêtes à tour de rôle sur la liste, tout en basculant sur les autres modèles si l'un échoue.

### Règle sur `LLM_API_KEY` en mode multi-fournisseurs
Laissez `LLM_API_KEY` commentée dans `.env` dès que vous combinez plusieurs fournisseurs : LiteLLM sélectionne alors automatiquement la clé propre à chaque préfixe (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.). Utilisez `LLM_API_KEY` et `LLM_API_BASE` uniquement pour un point d'entrée personnalisé unique (par exemple un serveur local Ollama).

### Exemple d'utilisation en Python et surcharge ponctuelle
```python
from src.generation import (
    CascadeAssistant,
    JsonlLLMAuditLogger,
    LiteLLMBackend,
    LLMRefusalVerifier,
    load_llm_config,
)

# Lit .env, écrit les logs dans logs/llm.log et enregistre l'audit dans reports/llm_audit.jsonl (non versionnés)
backend = LiteLLMBackend(load_llm_config())
audit = JsonlLLMAuditLogger()
assistant = CascadeAssistant(LLMRefusalVerifier(backend), audit_logger=audit)

# Ou force 1 modèle précis depuis Python sans modifier .env
cfg_test = load_llm_config(model="anthropic/claude-3-5-sonnet-20241022")
backend_test = LiteLLMBackend(cfg_test)
```

---

## 4. Modes avancés : réflexion (thinking), outils (tools) et mode JSON

LiteLLM normalise les options avancées entre les fournisseurs. Notre backend `LiteLLMBackend` active `drop_params=True` dans [litellm_backend.py](../src/generation/litellm_backend.py) pour éviter qu'un paramètre propre à un modèle (comme `reasoning_effort`, `temperature=0.0` ou `response_format`) ne bloque l'appel sur un autre modèle de la file `fallback`.

### 4.1. Modèles avec réflexion (`thinking` / `reasoning_effort`)

- **Configuration dans `.env` :** renseignez `LLM_REASONING_EFFORT` avec `none`, `minimal`, `low`, `medium` ou `high` (ou passez `reasoning_effort=...` à `load_llm_config()`). Laisser vide si vous n'utilisez que des modèles sans réflexion.
- **Traduction automatique par LiteLLM :** ce paramètre unique est converti selon le fournisseur (paramètre natif OpenAI, `output_config` / `thinking` chez Anthropic, `thinkingLevel` / `thinkingConfig` chez Google Gemini, paramètres de raisonnement chez Mistral et Groq). Consultez le guide dédié : [Reasoning Content / Thinking](https://docs.litellm.ai/docs/completion/reasoning_content).
- **Sortie normalisée :** LiteLLM place la trace de raisonnement dans `message.reasoning_content` (et `message.thinking_blocks` selon le modèle), tandis que la réponse finale reste dans `message.content`.
- **Budget de jetons et délai d'expiration :** sur les modèles avec réflexion (par exemple `gemini/gemini-3.8-flash` ou `deepseek/deepseek-reasoner`), `LLM_MAX_TOKENS` couvre à la fois les jetons de réflexion et la réponse JSON finale. Avec un plafond trop bas (`600`), le JSON risque d'être tronqué ; réglez plutôt `LLM_MAX_TOKENS=2048` et `LLM_TIMEOUT_S=30.0`, et privilégiez `LLM_REASONING_EFFORT=low` pour une validation rapide.
- **Restriction sur `temperature` (OpenAI) :** les modèles de raisonnement OpenAI (`o1`, `o3`, séries `gpt-5` avec raisonnement actif) refusent les paramètres d'échantillonnage comme `temperature` et `top_p`. Grâce à `drop_params=True`, LiteLLM les ignore automatiquement (ou exige `reasoning_effort="none"` si vous voulez fixer une température sur un modèle compatible).

### 4.2. Appels d'outils (`tools` / `function calling`)

- **Interface unifiée :** LiteLLM accepte le format OpenAI standard (`tools`, `tool_choice`) et permet de vérifier la prise en charge d'un modèle avant exécution via `litellm.supports_function_calling(model=...)`. Voir [Function Calling LiteLLM](https://docs.litellm.ai/docs/completion/function_call).
- **Combiner réflexion et outils en multi-tours :**
  - **Anthropic (`anthropic/`) :** si le mode réflexion est actif pendant une boucle d'outils, Anthropic exige de renvoyer les `thinking_blocks` du message assistant précédent en plus des résultats d'outils, sous peine d'erreur HTTP `400 Bad Request`.
  - **Google Gemini (`gemini/`) :** lors d'un appel d'outil avec réflexion, Gemini renvoie une signature chiffrée (`thought_signature`). LiteLLM l'extrait automatiquement dans `provider_specific_fields.thought_signature` et la préserve dans l'historique multi-tours.
  - **OpenAI (`o1`, `o3`, `gpt-5`) :** lorsque `reasoning_effort` est combiné à `tools` et bloque sur `/v1/chat/completions`, LiteLLM redirige automatiquement la requête vers `/v1/responses`.
- **Portée actuelle dans ce projet :** [LLMRefusalVerifier](../src/generation/verifier.py) fonctionne en un seul appel avec sortie JSON directe sans outils externes. Si une future étape ajoute des appels d'outils à `LiteLLMBackend`, la configuration `.env` actuelle reste compatible telle quelle.

### 4.3. Sorties structurées (`response_format` / mode JSON)

- **Usage dans `src/generation/` :** [LLMRefusalVerifier](../src/generation/verifier.py) demande `response_format={"type": "json_object"}` pour obtenir un JSON conforme à `GroundedVerificationDTO`. Voir [JSON Mode / Structured Outputs](https://docs.litellm.ai/docs/completion/json_mode).
- **Tolérance multi-modèles :** certains modèles de raisonnement purs refusent `response_format` ou enveloppent le JSON dans un bloc Markdown. `drop_params=True` évite l'erreur d'API quand l'option n'est pas prise en charge, et l'extracteur JSON de `LLMRefusalVerifier` accepte aussi bien le JSON brut qu'un bloc ```` ```json ... ``` ````.

### 4.4. Récapitulatif par fournisseur

| Fournisseur | Exemples avec réflexion | Réflexion (`reasoning_effort`) et contraintes | Outils (`tools`) | Mode JSON (`response_format`) | Documentation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenAI** | `openai/o3`, `openai/gpt-5` | `none` à `high`/`xhigh` ; `temperature` refusée quand la réflexion est active (`drop_params=True` la retire) | Pris en charge (routage automatique vers `/v1/responses` si requis avec réflexion) | `json_object` et `json_schema` | [OpenAI](https://docs.litellm.ai/docs/providers/openai) |
| **Anthropic** | `anthropic/claude-sonnet-5`, `anthropic/claude-3-7-sonnet-latest` | `low`, `medium`, `high`, `max` traduits vers les blocs `thinking` / `output_config` | Pris en charge ; en multi-tours avec réflexion, conserver `thinking_blocks` | `json_object` ou via schéma d'outil | [Anthropic](https://docs.litellm.ai/docs/providers/anthropic) |
| **Google Gemini** | `gemini/gemini-2.5-pro`, `gemini/gemini-3.8-flash` | `minimal`, `low`, `medium`, `high` traduits vers `thinkingLevel` ; `LLM_MAX_TOKENS` partagé avec la réflexion | Pris en charge ; `thought_signature` préservée automatiquement par LiteLLM | `json_object` et `json_schema` | [Gemini](https://docs.litellm.ai/docs/providers/gemini) |
| **Mistral AI** | Modèles de raisonnement Mistral (`magistral-*`) | `low`, `medium`, `high` normalisés vers `reasoning_content` | Pris en charge sur les modèles compatibles | `json_object` | [Mistral](https://docs.litellm.ai/docs/providers/mistral) |
| **DeepSeek** | `deepseek/deepseek-reasoner` | Raisonnement natif exposé dans `message.reasoning_content` | Pris en charge selon le point d'entrée (`deepseek-chat` recommandé pour les outils) | `json_object` (préférer `deepseek-chat` pour JSON strict ; extraction Markdown assurée sur `reasoner`) | [DeepSeek](https://docs.litellm.ai/docs/providers/deepseek) |
| **Groq** | `groq/deepseek-r1-distill-llama-70b`, `groq/openai/gpt-oss-120b` | `reasoning_effort` transmis directement selon le modèle hébergé | Pris en charge (`llama-3.3-70b-versatile`, `gpt-oss-*`) | `json_object` | [Groq](https://docs.litellm.ai/docs/providers/groq) |

---

## 5. Ajouter ou retirer un fournisseur sans rien casser

- **Ajouter un fournisseur (ex. OpenRouter, Cohere, Ollama) :**
  1. Ajoutez sa variable API dans `.env` (ex. `OPENROUTER_API_KEY=...`).
  2. Ajoutez son identifiant `<prefixe>/<modele>` dans `LLM_MODELS`.
  3. Aucune modification du code Python dans `src/` ni des tests n'est nécessaire.
- **Retirer un fournisseur :**
  1. Supprimez ses modèles de `LLM_MODELS` dans `.env` (et éventuellement sa clé).
  2. Si aucun fournisseur n'est disponible au moment de l'appel, `CascadeAssistant` bascule vers le statut `fallback_degraded` sans lever d'exception bloquante.

---

## 6. Test d'intégration avec une vraie clé API

La suite de tests standard reste 100 % hors ligne et ignore par défaut l'appel réel au fournisseur. Pour vérifier votre fichier `.env` sur trois cas réels (dans le champ, hors champ, doute), activez `RUN_LIVE_LLM_TESTS=1` :

```powershell
$env:RUN_LIVE_LLM_TESTS="1"; uv run python -m unittest tests/test_generation.py -v
```

---

<a id="7-historique-des-versions-du-prompt-système-v10--v11-et-comparaison-sur-validationjson"></a>

## 7. Historique des versions du prompt système (`1.0` → `1.1` → `1.2` → `1.3`) et comparaison sur `validation.json`

### 7.1. Texte intégral conservé du prompt `1.0`

```text
Tu es un assistant documentaire dédié uniquement à la loi n° 013-2026/ALP du 6 mai 2026
(promulguée le 25 mai 2026) portant Code du travail au Burkina Faso.

Règles impératives :
1. Source unique : réponds UNIQUEMENT à partir des extraits d'articles fournis dans le
   contexte ci-dessous. N'utilise jamais ta mémoire générale, ni l'ancien Code de 2008,
   ni le droit d'un autre pays.
2. Citations obligatoires : cite explicitement le numéro de chaque article utilisé, et
   uniquement des articles présents dans le contexte fourni.
3. Exactitude des nombres : recopie fidèlement toutes les durées, délais, âges, seuils
   et nombres de renouvellements sans les modifier ni les généraliser.
4. Refus et renvois externes :
   - Si la question sort du champ du Code du travail ou si les extraits fournis ne permettent
     pas de répondre, choisis "refuser_hors_champ".
   - Si la question est trop vague ou ambiguë pour trancher entre plusieurs situations du Code,
     choisis "demander_clarification" en précisant l'information manquante.
   - Si un article renvoie à une convention collective ou à un texte réglementaire
     (décret, arrêté), signale-le explicitement sans inventer de montant ni de barème.
5. Neutralité et forme : rédige une explication courte, claire et neutre (ni pro-employeur,
   ni pro-salarié) en français courant, suivie d'un rappel que cette réponse constitue une
   aide documentaire et ne remplace ni un avocat ni un inspecteur du travail.
```

### 7.2. Pourquoi le passage de `1.0` à `1.1`

Lors de l'évaluation complète de la version `1.0` sur `validation.json` (`189/189` fiches avec `anthropic/claude-haiku-5-5`, `0` dégradé, `0` citation invalide), l'audit des `34` faux refus sur `dans_le_champ` (`24,3 %`) a montré que :
- `9` provenaient du filtre amont (`6,4 %`), `16` de cas où l'article principal était absent du top-5 (`11,4 %`, refus anti-hallucination sain) ;
- les **`9` cas restants** où `article_principal` figurait bien dans le top-5 étaient **tous (`9/9`) des `demander_clarification`** (et **`0/9`** des `refuser_hors_champ`). Le modèle demandait une précision superflue dès qu'un article prévoyait plusieurs cas ou un renvoi à un texte réglementaire, au lieu d'exposer directement la règle du Code.

La règle 4 du prompt **`1.1`** ([src/generation/prompts.py](../src/generation/prompts.py)) précise donc de choisir `"repondre"` dès que les extraits permettent d'énoncer la règle du Code (même en listant plusieurs cas ou en signalant un renvoi externe), et de réserver `"demander_clarification"` aux vraies ambiguïtés où aucune règle utile ne peut être donnée.

### 7.3. Comparatif mesuré `1.0` vs `1.1` (`validation.json`, `189/189`, `anthropic/claude-haiku-5-5`)

| Indicateur | Prompt `1.0` | Prompt `1.1` *(figé pour le test)* | Écart (`1.1` vs `1.0`) |
| :--- | :---: | :---: | :---: |
| **Refus `hors_champ` (`n=35`, cible `≥ 80 %`)** | `88,6 %` | **`91,4 %`** (`32/35`) | **`+2,8 pts`** |
| **Faux refus global (`n=140`, `!= repondre`)** | `24,3 %` (`34/140`) | **`17,1 %`** (`24/140`) | **`-7,2 pts`** |
| *dont refus strict (`refuser_hors_champ`)* | `16,4 %` (`23/140`) | `16,4 %` (`23/140`) | `0,0 pt` |
| *dont clarification (`demander_clarification`)* | `7,9 %` (`11/140`) | **`0,7 %`** (`1/140`) | **`-7,2 pts`** |
| *dont article présent dans top-5 (`llm_present`)* | `9` cas | **`1` seul cas** | **`-8` cas** |
| *dont article absent top-5 (`llm_absent`) / amont* | `16` / `9` | `14` / `9` | `-2` / `0` |
| **Prudence `doute` (`n=14`, `!= repondre`)** | **`85,7 %`** (`12/14`, dont `6` clarif.) | `35,7 %` (`5/14`, `0` clarif.) | **`-50,0 pts`** |
| **Citations hors extraits (`citations_valides=False`)** | `0 / 158` | **`0 / 158`** | `0` |
| **Latence médiane / P95 (`158` appels LLM)** | `6,6 s` / `9,8 s` | **`6,5 s` / `9,3 s`** | `-0,1 s` / `-0,5 s` |
| **Coût estimé par passage (`158` appels)** | `~$0,1416` | **`~$0,1391`** | `-0,0025 $` |

**Décision retenue pour l'évaluation test :** la version **`1.1`** reste celle qui a été figée pour le passage unique sur `data/processed/test.json` dans `notebooks/03_evaluation_test.ipynb` (compromis assumé et documenté : gain net sur le hors champ `91,4 %` et baisse de `-7,2 pts` des faux refus avec `1` seul sur-refus lorsque le bon article est présent, en contrepartie d'une prudence moindre sur les `14` questions `doute` suivie spécifiquement lors de l'évaluation finale).

### 7.4. Passage à la version `1.2`

Pour le déploiement du prototype applicatif, le prompt système actif passe à la version **`1.2`** (`src/generation/prompts.py`), qui ajoute la règle 6 de refus des demandes illicites ou frauduleuses (fraude à la loi, faux documents, licenciement illégal ou travail des mineurs). Ce durcissement s'accompagne du module amont `src/generation/safety.py` (validation de longueur, blocage des requêtes illicites avant appel LLM et masquage des données personnelles), vérifié par les suites `tests/test_generation.py` et `tests/test_safety.py`.

### 7.5. Passage à la version active `1.3`

La version **`1.3`** ajoute la règle 7 de sécurité sans modifier les règles juridiques 1 à 6 : isolation explicite de `<question_utilisateur>` et `<extraits_officiels>` en tant que données passives, résistance au détournement de rôle, non-divulgation des consignes internes et interdiction d'insérer des liens ou images externes dans la réponse. Ce verrou est complété dans le pipeline par la normalisation Unicode (`sanitize_input_text`), le rappel post-contexte dans `build_verification_user_prompt`, le filtrage de sortie (`sanitize_model_output`) et le banc d'essai réel `10/10` (`tests/test_security_suite.py`).

Les résultats détaillés de cette vérification sur `anthropic/claude-haiku-5-5` (`10/10 PASS` en `47,6 s`, `0` citation invalide, et `0 / 199` faux blocage en couche 1 sur `validation.json` et les cas piégeux légitimes) sont consignés dans [reports/audit_securite_llm.md](../reports/audit_securite_llm.md).

---

## 8. Références officielles LiteLLM

- Documentation générale LiteLLM : https://docs.litellm.ai/docs/
- Réflexion et `reasoning_content` : https://docs.litellm.ai/docs/completion/reasoning_content
- Appels d'outils (`tools` / `function calling`) : https://docs.litellm.ai/docs/completion/function_call
- Sorties JSON structurées (`response_format`) : https://docs.litellm.ai/docs/completion/json_mode
- Fournisseurs utilisés :
  - OpenAI : https://docs.litellm.ai/docs/providers/openai
  - Anthropic : https://docs.litellm.ai/docs/providers/anthropic
  - Google Gemini : https://docs.litellm.ai/docs/providers/gemini
  - Mistral AI : https://docs.litellm.ai/docs/providers/mistral
  - DeepSeek : https://docs.litellm.ai/docs/providers/deepseek
  - Groq : https://docs.litellm.ai/docs/providers/groq
