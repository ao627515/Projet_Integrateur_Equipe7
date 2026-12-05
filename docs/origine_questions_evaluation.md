# Origine et traçabilité du jeu de 270 questions d'évaluation

**Références :** `docs/conception_jeu_evaluation.md`, `docs/reconstitution_generation_questions.md`, `docs/collecte_questions_usagers.md`.  
**Responsable :** TAPSOBA Faridatou (relecture par COMPAORE Alexis).  
**Fichier de réétiquetage associé :** `data/processed/origine_questions.csv` (fichier séparé qui préserve les empreintes SHA-256 gelées de `data/processed/validation.json` et `data/processed/test.json`).

---

## 1. Synthèse chiffrée du jeu de 270 questions

| Indicateur | Valeur exacte (`data/processed/jeu_evaluation_270.json`) |
| :--- | :--- |
| **Total des questions** | **270** (`189` en validation, `81` en test, découpage gelé 70/30 groupé par `famille_id`) |
| **Origine initiale (`origine`)** | `aveugle` : **206** (`76,3 %`), `equipe` : **64** (`23,7 %`) |
| **Statut champ (`statut_champ`)** | `dans_le_champ` : **200**, `hors_champ` : **50**, `doute` : **20** |
| **Strates (`strate`)** | `dans_le_champ__sans_renvoi` : **170**, `hors_champ` : **50**, `dans_le_champ__renvoi` : **30**, `doute` : **20** |
| **Registres (`registre`)** | `populaire` : **122**, `courant` : **94**, `soutenu` : **54** |
| **Validation juridique** | **270 / 270** marquées `valide` dans `jeu_evaluation_270.json` *(intégration des observations datées en attente dans `data/processed/revue_juriste_270.csv`, actuellement à `a_valider`)* |

---

## 2. Mode de production constaté (audit du 04/12/2026)

Le formulaire anonyme mis en ligne initialement n'a fourni aucune question exploitable. Les `270` questions du jeu d'évaluation ont toutes été produites par génération synthétique avec **Google Gemini**, selon une chaîne en étapes séparées décrite dans `docs/conception_jeu_evaluation.md` et `docs/reconstitution_generation_questions.md`. Pour compléter ce jeu synthétique par des formulations d'usagers réels, nous menons une collecte terrain séparée selon le protocole de `docs/collecte_questions_usagers.md`.

- **Origine des 206 questions initialement étiquetées `aveugle` et des 64 `equipe` :** génération synthétique en étapes distinctes (extraction de fiches de faits sans vocabulaire juridique, rédaction hors accès au Code du travail, contrôle de naturel, annotation et double annotation, contrôles automatiques anti-fuite lexicale).
- **Relecture humaine :** nous avons relu l'ensemble des `270` questions et soumis les `270` fiches à `SOULAMA Grace Hope` (l'intégration des commentaires datés dans `data/processed/revue_juriste_270.csv` reste à finaliser).
- **Traces brutes :** les échanges bruts de génération n'ont pas été archivés (`trace_brute_ref = non_archivee` dans `data/processed/origine_questions.csv`). Pour la collecte terrain ultérieure (`docs/collecte_questions_usagers.md`), l'export brut anonymisé est conservé hors Git avec son empreinte SHA-256 consignée.

---

## 3. Déclaration transparente de génération synthétique

Les `270` questions (`206` initialement étiquetées `aveugle` et `64` étiquetées `equipe`) proviennent d'une génération synthétique via Google Gemini, suivie d'une relecture humaine et d'une validation juridique.

- **Impact méthodologique assumé :** une question générée de manière synthétique ne doit pas être présentée comme une question d'utilisateur réel recueillie sur le terrain. La colonne `origine_reetiquetee` de `data/processed/origine_questions.csv` (`270/270` à `generee_ia_relue`) rétablit cette distinction sans modifier les découpages gelés (`validation.json` et `test.json`). Un lot indépendant de vraies questions d'utilisateurs externes est collecté séparément (`docs/collecte_questions_usagers.md`).

---

## 4. Grille de réétiquetage dans `data/processed/origine_questions.csv`

| Colonne | Rôle |
| :--- | :--- |
| `id`, `split`, `famille_id`, `strate`, `statut_champ`, `registre`, `persona` | Métadonnées figées du jeu (le champ `split` est déduit des identifiants de `validation.json` sans ouvrir `test.json`). |
| `origine_initiale` | Étiquette d'origine présente dans `jeu_evaluation_270.json` (`aveugle` ou `equipe`). |
| `origine_reetiquetee` | Étiquette auditée. Valeur appliquée aux `270` questions le 04/12/2026 : `generee_ia_relue` (génération synthétique relue et validée juridiquement). Autres valeurs prévues : `externe_reel` (utilisateur externe réel), `equipe_aveugle` (contributeur sans texte), `equipe_assistee_ia` (rédaction ou reformulation assistée) ou `equipe_avec_texte` (rédigée avec le Code sous les yeux). |
| `mode_collecte` | Canal utilisé (`whatsapp`, `formulaire`, `entretien`, `redaction_equipe`, `generation_ia`). |
| `outil_ia_utilise` | `aucun` ou nom de l'outil utilisé. |
| `auteur_ou_source` | Initiales du contributeur ou profil anonymisé (`externe_01`, `TF`, `AC`, `AAO`). |
| `trace_brute_ref` | Référence vers la trace brute (si disponible) ou `non_archivee`. |
| `commentaire_audit` | Justification brève en cas de changement d'étiquette par rapport à `origine_initiale`. |
