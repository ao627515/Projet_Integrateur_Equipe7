# Documentation de la collecte et traçabilité de l'origine des questions (Tâche B1)

**Références :** Retour J3 (section 4) ; Retour J5 (priorité 1) ; `Equipe7_J6_repartition_taches.pdf` (B1).
**Responsable :** TAPSOBA Faridatou — **Relecture :** COMPAORE Alexis.
**Fichier de réétiquetage associé :** `data/processed/origine_questions.csv` *(fichier séparé, afin de préserver intégralement les empreintes SHA-256 gelées de `validation.json` et `test.json`)*.

---

## 1. Synthèse chiffrée du jeu de 270 questions

| Indicateur | Valeur exacte (`jeu_evaluation_270.json`) |
| :--- | :--- |
| **Total des questions** | **270** (`189` validation / `81` test, découpage gelé 70/30 groupé par `famille_id`) |
| **Origine initiale (`origine`)** | `aveugle` : **206** (`76,3 %`) · `equipe` : **64** (`23,7 %`) |
| **Statut champ (`statut_champ`)** | `dans_le_champ` : **200** · `hors_champ` : **50** · `doute` : **20** |
| **Strates (`strate`)** | `dans_le_champ__sans_renvoi` : **170** · `hors_champ` : **50** · `dans_le_champ__renvoi` : **30** · `doute` : **20** |
| **Registres (`registre`)** | `populaire` : **122** · `courant` : **94** · `soutenu` : **54** |
| **Validation juridique** | **270 / 270** (`100 %` validées par `SOULAMA Grace Hope`, `revue_juriste_270.csv`) |

---

## 2. Protocole de collecte (à confirmer avant relecture par Alexis)

> **Faits confirmés le 04/12/2026 :** le formulaire anonyme n'a donné aucune question utilisable. Les 270 questions ont toutes été produites par une chaîne d'agents IA (Google Gemini), décrite dans `docs/conception_jeu_evaluation.md` et `docs/reconstitution_generation_questions.md`. Les puces ci-dessous sont conservées comme grille pour la collecte réelle du J7 (`docs/collecte_questions_reelles_J7.md`).

- **Qui a formulé les questions et combien ?**
  - Contributeurs internes (Équipe 7 : Faridatou, Alexis, Abdoul Aziz) : `[indiquer le nombre exact par personne ou au total]`.
  - Personnes externes sollicitées (salariés, étudiants, proches, profils RH/PME, etc.) : `[indiquer le nombre de répondants et le nombre de questions collectées]`.
- **Canal de collecte :** `[ex. messages WhatsApp, formulaire Google Forms, entretiens directs, tableur partagé]`.
- **Consigne exacte donnée aux participants :**
  > `[Coller la consigne exacte envoyée aux répondants, ex. : « Posez en langage courant des questions pratiques que vous vous poseriez sur le travail au Burkina Faso (contrat, salaire, congés, licenciement, etc.) sans consulter le texte de loi. »]`
- **Traces brutes conservées :** `[indiquer l'emplacement ou la nature des traces brutes anonymisées : export formulaire, captures/notes brutes, fichier tableur d'origine]`.

---

## 3. Déclaration transparente sur l'usage éventuel d'outils d'IA

> **Oui.** Les 270 questions ont été générées avec Google Gemini, organisé en agents séparés (fiches de faits, rédaction sans accès au Code, contrôle de naturel, annotation et double annotation par deux agents distincts, contrôles automatiques). Les 64 questions « equipe » ont aussi été réécrites par cette chaîne. Toutes les questions ont été relues par l'équipe et les 270 fiches validées par la juriste (`SOULAMA Grace Hope`). Les échanges bruts avec Gemini n'ont pas été archivés.

- **Usage d'un outil d'IA lors de la génération, reformulation ou mise en forme des questions :** `[Oui / Non — préciser exactement quel outil (ex. Claude, ChatGPT), pour quelles catégories de questions (ex. reformulations, personas, génération de brouillons), et comment elles ont été relues/validées par la juriste]`.
- **Impact méthodologique assumé :** conformément au retour J5 (priorité 1), toute question générée ou reformulée avec assistance IA ou rédigée en interne ne doit pas être présentée comme une question d'utilisateur réel collectée sur le terrain ; la colonne `origine_reetiquetee` de `data/processed/origine_questions.csv` rétablit cette distinction sans modifier les splits gelés, et un lot final de vraies questions d'utilisateurs externes est collecté séparément pour le J7 (tâche B7).

---

## 4. Grille de réétiquetage dans `data/processed/origine_questions.csv`

| Colonne | Rôle |
| :--- | :--- |
| `id`, `split`, `famille_id`, `strate`, `statut_champ`, `registre`, `persona` | Métadonnées figées du jeu (le `split` est déduit des IDs de `validation.json` sans ouvrir `test.json`). |
| `origine_initiale` | Étiquette d'origine présente dans `jeu_evaluation_270.json` (`aveugle` ou `equipe`). |
| `origine_reetiquetee` | Nouvelle étiquette auditée. **Valeur appliquée aux 270 questions le 04/12/2026 : `generee_ia_relue`** (générée par la chaîne d'agents IA, relue par l'équipe, validée par la juriste). Valeurs prévues pour d'autres cas : `externe_reel` (vrai utilisateur externe), `equipe_aveugle` (membre équipe sans texte), `equipe_assistee_ia` (brouillon/reformulation assistée par IA), ou `equipe_avec_texte` (rédigée avec le Code sous les yeux). |
| `mode_collecte` | Canal utilisé (`whatsapp`, `formulaire`, `entretien`, `redaction_equipe`, `generation_ia`). |
| `outil_ia_utilise` | `aucun` ou nom de l'outil (ex. `Claude`, `ChatGPT`). |
| `auteur_ou_source` | Initiales du contributeur ou profil anonymisé (`externe_01`, `TF`, `AC`, `AAO`). |
| `trace_brute_ref` | Référence vers la trace brute (si disponible) ou `non_archivee`. |
| `commentaire_audit` | Justification brève en cas de changement d'étiquette par rapport à `origine_initiale`. |
