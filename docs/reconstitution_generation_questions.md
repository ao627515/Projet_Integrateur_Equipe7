# Reconstitution réplicable de la génération cloisonnée du jeu d'évaluation (270 questions)

**Objet :** Décrire de manière autonome, complète et réplicable la chaîne cloisonnée (**Coordinateur + 7 étapes spécialisées, Étapes 0 à 6**) qui a permis de passer d'un périmètre initial de **250 questions** à un jeu d'évaluation final de **270 questions** sur le Code du travail 2026 du Burkina Faso, puis d'en détailler les algorithmes exacts, les consignes d'isolation et les résultats vérifiés.

---

## 1. Cadre juridique et passage de la conception initiale (`250 q.`) au pipeline cloisonné (`270 q.`)

### 1.1 Périmètre juridique source
Toute référence, numéro d'article et valeur chiffrée provient exclusivement de deux documents PDF officiels :
- **Texte :** Loi n° 013-2026/ALP du **6 mai 2026** portant Code du travail au Burkina Faso (**441 articles**, 10 Titres) ;
- **Promulgation :** Décret n° 2026-0613/PF du **25 mai 2026** ;
- **Publication :** Journal Officiel Spécial N°23 du **29 mai 2026** (version Journal Officiel de **128 pages** scannées avec couche texte préalable + version décret scannée pure de **127 pages** sans couche texte).

Les extractions antérieures non auditées (qui présentaient 96 articles sur 441 avec caractères corrompus `U+FFFD`, fusion de chapitres et collage d'articles) ainsi que les anciennes listes de questions rédigées texte sous les yeux ont été strictement exclues dès l'origine.

### 1.2 Périmètre initial (`250 q.`) et extension cloisonnée (`270 q.`)
Le pipeline cloisonné part des **6 principes directeurs** de la conception initiale à 250 questions et les étend pour éliminer les fuites entre jeux et outiller l'évaluation complète :

1. **Isolation aveugle :** les rédacteurs de la part `aveugle` ne voient jamais les articles ni les titres de chapitres (évite le biais lexical favorisant **BM25**).
2. **Étiquetage multi-articles :** distinction entre un `article_principal` et des `articles_complementaires` (35 % à 40 % visés) pour évaluer conjointement `Succès@5` et `Rappel@5`.
3. **Renvois externes explicites :** signalement obligatoire de tout renvoi à un décret, arrêté ou convention collective sans jamais inventer de taux ni de barème.
4. **Frontière nette `dans_le_champ` / `hors_champ` :** les exclusions traitées directement par le Code (ex. agents publics à l'Art. 2, travail forcé à l'Art. 6, abrogation du Code de 2008 à l'Art. 440) relèvent de `dans_le_champ` ; les sujets absents des 441 articles (fiscalité IUTS/TVA, fonction publique interne, droit commercial OHADA, droit civil/foncier/famille, droit étranger ou règles de 2008 abrogées, barèmes chiffrés CNSS hors Code, demandes hors droit) relèvent de `hors_champ`.
5. **Vérité terrain outillée :** réponse de référence sourcée et liste explicite des nombres clés pour vérifier la fidélité des réponses générées.
6. **Contrôles automatiques bloquants avant découpage :** vérification des effectifs, intégrité `1..441`, détection des fuites lexicales, anti-doublons et découpage stratifié unique (`random_state = 42`).

| Dimension | Conception initiale (`250 q.`) | Spécification cloisonnée (`270 q.`) |
| :--- | :--- | :--- |
| **Volume & strates** | `250` q. (`200` dans le champ + `50` hors champ) | **`270` q.** (`170` sans renvoi + `30` renvoi + `50` hors champ + **`20` `doute`**) |
| **Origine (`aveugle` / `equipe`)** | `190` `aveugle` (76,0 %) / `60` `equipe` (24,0 %) | **`206` `aveugle` (76,3 %) / `64` `equipe` (23,7 %)** |
| **Renvois externes** | `24/200` (12,0 %) | **`30/200` (15,0 %)** |
| **Anti-fuite entre splits** | Stratifié sur `strate` (`175 / 75`) | Stratifié sur `(strate, origine)` et **groupé par `famille_id`** (`189 Validation / 81 Test`) |
| **Schéma JSON** | `14` champs | **`26` champs** (ajout de `persona`, `registre`, `forme`, `type_question`, `famille_id`, `difficulte`, `comportement_attendu`, `source_pdf`, `pages_pdf`, `roles_articles_complementaires`, `points_cles`, `variantes_acceptables`, `conditions_exceptions`, `erreurs_frequentes`) |
| **Ingestion & Double codage** | Extraction JSON unique préalable | **Double PDF officiel + OCR local (`RapidOCR`)** + correctifs visuels PNG + **double annotation indépendante sur 30 % (`81` fiches)** |

---

## 2. Pipeline cloisonné par sessions (`Coordinateur` + `Étapes 0` à `6`)

### 2.1 Principe de cloisonnement par fenêtres de contexte
Si une même session lisait les 441 articles du Code puis rédigeait les questions, elle reproduirait mécaniquement le vocabulaire juridique des articles (trigrammes exacts, intitulés de chapitres), biaisant l'évaluation comparative entre recherche lexicale (**BM25**) et recherche sémantique (**embeddings**).

Le **Coordinateur** résout ce problème en exécutant chaque rôle critique dans une **session à fenêtre de contexte vierge** : chaque session reçoit exclusivement les données JSON autorisées pour son rôle, sans accès aux artefacts cachés des autres étapes.

```mermaid
flowchart TD
    COORD["Coordinateur (Pilotage central et boucles de rejet)"]
    E0["Etape 0 : Ingestion PDF, OCR local, diff et correctifs PNG"]
    E1["Etape 1 : Plan maitre deterministe (seed=42) et Fiches de vie"]
    E2["Etape 2 : Redacteurs aveugles (Populaire, Courant, Soutenu)"]
    E5["Etape 5 : Controleur de naturel (Note /5 + Drapeau scolaire)"]
    E3["Etape 3 : Annotateur juridique principal (Schema 26 champs)"]
    E4["Etape 4 : Double annotateur independant (30 % = 81 fiches)"]
    E6["Etape 6 : Moteur QA deterministe, BM25 et Splitter 70/30"]
    JUR["Relecture juridique humaine (270 fiches + revue datee en cours)"]
    GEL["Jeu gele : Validation (189) et Test (81)"]

    COORD -->|"2 PDF bruts"| E0
    E0 -->|"Corpus verifie (441 articles)"| COORD
    COORD -->|"Corpus + Quotas"| E1
    E1 -->|"Fiches de vie brutes sans jargon (lot par lot)"| E2
    E1 -.->|"Table des cibles (cachee a E2 et E4)"| E3
    E2 -->|"Questions redigees (lot par lot)"| E5
    E5 -->|"Rejet si note <= 3/5 ou scolaire"| E2
    E5 -->|"Questions validees"| E3
    E2 -->|"Questions seules (pilote + 30 % stratifie)"| E4
    E3 -->|"Fiches annotees (26 champs)"| E6
    E4 -->|"Double codage independant (81 fiches)"| E6
    E6 -->|"Alerte fuite lexicale / doublon / BM25 > 65 %"| COORD
    COORD -.->|"Boucle corrective (reecriture + overlap)"| E1
    E6 -->|"Tableau de revue (0 erreur bloquante)"| JUR
    JUR -->|"statut_relecture_juriste == valide"| E6
    E6 -->|"Decoupage stratifie groupe (seed=42)"| GEL
```

### 2.2 Matrice d'isolation des contextes

| Étape | Rôle | Contexte autorisé (Voit) | Isolation stricte (Ne voit JAMAIS) | Sortie produite |
| :--- | :--- | :--- | :--- | :--- |
| **Coordinateur** | Pilotage par phases, isolation des lots, boucles de rejet, fusion | Plans de lots, IDs, rapports QA, scripts déterministes | Ne rédige aucune question aveugle lui-même | Décisions de pilotage, sélection de lots, assemblage final |
| **Étape 0** | Extraction PDF, OCR local, comparaison, correctifs PNG | Les 2 PDF officiels bruts, 1 à 3 images PNG par passe | Anciennes extractions bruitées, anciennes listes de questions | Corpus vérifié de 441 articles (JSON/CSV/JSONL), table structurelle, rapport de divergences, correctifs visuels |
| **Étape 1** | Planification des quotas et rédaction des scénarios bruts | Corpus vérifié, structure Titres/Chapitres, table des quotas | Questions finales rédigées à l'Étape 2 | Plan maître de 270 emplacements (8 lots), fiches de vie brutes, table cachée des cibles |
| **Étape 2** | Rédaction à l'aveugle (3 profils : populaire, courant, soutenu) | **Uniquement** les fiches de vie d'un lot isolé | PDF, corpus des 441 articles, table des cibles, numéros d'articles, intitulés de chapitres | Questions rédigées (`id`, `persona`, `registre`, `forme`, `famille_id`, `question`) |
| **Étape 5** | Contrôle de naturel linguistique | `question`, `persona`, `registre`, `forme` seuls | PDF, articles cibles, annotations juridiques | Verdict de naturel (`note_naturel /5`, `drapeau_scolaire`, `verdict`) |
| **Étape 3** | Annotation juridique principale (`Annotateur A`) | Questions validées + cibles + textes des articles + PNG PDF | Annotations indépendantes de l'Annotateur B | Fiches complètes au schéma normalisé à 26 champs |
| **Étape 4** | Double annotation indépendante (`Annotateur B`, 30 % = `81` fiches) | Questions seules + moteur de recherche par regex sur le corpus | Table des cibles (Étape 1) et fiches annotées (`Annotateur A`) | Annotations indépendantes (`statut_champ`, `comportement_attendu`, `renvoi_externe`, `article_principal`, `articles_complementaires`, `justification`) |
| **Étape 6** | Contrôle qualité déterministe, BM25, accord et split | Jeu assemblé, corpus vérifié, annotations `Annotateur B` | Verrouillage strict du jeu `Test` après gel | Rapport QA, métriques BM25 et accord A/B, export de relecture juridique, découpage `Validation`/`Test` avec SHA-256 |

---

## 3. Contrats système et fonctionnement détaillé de chaque étape

### 3.1 Coordinateur (Pilotage central)
1. **Séquencement bloquant :** lance l'**Étape 0** et bloque toute suite tant que les 441 articles ne passent pas les 5 tests d'intégrité corpus.
2. **Pilotage avant masse :** lance l'**Étape 1**, exécute l'intégralité de la boucle sur le **pilote de 20 questions (`Lot 0`)**, et exige de l'**Étape 6** que le score `Succès@5` de BM25 hors registre soutenu reste `≤ 65 %` et l'accord inter-annotateurs `≥ 85 %` avant de débloquer les lots `1` à `7`.
3. **Exécution par sessions vierges :** invoque l'**Étape 2** séparément pour chaque lot (`20` puis `36`×6 et `34` fiches) afin d'éviter toute convergence de style.
4. **Boucles correctives :** réinjecte les items signalés en fuite lexicale ou destinés à la part `equipe` dans une boucle ciblée `Étape 1 → Étape 2 → Étape 3` (+ `Étape 4` sur les IDs en recouvrement), puis déclenche le gel final après marquage de l'état de validation (`270/270`).

### 3.2 Étape 0 : Pipeline d'ingestion PDF, OCR local, comparaison et tests corpus

#### Logique logicielle implémentée
Le pipeline d'ingestion fonctionne entièrement en local (aucun envoi de PDF volumineux vers une API externe, ce qui évite les échecs `HTTP 400`) et comprend 5 briques déterministes :

1. **Extraction et mise en cache JSONL par page :**
   - Extrait la couche texte (ou exécute l'OCR local `RapidOCR` page par page, sur GPU CUDA ou CPU) des deux PDF officiels (`128` pages JO et `127` pages Scan), avec verrou de processus pour empêcher deux exécutions simultanées.
   - Met en cache les pages extraites au format JSONL afin que toute correction ultérieure du parseur ou des correctifs visuels rejoue l'assemblage en quelques secondes sans relancer l'OCR.
2. **Parsing structurel et nettoyage typographique :**
   - Parcourt séquentiellement les lignes des pages à partir de `TITRE I`.
   - Filtre le bruit d'en-tête et de pied de page par expressions régulières (numéros de page isolés `1..999`, mentions `29 mai 2026`, `JOURNAL OFFICIEL`, `SPECIAL N°23`, `IMPRIMERIE DU JOURNAL OFFICIEL`, `Dépôt Légal`, tampons marginaux corrompus comme `BURKINA FAS`, `Laputre`, etc.).
   - Détecte les en-têtes `TITRE`, `CHAPITRE`, `Section` et les ouvertures d'articles via une regex tolérante aux coquilles OCR (`Article|Artiche|Articie` + `premier|1er` ou chiffres avec substitutions fréquentes `z→7`, `o→0`, `l/i→1`), tout en bornant les sauts de numérotation (`max_jump = 10`).
   - Nettoie le corps de chaque article : uniformisation des apostrophes et deux-points, correction de ligatures/caractères OCR connus (`ę/ě → e`, `$` interne à un mot → `s`, suppression des tampons en ligne), espacement après ponctuation (`[,;:]` et `1)`), et troncature de la formule finale après l'article `441` (`Ainsi fait et délibéré`).
3. **Détection d'anomalies, comparaison croisée et fusion :**
   - Contrôle la continuité `1..N`, l'absence de doublons, l'absence de `U+FFFD`, l'absence de fusion de `CHAPITRE` ou `TITRE` à l'intérieur d'un article, la longueur minimale (`≥ 15` caractères) et les caractères hors norme.
   - Compare chaque article entre les deux PDF via `difflib.SequenceMatcher` sur texte normalisé (minuscules, sans accents, alphanumérique) et compare les listes de nombres extraits (`\b\d+(?:[.,]\d+)?\b`). Tout écart `< 0,90` de similarité ou divergence numérique est consigné.
   - Fusionne en conservant la source JO comme base principale et en injectant depuis le PDF scanné les articles manquants ou corrompus (en reprenant `titre` et `chapitre` de l'article précédent si le Titre concorde).
4. **Rendu PNG isolé et application des correctifs visuels persistants :**
   - Mode dédié rendant uniquement **1 à 3 pages PNG** ciblées à la fois pour inspection visuelle humaine/multimodale sans jamais modifier le corpus existant.
   - Après fusion, applique une table JSON persistante de correctifs vérifiés sur image (chaque entrée contient `{numero, texte, verified_on, reason}`) afin que toute régénération du parseur préserve les corrections manuelles.
5. **Suite de 5 tests automatisés anti-régression :**
   - *Complétude :* exactement `441` articles numérotés `1..441` sans aucun champ vide.
   - *Cohérence JSON/CSV :* égalité exacte ligne par ligne entre l'export JSON et l'export CSV (normalisation `\r\n → \n`).
   - *Propreté Unicode/typographique :* zéro `\ufffd`, zéro caractère de contrôle hors `\n\t`, normalisation `NFKC` identique, aucun début en minuscule, fin obligatoire par `. ; : ? ! » )`, aucun caractère hors jeu autorisé, aucun mot collé (`minusculeMajuscule`), aucun mot alphabétique `> 22` lettres.
   - *Séquence de pages :* couverture continue de toutes les pages `5` à `128` du PDF JO principal.
   - *Validité référentielle :* 100 % des `article_principal` et `articles_complementaires` du jeu de 270 questions existent dans `1..441`.

### 3.3 Étape 1 : Planification algorithmique (`seed=42`) et Fiches de vie brutes

#### Algorithme déterministe du plan maître
Le générateur de plan utilise exclusivement `random.Random(42)` sur le corpus vérifié des 441 articles et garantit mathématiquement l'ensemble des quotas cibles :

1. **Quotas `dans_le_champ` par Titre (`200` questions, `80` multi-articles planifiées, `30` renvois externes) :**
   - `T1` (Art. 1–6) : `8` q., `2` multi, `0` renvoi ;
   - `T2` (Art. 7–34) : `18` q., `7` multi, `4` renvois ;
   - `T3` (Art. 35–153) : `56` q., `26` multi, `11` renvois ;
   - `T4` (Art. 154–257) : `50` q., `22` multi, `8` renvois ;
   - `T5` (Art. 258–293) : `16` q., `6` multi, `2` renvois ;
   - `T6` (Art. 294–336) : `16` q., `6` multi, `2` renvois ;
   - `T7` (Art. 337–406) : `22` q., `8` multi, `2` renvois ;
   - `T8` (Art. 407–433) : `8` q., `2` multi, `1` renvoi ;
   - `T9` (Art. 434–437) : `3` q., `1` multi, `0` renvoi ;
   - `T10` (Art. 438–441) : `3` q., `0` multi, `0` renvoi.
2. **Repérage automatique des articles à renvoi externe :** tout article dont le texte en minuscules contient au moins un des mots-clés `convention`, `décret`/`decret`, `arrêté`/`arrete`, `réglementaire`/`règlementaire`/`reglementaire`.
3. **Sélection des articles cibles par Titre :**
   - Sélectionne d'abord l'**article médian** (`nums[len(nums) // 2]`) de chaque chapitre du Titre (garantit 100 % des chapitres couverts) ;
   - Ajoute des articles à renvoi mélangés jusqu'à atteindre le quota `renv_q` du Titre ;
   - Complète aléatoirement dans la plage d'articles du Titre jusqu'à `tot_q`, en remplaçant si nécessaire pour garantir exactement `renv_q` renvois.
4. **Ajout des emplacements `hors_champ` (`50`) et `doute` (`20`) :**
   - `hors_champ` (`50`) : `fiscal_iuts_tva` (`8`), `fonction_publique_interne` (`7`), `ohada_commercial` (`8`), `civil_foncier_famille` (`7`), `droit_etranger_ou_2008_abroge` (`7`), `cnss_baremes_chiffres` (`7`), `hors_droit_ou_abusif` (`6`) ;
   - `doute` (`20`) : `domaine_hc = "ambigu_incomplet"`, `forme = "vague_incomplet"`.
5. **Mélange et distribution des profils, formes et longueurs (`270` emplacements) :**
   - Mélange séparé des `200` emplacements `dans_le_champ`, puis fusion et mélange global des `270` emplacements ;
   - **16 personas × 3 registres (`122` populaire / `94` courant / `54` soutenu) :**
     - *Populaire (`122`) :* `ouvrier_manoeuvre` (18), `employe_boutique` (18), `gardien_chauffeur` (16), `employe_domestique` (14), `apprenti_stagiaire` (16), `femme_enceinte_mere` (16), `travailleur_licencie` (12), `tiers_proche` (12) ;
     - *Courant (`94`) :* `travailleur_licencie` (6), `jeune_diplome` (13), `candidat_embauche` (10), `patron_tpe` (16), `gerant_pme` (19), `rh_paie` (16), `delegue_syndicat` (14) ;
     - *Soutenu (`54`) :* `drh_dg` (27), `juriste_inspecteur_etudiant` (27).
   - **10 formes (`250` non-doute + `20` `vague_incomplet`) :** `recit_situation` (48), `directe_courte` (38), `doute_droit` (27), `plainte_colere` (24), `inquietude` (24), `multi_questions` (22), `fausse_croyance` (22), `sujet_implicite` (22), `vague_incomplet` (2 + 20 = 22), `style_sms` (21).
   - **Longueurs cibles :** `81` `1_phrase`, `121` `2-3_phrases`, `68` `long`.
6. **Appariement des 16 familles de paraphrases et marquage multi-articles :**
   - Prend les 32 premiers emplacements `dans_le_champ__sans_renvoi` deux à deux (`FAM_01` à `FAM_16`) et force le second à partager le même `target_article` et `titre_code` que le premier ;
   - Marque les 80 premiers emplacements `dans_le_champ` avec `multi_articles = True`.
7. **Découpage en 8 lots (`Q001` à `Q270`) :**
   - `Lot 0` (pilote = `20` items) : la paire `FAM_01` + `9` autres `dans_le_champ__sans_renvoi` + `3` `dans_le_champ__renvoi` + `4` `hors_champ` + `2` `doute` ;
   - `Lots 1..6` : `36` items chacun ; `Lot 7` : `34` items.

#### Consigne rédactionnelle de l'Étape 1 (séparation fiches / cibles)
> À partir de chaque emplacement du lot, produis deux structures strictement séparées :
> 1. **Fiche de vie brute** : `{id, persona, registre, forme, longueur_cible, famille_id, faits_bruts, tournures_interdites}`. Rédige `faits_bruts` en langage concret du quotidien au Burkina Faso, **sans aucun terme juridique** ni numéro d'article ni nom de chapitre. Extrais de l'article cible `6` à `19` `tournures_interdites` (mots-clés légaux, délais chiffrés, numéros d'articles) que le rédacteur n'aura pas le droit d'utiliser.
> 2. **Table cachée des cibles** : `{id, strate, renvoi_externe, article_principal, articles_complementaires}`, jamais exposée aux rédacteurs aveugles ni au double annotateur.

### 3.4 Étape 2 : Rédacteurs aveugles (3 profils : `Populaire`, `Courant`, `Soutenu`)
- **Consigne système (session isolée par lot) :**
  > Tu ne reçois que les fiches de vie d'un seul lot et tu n'as accès ni au Code du travail ni aux articles cibles. Pour chaque fiche, incarne le `persona` demandé et rédige le champ `question` conformément au `registre`, à la `forme` et à la `longueur_cible` (`1_phrase` ≤ 20 mots, `2-3_phrases` 21–55 mots, `long` > 55 mots).
  > Interdictions absolues : employer une expression de `tournures_interdites`, citer un numéro d'article ou un intitulé de chapitre, ou rédiger un cas d'école artificiel. Utilise un ancrage local burkinabè sobre (boutique, atelier, chantier, Ouaga/Bobo), avec au plus 25 % de légères imperfections de frappe ou d'accord en `populaire`/`courant` (0 % en `soutenu`, jamais sur les chiffres).
- **Format de sortie :** `{id, persona, registre, forme, famille_id, question}`.

### 3.5 Étape 5 : Contrôleur de naturel
- **Consigne système (aucun accès aux articles ni aux cibles) :**
  > En voyant uniquement `{id, persona, registre, forme, question}`, note le réalisme de 1 à 5 (« Une vraie personne de ce profil au Burkina Faso écrirait-elle ce message ? ») et pose `drapeau_scolaire: true` si la formulation sonne comme un exercice juridique ou trahit un jargon incohérent avec le persona. Toute note `≤ 3/5` ou `drapeau_scolaire: true` est renvoyée à l'Étape 2 pour réécriture.
- **Format de sortie :** `{id, note_naturel, drapeau_scolaire, verdict}`.

### 3.6 Étape 3 : Annotateur juridique principal (`Annotateur A`)
- **Consigne système :**
  > Reçois les questions validées, les extraits d'articles du corpus vérifié, les cibles de l'Étape 1 et, pour tout chiffre clé, les pages PNG du PDF. Produis l'enregistrement complet au **schéma normalisé à 26 champs** avec `statut_relecture_juriste = "a_valider"` :
  > - *Identité & style :* `id`, `question`, `origine` (`"aveugle"` ou `"equipe"`), `statut_champ` (`"dans_le_champ"`, `"hors_champ"`, `"doute"`), `renvoi_externe` (`"oui"`, `"non"`, `"na"`), `strate`, `persona`, `registre`, `forme`, `type_question` (`factuelle_simple`, `multi_articles`, `fausse_premisse`, `hors_champ`, `doute`), `famille_id`, `difficulte` (`facile`, `moyenne`, `difficile`), `comportement_attendu` (`repondre`, `repondre_avec_renvoi`, `refuser_hors_champ`, `demander_clarification`).
  > - *Références juridiques :* `theme_titre`, `source_pdf`, `pages_pdf`, `article_principal` (`int` ou `null`), `articles_complementaires` (`list[int]`, $|R_i| \le 4$ cible, plafond `5`), `roles_articles_complementaires` (`{article, role, pages_pdf}` où `role ∈ {condition, forme, exception, sanction, renvoi, definition, procedure}`).
  > - *Vérité terrain :* `nombres_cles` (valeurs vérifiées sur PDF), `points_cles` (`{element, article, page_pdf}`), `variantes_acceptables`, `conditions_exceptions`, `erreurs_frequentes`, `reponse_reference` (terminée par `"Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail."`), `statut_relecture_juriste`.
  > Pour `hors_champ`, orienter vers l'institution adaptée (DGI, CNSS, Fonction publique, notaire/OHADA) sans citer d'article cible (`article_principal = null`). Pour `doute`, lister les informations manquantes et formuler 2 à 3 questions de clarification ciblées.

### 3.7 Étape 4 : Double annotateur indépendant (`Annotateur B`, 30 % = `81` fiches)
- **Isolation et outil de recherche autonome :** la session de double annotation ne voit ni la table des cibles de l'Étape 1 ni les fiches annotées par `Annotateur A`. Elle interroge le corpus des 441 articles via un utilitaire de recherche en mémoire qui charge le corpus JSONL, indexe par `numero`, et expose deux modes de requête :
  1. recherche par expression régulière insensible à la casse (`re.IGNORECASE`) sur `texte`, `chapitre` et `section` ;
  2. consultation directe de numéros d'articles donnés (`nums:a,b,c`) affichant `numero`, `titre`, `chapitre`, `section` et `texte`.
- **Consigne & Format de sortie :** ré-annoter de façon indépendante `{id, statut_champ, comportement_attendu, renvoi_externe, article_principal, articles_complementaires, justification}`.

### 3.8 Étape 6 : Moteur de contrôle qualité déterministe, métriques et découpage 70/30

#### Prétraitement lexical partagé
1. Passage en minuscules et retrait des diacritiques français (`é/è/ê/ë → e`, `à/â/ä → a`, `î/ï → i`, `ô/ö → o`, `ù/û/ü → u`, `ç → c`, `œ → oe`).
2. Découpage en jetons alphanumériques (`[a-z0-9]+`).
3. Si filtrage des mots outils activé : conservation des termes de longueur `≥ 3` caractères absents d'une liste française fusionnant ~95 mots outils de base (incluant abréviations SMS `svp`, `cmt`, `estce`, `cest`) avec les listes `nltk` et `spacy` si disponibles.
4. Construction des trigrammes contigus `(terms[i], terms[i+1], terms[i+2])`.

#### Batterie des 5 contrôles bloquants
1. **Schéma et intégrité :** présence des 26 clés requises ; `origine ∈ {"aveugle", "equipe"}` ; pour `dans_le_champ`, existence de `article_principal` et de tous les `articles_complementaires` dans `1..441`, `article_principal` absent des complémentaires, zéro doublon interne, et `1 + len(articles_complementaires) <= 5`.
2. **Détection de données personnelles (PII) :** recherche par regex d'adresses e-mail (`[\w.\-+]+@[\w\-]+\.[\w.\-]+`) et de numéros de téléphone au format burkinabè (`(?:\+?226[\s\-]?)?(?:\d{2}[\s\-]?){4}\b`).
3. **Quotas (mode complet) :** volume `== 270` ; strates exactes `(170, 30, 50, 20)` ; origines exactes `(206 aveugle, 64 equipe)` ; ratio `aveugle ≥ 0,75` ; `multi_articles ≥ 76` ; aucune `forme > 25 %`.
4. **Anti-fuite lexicale (parallélisé par `ThreadPoolExecutor`) :** pour chaque question `dans_le_champ`, concaténation des textes des articles de $R_i = \{\text{article\_principal}\} \cup \text{articles\_complementaires}$, extraction des mots pleins (`min_len = 3`), calcul du taux de recouvrement `|set(q_terms) ∩ set(r_terms)| / max(1, |set(q_terms)|)` et de l'intersection des trigrammes (`ngrams(q_terms, 3) ∩ ngrams(r_terms, 3)`). Blocage/rejet si trigrammes non vides ou recouvrement `> 0,30` (`populaire`/`courant`) ou `> 0,40` (`soutenu`).
5. **Anti-doublons vectoriel TF-IDF :** vectorisation des mots pleins via `TfidfVectorizer(lowercase=False, token_pattern=r"\S+")`, calcul de la matrice de similarité cosinus (multiplication matricielle PyTorch sur GPU CUDA si disponible, sinon `cosine_similarity` CPU), comparaison de chaque paire `(i, j)` avec seuil `≤ 0,85` si même `famille_id` non nul et `≤ 0,75` sinon.

#### Métriques diagnostiques
- **Benchmark BM25 :** indexation des 441 articles (`BM25Okapi`, sans suppression des mots outils), interrogation par `question` tokenisée sur le top-5, calcul de `Succès@5` (`1` si `article_principal ∈ top5`, sinon `0`) et `Rappel@5` (`|R_i ∩ top5| / |R_i|`), ventilé sur l'ensemble `dans_le_champ` et sur le sous-ensemble hors `soutenu`.
- **Accord inter-annotateurs (`A` vs `B`) :** pourcentage de correspondance exacte sur `article_principal` (cible `≥ 85 %`) et moyenne de l'indice de Jaccard $|R_A \cap R_B| / |R_A \cup R_B|$ (cible `≥ 0,60`).

#### Algorithme exact de découpage stratifié groupé `70/30` (`random_state = 42`)
1. **Verrou juriste bloquant :** si `freeze=True` et qu'au moins un item n'a pas `statut_relecture_juriste == "valide"`, le découpage est refusé.
2. **Stratification :** regroupement des items par couple `(strate, origine)` trié lexicographiquement.
3. **Groupement anti-fuite :** au sein de chaque strate, regroupement par clé `FAM::<famille_id>` (si `famille_id` non nul) ou `ID::<id>`, calcul de `target_test = round(len(s_items) * 0.30)`.
4. **Affectation déterministe :** mélange des groupes via `random.Random(42).shuffle(group_list)`, placement en tête des groupes multi-items (`len > 1`) suivis des singletons (`len == 1`), puis ajout à `Test` tant que `len(cur_test) + len(g) <= target_test`, sinon ajout à `Validation`.
5. **Vérification post-split et empreintes :** assertion `val_fams & test_fams == ∅`, écriture atomique via fichier temporaire + remplacement, et calcul des empreintes **SHA-256**.

---

## 4. Déroulement chronologique réel et boucles correctives (Phases 0 à 7)

1. **Phase 0–1 (Étape 0) : Ingestion et assainissement du corpus :**
   - Double extraction OCR sur les `128` pages JO (`438` articles parsés, manquants `[114, 436, 437]`, `16` suspects) et les `127` pages scannées (`435` articles parsés, manquants `[1..6]`), mettant en évidence `70` divergences.
   - Vérification visuelle sur PNG isolés (`6` correctifs initiaux), puis passage à **`30` correctifs** après l'audit exploratoire ayant corrigé `61` anomalies résiduelles (`61 → 0`), validé par `5/5` tests unitaires verts.
2. **Phase 2 (Étape 1) : Génération du plan maître (`seed = 42`) :**
   - Production des `270` emplacements répartis en `8` lots (`Lot 0` pilote = `20`, `Lots 1..6` = `36` chacun, `Lot 7` = `34`), avec `16` familles de paraphrases `FAM_01`..`FAM_16`, `16` personas et `10` formes.
3. **Phase 3 (Pilote `Lot 0`, `Q001`–`Q020`, `n = 20`) :**
   - Enchaînement `Étape 1 → Étape 2 → Étape 5 → Étape 3 + Étape 4 → Étape 6` sur `11` sans renvoi (dont `FAM_01`), `3` renvois, `4` hors champ, `2` doute (`6/14` multi-articles).
   - **Étape 5 :** `20/20` questions notées `4` ou `5/5`, `0` drapeau scolaire.
   - **Étape 6 :** `0` fuite lexicale, `0` doublon, `0` erreur ; **BM25 pilote `Succès@5 = 7,14 %` (`all`) et `0,0 %` (`non_soutenu`, `n=9 ≤ 65 %`)** ; **accord `Annotateur A vs Annotateur B` = `95,0 %`**, Jaccard **`0,752`**. Pipeline validé pour la production complète.
4. **Phase 4 (`Lots 1 à 7`, `Q021`–`Q270`, `n = 250`) :**
   - Exécution en `7` sessions isolées Étape 2 + annotation Étape 3 par lot avec fourniture uniquement du contexte d'articles du lot.
5. **Phase 5 (Étape 4, `n = 81`) : Double codage indépendant sur 30 % :**
   - Échantillonnage de `61` questions hors pilote en deux tranches (`31` + `30`), annotées en aveugle via l'utilitaire de recherche regex, puis fusionnées avec les `20` annotations `Annotateur B` du pilote (`81` items au total).
6. **Phase 6 (Passe `equipe` `64 q.` + boucle de rejet `Q069`) :**
   - **Rééquilibrage `206 aveugle / 64 equipe` :** sélection stratifiée de `64` identifiants en deux tranches de `32` (`43` sans renvoi, `7` renvoi, `10` hors champ, `4` doute ; `26` populaire, `26` courant, `12` soutenu), archivage des versions initiales, réécriture interne sans recopie, ré-annotation `Annotateur A`, et ré-annotation `Annotateur B` en aveugle sur les `14` identifiants en recouvrement (`Q003, Q006, Q009, Q010, Q011, Q013, Q068, Q078, Q083, Q089, Q196, Q215, Q234, Q235`).
   - **Boucle corrective anti-fuite sur `Q069` :** détection par l'Étape 6 d'une fuite lexicale → retour à l'Étape 1 qui enrichit la liste des mots interdits (`heures`, `effectuées`, `au-delà`, `durée`, `heures effectuées`, `durée légale`) → reformulation par l'Étape 2 → mise à jour Étape 3 → `Fuites = 0`.
7. **Phase 7 (Étape 6 + Relecture juridique + Gel `70/30`) :**
   - Export du tableau de relecture juriste (`data/processed/revue_juriste_270.csv`), marquage des `270/270` fiches à `"valide"` dans `jeu_evaluation_270.json` *(l'intégration des observations datées de `SOULAMA Grace Hope` dans `revue_juriste_270.csv` reste en attente)*, puis exécution du découpage bloqué `70/30` (`random_state = 42`) figeant `Validation` (`189`) et `Test` (`81`) sans aucune famille partagée.

---

## 5. Bilan quantitatif vérifié et empreintes SHA-256

### 5.1 Répartition finale (`270` = `189 Validation` + `81 Test`)
| Strate | Total (`270`) | `aveugle` (`206`) | `equipe` (`64`) | `Validation` (`189`) | `Test` (`81`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dans_le_champ__sans_renvoi` | **170** | 127 | 43 | **119** | **51** |
| `dans_le_champ__renvoi` | **30** | 23 | 7 | **21** | **9** |
| `hors_champ` | **50** | 40 | 10 | **35** | **15** |
| `doute` | **20** | 16 | 4 | **14** | **6** |
| **Total** | **270** | **206 (76,3 %)** | **64 (23,7 %)** | **189 (144 av. / 45 eq.)** | **81 (62 av. / 19 eq.)** |

### 5.2 Distributions, couverture et métriques QA finales
- **Registres :** `populaire = 122` (45,2 %), `courant = 94` (34,8 %), `soutenu = 54` (20,0 %).
- **Multi-articles (`dans_le_champ`) :** **`94/200` (47,0 %)**, soit `49/140` (35,0 %) en `Validation` et `45/60` (75,0 %) en `Test` *(cible ≥ 80, plancher bloquant ≥ 76)*.
- **Types de questions :** `multi_articles` (`94`), `factuelle_simple` (`84`), `hors_champ` (`50`), `fausse_premisse` (`22`), `doute` (`20`).
- **Difficultés :** `facile` (`116`), `moyenne` (`108`), `difficile` (`46`).
- **Formes (plafond ≤ 25 %) :** `recit_situation` (48 = 17,8 %), `directe_courte` (38), `doute_droit` (27), `plainte_colere` (24), `inquietude` (24), `multi_questions` (22), `fausse_croyance` (22), `sujet_implicite` (22), `vague_incomplet` (22), `style_sms` (21).
- **Couverture corpus (`dans_le_champ`) :** `10/10` Titres couverts (`T3`: 55, `T4`: 49, `T7`: 23, `T2`: 17, `T5`: 17, `T6`: 15, `T1`: 10, `T8`: 8, `T9`: 3, `T10`: 3), `182` articles principaux distincts, **`239/441` articles distincts dans $R_i$ (`54,2 % ≥ 45 %`)**.
- **Familles de paraphrases :** `16` familles de `2` items (`32` items), `0` famille partagée entre `Validation` et `Test`.
- **Contrôles QA :** `0` erreur bloquante, `0` fuite lexicale, `0` doublon, `0` PII.
- **BM25 (Étape 6, top-5) :**
  - avant les 24 correctifs visuels additionnels post-exploration : `Succès@5 = 14,5 %` / `Rappel@5 = 13,42 %` (`all`, `n=200`) et `10,83 %` / `9,98 %` (`non_soutenu`, `n=157`) ;
  - sur le corpus final à `30` correctifs visuels : `Succès@5 = 14,5 %` / `Rappel@5 = 13,92 %` (`all`, `n=200`) et `10,83 %` / `10,62 %` (`non_soutenu`, `n=157`).
- **Accord inter-annotateurs (`Annotateur A` vs `Annotateur B`, `n=81`) :** **`87,65 %`** sur `article_principal` (seuil `≥ 85 %`), Jaccard moyen **`0,716`** (seuil `≥ 0,60`).

### 5.3 Empreintes SHA-256 de contrôle des livrables gelés
| Artefact | Empreinte SHA-256 attendue |
| :--- | :--- |
| Corpus vérifié des 441 articles (JSON) | `d11427030df93d05b04d560358ee963a089de3fad625871258eb25c23465a389` |
| Jeu complet validé des 270 questions (JSON) | `9f3911f4797d581d2df9f139847b12d0bb3f79ff00c056984bb075b3ee821784` |
| Jeu de Validation gelé (189 questions, JSON) | `b6bc2935e429557e3bd0df3f8888b4bf108916b81b09d31b9cafa3ea2ca9d775` |
| Jeu de Test gelé (81 questions, JSON) | `8eb33c71a1651a2f966826550712082030298c178e51cd1d548edfea304c28f2` |

---

## 6. Protocole autonome de réplication pas à pas

Pour reproduire exactement ce pipeline dans un environnement vierge et obtenir des résultats identiques :

1. **Reconstituer le corpus (Étape 0) :** exécuter l'extraction locale `RapidOCR` sur les deux PDF officiels, appliquer le nettoyage structurel par regex et les 30 correctifs visuels vérifiés sur PNG, puis valider les 5 assertions d'intégrité (`1..441` continu, identité JSON/CSV, propreté Unicode/typographique, pages `5..128`).
2. **Générer le plan maître (Étape 1, script déterministe) :** exécuter l'algorithme de planification avec `random.Random(42)` sur le corpus des 441 articles en conservant exactement les tables `TITRE_QUOTAS`, `HC_DOMAINS`, `PERSONAS_QUOTAS`, `NON_DOUTE_FORMES`, `long_pool`, les 16 familles `FAM_01`..`FAM_16` et le découpage `20 + 6×36 + 34`.
3. **Exécuter le pilote (`Lot 0`, `n=20`) sous isolation :** produire les 20 fiches de vie sans jargon ni numéro d'article, faire rédiger les questions à l'Étape 2 (session vierge), filtrer à l'Étape 5 (naturalité `≥ 4/5`), annoter en parallèle aux Étapes 3 et 4 (sans partage entre elles), puis vérifier à l'Étape 6 que `BM25 non_soutenu ≤ 65 %` et `accord ≥ 85 %`.
4. **Produire les `Lots 1..7` et la double annotation (`n=81`) :** ouvrir une session isolée par lot pour l'Étape 2, faire annoter à l'Étape 3 au schéma 26 champs, puis faire ré-annoter `61` questions stratifiées à l'Étape 4 (`20 + 61 = 81`) via la recherche regex corpus.
5. **Appliquer la passe `equipe` (`64` q.) et les boucles anti-fuite :** réécrire les 64 items `equipe` selon la stratification exacte (`43/7/10/4` et `26/26/12`), mettre à jour `Annotateur B` sur les `14` items en recouvrement, et relancer l'Étape 6 jusqu'à obtenir `0` fuite lexicale, `0` doublon TF-IDF et `0` PII.
6. **Valider et geler (Étape 6) :** soumettre les 270 fiches à relecture juridique (`statut_relecture_juriste == "valide"` à 100 %, avec intégration des observations datées en attente dans `revue_juriste_270.csv`), puis exécuter le découpage déterministe stratifié sur `(strate, origine)` et groupé par `famille_id` avec `random_state = 42` et vérifier l'identité des empreintes SHA-256.
