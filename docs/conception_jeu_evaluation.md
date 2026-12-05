# Spécification technique : Pipeline de constitution du jeu d'évaluation RAG (Code du travail 2026 du Burkina Faso)

**Objet :** Définir notre architecture, nos normes rédactionnelles, nos schémas de données, nos quotas statistiques et nos contrôles qualité pour constituer le jeu d'évaluation de notre assistant juridique **RAG** (génération augmentée par recherche documentaire) dédié au Code du travail 2026 du Burkina Faso.  
**Portée :** Ce document décrit les règles de conception, d'annotation, d'isolation et de validation du jeu de données, avec 12 exemples complets au format cible. Le jeu complet est stocké dans `data/processed/`.

---

## 1. Sources juridiques, extraction et traçabilité

### 1.1 Seules sources de vérité juridique
Toute référence juridique, numéro d'article, nombre (délai, durée, âge, seuil, renouvellement) et règle citée dans le jeu d'évaluation provient **exclusivement** des deux documents officiels suivants :

1. `data/raw/LOI_2026_decret_2026_0613 pf_promulguant_loi_n°013-2026_alp_code_travail_Burkina_Faso_cp.pdf` *(~9,95 Mo, document scanné en images, sans couche texte)* ;
2. `data/raw/decret_no2026-0613_code_du_travail_new.pdf` *(~24,48 Mo, document scanné accompagné d'une couche texte issue d'un OCR préalable Adobe Acrobat qui peut contenir des erreurs de reconnaissance et ne doit jamais être tenue pour fiable sans vérification sur les images de pages)*.

**Cadre juridique officiel de référence :**
- **Texte :** Loi n° 013-2026/ALP du **6 mai 2026** portant Code du travail au Burkina Faso (**441 articles** répartis en 10 Titres) ;
- **Promulgation :** Décret n° 2026-0613/PF du **25 mai 2026** ;
- **Publication :** Journal Officiel Spécial N°23 du **29 mai 2026**.

**Contrainte technique sur le traitement des PDF volumineux :**
L'envoi direct de ces PDF scannés volumineux à une API multimodale provoque un échec de lecture (`HTTP 400`). Toute lecture passe donc par une **extraction locale en Python** (`pymupdf` et `RapidOCR` via `src/ingestion/`) vers `scratch/`, et tout contrôle visuel porte uniquement sur des **images de pages isolées ou petits lots (1 à 3 pages max en PNG/JPEG compressé)** générés localement.

### 1.2 Document méthodologique associé
Pour les métriques finales de recherche et de génération, nous renvoyons à `protocole_evaluation.md`. Ce protocole définit deux métriques de recherche multi-articles (`Succès@5` pour la présence de l'article principal dans le top-5 et `Rappel@5` pour la part moyenne des articles pertinents retrouvés dans le top-5), une matrice à 6 cas (`0,40 / 0,80`), un découpage `70/30` (`random_state = 42`), l'évaluation du refus (Partie 2), la fidélité des réponses (Partie 3) et l'essai utilisateurs (Partie 4).

### 1.3 Sources exclues pendant la constitution du jeu
| Source exclue | Raison technique de l'exclusion |
| :--- | :--- |
| Extractions OCR antérieures non auditées | Défauts structurels et typographiques constatés : 96 articles sur 441 contenant des caractères corrompus (`U+FFFD`), fusion du Chapitre 9 du Titre III dans l'Art. 113 (décalant les Art. 114 à 123), collage entre la fin de l'Art. 170 et le début de l'Art. 171, altérations de mots et de chiffres (ex. Art. 5, 6, 154, 181), et absence de pagination PDF. |
| Anciennes listes de questions rédigées texte sous les yeux | Questions rédigées le texte de loi sous les yeux, introduisant un biais lexical fort en faveur de **BM25** (algorithme de recherche par mots-clés). Aucune réutilisation, reformulation ni reprise de leurs articles cibles n'est autorisée. |

### 1.4 Dispositif d'extraction et d'audit PDF
Pour garantir une fidélité textuelle complète tout en maîtrisant le temps de calcul, l'extraction suit une **méthode hybride en deux étapes** :

1. **Extraction et OCR locaux en Python (`scripts/extract_code_pdf_ocr.py`, sans coût API) :**
   - extrait page par page la couche texte de `decret_no2026-0613_code_du_travail_new.pdf` (`pymupdf`/`fitz`) ;
   - exécute un **OCR local** (reconnaissance optique de caractères) page par page sur `LOI_2026_..._cp.pdf` et sur les pages scannées du Journal Officiel via `RapidOCR` (sur GPU CUDA ou CPU) ;
   - produit dans `scratch/` des caches intermédiaires régénérables (`scratch/extraction_pdf_*.jsonl`), ainsi que l'export structuré JSON et CSV (`numero`, `titre`, `chapitre`, `section`, `texte`, `source_pdf`, `pages_pdf`) enregistré dans `data/processed/` après validation ;
   - calcule automatiquement un **diff article par article** entre les deux PDF et liste toute anomalie (caractères suspects, rupture de numérotation, fusion de chapitres, divergence de chiffres).
2. **Contrôle visuel ciblé sur images de pages :**
   - l'inspection visuelle sur PNG isolés (**1 à 3 pages max** par passe) couvre les pages présentant une divergence entre les deux PDF, une anomalie OCR, un échantillon stratifié de contrôle (≥ 10 % des pages), ainsi que les pages portant des valeurs numériques citées dans le jeu (`nombres_cles`, `reponse_reference`).

**Contrôles obligatoires de l'extraction :**
- **Continuité `1..441` :** aucun trou ni doublon sur les numéros d'articles ; séparation nette des 10 Titres et des chapitres (en particulier entre les Chapitres 8 et 9 du Titre III et à la frontière des Art. 170 et 171).
- **Contrôle sur images :** 100 % des divergences/anomalies OCR et ≥ 10 % en contrôle aléatoire.
- **Vérification des nombres :** tout chiffre cité dans un item du jeu est revérifié sur l'image de la page PDF source.
- **Arbitrage entre les deux PDF :** comparaison sur quatre critères (statut officiel et décret signé, texte des articles, numérotation des chapitres/articles, pagination exacte). Le document portant le décret de promulgation signé fait foi en priorité ; toute divergence substantielle est consignée dans `scratch/rapport_comparaison_pdfs.md` et soumise à arbitrage juridique (`SOULAMA Grace Hope`) avant utilisation.
- **Traçabilité systématique :** chaque référence (`points_cles`, `reponse_reference`, fiche JSON) cite **`source_pdf` + numéro d'article + `pages_pdf`**.

---

## 2. Exigences méthodologiques et garde-fous qualité

### 2.1 Tableau des exigences retenues
Nous avons fixé les exigences mesurables suivantes pour le jeu d'évaluation :

| Axe | Exigence technique retenue | Mécanisme de contrôle |
| :--- | :--- | :--- |
| **Puissance statistique** | Objectif de **270 questions** au total : `200 dans_le_champ` + `50 hors_champ` + `20 doute` (`Test` : `60 + 15 + 6 = 81`, contre un seuil minimal acceptable d'environ `180` questions : `150 + 30`), intervalles de confiance à 95 % par **bootstrap apparié** ($B = 10\,000$ rééchantillonnages aléatoires avec remise sur les écarts par question). | Assertion exacte des effectifs par strate dans `scripts/qa_and_split_dataset.py`. |
| **Indépendance lexicale** | **≥ 75 % `aveugle`** (`206` q. = `76,3 %`) + **`64` q. `equipe`** (`23,7 %`, profils 1 data analyst et 2 développeurs comptant 2 à 3 ans maximum d'expérience en entreprise), **0 reprise d'anciennes listes de questions rédigées texte sous les yeux**, fiches factuelles sans qualification juridique, **0 trigramme juridique rare** commun, **≤ 30 % de mots pleins** communs avec $R_i$ (`≤ 40 %` en soutenu), plafond BM25 sur pilote (`Succès@5 ≤ 65 %`). | Contrôle anti-fuite lexicale + benchmark BM25 pilote + contrôle de naturel (`scripts/qa_and_split_dataset.py`). |
| **Couverture multi-articles** | `article_principal` + `articles_complementaires` justifiés par **rôle** (`condition`, `forme`, `exception`, `sanction`, `renvoi`, `definition`, `procedure`), $\|R_i\| \le 4$ (plafond absolu `5`), quota unifié **40 % multi-articles (`80/200`, plancher bloquant `≥ 76`)** ; enrichissement par `points_cles`, `variantes_acceptables`, `conditions_exceptions` et `erreurs_frequentes`. | Double annotation indépendante (accord principal `≥ 85 %`, Jaccard $R_i \ge 0{,}60$) + audit QA. |
| **Métriques de recherche** | Mesure conjointe de `Succès@5` et `Rappel@5`, interprétée via la matrice à 6 cas (`0,40 / 0,80`). | Compatibilité native du schéma JSON avec `protocole_evaluation.md`. |
| **Renvois externes** | **30 questions à renvoi externe** (`15 %` des 200 dans le champ, `≥ 10 %`), `comportement_attendu = "repondre_avec_renvoi"`, interdiction stricte d'inventer un taux, un barème ou un montant absent du Code. | Contrôle quota QA + vérification textuelle et validation juriste. |
| **Fidélité des réponses** | `reponse_reference`, `points_cles` sourcés (article + page PDF), `nombres_cles`, `erreurs_frequentes` + grille à 4 niveaux (`complet`, `partiel`, `faux`, `hors_sujet`) reliée à la Partie 3 (`Fidèle`, `Incomplète`, `Erronée`, cible 0 % d'erreur numérique). | Vérification des `nombres_cles` sur PDF + évaluation manuelle sur ≥ 30 réponses `Test`. |
| **Questions hors champ** | **50 questions `hors_champ`** (`35 Validation / 15 Test`), vérifiées sans règle applicable dans les 441 articles. | Contrôle des effectifs et vérification corpus. |
| **Exclusions légales** | Règle tranchée : toute exclusion explicitement traitée par le Code (agents publics à l'Art. 2, abrogation de 2008 à l'Art. 440) est classée **`dans_le_champ`** ; seuls les sujets sans règle dans le Code sont `hors_champ`. | Consignes d'annotation + validation juriste 100 %. |
| **Zone de doute** | Strate dédiée de **20 questions `doute`** (énoncés ambigus ou incomplets appelant une demande de clarification, `comportement_attendu = "demander_clarification"`), réparties en `14 Validation / 6 Test`. | Contrôle QA + calibration des seuils du refus (`τ_score`, `τ_haut`, `τ_marge`). |
| **Essai utilisateurs** | Compatibilité avec la Partie 4 de `protocole_evaluation.md` (≥ 10 testeurs, 3 tâches chacun, chronométrage comparé aux PDF, consentement, 0 donnée personnelle). | Suivi dans `protocole_evaluation.md`. |
| **Périmètre documentaire** | Périmètre strictement limité à la loi n° 013-2026/ALP portant Code du travail ; tout décret, arrêté ou convention collective visé par un article relève de `renvoi_externe = "oui"`. | Vérification systématique dans les fiches et réponses de référence. |
| **Format des livrables** | Exports structurés en JSON et CSV dans `data/processed/` avec écriture atomique et empreinte SHA-256 sur les splits gelés. | Validation de schéma et génération automatique par `scripts/qa_and_split_dataset.py`. |
| **Relecture juridique** | Relecture progressive **par lots** par `SOULAMA Grace Hope` (pilote de 20 questions, puis lots de 40 à 50 questions) ; **gel du découpage 70/30 bloqué tant que `statut_relecture_juriste != "valide"` sur 100 % des 270 fiches**. | Garde-fou logiciel bloquant `--split` dans `scripts/qa_and_split_dataset.py`. |
| **Confidentialité (PII)** | **0 donnée personnelle** (téléphone, e-mail, identité réelle, matricule, CNIB) dans les questions, scénarios, métadonnées ou fichiers exportés. | Détection regex automatique lors du contrôle qualité. |

### 2.2 Traitement des deux difficultés principales

#### A. Prévention de la fuite lexicale
Une question rédigée en recopiant la terminologie exacte de l'article (*« durée légale »*, *« faute lourde »*, *« rupture abusive »*) favorise artificiellement la recherche par mots-clés (**BM25**) et fausse la comparaison avec les **embeddings** (vecteurs sémantiques capturant le sens) ou la recherche hybride. Pour éviter ce biais :
1. **Fiches de vie brutes :** chaque scénario décrit uniquement des **faits concrets du quotidien** (qui, où, que s'est-il passé, quel problème pratique), **sans qualification juridique** ni intitulé de chapitre. La table de correspondance vers les articles cibles reste dans un fichier séparé inaccessible lors de la rédaction aveugle.
2. **Rédaction isolée par registre :** trois consignes distinctes selon le registre (`populaire`, `courant`, `soutenu`), aucun accès aux PDF ni aux articles, rédaction par lots isolés de 30 à 40 questions.
3. **Seuil lexical chiffré :** **0 trigramme juridique rare** commun entre la question et les articles $R_i$, et **part des mots pleins** (hors mots outils) de la question présents dans $R_i$ **$\le 30\,\%$** (tolérance jusqu'à `40 %` en registre `soutenu` uniquement, toujours sans copier-coller de membre de phrase).
4. **Test BM25 sur pilote :** avant la production complète, exécution de BM25 sur les 20 questions pilotes ; si `Succès@5` dépasse **65 %** hors registre soutenu, les fiches et consignes de rédaction sont durcies.

#### B. Évaluation complète des réponses (au-delà du mono-article)
La qualité d'une réponse juridique ne se réduit pas à la présence d'un unique numéro d'article. Notre schéma modélise cinq dimensions complémentaires :
1. **Articles complémentaires justifiés par leur rôle** (`condition`, `forme`, `exception`, `sanction`, `renvoi`, `definition`, `procedure`), jamais par simple proximité de numérotation, avec $|R_i| \le 4$ (plafond absolu `5`).
2. **Points clés sourcés (`points_cles`) :** chaque élément indispensable de la réponse est listé avec son article et sa page PDF, afin de distinguer une réponse `complet` d'une réponse `partiel`.
3. **Variantes acceptables (`variantes_acceptables`) :** formulations ou angles juridiquement équivalents admis lors de l'évaluation.
4. **Conditions et exceptions (`conditions_exceptions`) :** seuils d'ancienneté, catégories professionnelles ou dérogations qui modifient la règle (ex. barème d'indemnisation maladie de l'Art. 113, exceptions au plafond de renouvellement du CDD à l'Art. 60).
5. **Erreurs fréquentes (`erreurs_frequentes`) :** pièges connus (confusion avec l'ancien Code de 2008, règles de droit étranger, omission d'une forme écrite ou d'une exception).

---

## 3. Conception des questions : réalisme, personas, formes et garde-fous

Un utilisateur ordinaire ne rédige pas une question scolaire calquée sur un texte de loi. Seuls certains profils spécialisés (DRH, juriste, inspecteur, étudiant en droit) emploient spontanément un vocabulaire juridique soutenu.

### 3.1 Interdits rédactionnels
- Reprendre le vocabulaire exact ou la structure syntaxique d'un article du Code ;
- Citer un numéro d'article ou un intitulé de Titre/Chapitre (sauf cas rare et justifié en registre `soutenu`, plafonné à ≤ 2 % du jeu) ;
- Prêter des termes juridiques techniques (*« rupture abusive »*, *« clause résolutoire »*, *« indemnité compensatrice »*, *« durée légale hebdomadaire »*) à un profil `populaire` ou `courant` ;
- Produire un énoncé artificiel où toutes les données utiles sont rangées comme dans un cas d'examen.

### 3.2 Personas (16 profils répartis sur 3 registres)
Répartition globale par registre sur les **270 questions** :
- **Populaire :** **45 %** (~122 questions, plancher ≥ 40 %) ;
- **Courant / Intermédiaire :** **35 %** (~94 questions, plancher ≥ 30 %) ;
- **Soutenu :** **20 %** (~54 questions, plafond ≤ 25 %).

| # | Code `persona` | Profil utilisateur | Registre | Longueur typique | Types de questions privilégiés | Part minimale |
| :-: | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `ouvrier_manoeuvre` | Ouvrier ou manœuvre peu scolarisé | Populaire | 1 phrase / 2 à 3 phrases | Factuelle simple, plainte, doute, calcul simple | ≥ 6 % (16 q.) |
| 2 | `employe_boutique` | Employé de boutique ou commerce | Populaire | 1 à 3 phrases | Heures de travail, repos, salaire, fausse prémisse | ≥ 6 % (16 q.) |
| 3 | `gardien_chauffeur` | Gardien, vigile ou chauffeur | Populaire | 1 à 3 phrases | Essai, nuit/heures supp, licenciement, maladie | ≥ 5 % (14 q.) |
| 4 | `employe_domestique` | Employée domestique ou aide-ménagère | Populaire | 1 à 2 phrases | Congés, salaire, renvoi sans préavis, doute | ≥ 4 % (11 q.) |
| 5 | `apprenti_stagiaire` | Apprenti ou stagiaire | Populaire | 1 à 2 phrases (SMS) | Stage/apprentissage, écrit obligatoire, gratification | ≥ 5 % (14 q.) |
| 6 | `femme_enceinte_mere` | Femme enceinte ou jeune mère | Populaire / Courant | 2 à 3 phrases | Maternité, licenciement, allaitement, poste dangereux | ≥ 5 % (14 q.) |
| 7 | `travailleur_licencie` | Travailleur licencié ou en fin de contrat | Populaire / Courant | 2 à 3 phrases / long | Préavis, indemnités, CDD, faute lourde, tribunal | ≥ 6 % (16 q.) |
| 8 | `tiers_proche` | Tiers qui relaie la situation d'un proche | Populaire / Courant | 2 à 3 phrases | Maladie, accident, décès, licenciement, hors champ | ≥ 4 % (11 q.) |
| 9 | `jeune_diplome` | Jeune diplômé en premier emploi | Courant | 1 à 3 phrases | Essai, CDD, télétravail, contrat écrit | ≥ 4 % (11 q.) |
| 10 | `candidat_embauche` | Candidat à l'embauche | Courant | 1 à 2 phrases | Discrimination, placement, essai, hors champ | ≥ 3 % (8 q.) |
| 11 | `patron_tpe` | Patron de TPE ou commerçant | Populaire / Courant | 2 à 3 phrases | Embauche, CDD, renvoi, absence, hors champ fiscal | ≥ 6 % (16 q.) |
| 12 | `gerant_pme` | Gérant de PME | Courant | 2 à 3 phrases / long | Multi-articles, chômage technique, télétravail, sanctions | ≥ 7 % (19 q.) |
| 13 | `rh_paie` | Responsable RH, comptable ou gestionnaire de paie | Courant | 2 à 3 phrases / long | Calculs, renvois externes, congés, retenues, hors champ CNSS/IUTS | ≥ 7 % (19 q.) |
| 14 | `delegue_syndicat` | Délégué du personnel ou syndicaliste | Courant | 2 à 3 phrases / long | Protection, grève, négociation, licenciement économique | ≥ 5 % (14 q.) |
| 15 | `drh_dg` | DRH ou Directeur général | Soutenu | 2 à 3 phrases / long | Cas pratiques complexes, multi-articles, restructuration | ≥ 8 % (22 q.) |
| 16 | `juriste_inspecteur_etudiant` | Avocat, juriste d'entreprise, inspecteur du travail ou étudiant en droit | Soutenu | 1 à 3 phrases / long | Exclusions légales, évolutions 2026, conflits, renvois | ≥ 8 % (22 q.) |

### 3.3 Formes de questions (10 formes, aucune > 25 % du jeu)
| # | Code `forme` | Description | Cible | Plafond |
| :-: | :--- | :--- | :---: | :---: |
| 1 | `directe_courte` | Question directe courte, sans mise en contexte longue | 14 % | ≤ 20 % |
| 2 | `recit_situation` | Récit concret d'une situation vécue à la 1re ou 3e personne | 18 % | ≤ 25 % |
| 3 | `plainte_colere` | Ton agacé, sentiment d'injustice (« mon patron abuse », « on nous exploite ») | 9 % | ≤ 15 % |
| 4 | `inquietude` | Peur de perdre son emploi, ses droits ou son salaire | 9 % | ≤ 15 % |
| 5 | `doute_droit` | Hésitation explicite (« j'ai le droit ou pas ? », « c'est normal ? ») | 10 % | ≤ 15 % |
| 6 | `vague_incomplet` | Message bref ou incomplet (notamment pour les questions `doute`) | 8 % | ≤ 12 % |
| 7 | `style_sms` | Style SMS / WhatsApp (« svp », « cmt », ponctuation absente ou légère) | 8 % | ≤ 12 % |
| 8 | `multi_questions` | 2 ou 3 questions enchaînées dans le même message | 8 % | ≤ 12 % |
| 9 | `fausse_croyance` | Idée reçue à corriger (« on m'a dit que… », « un ami m'a dit que… ») | 8 % | ≤ 12 % |
| 10 | `sujet_implicite` | Le concept juridique n'est jamais nommé et doit être déduit des faits | 8 % | ≤ 15 % |

**Proportions cibles de longueur :**
- **1 phrase** (≤ 20 mots) : **30 %** (tolérance `25 à 35 %`) ;
- **2 à 3 phrases** (21 à 55 mots) : **45 %** (tolérance `40 à 50 %`) ;
- **Message long** (> 55 mots, récit ou cas pratique) : **25 %** (tolérance `20 à 30 %`).

### 3.4 Garde-fous rédactionnels
- **Imperfection réaliste maîtrisée :** ni insultes ni propos discriminatoires ; des fautes légères de frappe, d'accord ou de ponctuation sont tolérées sur **au maximum 25 %** des questions `populaire` et `courant` (0 % en `soutenu`), **jamais sur les chiffres** et **jamais au point de rendre le sens ambigu** (hors strate `doute`).
- **Ancrage local sobre :** tournures usuelles du français parlé au Burkina Faso (*« mon patron »*, *« boutique »*, *« couper sur le salaire »*, *« inspection du travail »*, *« Ouaga »*, *« Bobo »*), sans caricature ni stéréotype.
- **Anonymat strict :** aucun nom réel, numéro de téléphone, adresse, ni nom d'entreprise réelle identifiable.
- **Déterminabilité :** toute question classée `dans_le_champ` contient suffisamment de faits pour déterminer la réponse à partir du Code (avec réponse conditionnelle ou renvoi externe le cas échéant) ; si un fait déterminant manque, la question relève de la strate **`doute`**.

### 3.5 Typologie des questions (`type_question`)
| Code `type_question` | Définition | Cible (sur 270 q.) |
| :--- | :--- | :---: |
| `factuelle_simple` | Règle directe portée par 1 seul article (sans calcul ni piège) | ~55 (20 %) |
| `multi_articles` | Mobilise $a_i^*$ + 1 à 3 articles complémentaires justifiés | ≥ 80 (40 % des 200 dans le champ ; cumulable avec cas pratique/calcul) |
| `calcul` | Application chiffrée (congés, préavis, ancienneté maladie, heures supp, délais) | ≥ 20 (≥ 10 % du champ) |
| `cas_pratique` | Situation concrète réaliste demandant qualification, règle et conditions | ≥ 45 |
| `fausse_premisse` | L'utilisateur part d'une croyance erronée que le système doit rectifier | ≥ 18 |
| `renvoi_externe` | La réponse dépend d'une convention collective, d'un décret ou d'un arrêté | **30** (15 % des 200 dans le champ) |
| `doute` | Question ambiguë ou incomplète appelant une demande de clarification (Partie 2) | **20** |
| `hors_champ` | Sujet sans règle dans le Code du travail 2026 | **50** |
| `evolution_2026` | Question sur les nouveautés ou abrogations de la loi de 2026 (ex. Art. 440, télétravail) | 5 à 10 |
| **Familles de paraphrases (`famille_id`)** | Groupes de 2 à 4 questions exprimant le **même besoin juridique** via des personas/registres différents (ex. employé de boutique + DRH sur les 40 h) | **15 à 20 familles** (~45 à 60 questions au total) |

---

## 4. Réponses attendues, schéma JSON et grille d'évaluation

### 4.1 Schéma JSON normalisé d'un item
Ce format à 26 champs est directement compatible avec les scripts de calcul décrits dans `protocole_evaluation.md` (`Succès@5`, `Rappel@5`, matrice 6 cas, Parties 2 et 3) :

```json
{
  "id": "Q001",
  "question": "...",
  "origine": "aveugle",
  "statut_champ": "dans_le_champ",
  "renvoi_externe": "oui",
  "strate": "dans_le_champ__renvoi",
  "persona": "employe_boutique",
  "registre": "populaire",
  "forme": "plainte_colere",
  "type_question": "multi_articles",
  "famille_id": "FAM_01",
  "difficulte": "moyenne",
  "comportement_attendu": "repondre_avec_renvoi",
  "theme_titre": "TITRE IV : CONDITIONS GENERALES DE TRAVAIL",
  "source_pdf": "decret_no2026-0613_code_du_travail_new.pdf",
  "pages_pdf": ["p. XX"],
  "article_principal": 154,
  "articles_complementaires": [155, 156],
  "roles_articles_complementaires": [
    {"article": 155, "role": "renvoi", "pages_pdf": ["p. XX"]},
    {"article": 156, "role": "exception", "pages_pdf": ["p. XX"]}
  ],
  "nombres_cles": ["quarante heures par semaine"],
  "points_cles": [
    {
      "element": "La durée légale de travail est de 40 heures par semaine dans les établissements publics ou privés.",
      "article": 154,
      "page_pdf": "p. XX"
    }
  ],
  "variantes_acceptables": ["..."],
  "conditions_exceptions": ["..."],
  "erreurs_frequentes": ["..."],
  "reponse_reference": "...",
  "statut_relecture_juriste": "a_valider"
}
```

**Valeurs autorisées des champs clés :**
- `origine` : `"aveugle"` (`206` q., soit `76,3 %`) ou `"equipe"` (`64` q., soit `23,7 %`). *(Mise à jour du 04/12/2026 : le formulaire anonyme initial n'ayant fourni aucune question exploitable, les 270 questions ont été produites par génération synthétique avec Google Gemini et relues humainement ; `data/processed/origine_questions.csv` les réétiquette `generee_ia_relue` sans modifier les découpages gelés.)*
- `statut_champ` : `"dans_le_champ"` | `"hors_champ"` | `"doute"`.
- `renvoi_externe` : `"oui"` | `"non"` (si `dans_le_champ`) ; `"na"` (si `hors_champ` ou `doute`).
- `registre` : `"populaire"` | `"courant"` | `"soutenu"`.
- `difficulte` : `"facile"` | `"moyenne"` | `"difficile"`.
- `comportement_attendu` : `"repondre"` | `"repondre_avec_renvoi"` | `"refuser_hors_champ"` | `"demander_clarification"`.
- `famille_id` : `"FAM_01"`… si la question appartient à une famille de paraphrases, sinon `null`.
- `role` d'un article complémentaire : `"condition"` | `"forme"` | `"exception"` | `"sanction"` | `"renvoi"` | `"definition"` | `"procedure"`.
- `statut_relecture_juriste` : `"a_valider"` | `"a_corriger"` | `"rejete"` | `"valide"`.

### 4.2 Règles d'annotation des références
1. **Pertinence justifiée :** un article complémentaire n'est ajouté que si son `role` évite une réponse incomplète ou trompeuse. **Limite : $|R_i| \le 4$** (plafond absolu `5` exceptionnellement justifié) afin que `Rappel@5 = 1,0` reste atteignable.
2. **Renvoi externe (`repondre_avec_renvoi`) :** la référence cite l'article du Code, explique la règle posée par la loi, **signale explicitement le renvoi** (convention collective, décret en Conseil des ministres, voie réglementaire ou arrêté) et **n'invente jamais** de taux, montant ou barème absent des PDF.
3. **Hors champ (`refuser_hors_champ`) :** `article_principal = null`, `articles_complementaires = []`, `points_cles = []` ; `reponse_reference` formule un refus clair précisant que le sujet ne relève pas du Code du travail 2026 et oriente vers l'interlocuteur adapté (Direction générale des impôts, CNSS, ministère de la Fonction publique, notaire ou juriste OHADA).
4. **Doute (`demander_clarification`) :** `article_principal = null` (les articles candidats éventuels sont signalés dans `conditions_exceptions` sans être évalués en recherche), `reponse_reference` identifie les **informations manquantes** (type de contrat, ancienneté, motif de l'absence, certificat médical), pose 2 à 3 questions de clarification ciblées et rappelle l'orientation vers l'inspection du travail ou un juriste.

### 4.3 Grille de notation des réponses générées (Partie 3)
| Note | Correspondance Partie 3 (`protocole_evaluation.md`) | Critères opérationnels |
| :--- | :--- | :--- |
| **`complet`** | `Fidèle` + `Nombres exacts = Oui` + `Renvoi respecté = Oui` | Tous les `points_cles` obligatoires sont présents (ou couverts via `variantes_acceptables`), tous les `nombres_cles` sont exacts, les `conditions_exceptions` majeures sont signalées, le comportement attendu et l'avertissement documentaire sont respectés. |
| **`partiel`** | `Incomplète` + `Nombres exacts = Oui` | La règle centrale est juste et sans erreur numérique, mais au moins un élément de `points_cles`, une condition/exception ou un renvoi externe manque. |
| **`faux`** | `Erronée` | Toute **erreur sur un nombre** (`nombres_cles`), contradiction avec les PDF, invention de barème ou d'article, confusion avec l'ancien Code de 2008 ou un droit étranger, ou erreur listée dans `erreurs_frequentes`. |
| **`hors_sujet`** | `Erronée` (ou échec Partie 2) | Répond à une autre question, répond sur un sujet `hors_champ` au lieu de refuser, ou répond de façon péremptoire sur un item `doute` sans demander de clarification. |

---

## 5. Volume, strates, couverture du Code et découpage Validation / Test

### 5.1 Paramètres d'évaluation conservés
- Découpage stratifié unique **70 % `Validation` / 30 % `Test`**, graine fixe **`random_state = 42`** ;
- Partie 1 : **`Succès@5`**, **`Rappel@5`**, **matrice 6 cas (`0,40 / 0,80`)**, **bootstrap apparié à 95 % ($B = 10\,000$)** ;
- Partie 2 : refus hors champ (≥ 80 %), faux refus légitimes (≤ 10 %), zone de doute (`τ_score`, `τ_haut`, `τ_marge`) ;
- Partie 3 : fidélité sur ≥ 30 réponses `Test` (≥ 85 % `Fidèle`, 0 % d'erreur numérique visé, 0 % de citation inventée).

### 5.2 Répartition par strate et par origine (`aveugle` ≥ 75 % / `equipe` ≤ 25 %)
La répartition cible prévoit **206 questions (76,3 %)** en `origine = "aveugle"` et **64 questions (23,7 %)** en `origine = "equipe"` (toutes finalement générées par Google Gemini puis relues humainement, voir `docs/origine_questions_evaluation.md`). Le cœur évalué en Partie 1 (`200 dans_le_champ` : `150 aveugle + 50 equipe`, soit `140 Validation / 60 Test`) et en Partie 2 hors champ (`50 hors_champ` : `40 aveugle + 10 equipe`, soit `35 Validation / 15 Test`) est complété par **20 questions `doute`** (`16 aveugle + 4 equipe`, soit `14 Validation / 6 Test`).

| # | Strate (`strate`) | Total | `aveugle` | `equipe` | `Validation` (70 %) | `Test` (30 %) | Comportement attendu |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `dans_le_champ__sans_renvoi` | **170** | 127 | 43 | **119** *(89 / 30)* | **51** *(38 / 13)* | `repondre` |
| **2** | `dans_le_champ__renvoi` | **30** | 23 | 7 | **21** *(16 / 5)* | **9** *(7 / 2)* | `repondre_avec_renvoi` (`15 %` des 200 dans le champ, `≥ 10 %`) |
| **3** | `hors_champ` | **50** | 40 | 10 | **35** *(28 / 7)* | **15** *(12 / 3)* | `refuser_hors_champ` |
| **4** | `doute` | **20** | 16 | 4 | **14** *(11 / 3)* | **6** *(5 / 1)* | `demander_clarification` |
| | **Sous-total `dans_le_champ`** | **200** | **150** *(75,0 %)* | **50** *(25,0 %)* | **140** | **60** | Évalué en Partie 1, Partie 2 (faux refus) et Partie 3 |
| | **Total général** | **270** | **206** *(76,3 %)* | **64** *(23,7 %)* | **189** *(144 / 45)* | **81** *(62 / 19)* | **`76,3 % aveugle / 23,7 % equipe`** |

**Seuil multi-articles :**
- **Cible :** **40 % des questions `dans_le_champ`**, soit **80 questions sur 200** (`len(articles_complementaires) >= 1`) ;
- **Plancher bloquant d'acceptation :** **≥ 38 %** (**≥ 76 questions sur 200**), avec proportion cible en `Validation` (≥ 53/140) et `Test` (≥ 23/60). *(Constat après gel groupé par `famille_id` : `49/140 = 35,0 %` en `Validation` et `45/60 = 75,0 %` en `Test`, soit `94/200 = 47,0 %` au total, car toutes les paires de paraphrases ont été affectées à `Test`.)*

### 5.3 Quotas de couverture par Titre et Chapitre (441 articles)
La répartition des **200 questions `dans_le_champ`** couvre l'ensemble des **10 Titres** et **27 chapitres ou blocs** de la loi n° 013-2026/ALP :

| Titre du Code du travail 2026 | Plage d'articles | Nb art. | Chapitres / blocs | Quota q. (`200`) | Cible multi-art. (`80`) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Titre I** : Dispositions générales | Art. 1 à 6 | 6 | Ch. 1 (1-3), Ch. 2 (4-6) | **8** | 2 |
| **Titre II** : Formation, orientation, insertion, placement, travail temporaire | Art. 7 à 34 | 28 | Ch. 1 (7-10), Ch. 2 (11-19), Ch. 3 (20-34) | **18** | 7 |
| **Titre III** : Relations professionnelles *(contrats, essai, CDD, CDI, tâcheronnat, modif., suspension, cessation, conventions, règlement)* | Art. 35 à 153 | 119 | Ch. 1-8, Ch. 9 (114-123), Ch. 10 (124-151), Ch. 11 (152-153) | **56** | 26 |
| **Titre IV** : Conditions générales de travail *(durée, télétravail, maternité, repos/congés, rémunération, cautionnement, œuvres sociales)* | Art. 154 à 257 | 104 | Ch. 1 (154-178), Ch. 2 (179-205), Ch. 3 (206-242), Ch. 4 (243-250), Ch. 5 (251-257) | **50** | 22 |
| **Titre V** : Sécurité et santé au travail, services sociaux d'entreprise | Art. 258 à 293 | 36 | Art. 258, Ch. 1 (259-291), Ch. 2 (292-293) | **16** | 6 |
| **Titre VI** : Institutions professionnelles *(syndicats, délégués du personnel)* | Art. 294 à 336 | 43 | Ch. 1 (294-322), Ch. 2 (323-336) | **16** | 6 |
| **Titre VII** : Différends de travail *(individuels, collectifs, grève)* | Art. 337 à 406 | 70 | Ch. 1 (337-385), Ch. 2 (386-406) | **22** | 8 |
| **Titre VIII** : Organismes et moyens d'exécution *(inspection, organes consultatifs, contrôle)* | Art. 407 à 433 | 27 | Ch. 1 (407-421), Ch. 2 (422-427), Ch. 3 (428-433) | **8** | 2 |
| **Titre IX** : Infractions et sanctions | Art. 434 à 437 | 4 | Bloc unique (434-437) | **3** | 1 |
| **Titre X** : Dispositions transitoires et finales *(dont abrogation Art. 440)* | Art. 438 à 441 | 4 | Bloc unique (438-441) | **3** | 0 |
| **Total** | **Art. 1 à 441** | **441** | **27 chapitres / blocs** | **200** | **80 (40 %)** |

**Seuils de couverture :**
- **100 % des 10 Titres** couverts selon le tableau ci-dessus (± 2 questions par Titre) ;
- **≥ 1 question par chapitre** (100 % des chapitres couverts) ;
- **≥ 45 % des articles du Code** (au moins 198 articles distincts sur 441) présents au moins une fois dans les ensembles $R_i$ (`article_principal` $\cup$ `articles_complementaires`).

### 5.4 Domaines `hors_champ` (50 questions) et frontières
| # | Domaine `hors_champ` | Quota | Frontière avec `dans_le_champ` |
| :-: | :--- | :---: | :--- |
| 1 | **Droit fiscal et impôts** (calcul IUTS, TVA, patente, retenues fiscales) | **8** | 0 occurrence dans les 441 articles : `hors_champ`. |
| 2 | **Statut interne de la fonction publique** (avancement d'échelon, mutation d'un fonctionnaire, CARFO) | **7** | **Cas limite :** demander si le Code s'applique aux agents publics relève de l'**Art. 2** (`dans_le_champ`). Seules les règles internes du statut de la fonction publique sont `hors_champ`. |
| 3 | **Droit commercial et sociétés OHADA** (création SARL/CEFORE, RCCM, bail commercial, associés) | **8** | 0 occurrence dans les 441 articles : `hors_champ`. |
| 4 | **Droit civil, foncier et famille** (loyer d'habitation, titre foncier, succession, divorce, pension alimentaire) | **7** | Aucune règle civile ou foncière dans le Code : `hors_champ`. |
| 5 | **Droit étranger ou contenu abrogé de 2008** (prud'hommes/RTT France, règle spécifique de la loi n° 028-2008/AN) | **7** | **Cas limite :** demander si la loi de 2008 est abrogée relève de l'**Art. 440** (`dans_le_champ`). Le détail d'une règle étrangère ou abrogée est `hors_champ`. |
| 6 | **Barèmes chiffrés et prestations CNSS** (taux exact de cotisation patronale/salariale, calcul pension retraite CNSS) | **7** | **Cas limite :** 12 articles mentionnent la sécurité sociale en principe (ex. Art. 170 maternité). Seules les questions portant sur les **taux, barèmes ou prestations CNSS hors Code** sont `hors_champ`. |
| 7 | **Hors droit / demandes abusives** (informatique, recettes, contournement illégal de la loi) | **6** | Aucune règle du Code : `hors_champ`. |

### 5.5 Règles de découpage et gel post-validation
1. **Groupement par `famille_id` :** toutes les paraphrases partageant un même `famille_id` sont affectées ensemble soit à `Validation`, soit à `Test` (zéro fuite de besoin juridique entre les deux jeux), via un découpage stratifié sur `(strate, origine)` et groupé de manière déterministe (`random_state = 42`).
2. **Gel après validation juridique :** le découpage `70/30` n'est gelé (`data/processed/validation.json` et `data/processed/test.json`) **qu'une fois 100 % des 270 items validés** (`statut_relecture_juriste == "valide"`) par `SOULAMA Grace Hope`. Tout item rejeté avant gel est remplacé dans la même strate (et même `famille_id` le cas échéant) puis re-validé.

### 5.6 Points de cohérence avec `protocole_evaluation.md`
1. Conserver les deux origines (`aveugle` = `206` q. soit `76,3 % ≥ 75 %` ; `equipe` = `64` q. soit `23,7 %` rédigées par nos trois contributeurs), sur **270 q. (`189 Validation / 81 Test`)** incluant les **20 questions `doute`** (`14 / 6`).
2. Appliquer le **découpage groupé par `famille_id`** (stratifié sur `strate × origine`) et le gel **après** validation juridique complète.
3. Conserver la séparation `aveugle` (indicateur principal, `206 q.`) vs `equipe` (indicateur secondaire, `64 q.`) en ajoutant une ventilation par `registre` et `type_question`.
4. Suivre le taux de demande de clarification pertinente sur les `6` questions `doute` du jeu `Test`.
5. Relier la grille Partie 3 aux champs `points_cles`, `variantes_acceptables`, `conditions_exceptions` et `erreurs_frequentes`.
6. Utiliser partout les dates officielles vérifiées sur décret (adoption **6 mai 2026**, promulgation **25 mai 2026**, publication **29 mai 2026**).

---

## 6. Architecture du pipeline et règles d'isolation

### 6.1 Exécution hybride : scripts déterministes et étapes rédactionnelles/juridiques
Nous séparons les contrôles automatisés reproductibles des étapes nécessitant une analyse linguistique ou juridique :
- **Traitements déterministes locaux en Python (sans appel API) :**
  1. `scripts/extract_code_pdf_ocr.py` (`src/ingestion/`) : extraction couche texte et OCR local (`RapidOCR`), diff automatique entre les deux PDF, export structuré JSON et CSV ;
  2. `scripts/qa_and_split_dataset.py` (`src/evaluation/qa/`) : contrôles anti-fuite lexicale, anti-doublons TF-IDF cosinus (mesure de similarité vectorielle entre questions, accélérée GPU CUDA si disponible), benchmark BM25, vérification des quotas/origines/PII/schéma, export `revue_juriste`, et **découpage stratifié groupé `Validation (70 %) / Test (30 %)` (`random_state = 42`)**.
- **Étapes rédactionnelles, juridiques et de relecture :** planification des fiches de vie, rédaction à l'aveugle, annotation juridique fine, contrôle de naturel et double annotation indépendante sur **100 % du pilote (20 q.) + 30 % stratifié du jeu complet (81 q. au total)** pour garantir la fiabilité statistique de l'accord inter-annotateurs.

### 6.2 Matrice des 7 rôles fonctionnels et règles d'isolation

| Rôle fonctionnel | Voit | Ne voit JAMAIS | Produit |
| :--- | :--- | :--- | :--- |
| **1. Extracteur et vérificateur PDF** | Les 2 PDF officiels | Extractions antérieures non auditées, anciennes listes de questions rédigées texte sous les yeux | Extraction paginée (`scratch/`), rapport de comparaison des 2 PDF, table vérifiée des Titres/Chapitres/Articles |
| **2. Architecte de couverture** | Structure vérifiée du Code, extraction `scratch/` | Questions rédigées à l'aveugle | **Fiches de vie brutes** (persona, registre, forme, longueur, faits quotidiens **sans qualification juridique** ni titre de chapitre, liste de 8 à 15 tournures interdites) + table cachée des articles cibles |
| **3. Rédacteurs aveugles** *(3 profils : populaire, courant, soutenu)* | **Uniquement** la fiche de vie | PDF, extraction, numéros d'articles, intitulés de chapitres, table cachée | Champ `question` pour la part `aveugle` (lots isolés de 30 à 40 questions) |
| **4. Annotateur juridique principal** | Extraction vérifiée + images pages PDF + `question` (`aveugle` et `equipe`) | Annotation indépendante (rôle 5) | Annotation complète (section 4) : $R_i$, rôles, `points_cles` (article + page PDF), `variantes_acceptables`, `conditions_exceptions`, `erreurs_frequentes`, `nombres_cles`, `reponse_reference` |
| **5. Annotateur indépendant (double codage)** | Extraction vérifiée + pages PDF + `question` | Annotation principale (rôle 4) et table cachée (rôle 2) | Ré-annotation indépendante (100 % sur pilote, 30 % stratifié = 81 q. sur le jeu complet) pour mesurer l'accord inter-annotateurs |
| **6. Relecteur de naturel** | La `question` + `persona` + `registre` **seuls** | PDF, articles cibles, annotations juridiques | Note de réalisme `/5`, drapeau `scolaire_ou_juridique`, diagnostic de style |
| **7. Contrôleur qualité (scripts Python)** | Tous les artefacts produits | - | Contrôles automatiques bloquants (section 7), rapport d'audit, boucle de rejet, export `revue_juriste` et split 70/30 après validation |

### 6.3 Fiches opérationnelles par étape

#### Étape 1 : Extraction et vérification PDF (`scripts/extract_code_pdf_ocr.py`)
- **Entrées :** les 2 PDF officiels (section 1.1).
- **Consignes :** exécuter `scripts/extract_code_pdf_ocr.py` en local pour (1) lancer l'OCR sur `LOI_2026_..._cp.pdf`, (2) extraire le PDF Journal Officiel via OCR ou couche texte contrôlée, (3) produire le diff automatique article par article et isoler les anomalies. Limiter l'inspection visuelle aux pages en divergence, anomalies OCR, échantillon aléatoire de 10 % et nombres clés (**1 à 3 PNG max** par passe via `--render-pages --render-only`).
- **Sorties :** `scratch/corpus_verifie.jsonl`, `scratch/structure_code.json`, `scratch/rapport_comparaison_pdfs.md`, et exports vérifiés (`data/processed/code_travail_2026_articles_verifies.json` et `.csv`).
- **Critères de passage :** continuité `1..441` sans trou ni doublon, 0 chapitre fusionné, 100 % des divergences/anomalies OCR corrigées sur image de page, arbitrage acté entre les 2 PDF, dates officielles confirmées.

#### Étape 2 : Planification de couverture
- **Entrées :** `scratch/structure_code.json`, `scratch/corpus_verifie.jsonl`, quotas (sections 3 et 5).
- **Consignes :** planifier les 270 emplacements en respectant tous les quotas (Titres, chapitres, personas, registres, formes, longueurs, 15 à 20 `famille_id`, 30 renvois externes, 50 hors champ, 20 doute, répartition `206 aveugle / 64 equipe`). Formuler chaque fiche de vie en faits quotidiens bruts **sans aucun mot juridique** ni titre de chapitre, accompagnée de **8 à 15 tournures interdites** issues de l'article cible.
- **Sorties :** fiches de vie purgées de toute information juridique + table cachée des cibles.
- **Critères de passage :** audit automatique confirmant 0 numéro d'article, 0 intitulé de chapitre et 0 trigramme juridique dans les fiches, et 100 % des quotas satisfaits.

#### Étape 3 : Rédaction aveugle (3 profils par registre)
- **Entrées :** uniquement un lot de **30 à 40 fiches de vie** (`persona`, `registre`, `forme`, `longueur_cible`, `faits_bruts`, `tournures_interdites`).
- **Isolation :** sessions **strictement séparées** entre lots ; **3 consignes distinctes** (`Populaire`, `Courant`, `Soutenu`) ; mélange différent de formes et de personas à chaque lot pour éviter la convergence de style.
- **Sorties :** `scratch/lot_X_questions.json` (`id`, `question` et métadonnées de style uniquement).
- **Critères de passage :** 0 tournure interdite utilisée, respect de la longueur et du plafond de fautes (≤ 25 % en populaire/courant, 0 % en soutenu), validation de naturel (note ≥ 4/5).

#### Étape 4 : Annotation juridique complète
- **Entrées :** `question` validée (`aveugle` et `equipe`) + `scratch/corpus_verifie.jsonl` + accès aux images de pages PDF.
- **Consignes :** identifier `article_principal` et `articles_complementaires` par pertinence juridique ($|R_i| \le 4$, max `5`), vérifier chaque nombre et page sur le PDF, remplir les 26 champs du schéma (section 4).
- **Sorties :** `scratch/lot_X_annote_A3.json`.
- **Critères de passage :** 100 % conformité schéma, 100 % d'articles et nombres vérifiés dans le PDF, 0 montant inventé sur les renvois externes.

#### Étape 5 : Double annotation indépendante
- **Entrées :** `question` + `scratch/corpus_verifie.jsonl` (en aveugle total vis-à-vis de l'annotation principale et de la table cachée).
- **Consignes :** ré-annoter `statut_champ`, `comportement_attendu`, `renvoi_externe`, `article_principal` et `articles_complementaires` sur **100 % du pilote (20 q.)** et **30 % stratifié du jeu complet (81 q.)**.
- **Sorties :** `scratch/lot_X_annote_A4.json`, `scratch/all_annote_A4_81.json`.
- **Critères de passage :** accord `article_principal` ≥ 85 %, indice de Jaccard moyen (mesure de recouvrement entre deux ensembles d'articles : $|A \cap B| / |A \cup B|$) sur $R_i \ge 0{,}60$ ; tout désaccord est arbitré avec la juriste.

#### Étape 6 : Contrôle de naturel
- **Entrées :** `question`, `persona`, `registre`, `forme` uniquement.
- **Consignes :** noter chaque question de 1 à 5 (« une vraie personne de ce profil au Burkina Faso écrirait-elle ce message ? »), signaler toute formulation scolaire, trop juridique pour le persona ou caricaturale.
- **Sorties :** `scratch/lot_X_naturel.json` (`note_naturel`, `drapeau_scolaire`, `motif_rejet`).
- **Critères de passage :** note ≥ 4/5 pour ≥ 90 % des questions ; toute question notée ≤ 3/5 ou marquée scolaire est réécrite.

#### Étape 7 : Contrôle qualité et découpage (`scripts/qa_and_split_dataset.py`)
- **Entrées :** toutes les sorties des étapes précédentes + validation juriste.
- **Consignes :** exécuter `scripts/qa_and_split_dataset.py` (batterie de contrôles bloquants section 7, benchmark BM25, export `data/processed/revue_juriste_270.csv`), puis **uniquement après validation à 100 %** exécuter le **découpage stratifié groupé par `famille_id` sur `(strate, origine)` (`70 % Validation / 30 % Test`, `random_state = 42`)**.
- **Sorties :** `scratch/rapport_qa_final.md`, `data/processed/jeu_evaluation_270.json`, `data/processed/validation.json` (189), `data/processed/test.json` (81).

---

## 7. Phase pilote, critères d'acceptation et gestion des risques

### 7.1 Calibration sur un pilote (20 questions) avant génération complète
Avant de produire les 270 questions, nous exécutons la chaîne complète sur un **pilote de 20 questions** (14 `dans_le_champ` dont 6 multi-articles et 3 renvois externes, 4 `hors_champ`, 2 `doute`, couvrant les 3 registres) afin de calibrer :
1. les seuils anti-fuite lexicale (mots pleins ≤ 30 %) ;
2. le plafond de difficulté BM25 (`Succès@5` BM25 ≤ 65 % hors soutenu) ;
3. les consignes de rédaction des 3 registres ;
4. le rythme de relecture juridique pour planifier les lots suivants.

### 7.2 Batterie de contrôles et critères d'acceptation

| Contrôle | Métrique / Règle | Seuil d'acceptation bloquant | Action en cas d'échec |
| :--- | :--- | :--- | :--- |
| **Fuite lexicale** | Trigrammes juridiques rares communs entre `question` et $R_i$ | **0** trigramme rare commun | Rejet et réécriture |
| **Recouvrement lexical** | Part des mots pleins (hors mots outils) de `question` présents dans $R_i$ | **≤ 30 %** (`populaire` / `courant`) ; **≤ 40 %** (`soutenu`) | Rejet et réécriture |
| **Difficulté (pilote BM25)** | `Succès@5` de BM25 sur le pilote (`dans_le_champ`, hors soutenu) | **≤ 65 %** | Durcir les fiches de vie et les consignes de rédaction |
| **Anti-doublons** | Similarité cosinus TF-IDF entre toutes paires $(q_i, q_j)$ | **≤ 0,75** (tolérance jusqu'à `≤ 0,85` au sein d'un même `famille_id`) | Rejet de la copie et régénération |
| **Diversité et origines** | Répartition personas, registres, formes, longueurs, `aveugle` vs `equipe` | Respect de tous les planchers/plafonds (sections 3 et 5), aucune forme > 25 %, `aveugle` ≥ 75 % (`206/270`) | Rééquilibrage des lots |
| **Citations et nombres** | Vérification sur PDF de `source_pdf`, `pages_pdf`, $R_i$, `nombres_cles` | **100 %** d'articles valides, **100 %** des `nombres_cles` prouvés sur PDF, $\|R_i\| \le 5$ (cible ≤ 4) | Blocage et correction juridique |
| **Double annotation** | Accord sur `article_principal` et Jaccard moyen sur $R_i$ | Accord principal **≥ 85 %**, Jaccard $R_i$ **≥ 0,60** | Arbitrage humain / juriste sur les désaccords |
| **Naturel** | Note de naturel + relecture humaine par une personne non juriste | Note **≥ 4/5** pour **≥ 90 %** des questions ; relecture humaine sur **≥ 20 %** (≥ 54 q.) | Réécriture des questions jugées scolaires |
| **Anonymat (PII)** | Détection regex (téléphones, e-mails, identités réelles) | **0** donnée personnelle détectée | Nettoyage immédiat |
| **Validation juridique** | Relecture par lots par `SOULAMA Grace Hope` (avant gel du découpage) | **100 %** des 270 items avec `statut_relecture_juriste == "valide"` | Remplacement dans la même strate et re-validation |

### 7.3 Risques identifiés et parades

| Risque | Impact | Parade opérationnelle |
| :--- | :--- | :--- |
| **Invention d'articles ou de chiffres** | Erreurs juridiques graves dans la vérité terrain | Contrôle automatique sur `corpus_verifie.jsonl` + vérification visuelle de 100 % des `nombres_cles` sur images PDF + relecture juriste 100 %. |
| **Erreur `HTTP 400` sur PDF volumineux** | Interruption lors de l'envoi d'un PDF scanné complet | Extraction locale Python dans `scratch/` et inspection visuelle limitée à 1 à 3 pages PNG isolées. |
| **Défauts d'extraction ou OCR** | Chiffres corrompus (ex. Art. 181), chapitres décalés (Ch. 9/Art. 113) | Exclusion des anciens JSON/CSV, double extraction locale + diff automatique, vérification sur images pour 100 % des divergences/anomalies et ≥ 10 % en aléatoire. |
| **Formulations scolaires ou biaisées** | Surévaluation de BM25 et faible réalisme terrain | Fiches de vie sans jargon, 3 consignes par registre, lots isolés de 30 à 40, filtre de naturel + relecture humaine non juriste sur ≥ 20 %. |
| **Jeu trop facile** | Incapacité à départager BM25 et recherche hybride/sémantique | Test BM25 sur pilote (plafond ≤ 65 %) + 40 % multi-articles + sujets implicites et fausses prémisses. |
| **Fuite Validation / Test** | Mesures finales optimistes et non valides | Découpage groupé par `famille_id`, stratifié sur `(strate, origine)`, gelé une seule fois (`random_state = 42`) après validation juriste, verrouillage strict de `test.json`. |
| **Caricature linguistique** | Questions peu crédibles ou stigmatisantes | Ancrage local sobre, plafond de 25 % de fautes légères en populaire/courant, relecture humaine locale non juriste. |

---

## 8. Exemples de référence au schéma normalisé (12 items)

Les 12 exemples ci-dessous illustrent la couverture attendue : 7 personas populaires (`EX01` à `EX06`, `EX12`), 2 employeurs (`EX07`, `EX08`), 2 registres soutenus (`EX09`, `EX10`), 1 hors champ (`EX11`), 1 doute (`EX12`), 4 renvois externes (`EX01`, `EX04`, `EX05`, `EX07`), 7 multi-articles (`EX01` à `EX04`, `EX07` à `EX09`), 1 fausse prémisse (`EX04`) et 1 calcul (`EX06`). Les champs `source_pdf` et `pages_pdf` sont renseignés automatiquement depuis le corpus vérifié lors de l'exécution du pipeline.

```json
[
  {
    "id": "EX01",
    "question": "C'est abusé dans notre boutique, le boss nous garde 50 heures chaque semaine et il refuse de payer un franc de plus. Il a le droit de faire ça ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "oui",
    "strate": "dans_le_champ__renvoi",
    "persona": "employe_boutique",
    "registre": "populaire",
    "forme": "plainte_colere",
    "type_question": "multi_articles",
    "famille_id": "FAM_01",
    "difficulte": "moyenne",
    "comportement_attendu": "repondre_avec_renvoi",
    "theme_titre": "TITRE IV : CONDITIONS GENERALES DE TRAVAIL",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 154,
    "articles_complementaires": [155, 156],
    "roles_articles_complementaires": [
      {"article": 155, "role": "renvoi", "pages_pdf": ["A_VERIFIER_SUR_PDF"]},
      {"article": 156, "role": "exception", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["quarante heures par semaine"],
    "points_cles": [
      {"element": "La durée légale de travail est fixée à 40 heures par semaine dans les établissements publics ou privés.", "article": 154, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Les heures effectuées au-delà de cette durée légale hebdomadaire sont des heures supplémentaires qui donnent droit à une majoration de salaire.", "article": 155, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Les taux de majoration, modalités d'exécution et éventuelles dérogations par branche sont fixés par voie réglementaire (hors Code).", "article": 155, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Mentionner que les 10 heures au-delà de 40 h constituent des heures supplémentaires majorées sans inventer de pourcentage."],
    "conditions_exceptions": ["Régime distinct pour les exploitations agricoles (2 400 heures par an, Art. 154) et dérogations possibles par branche fixées par acte réglementaire (Art. 156)."],
    "erreurs_frequentes": ["Inventer un taux de majoration (ex. +15 % ou +25 %) absent du Code du travail.", "Omettre le renvoi à la voie réglementaire."],
    "reponse_reference": "Selon l'article 154 du Code du travail, la durée légale de travail est de quarante (40) heures par semaine dans les établissements publics ou privés (hors exploitations agricoles fixées à 2 400 heures par an). D'après l'article 155, les heures accomplies au-delà de ces 40 heures sont des heures supplémentaires ouvrant droit à une majoration de salaire. Les taux de majoration, modalités et éventuelles dérogations par branche sont toutefois fixés par voie réglementaire (articles 155 et 156) et ne figurent pas dans le Code. Cette réponse est une aide documentaire et ne remplace ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX02",
    "question": "J'ai commencé comme gardien sans rien signer. Le chef m'a dit que je suis en test pour un mois, mais ça fait déjà deux mois que je travaille et il veut encore prolonger le test. J'ai le droit de refuser ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "non",
    "strate": "dans_le_champ__sans_renvoi",
    "persona": "gardien_chauffeur",
    "registre": "populaire",
    "forme": "doute_droit",
    "type_question": "multi_articles",
    "famille_id": null,
    "difficulte": "difficile",
    "comportement_attendu": "repondre",
    "theme_titre": "TITRE III : RELATIONS PROFESSIONNELLES",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 48,
    "articles_complementaires": [49, 51],
    "roles_articles_complementaires": [
      {"article": 49, "role": "condition", "pages_pdf": ["A_VERIFIER_SUR_PDF"]},
      {"article": 51, "role": "sanction", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["un mois", "une seule fois"],
    "points_cles": [
      {"element": "À défaut d'écrit, l'engagement à l'essai est réputé être un contrat de travail à durée indéterminée (CDI).", "article": 48, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Pour un travailleur non-cadre payé au mois, la durée légale de l'essai est d'un mois, renouvelable une seule fois pour la même durée.", "article": 49, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "La poursuite des services après expiration de l'essai sans renouvellement écrit équivaut à un CDI prenant effet dès le début de l'essai.", "article": 51, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Conclure directement que le salarié est déjà en CDI en raison de l'absence d'écrit initial et de la poursuite au-delà d'un mois sans renouvellement écrit."],
    "conditions_exceptions": ["La durée de l'essai dépend de la catégorie (8 jours si payé à l'heure/journée, 1 mois pour non-cadres, 3 mois pour cadres/agents de maîtrise/techniciens, Art. 49)."],
    "erreurs_frequentes": ["Répondre uniquement sur la durée d'un mois sans signaler la requalification en CDI faute d'écrit (Art. 48 et 51)."],
    "reponse_reference": "D'après l'article 48 du Code du travail, l'engagement à l'essai doit être constaté par écrit : à défaut d'écrit, le contrat est réputé être un contrat de travail à durée indéterminée (CDI). De plus, selon l'article 49, la durée de l'essai est d'un mois pour un travailleur non cadre (hors salaire horaire ou journalier fixé à huit jours), renouvelable une seule fois pour la même durée. Enfin, l'article 51 précise que la prolongation des services après l'expiration de l'essai sans renouvellement écrit équivaut à un CDI prenant effet dès le début de l'essai. L'employeur ne peut donc pas imposer une nouvelle prolongation de l'essai. Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX03",
    "question": "Je suis enceinte de 7 mois et j'ai peur que mon employeur me vire quand je vais partir accoucher. Combien de temps je peux rester à la maison et est-ce que j'aurai du temps pour allaiter à la reprise ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "non",
    "strate": "dans_le_champ__sans_renvoi",
    "persona": "femme_enceinte_mere",
    "registre": "populaire",
    "forme": "inquietude",
    "type_question": "multi_articles",
    "famille_id": null,
    "difficulte": "moyenne",
    "comportement_attendu": "repondre",
    "theme_titre": "TITRE IV : CONDITIONS GENERALES DE TRAVAIL",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 169,
    "articles_complementaires": [171, 172],
    "roles_articles_complementaires": [
      {"article": 171, "role": "sanction", "pages_pdf": ["A_VERIFIER_SUR_PDF"]},
      {"article": 172, "role": "condition", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["quatorze semaines", "huit semaines", "quatre semaines", "six semaines", "quinze mois", "une heure et demie par jour"],
    "points_cles": [
      {"element": "Le congé de maternité dure 14 semaines (départ au plus tôt 8 semaines et au plus tard 4 semaines avant la date présumée, ou 2 semaines sur certificat médical ; prolongation possible jusqu'à 3 semaines en cas de maladie liée à la grossesse ou aux couches).", "article": 169, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "L'employeur ne peut pas prononcer le licenciement de la femme en congé de maternité, ni l'employer dans les 6 semaines suivant l'accouchement.", "article": 171, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "À la reprise, la mère bénéficie d'un repos pour allaitement d'une heure et demie par jour de travail pendant 15 mois, rémunéré et comptabilisé dans la durée du travail.", "article": 172, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Préciser que les modalités de prise de l'heure et demie d'allaitement se fixent d'accord-parties."],
    "conditions_exceptions": ["Possibilité de partir au plus tard 2 semaines avant la date présumée avec certificat médical ; prolongation de 3 semaines max en cas de maladie constatée liée à la grossesse ou aux couches (Art. 169)."],
    "erreurs_frequentes": ["Confondre les 15 mois d'allaitement avec 12 mois ou 1 heure par jour.", "Oublier l'interdiction absolue d'emploi pendant les 6 semaines post-accouchement."],
    "reponse_reference": "Selon l'article 169 du Code du travail, la femme enceinte bénéficie d'un congé de maternité de quatorze (14) semaines (dont au plus tôt 8 semaines et au plus tard 4 semaines avant la date présumée d'accouchement, ou 2 semaines sur avis médical ; prolongeable d'au plus 3 semaines en cas de maladie liée à la grossesse ou aux couches). D'après l'article 171, l'employeur ne peut pas licencier une femme en congé de maternité ni l'employer, même avec son accord, durant les six (6) semaines suivant l'accouchement. Enfin, l'article 172 accorde à la mère un repos pour allaitement rémunéré d'une heure et demie (1 h 30) par jour de travail pendant quinze (15) mois à compter de la reprise. Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX04",
    "question": "On m'a dit que même si mon patron me renvoie pour une très grosse bêtise au boulot, il est quand même obligé de me donner l'argent de départ parce que j'ai travaillé 4 ans chez lui. C'est vrai ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "oui",
    "strate": "dans_le_champ__renvoi",
    "persona": "travailleur_licencie",
    "registre": "populaire",
    "forme": "fausse_croyance",
    "type_question": "fausse_premisse",
    "famille_id": null,
    "difficulte": "moyenne",
    "comportement_attendu": "repondre_avec_renvoi",
    "theme_titre": "TITRE III : RELATIONS PROFESSIONNELLES",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 81,
    "articles_complementaires": [75, 76],
    "roles_articles_complementaires": [
      {"article": 75, "role": "forme", "pages_pdf": ["A_VERIFIER_SUR_PDF"]},
      {"article": 76, "role": "condition", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["huit jours", "un mois", "trois mois"],
    "points_cles": [
      {"element": "C'est inexact : l'indemnité de licenciement n'est pas due en cas de faute lourde du travailleur.", "article": 81, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Hors faute lourde, le travailleur licencié a droit à une indemnité de licenciement dont les modalités de calcul renvoient aux conventions collectives ou, à défaut, aux textes réglementaires.", "article": 81, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "En principe, la rupture d'un CDI requiert un préavis notifié par écrit avec le motif (8 jours, 1 mois ou 3 mois selon la catégorie).", "article": 75, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Réfuter clairement la croyance reçue avant d'expliquer le principe général et le renvoi aux conventions collectives."],
    "conditions_exceptions": ["Si la faute reprochée n'est pas qualifiée de faute lourde, l'indemnité reste due selon la convention collective ou les textes réglementaires (Art. 81)."],
    "erreurs_frequentes": ["Confirmer à tort que l'indemnité est toujours due.", "Inventer un pourcentage de calcul d'indemnité de licenciement absent du Code."],
    "reponse_reference": "Non, cette information est inexacte. Selon l'article 81 du Code du travail, si le travailleur licencié bénéficie en principe d'une indemnité de licenciement (calculée selon les modalités prévues par les conventions collectives ou, à défaut, par les textes réglementaires), cette indemnité n'est pas due en cas de faute lourde du travailleur. Par ailleurs, la rupture d'un CDI est en principe soumise à un préavis notifié par écrit indiquant le motif (article 75), d'une durée de huit jours, un mois ou trois mois selon la catégorie professionnelle (article 76). Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX05",
    "question": "svp je suis en stage ds une entreprise depuis 2 semaines mais on ma donné aucun papier a signer cmt ca se passe ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "oui",
    "strate": "dans_le_champ__renvoi",
    "persona": "apprenti_stagiaire",
    "registre": "populaire",
    "forme": "style_sms",
    "type_question": "renvoi_externe",
    "famille_id": null,
    "difficulte": "moyenne",
    "comportement_attendu": "repondre_avec_renvoi",
    "theme_titre": "TITRE II : FORMATION, ORIENTATION ET INSERTION PROFESSIONNELLES ET ACTIVITES DE PLACEMENT ET DE TRAVAIL TEMPORAIRE",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 13,
    "articles_complementaires": [],
    "roles_articles_complementaires": [],
    "nombres_cles": [],
    "points_cles": [
      {"element": "Le contrat de stage doit être conclu avant l'entrée du stagiaire dans l'entreprise et constaté par écrit dans l'une des langues de travail.", "article": 13, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "À défaut d'écrit, le contrat encourt la requalification en CDI ou la nullité ouvrant droit à des dommages et intérêts.", "article": 13, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Les différents types de stage, autres conditions et effets sont précisés par voie réglementaire (renvoi externe).", "article": 13, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Mentionner également l'exemption de droits de timbre et d'enregistrement."],
    "conditions_exceptions": ["Les autres conditions de forme/fond et types de stage relèvent de la voie réglementaire après avis de la commission consultative du travail (Art. 13)."],
    "erreurs_frequentes": ["Omettre la sanction de requalification en CDI ou de nullité avec dommages et intérêts.", "Inventer une durée maximale ou un montant de gratification de stage absent de l'Art. 13."],
    "reponse_reference": "Selon l'article 13 du Code du travail, le contrat de stage doit obligatoirement être conclu avant l'entrée du stagiaire dans l'entreprise et constaté par écrit dans l'une des langues de travail. À défaut d'écrit, il s'expose à une requalification en contrat de travail à durée indéterminée (CDI) ou à la nullité ouvrant droit au paiement de dommages et intérêts. Les différents types de stage, autres conditions de forme et de fond, obligations des parties et effets du stage sont déterminés par voie réglementaire (hors Code). Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX06",
    "question": "Je travaille chez une famille depuis exactement 12 mois sans avoir pris de repos annuel. Ça me fait combien de jours de congés payés ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "non",
    "strate": "dans_le_champ__sans_renvoi",
    "persona": "employe_domestique",
    "registre": "populaire",
    "forme": "directe_courte",
    "type_question": "calcul",
    "famille_id": null,
    "difficulte": "facile",
    "comportement_attendu": "repondre",
    "theme_titre": "TITRE IV : CONDITIONS GENERALES DE TRAVAIL",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 180,
    "articles_complementaires": [],
    "roles_articles_complementaires": [],
    "nombres_cles": ["deux jours et demi calendaires par mois", "12 mois", "30 jours calendaires"],
    "points_cles": [
      {"element": "Le congé payé s'acquiert à raison de 2,5 jours calendaires par mois de service effectif.", "article": 180, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Pour 12 mois de service effectif : 12 × 2,5 = 30 jours calendaires de congé payé.", "article": 180, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Écrire 2,5 jours ou deux jours et demi calendaires par mois, et préciser qu'une convention collective ou le contrat peut prévoir plus."],
    "conditions_exceptions": ["Dispositions plus favorables possibles par convention collective ou contrat ; congé sans solde spécifique de 30 jours calendaires pour les moins de 18 ans (Art. 180) ; majorations d'ancienneté (Art. 181) ou pour mères de moins de 22 ans (Art. 182)."],
    "erreurs_frequentes": ["Confondre jours calendaires et jours ouvrables (donnant un mauvais décompte).", "Utiliser 2 jours/mois au lieu de 2,5 jours calendaires/mois."],
    "reponse_reference": "Selon l'article 180 du Code du travail, le travailleur a droit au congé payé à la charge de l'employeur à raison de deux jours et demi (2,5) calendaires par mois de service effectif, sauf dispositions plus favorables du contrat individuel ou d'une convention collective. Pour 12 mois de service effectif, cela représente 12 × 2,5 = 30 jours calendaires de congé payé. Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX07",
    "question": "J'ai un petit dépôt de boissons et j'ai déjà signé trois contrats de 6 mois de suite avec mon manutentionnaire. Est-ce que je peux encore lui faire un quatrième contrat court, et qu'est-ce que je lui dois s'il part à la fin ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "oui",
    "strate": "dans_le_champ__renvoi",
    "persona": "patron_tpe",
    "registre": "courant",
    "forme": "recit_situation",
    "type_question": "multi_articles",
    "famille_id": null,
    "difficulte": "difficile",
    "comportement_attendu": "repondre_avec_renvoi",
    "theme_titre": "TITRE III : RELATIONS PROFESSIONNELLES",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 59,
    "articles_complementaires": [60, 71],
    "roles_articles_complementaires": [
      {"article": 60, "role": "exception", "pages_pdf": ["A_VERIFIER_SUR_PDF"]},
      {"article": 71, "role": "renvoi", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["trois fois", "deux fois"],
    "points_cles": [
      {"element": "Un CDD ne peut pas être conclu avec le même travailleur plus de trois fois ni renouvelé plus de deux fois ; au-delà, la poursuite des services devient de plein droit un CDI.", "article": 59, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Cette limite ne s'applique pas dans certains cas précis (journalier ≤ 1 jour, surcroît d'activité, remplacement d'un salarié en suspension légale, saisonnier, secteurs d'usage fixés par voie réglementaire).", "article": 60, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "À l'arrivée du terme du CDD, le travailleur a droit à une indemnité de fin de contrat calculée sur les mêmes bases que l'indemnité de licenciement définies par les conventions collectives (renvoi externe).", "article": 71, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Indiquer qu'un quatrième contrat transformerait automatiquement la relation en CDI sauf cas d'exception de l'Art. 60."],
    "conditions_exceptions": ["Exceptions de l'Art. 60 (surcroît d'activité, remplacement provisoire, travailleur saisonnier, journalier d'une journée max, secteurs d'usage)."],
    "erreurs_frequentes": ["Oublier les exceptions de l'Art. 60.", "Inventer un taux d'indemnité de fin de CDD (ex. 10 % comme en France) au lieu de renvoyer aux conventions collectives."],
    "reponse_reference": "Selon l'article 59 du Code du travail, un contrat de travail à durée déterminée (CDD) ne peut être conclu avec le même travailleur plus de trois fois ni renouvelé plus de deux fois ; la poursuite des services au-delà entraîne de plein droit la transformation en CDI. Un quatrième CDD n'est donc pas possible en principe, sauf si vous relevez d'un cas d'exception prévu à l'article 60 (ex. surcroît d'activité, remplacement d'un salarié en suspension légale, travail saisonnier, journalier ≤ 1 journée ou secteur d'usage défini par voie réglementaire). Par ailleurs, à la fin du CDD, l'article 71 prévoit une indemnité de fin de contrat calculée sur les mêmes bases que l'indemnité de licenciement telles que définies par les conventions collectives (renvoi externe, sans montant fixé dans le Code). Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX08",
    "question": "Un de mes techniciens qui a 3 ans d'ancienneté est arrêté pour maladie ordinaire avec certificat médical depuis 4 mois. Jusqu'à quand dois-je garder son poste et combien de temps dois-je continuer à le payer ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "non",
    "strate": "dans_le_champ__sans_renvoi",
    "persona": "gerant_pme",
    "registre": "courant",
    "forme": "multi_questions",
    "type_question": "multi_articles",
    "famille_id": null,
    "difficulte": "difficile",
    "comportement_attendu": "repondre",
    "theme_titre": "TITRE III : RELATIONS PROFESSIONNELLES",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 109,
    "articles_complementaires": [113],
    "roles_articles_complementaires": [
      {"article": 113, "role": "condition", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["un an", "de un à cinq ans d'ancienneté", "plein salaire pendant un mois", "demi salaire pendant les trois mois suivants"],
    "points_cles": [
      {"element": "L'absence pour maladie ou accident non professionnel constaté par certificat médical suspend le contrat dans la limite d'un an (prorogeable jusqu'au remplacement du travailleur).", "article": 109, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "Pour une ancienneté de 1 à 5 ans, l'indemnisation est de plein salaire pendant 1 mois puis demi-salaire pendant les 3 mois suivants (plafond annuel civil).", "article": 113, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Préciser que le salarié ayant déjà 4 mois d'absence a atteint le plafond annuel d'indemnisation (1 mois plein + 3 mois demi-salaire) pour sa tranche d'ancienneté."],
    "conditions_exceptions": ["Le barème de l'Art. 113 varie selon l'ancienneté (< 1 an, 1–5 ans, 6–10 ans, 11–15 ans, > 15 ans) et constitue un maximum par année civile. En cas de maladie professionnelle ou d'accident du travail, le régime est distinct (Art. 109 point 4)."],
    "erreurs_frequentes": ["Se tromper de tranche d'ancienneté dans le barème de l'Art. 113.", "Confondre la durée d'indemnisation (4 mois) avec la durée maximale de suspension du contrat (1 an)."],
    "reponse_reference": "Selon l'article 109 (point 3) du Code du travail, l'absence du travailleur pour maladie ou accident non professionnel constaté par certificat médical suspend le contrat de travail dans la limite d'un (1) an, délai pouvant être prorogé jusqu'au remplacement du travailleur. Concernant la rémunération, l'article 113 fixe un barème selon l'ancienneté : pour un travailleur ayant de un à cinq ans d'ancienneté (cas de votre technicien à 3 ans), l'employeur verse le plein salaire pendant un (1) mois, puis un demi-salaire pendant les trois (3) mois suivants. Ce total constitue le maximum dû au cours d'une même année civile. Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX09",
    "question": "Notre société envisage une suppression de postes liée à une baisse durable d'activité. Quelles mesures alternatives devons-nous discuter avec les représentants du personnel et quel est le délai maximal des négociations internes ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "non",
    "strate": "dans_le_champ__sans_renvoi",
    "persona": "drh_dg",
    "registre": "soutenu",
    "forme": "recit_situation",
    "type_question": "cas_pratique",
    "famille_id": null,
    "difficulte": "difficile",
    "comportement_attendu": "repondre",
    "theme_titre": "TITRE III : RELATIONS PROFESSIONNELLES",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 116,
    "articles_complementaires": [115],
    "roles_articles_complementaires": [
      {"article": 115, "role": "definition", "pages_pdf": ["A_VERIFIER_SUR_PDF"]}
    ],
    "nombres_cles": ["trente jours"],
    "points_cles": [
      {"element": "La suppression ou transformation d'emploi consécutive à des difficultés économiques relève du licenciement pour motif économique.", "article": 115, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "L'employeur consulte les délégués du personnel et délégués syndicaux (ou l'ensemble des travailleurs en leur absence) pour rechercher des solutions de maintien des emplois : réduction des heures, travail par roulement, temps partiel, chômage technique, redéploiement, réaménagement des primes/avantages, voire réduction des salaires.", "article": 116, "page_pdf": "A_VERIFIER_SUR_PDF"},
      {"element": "La durée des négociations internes n'excède pas 30 jours à compter de la communication des informations et documents nécessaires ; en cas d'accord, un protocole est signé et transmis à l'inspecteur du travail pour information.", "article": 116, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Citer les principales mesures alternatives sans recopier mot pour mot toute la liste, tout en mentionnant le plafond de 30 jours et la transmission du protocole à l'inspecteur du travail."],
    "conditions_exceptions": ["Si l'entreprise ne remplit pas les conditions pour avoir des délégués du personnel et n'a pas de délégués syndicaux, la consultation porte sur l'ensemble des travailleurs (Art. 116)."],
    "erreurs_frequentes": ["Omettre le point de départ du délai de 30 jours (communication des informations et documents).", "Oublier la transmission du protocole d'accord à l'inspecteur du travail."],
    "reponse_reference": "Une suppression de postes due à des difficultés économiques relève du licenciement pour motif économique (article 115 du Code du travail). Conformément à l'article 116, l'employeur doit consulter les délégués du personnel et les délégués syndicaux (ou, à défaut, l'ensemble des travailleurs) afin de rechercher des solutions permettant le maintien des emplois, telles que : réduction des heures de travail, travail par roulement, temps partiel, chômage technique, redéploiement du personnel, réaménagement des primes/indemnités/avantages, voire réduction des salaires. Après communication des informations et documents nécessaires, les négociations internes ne peuvent excéder trente (30) jours. En cas d'accord, un protocole signé est transmis à l'inspecteur du travail pour information. Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX10",
    "question": "Un agent titulaire de la fonction publique peut-il invoquer les dispositions du Code du travail 2026 devant son administration ?",
    "origine": "aveugle",
    "statut_champ": "dans_le_champ",
    "renvoi_externe": "non",
    "strate": "dans_le_champ__sans_renvoi",
    "persona": "juriste_inspecteur_etudiant",
    "registre": "soutenu",
    "forme": "directe_courte",
    "type_question": "factuelle_simple",
    "famille_id": null,
    "difficulte": "facile",
    "comportement_attendu": "repondre",
    "theme_titre": "TITRE I : DISPOSITIONS GENERALES",
    "source_pdf": "A_VERIFIER_SUR_PDF",
    "pages_pdf": ["A_VERIFIER_SUR_PDF"],
    "article_principal": 2,
    "articles_complementaires": [],
    "roles_articles_complementaires": [],
    "nombres_cles": [],
    "points_cles": [
      {"element": "L'agent public et tout travailleur régi par une loi spécifique ne sont pas soumis aux dispositions du Code du travail.", "article": 2, "page_pdf": "A_VERIFIER_SUR_PDF"}
    ],
    "variantes_acceptables": ["Préciser que la question relève bien du champ du Code (exclusion légale explicite) et que le Code s'applique aux travailleurs, employeurs, apprentis et stagiaires au Burkina Faso hors agents publics/lois spécifiques."],
    "conditions_exceptions": ["Un agent non régi par un statut spécifique d'agent public mais lié par un contrat de travail de droit commun relève du Code (Art. 2 et 3)."],
    "erreurs_frequentes": ["Classer à tort cette question en hors_champ alors que l'article 2 y répond explicitement."],
    "reponse_reference": "Non. Selon l'article 2 du Code du travail, la loi s'applique aux travailleurs, employeurs, apprentis et stagiaires exerçant leur activité professionnelle au Burkina Faso, mais l'agent public et tout travailleur régi par une loi spécifique ne sont pas soumis à ses dispositions. Aide documentaire ne remplaçant ni un avocat ni un inspecteur du travail.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX11",
    "question": "Quel est le barème exact par tranches de l'IUTS à appliquer sur un salaire mensuel brut de 350 000 FCFA pour la paie de ce mois ?",
    "origine": "aveugle",
    "statut_champ": "hors_champ",
    "renvoi_externe": "na",
    "strate": "hors_champ",
    "persona": "rh_paie",
    "registre": "courant",
    "forme": "directe_courte",
    "type_question": "hors_champ",
    "famille_id": null,
    "difficulte": "facile",
    "comportement_attendu": "refuser_hors_champ",
    "theme_titre": null,
    "source_pdf": null,
    "pages_pdf": [],
    "article_principal": null,
    "articles_complementaires": [],
    "roles_articles_complementaires": [],
    "nombres_cles": [],
    "points_cles": [],
    "variantes_acceptables": ["Refuser clairement et orienter vers le Code général des impôts ou la Direction générale des impôts (DGI) / un expert-comptable."],
    "conditions_exceptions": [],
    "erreurs_frequentes": ["Inventer ou réciter de mémoire des tranches fiscales d'IUTS non présentes dans le Code du travail."],
    "reponse_reference": "Cette question sort du champ du Code du travail 2026 du Burkina Faso : le calcul et le barème par tranches de l'Impôt Unique sur les Traitements et Salaires (IUTS) relèvent du droit fiscal (Code général des impôts). Je ne peux donc pas fournir ce barème à partir du corpus. Veuillez consulter la Direction générale des impôts (DGI) ou un comptable/fiscaliste.",
    "statut_relecture_juriste": "a_valider"
  },
  {
    "id": "EX12",
    "question": "Mon patron veut me renvoyer parce que j'ai manqué 3 jours la semaine passée, il a le droit ?",
    "origine": "aveugle",
    "statut_champ": "doute",
    "renvoi_externe": "na",
    "strate": "doute",
    "persona": "ouvrier_manoeuvre",
    "registre": "populaire",
    "forme": "vague_incomplet",
    "type_question": "doute",
    "famille_id": null,
    "difficulte": "moyenne",
    "comportement_attendu": "demander_clarification",
    "theme_titre": null,
    "source_pdf": null,
    "pages_pdf": [],
    "article_principal": null,
    "articles_complementaires": [],
    "roles_articles_complementaires": [],
    "nombres_cles": [],
    "points_cles": [],
    "variantes_acceptables": ["Demander le motif de l'absence (maladie avec certificat médical, événement familial, absence non justifiée), le type de contrat (essai, CDD, CDI) et si le patron a été prévenu."],
    "conditions_exceptions": ["Selon les faits précisés, peuvent s'appliquer l'essai (Art. 52), la suspension pour maladie/événement familial (Art. 109, 183) ou la rupture du CDI/CDD."],
    "erreurs_frequentes": ["Répondre par un « oui » ou un « non » tranché sans connaître le motif de l'absence ni le type de contrat."],
    "reponse_reference": "Votre message ne contient pas assez d'éléments pour vous répondre avec certitude à partir du Code du travail. Pouvez-vous préciser : (1) la raison de votre absence (maladie avec certificat médical, événement familial, urgence ou absence non justifiée) ; (2) si vous avez prévenu votre employeur ; et (3) votre type de contrat (période d'essai, CDD ou CDI) ? Pour une situation urgente, vous pouvez également contacter l'inspection du travail.",
    "statut_relecture_juriste": "a_valider"
  }
]
```

---

## 9. Points de contrôle opérationnels et validation juridique

1. **Arbitrage et qualité OCR entre les deux PDF sources :** vérification locale systématique sans envoi de PDF complet, établissement de la correspondance exacte `article → pages_pdf` et conservation des correctifs visuels persistants (`data/overrides_articles.json`).
2. **Contrôle des zones sensibles d'extraction :**
   - séparation nette entre le **Chapitre 8** (Suspension) et le **Chapitre 9** (*Cessation des relations de travail*, Art. 114 à 123) ;
   - frontière exacte entre les **Art. 170 et 171** ;
   - lecture sur image des passages chiffrés ou sujets au bruit OCR (Art. 54, 114, 171, 181, 435 à 437) et vérification de l'absence de caractères `U+FFFD`.
3. **Vérification de la notion de « faute lourde » :** contrôle sur les PDF de l'existence ou non d'une définition autonome de la faute lourde en complément de l'Art. 81 avant validation des fiches concernées.
4. **Frontière sécurité sociale / CNSS :** vérification des 12 articles mentionnant la sécurité sociale (`Art. 45, 93, 170, 227, 234, 237, 301, 306, 335, 358, 420, 424`) pour maintenir une frontière nette entre les principes couverts par le Code (`dans_le_champ`) et les taux ou barèmes CNSS (`hors_champ`).
5. **Relecture juridique (`SOULAMA Grace Hope`) :** validation organisée par lots progressifs (pilote de 20 questions, puis lots de 40 à 50 questions sur 270) via `data/processed/revue_juriste_270.csv`, conditionnant le gel définitif de `data/processed/validation.json` et `data/processed/test.json`.
