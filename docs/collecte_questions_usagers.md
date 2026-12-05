# Protocole de collecte des questions réelles d'usagers

**Responsable :** COMPAORE Alexis Awossonoyi  
**Statut :** collecte ouverte le `04/12/2026`, clôture prévue le `11/12/2026`.

---

## 1. Objectif

Constituer un lot indépendant de **questions écrites par de vrais usagers**, jamais consulté avant l'évaluation finale sur le terrain. Ce lot sert à vérifier si les écarts mesurés sur le jeu synthétique (`data/processed/jeu_evaluation_270.json`) se confirment sur des formulations spontanées d'utilisateurs réels.

## 2. Outil, canal et hébergement

- **Formulaire Google Forms :** « Vos questions sur le travail : aidez-nous à tester un assistant d'information juridique » (lien : `https://forms.gle/w4WBMTUQidMe7rhKA`).
- **Diffusion prévue :** groupes professionnels (RH, gérants de PME, représentants du personnel), réseaux associatifs et contacts professionnels externes.
- **Diffusion réelle :** messages et groupes WhatsApp, et envois directs à des contacts personnels et professionnels. Chaque diffusion est consignée avec sa date et son canal dans le tableau de suivi de la section 6. Ces canaux passent par le réseau de l'équipe : les répondants ne représentent pas l'ensemble des usagers, ce qui sera indiqué dans le rapport J7.
- **Hébergement et conformité :** Google Forms est hébergé hors du Burkina Faso. Mesures appliquées : aucune donnée personnelle demandée, adresses électroniques non collectées (option de partage désactivée), connexion à un compte Google facultative et consigne d'anonymat affichée en première page (voir aussi `reports/rapport_exploration.md`, section 8).

## 3. Contenu du formulaire

| Page | Contenu | Obligatoire |
| :--- | :--- | :---: |
| 1. Présentation | Présentation de l'assistant, durée estimée (environ 10 min), consigne « ne consultez pas le Code du travail », rappel sur l'hébergement hors Burkina Faso, anonymat et mention que l'outil fournit une aide documentaire et non un conseil juridique. Case de consentement : « J'accepte que mes questions, anonymes, soient utilisées pour tester l'outil. » | Oui (consentement) |
| 2. Profil indicatif | Salarié, Employeur ou gérant, Responsable RH, Étudiant, Autre | Non |
| 3. Situations de travail | 10 champs de texte libre : « une situation par case, comme vous la raconteriez à un proche », sans recourir à un assistant de rédaction automatique. | Situation 1 obligatoire, 2 à 10 facultatives |

## 4. Participants admissibles

- **Admis :** toute personne extérieure aux contributeurs du projet, qu'elle connaisse ou non le Code du travail.
- **Exclus :** les trois contributeurs du produit et la juriste `SOULAMA Grace Hope`, qui connaissent le jeu d'évaluation et le fonctionnement du moteur.
- Les saisies réalisées en interne pour tester le formulaire sont supprimées avant l'ouverture aux répondants.
- **Volume visé :** au moins 50 situations provenant d'au moins 15 personnes distinctes (minimum pour évaluer) ; objectif de 100 situations provenant de 30 personnes, pour des intervalles d'environ ±9 points et une quinzaine de questions hors champ. Les intervalles de confiance sont calculés par bootstrap sur les répondants, car les situations d'une même personne ne sont pas indépendantes. Si ce volume n'est pas atteint à la clôture, l'évaluation porte sur l'ensemble des réponses reçues et indique l'effectif réel.

## 5. Règles d'isolation du lot scellé

1. **Aucune lecture avant clôture :** seul le compteur global de réponses est suivi pendant la collecte.
2. **Clôture et empreinte :** à la fermeture du formulaire, COMPAORE Alexis désactive la saisie, exporte le fichier CSV brut et calcule son empreinte SHA-256 (`Get-FileHash .\reponses_brutes.csv -Algorithm SHA256`).
3. **Stockage hors dépôt public :** l'export brut contenant du texte libre n'est jamais versionné dans Git ; il reste en local privé. Seuls la date de clôture, le nombre de lignes et l'empreinte SHA-256 sont consignés dans la section 6.
4. **Nettoyage et évaluation :** avant l'étiquetage, une personne unique supprime toute mention nominative résiduelle (noms, entreprises, numéros, lieux précis) dans une copie locale nettoyée. Les questions hors du champ du Code du travail sont conservées pour mesurer le taux de refus hors champ.
5. **Gel du système :** le système évalué est figé avant la lecture des réponses ; son commit est noté dans la section 6 avant le nettoyage de l'export. Aucun hyperparamètre, seuil ou prompt n'est modifié à partir de ce lot. Les modifications faites pendant la collecte sont permises, puisque personne n'a vu les questions, mais elles sont listées dans la section 8 et dans le rapport J7.

## 6. Suivi de la collecte

| Étape | Date effective | Canal / Support | Effectif | Empreinte SHA-256 |
| :--- | :--- | :--- | :---: | :--- |
| Suppression des tests internes et réglages formulaire | `04/12/2026` | Google Forms | 0 | Sans objet |
| Ouverture et diffusion | `04/12/2026` | WhatsApp, contacts directs | 0 | Sans objet |
| Point d'étape (compteur seul, réponses non lues) | `05/12/2026` | Google Forms | 1 à 5 réponses | Sans objet |
| Relance | À renseigner | WhatsApp, contacts directs | À renseigner | Sans objet |
| Clôture et export brut hors Git | `11/12/2026` (prévue) | Export CSV privé | À renseigner | À calculer à la clôture |
| Système figé avant lecture | À renseigner | Commit : à renseigner | Sans objet | Sans objet |

## 7. Vérifications faites avant l'ouverture (04/12/2026)

Avant l'ouverture publique du formulaire, quatre vérifications ont été appliquées sur Google Forms :
1. supprimer toutes les réponses de test internes ;
2. limiter l'obligation de saisie à la première situation (situations 2 à 10 facultatives) afin d'éviter les saisies artificielles ;
3. afficher en page 1 la mention sur l'hébergement Google et l'interdiction de saisir des données personnelles ;
4. demander explicitement en page 3 de rédiger sans l'aide d'un outil d'intelligence artificielle.

## 8. Modifications du système pendant la collecte

Ces modifications ont été faites après l'ouverture du formulaire, sans lecture des réponses :

| Date | Modification | Effet sur le système évalué |
| :--- | :--- | :--- |
| `04/12/2026` | PR n° 36 : prototype (API et interface), prompt `1.2`, filtre de refus amont avec `alpha = 0,04`, masquage des données personnelles, avertissement toujours affiché | Oui : c'est la version qui sera évaluée |
| `04/12/2026` | PR n° 37 : expérience d'affinage de `multilingual-e5-small` | Non : le modèle affiné n'est pas utilisé par le prototype |
| `05/12/2026` | PR n° 38 : audit de cohérence et nettoyage du code | Non annoncé : refactoring déclaré sans changement de comportement ni de métriques |

## 9. Procédure de clôture (11/12/2026)

1. Noter le nombre de réponses affiché, sans les lire.
2. Désactiver « Accepter les réponses » dans Google Forms.
3. Noter dans la section 6 le commit du système évalué (`git rev-parse HEAD` sur `main`).
4. Exporter les réponses en CSV dans un dossier local hors du dépôt.
5. Calculer l'empreinte : `Get-FileHash .eponses_brutes.csv -Algorithm SHA256`.
6. Consigner dans la section 6 la date, le nombre de lignes et l'empreinte, puis commiter ce seul fichier.
7. Seulement ensuite, nettoyer une copie de l'export (règle 4) et lancer l'évaluation.
