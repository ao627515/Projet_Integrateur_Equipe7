# Protocole de collecte des questions réelles d'usagers

**Responsable :** COMPAORE Alexis Awossonoyi  
**Statut :** prêt pour ouverture de la collecte terrain.

---

## 1. Objectif

Constituer un lot indépendant de **questions écrites par de vrais usagers**, jamais consulté avant l'évaluation finale sur le terrain. Ce lot sert à vérifier si les écarts mesurés sur le jeu synthétique (`data/processed/jeu_evaluation_270.json`) se confirment sur des formulations spontanées d'utilisateurs réels.

## 2. Outil, canal et hébergement

- **Formulaire Google Forms :** « Vos questions sur le travail : aidez-nous à tester un assistant d'information juridique » (lien : `https://forms.gle/w4WBMTUQidMe7rhKA`).
- **Diffusion prévue :** groupes professionnels (RH, gérants de PME, représentants du personnel), réseaux associatifs et contacts professionnels externes. Chaque diffusion est consignée avec sa date et son canal dans le tableau de suivi de la section 6.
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
- **Volume visé :** au moins 50 situations provenant d'au moins 15 personnes distinctes. Si ce volume n'est pas atteint à la clôture, l'évaluation porte sur l'ensemble des réponses reçues et indique l'effectif réel.

## 5. Règles d'isolation du lot scellé

1. **Aucune lecture avant clôture :** seul le compteur global de réponses est suivi pendant la collecte.
2. **Clôture et empreinte :** à la fermeture du formulaire, COMPAORE Alexis désactive la saisie, exporte le fichier CSV brut et calcule son empreinte SHA-256 (`Get-FileHash .\reponses_brutes.csv -Algorithm SHA256`).
3. **Stockage hors dépôt public :** l'export brut contenant du texte libre n'est jamais versionné dans Git ; il reste en local privé. Seuls la date de clôture, le nombre de lignes et l'empreinte SHA-256 sont consignés dans la section 6.
4. **Nettoyage et évaluation :** avant l'étiquetage, une personne unique supprime toute mention nominative résiduelle (noms, entreprises, numéros, lieux précis) dans une copie locale nettoyée. Les questions hors du champ du Code du travail sont conservées pour mesurer le taux de refus hors champ.
5. **Gel du système :** aucun hyperparamètre, seuil ou prompt système n'est modifié à partir de ce lot.

## 6. Suivi de la collecte

| Étape | Date effective | Canal / Support | Effectif | Empreinte SHA-256 |
| :--- | :--- | :--- | :---: | :--- |
| Suppression des tests internes et réglages formulaire | À renseigner à l'ouverture | Google Forms | 0 | Sans objet |
| Ouverture et diffusion | À renseigner à l'ouverture | Canaux externes | 0 | Sans objet |
| Clôture et export brut hors Git | À renseigner à la clôture | Export CSV privé | 0 | À calculer à la clôture |

## 7. Vérifications préalables à l'ouverture

Avant l'ouverture publique du formulaire, quatre vérifications sont appliquées sur Google Forms :
1. supprimer toutes les réponses de test internes ;
2. limiter l'obligation de saisie à la première situation (situations 2 à 10 facultatives) afin d'éviter les saisies artificielles ;
3. afficher en page 1 la mention sur l'hébergement Google et l'interdiction de saisir des données personnelles ;
4. demander explicitement en page 3 de rédiger sans l'aide d'un outil d'intelligence artificielle.
