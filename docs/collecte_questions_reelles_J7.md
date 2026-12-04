# Collecte de vraies questions d'usagers (B7, lot final du J7)

*Responsable : Alexis. Ouverture de la collecte : `[date]`. Clôture : `[date]`, avant le J7.*

## 1. Objectif

Constituer un **lot final de questions écrites par de vrais usagers**, jamais consulté par l'équipe avant le J7. Ce lot sert à vérifier si les écarts mesurés au J5 et au J6 tiennent sur des questions qui n'ont pas été construites par l'équipe (rapport J5 v2, section 3 : le jeu actuel défavorise les méthodes lexicales).

## 2. Outil et canal

- **Formulaire Google Forms** : « Vos questions sur le travail : aidez-nous à tester un outil étudiant » (lien : `https://forms.gle/w4WBMTUQidMe7rhKA`).
- **Diffusion** : `[à compléter : groupes WhatsApp, syndicats, camarades de promotion, entourage…]`. Noter pour chaque diffusion la date et le canal dans le tableau de la section 6.
- **Hébergement** : Google Forms est un service hébergé à l'étranger. Mesures prises : aucune donnée personnelle demandée, adresses e-mail non collectées (paramètre « Non partagé »), connexion à Google non obligatoire, consigne d'anonymat sur la première page. Cette ligne doit figurer dans la liste de conformité (B6).

## 3. Contenu du formulaire

| Page | Contenu | Obligatoire |
| :--- | :--- | :---: |
| 1. Présentation | Équipe, durée (≈ 10 min), consigne « ne consultez pas le Code », anonymat, pas de réponse juridique. Case de consentement : « J'accepte que mes questions, anonymes, soient utilisées pour tester l'outil. » | Oui (consentement) |
| 2. Votre profil | « Vous êtes plutôt : » Salarié, Employeur ou gérant, Responsable RH, Étudiant, Autre | Non |
| 3. Vos situations de travail | Situations 1 à 10, texte libre, « une situation par case, comme vous la raconteriez à un ami » | `[1 à 5 aujourd'hui : voir section 7]` |

## 4. Qui peut répondre

- **Oui** : toute personne extérieure à l'équipe, qu'elle connaisse ou non le Code du travail.
- **Non** : les trois membres de l'équipe et la juriste, qui connaissent le jeu de test et le système.
- Les réponses saisies par l'équipe pour tester le formulaire sont supprimées avant l'ouverture (section 7).

**Cible** : au moins `[50]` situations venant d'au moins `[15]` personnes. Si la cible n'est pas atteinte à la clôture, on évalue sur ce qui a été reçu et on le dit.

## 5. Lot scellé : règles

1. **Personne ne lit les réponses avant le J7.** On peut seulement regarder le *nombre* de réponses dans l'onglet « Réponses » (sans ouvrir le détail).
2. **À la clôture**, Alexis désactive « Accepter les réponses », télécharge l'export CSV et calcule son empreinte :
   `Get-FileHash .\reponses_brutes.csv -Algorithm SHA256`
3. **L'export brut n'est pas versionné** (texte libre, risque de données personnelles saisies malgré la consigne). Il est rangé dans un dossier privé de l'équipe. Seuls sa date, son nombre de lignes et son empreinte SHA-256 sont notés dans la section 6 et commités.
4. **Au J7**, avant tout étiquetage : une seule personne retire de l'export les noms, entreprises, numéros ou lieux trop précis, puis enregistre la version nettoyée. Les questions hors du Code du travail sont gardées : elles servent à mesurer les refus hors champ.
5. **Aucun réglage du système** (seuils, prompt, modèles) n'est modifié après l'ouverture du lot. Toute modification ultérieure est signalée comme telle dans le rapport J7.

## 6. Journal de collecte

| Date | Action | Canal | Nombre de réponses |
| :--- | :--- | :--- | :---: |
| `[ ]` | Ouverture du formulaire | — | 0 |
| `[ ]` | Diffusion | `[ ]` | — |
| `[ ]` | Clôture et export (SHA-256 : `[ ]`) | — | `[ ]` |

## 7. Points à régler avant l'ouverture

- **Supprimer les réponses de test** de l'équipe (onglet « Réponses », menu ⋮, « Supprimer toutes les réponses »), et ne pas envoyer de brouillon rempli par un membre de l'équipe.
- **Réduire les situations obligatoires** : aujourd'hui, les situations 1 à 5 sont obligatoires. On recommande une seule obligatoire et les autres facultatives, pour éviter des réponses de remplissage.
- **Ajouter une phrase d'hébergement** en page 1 : « Les réponses sont stockées par Google ; n'écrivez aucune information personnelle. »
- **Usage d'un outil d'IA** : demander aux répondants de ne pas faire rédiger leurs questions par un assistant d'IA (à ajouter dans la consigne de la page 3).
