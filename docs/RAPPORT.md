<p align="center"><img src="images/logos/logo_clair.png" alt="Logo Projet Vision" height="80">&nbsp;&nbsp;&nbsp;&nbsp;<img src="images/logos/emsi.png" alt="Logo EMSI" height="80"></p>

# Rapport de projet : analyse d'un point de vente par vision par ordinateur

**École :** École Marocaine des Sciences de l'Ingénieur (EMSI)  
**Encadrement :** Houda Orchi  
**Auteurs :** Yahya Baid · Wenn Bouka · Ahmed Raoui · **Année :** 2026  
**Dépôt :** https://github.com/yahyaLago/projet-vision  
**Versions du rapport :** [Word](Rapport_projet_vision.docx) · [PDF](Rapport_projet_vision.pdf) · Markdown (ce fichier)  
**Diaporama de soutenance :** [docs/soutenance/soutenance_projet_vision.pptx](soutenance/soutenance_projet_vision.pptx)  
**Guide fichier par fichier :** [docs/GUIDE_DU_PROJET.md](GUIDE_DU_PROJET.md)

---

## Résumé

Ce projet montre qu'une simple caméra et un ordinateur portable, sans carte graphique
ni service en ligne, suffisent pour répondre à deux questions concrètes d'un
commerçant :

1. **Combien de clients passent, et combien de temps restent-ils ?** Un module de
   détection et de suivi de visages compte les personnes distinctes, mesure leur
   temps de présence et reconnaît une personne qui sort puis revient (elle garde
   son numéro).
2. **Que disent les tickets de caisse ?** Un module d'OCR lit une photo, un scan ou
   un PDF de ticket et en tire une fiche structurée (société, date, adresse, total,
   TVA, moyen de paiement, articles), vérifiée par le calcul.

Les deux sont réunis dans un **bilan du point de vente** (conversion, panier moyen),
avec un **historique** jour par jour, l'**affluence par heure**, le comptage des
**entrées et sorties**, le **floutage des visages**, la lecture des **tickets
marocains** (arabe, dirham) et une **démo en un clic**.

Résultats principaux, tous **mesurés** sur des données annotées :

| Mesure | Valeur |
| --- | --- |
| Suivi, vidéo réelle annotée image par image : IDF1 | **0,74** (MOTA 0,87) |
| Personnes comptées sans / avec ré-identification | 14 → **3** (4 personnes réelles, dont une vue 2 images) |
| OCR, 200 tickets réels SROIE : total juste | **89 %** (date 95 %, société 76 %) |
| OCR, tickets français photographiés (12 tickets générés) | **100 %** sur société, date, total, paiement |
| Entrées / sorties à une ligne virtuelle (vidéo de démonstration) | **2 entrées, 1 sortie** : exactes |
| Tests automatiques | **178** (suivi 75, OCR 86, interface 17), intégration continue GitHub et Docker |

---

## 1. Contexte et objectifs

Un petit commerce n'a ni le budget ni les compétences pour installer un système de
comptage professionnel. L'objectif est un outil :

- **local** : aucune image ne quitte l'ordinateur (vie privée, RGPD) ;
- **léger** : temps réel sur processeur, sans GPU ;
- **mesuré** : chaque choix technique est justifié par une évaluation chiffrée ;
- **utilisable** : une interface web simple, sans ligne de commande.

## 2. Architecture générale

Le dépôt sépare le **back-end** (le calcul) du **front-end** (l'interface) :

```
projet-vision/
├── backend/
│   ├── face_tracking/     moteur 1 : détection, suivi, ré-identification, zones chaudes
│   └── ocr_extraction/    moteur 2 : lecture et extraction des tickets
├── frontend/              interface web Streamlit (5 pages), bilan et historique SQLite
├── scripts/               fabrication des vidéos de démonstration
└── docs/                  rapport, guide, diaporama, images, vidéo de démonstration
```

Chaque moteur du back-end a son propre paquet `src`, son `main.py`, sa configuration et
ses tests : il s'utilise seul, en ligne de commande. Le front-end ne fait aucun calcul de
vision : il appelle les moteurs comme des programmes (sous-processus) dans un dossier
temporaire, puis lit les fichiers produits (CSV, JSON, images, vidéo). Le contrat entre
les deux est donc un ensemble de fichiers documentés, et les deux paquets `src`
n'entrent pas en collision. Le rôle de chaque fichier est détaillé dans le
[guide du projet](GUIDE_DU_PROJET.md).

## 3. Module 1 : comptage et suivi des clients

### 3.1 Chaîne de traitement

| Étape | Méthode | Rôle |
| --- | --- | --- |
| Détection | **YuNet** (OpenCV, réseau léger) | trouve les visages et 5 points clés (yeux, nez, bouche) |
| Suivi | **KCF** + **filtre de Kalman** | suit chaque visage entre deux détections ; Kalman prolonge la trajectoire quand KCF perd la cible |
| Association | **algorithme hongrois** | relie détections et pistes ; coût = IoU + apparence (histogramme couleur) |
| Empreinte | **SFace** | 128 nombres par visage, alignés grâce aux 5 points ; même personne ⇔ cosinus ≥ 0,363 |
| Identité | mémoire + galeries | une piste perdue reste 90 images en mémoire ; un visage qui revient et ressemble reprend son numéro |

![Suivi et ré-identification](images/suivi_reid.jpg)

*Figure 1 — Démonstration avec des visages publics (exemples d'OpenCV) : la personne n° 2 sort de l'image puis revient ; elle retrouve son numéro grâce à son empreinte SFace (similarité 0,95).*

### 3.2 Problèmes rencontrés et solutions

Les essais réels à la webcam ont révélé des défauts que la séquence synthétique ne
montrait pas. Chacun a été corrigé, puis vérifié :

| Problème observé | Cause | Solution |
| --- | --- | --- |
| « Nous sommes 2, il affiche 5 personnes » | une détection ratée ou un profil crée une nouvelle piste | ré-identification par empreinte SFace au lieu de la couleur |
| Numéros 1, 2, 4, 7 : où sont 3, 5, 6 ? | les fragments (fausses détections) consommaient un numéro | **période d'essai** : un visage n'est numéroté qu'après 30 images ; numéros sans trou |
| Une personne « vole » le numéro d'une autre | seuil unique trop permissif quand deux visages se ressemblent | **garde d'identité** et bande de seuil ambiguë (0,40 hors de la zone de disparition) |
| Même personne comptée deux fois | deux pistes pour un seul visage | **recollage** des pistes confirmées dont les empreintes concordent |
| Photo de deux personnes : 0 compté | la période d'essai (30 images) ne peut pas être atteinte sur 1 image | sur une photo, chaque visage détecté est compté directement |
| Visages lointains au fond de la salle | petits visages, empreintes peu fiables | option « taille minimale d'un visage » ; pas d'empreinte sur un visage trop petit |

### 3.3 Évaluation sur vidéo réelle

**Protocole.** Deux enregistrements webcam bruts ont été annotés image par image
(boîtes et identités), de façon semi-automatique : YuNet sur chaque image, liaison en
morceaux par IoU ≥ 0,5, puis étiquetage des identités par un humain sur des planches
contact (`backend/face_tracking/scripts/annotate.py`). Les métriques **MOTA** (erreurs de
détection et changements d'identité) et **IDF1** (part des visages attribués à la
bonne identité) sont implémentées sans dépendance (`src/mot_metrics.py`, 3 tests
calculés à la main). Les vidéos, qui montrent de vraies personnes, restent locales.

**Ablation** (on retire une brique à la fois, même vidéo) :

| Variante | IDF1 | Personnes comptées (réel : 4) |
| --- | --- | --- |
| **Système complet** | **0,74** | 3 |
| Sans recollage des pistes | 0,675 | 5 |
| Sans ré-identification | 0,541 | 14 |
| Couleurs au lieu de SFace | 0,438 | 5 |

Sans ré-identification, chaque retour devant la caméra crée une nouvelle « personne »
(14 au lieu de 4). L'empreinte SFace est la brique la plus importante. La personne
non comptée n'est visible que sur 2 images, moins que la période d'essai : c'est un
choix assumé, qui évite de compter des fragments.

**Vitesse :** environ 15 images par seconde à la webcam, sur processeur seul.

![Trajectoires](images/trajectoires.png)

*Figure 2 — Trajectoires des centres des visages, exportées en CSV et en image.*

### 3.4 Entrées et sorties : la ligne de comptage

Le nombre de personnes distinctes ne dit pas combien sont **entrées** dans le magasin.
Une **ligne virtuelle** (verticale ou horizontale, position et sens réglables) est
tracée sur l'image, par exemple à la porte (`src/line_counter.py`, section
`counting_line` de la configuration). À chaque image, on regarde de quel côté de la
ligne se trouve le centre de chaque visage suivi :

- un passage d'un côté à l'autre compte une **entrée** ou une **sortie** selon le sens ;
- une **marge d'hystérésis** (3 % de l'image) autour de la ligne évite de compter dix
  passages quand un visage tremble juste dessus ;
- seuls les visages **confirmés** (numérotés après la période d'essai) comptent : une
  fausse détection ne crée pas d'entrée ;
- grâce à la ré-identification, une personne qui ressort puis revient est comptée deux
  fois à la ligne, mais **une seule fois** comme client.

Chaque passage est exporté (`<det>_<trk>_passages.csv` : personne, image, instant, sens)
et la ligne est dessinée en pointillés cyan avec les compteurs. Sur la vidéo de
démonstration (la personne n° 2 entre, ressort puis revient), le résultat est exact :
**2 entrées et 1 sortie**, pour 2 clients.

### 3.5 Floutage des visages

Option `inference.blur_faces` (case « Flouter les visages » dans l'interface) : chaque
visage suivi est **pixellisé** (`src/privacy.py`, blocs de 8 × 8, marge de 15 %) dans la
vidéo exportée, le GIF, l'aperçu et la carte des zones chaudes. Le comptage n'en dépend
pas, puisqu'il se fait sur l'image d'origine, avant le floutage. Une vidéo de magasin peut ainsi être montrée
sans révéler qui y passe. Limite : un visage que le détecteur ne voit pas (tête baissée)
n'est pas flouté pendant ces quelques images.

![Ligne de comptage et floutage](images/ligne_floutage.png)

*Figure 3 — Vidéo de démonstration avec la ligne de comptage (pointillés cyan, compteurs en bas à droite) et les visages pixellisés.*

## 4. Module 2 : lecture des tickets de caisse

### 4.1 Chaîne de traitement

1. **Prétraitement** : niveaux de gris, débruitage, redressement (transformée de
   Hough) ; **agrandissement** des petites images (moins de 250 000 pixels, jusqu'à ×4).
   La binarisation est désactivée : sur 12 photos réelles, elle faisait chuter le score
   de 0,57 à 0,39 (elle efface les caractères pâles des tickets thermiques).
2. **OCR** : Tesseract, français et anglais (arabe en option, voir 4.5), ligne par
   ligne avec les boîtes.
3. **Réparation des erreurs de lecture** : `O` lu à la place de `0`, décimales coupées
   (`12. 50`), mots-clés abîmés (`T0TAL`, `Tetel`).
4. **Règles d'extraction** : mots-clés de total classés du plus fiable au moins fiable,
   formats de date, codes postaux, enseignes connues, formes juridiques (`SARL`, `SDN BHD`).
5. **Classifieur de lignes** (appris sur SROIE) : filet de sécurité quand une règle ne
   trouve rien.
6. **Contrôles** : cohérence articles = total, ordre jour/mois déduit du ticket lui-même.

### 4.2 Le total prouvé par trois sources

Le total est le champ le plus important et le plus souvent abîmé. Trois sources
indépendantes sont comparées :

- la **ligne du total** (`TOTAL A PAYER 35,69`) ;
- le **paiement** : espèces données − monnaie rendue (`50,00 − 14,31 = 35,69`) ;
- la **somme des articles**.

Si les deux premières se contredisent, la somme des articles tranche ; une ligne de
sous-total (hors taxe) ne peut pas l'emporter ainsi ; sans arbitre, un paiement en
billets ronds (multiple de 5 €) est préféré. Si le total n'est pas prouvé sur une
petite image, l'image est **relue avec d'autres réglages** (agrandissement ×3 ou ×4,
contours renforcés, découpage différent) jusqu'à ce que la ligne du total et le
paiement concordent.

**Cas réel.** Un ticket Carrefour de 387 × 516 pixels, envoyé par WhatsApp : au départ
l'OCR ne lisait que 2 lignes et rien n'était extrait. Après ces améliorations, la fiche
est complète et juste : Carrefour, 13/12/2023, **35,69 €** (prouvé par 50,00 − 14,31),
TVA 1,61, espèces, EUR.

### 4.3 Dates abîmées

Sur une image compressée, l'OCR confond 0 avec 4, 6, 8 ou 9 (`67-12-2025`,
`23-92-2623`). Les années hors 1990-2099 sont refusées, puis une date invalide est
réparée en remplaçant au plus deux de ces chiffres. Si deux réparations sont possibles
(`13.21.2025` : mois 01 ou 11 ?), **rien n'est proposé plutôt qu'une date fausse**.
Une date impossible ne sert plus non plus à deviner l'ordre jour/mois.

### 4.4 Évaluation

**200 tickets réels SROIE** (jeu public, malaisien) :

| Champ | Exactitude |
| --- | --- |
| Date | 95 % |
| Total | 89 % |
| Société | 76 % |
| Adresse (mot pour mot) | 54 % |

**36 tickets français générés** (`backend/ocr_extraction/scripts/make_test_receipts.py`) :
12 tickets (6 enseignes, 3 formats de date, espèces ou carte) en trois qualités, avec
leur vérité. Ce sont de vraies images : rendu, inclinaison, flou, éclairage inégal,
JPEG.

| Qualité | Société | Date | Total | Paiement |
| --- | --- | --- | --- | --- |
| Scan net | 100 % | 100 % | 100 % | 100 % |
| Photo de téléphone | 100 % | 100 % | 100 % | 100 % |
| Image WhatsApp (340 px, JPEG 25) | 100 % | 83 % | 92 % | 100 % |

Sur les images WhatsApp, avant les améliorations : société 83 %, **date 17 %**, total 83 %.
Chaque modification a été vérifiée sur SROIE : une règle d'arbitrage qui faisait perdre
2 points sur le total a été corrigée jusqu'à retrouver 0,89.

![Exemple de fiche extraite](images/exemple_ocr.png)

*Figure 4 — Ticket généré (Marjane) et fiche extraite : société, date, total 27,60 €, paiement, articles.*

### 4.5 Tickets marocains : arabe et dirham

Beaucoup de tickets au Maroc mélangent l'arabe et le français, en dirhams. Ajouts :

- **langue** « Arabe + français » dans la page Tickets (`ara+fra+eng`) : le modèle arabe
  de Tesseract est téléchargé automatiquement la première fois (`models/tessdata`) ;
- **devise MAD** reconnue sous toutes ses formes : `MAD`, `DH`, `DHS`, `Dirhams`, `درهم`,
  `د.م` (mais pas « DH » au milieu d'un mot, comme `ADHESION`) ;
- mots-clés arabes du **total** (`المبلغ الإجمالي`, `المجموع`, `الإجمالي`), de la **TVA**
  (`الضريبة`, `ض.ق.م`) et du **paiement** (`نقدا` espèces, `بطاقة` carte) ;
- enseignes marocaines (Marjane, BIM, Carrefour Market, Label'Vie…).

Sept tests couvrent ces cas. Les scores sur SROIE et sur les tickets français générés
sont **inchangés** (vérifiés après la modification). La lecture de l'arabe imprimé reste
moins fiable que celle du français : c'est une option, pas le réglage par défaut.

## 5. Interface web

Une application **Streamlit** locale (http://localhost:8501), en cinq pages, avec un
**thème sombre et un thème clair** (elle suit le réglage du système ; choix manuel dans
le menu ⋮ > Settings) et une mise en page adaptée au **téléphone** :

- **Accueil** : bouton **« Démo en un clic »** (voir 5.4), présentation, chiffres clés,
  schéma des deux chaînes, aperçu en onglets (vidéo, fiche de ticket, trajectoires) ;
- **Clients** : webcam en direct, vidéo, photo ou démonstration ; tableau de bord
  (personnes distinctes, présence moyenne, maximum simultané, retours reconnus,
  **entrées, sorties et solde** à la ligne de comptage, présence par personne, courbe
  des personnes à l'écran, vidéo annotée, trajectoires, **zones chaudes**, exports CSV
  et MP4) ; options « ligne de comptage » et « flouter les visages » ;
- **Tickets** : dépôt d'une image ou d'un PDF, en français, anglais ou arabe ; total en
  grand au format français, badge de cohérence (« Ticket cohérent » ou « Total
  prouvé »), une tuile par champ avec barre de confiance et ligne source, articles,
  texte lu, export JSON. L'adresse à ouvrir depuis un **téléphone** sur le même Wi-Fi
  est affichée : le bouton d'envoi y propose directement l'appareil photo ;
- **Bilan** : les deux modules réunis et l'historique (voir 5.2 et 5.3) ;
- **Résultats** : toutes les mesures ci-dessus et les limites.

![Page d'accueil](images/ecrans/accueil.jpg)

*Figure 5 — Page d'accueil : logo, chiffres clés mesurés, les deux chaînes de traitement, l'aperçu en onglets et le bloc du projet académique (EMSI, encadrement, auteurs).*

![Page Clients](images/ecrans/clients.jpg)

*Figure 6 — Page Clients : choix de la source (webcam, vidéo, photo, démonstration) et réglages avancés.*

![Page Tickets](images/ecrans/tickets.jpg)

*Figure 7 — Page Tickets : dépôt d'une image ou d'un PDF.*

![Page Résultats](images/ecrans/resultats.jpg)

*Figure 8 — Page Résultats : mesures sur données réelles (suivi, ablation, OCR).*

### 5.1 Zones chaudes

Chaque image où un visage numéroté est vu dépose une tache de chaleur à la position de
son centre, de la taille du visage ; la carte est lissée puis posée sur la première image
de la scène. L'image est aussi découpée en 3 × 3 zones : pour chacune, la part du temps
de présence et le nombre de personnes passées (`<det>_<trk>_heatmap.png` et `_zones.csv`).
Le commerçant voit où les clients s'arrêtent, donc où placer les promotions. Les
fragments en période d'essai (fausses détections) ne comptent pas. Sur la vidéo de
démonstration, la personne restée à gauche occupe 62 % du temps, celle qui passe à
droite 38 %.

![Zones chaudes](images/zones_chaudes.jpg)

*Figure 9 — Zones chaudes sur la vidéo de démonstration : 62 % du temps à gauche, 38 % à droite.*

### 5.2 Bilan du point de vente

C'est ce qui relie les deux modules. Le nombre de clients vient de la dernière analyse,
les montants des tickets lus (un par un ou plusieurs à la fois). L'interface calcule :

- **taux de conversion** = tickets ÷ clients : la part des visiteurs qui achètent ;
- **panier moyen** = chiffre d'affaires ÷ tickets dont le total est lisible ;
- chiffre d'affaires, TVA, totaux vérifiés, répartition des moyens de paiement.

Un ticket sans total compte comme un achat, mais pas dans le chiffre d'affaires, et il
est signalé. Une conversion supérieure à 100 % est signalée aussi (clients non vus par la
caméra, ou tickets d'une autre période). L'exemple intégré (12 tickets de test, 30
clients) donne une conversion de 40 %.

### 5.3 Historique et affluence par heure

Un bilan d'un seul moment ne suffit pas : le commerçant veut comparer ses journées.
Chaque analyse de la page Clients et chaque ticket lu sont donc enregistrés dans une
base **SQLite** locale (`frontend/history.py`, fichier `frontend/data/historique.sqlite`,
non versionné), en trois tables :

| Table | Une ligne par… | Contenu |
| --- | --- | --- |
| `analyses` | analyse vidéo | date, source, clients, présence moyenne, entrées, sorties |
| `visits` | personne d'une analyse | **heure d'arrivée** (début de l'analyse + instant d'apparition), présence |
| `tickets` | ticket lu | société, date, total, TVA, paiement, devise, total vérifié |

La page Bilan en tire un **bilan par jour** (clients, entrées, tickets, chiffre
d'affaires, conversion, panier moyen), l'**affluence par heure** (arrivées de clients
heure par heure, tous jours confondus) et l'**heure de pointe**. Tout s'exporte en un
classeur **Excel** (bilan par jour, analyses, visiteurs, tickets) ; un bouton efface
l'historique. Un même ticket lu deux fois le même jour n'est compté qu'une fois. Aucune
image ni empreinte de visage n'est enregistrée : seulement des nombres et des heures.

### 5.4 Démo en un clic

Pour une soutenance ou un premier essai, le bouton **« Démo en un clic »** de l'accueil
enchaîne tout, sans aucune manipulation (environ une minute) :

1. analyse **réelle** de la vidéo de démonstration (deux visages publics d'OpenCV), avec
   la ligne de comptage : 2 clients, 2 entrées, 1 sortie ;
2. lecture **réelle** des 12 tickets de test par l'OCR ;
3. une **semaine simulée** (affluence avec pointes à midi et en fin d'après-midi,
   ventes tirées parmi les 12 tickets) dans une base à part (`demo.sqlite`), pour
   montrer l'historique et l'affluence par heure ;
4. ouverture de la page Bilan : 30 clients du jour (les 2 de la vidéo + 28 simulés),
   12 tickets, conversion 40 %, panier moyen, historique, vidéo analysée.

Un bandeau « Mode démonstration » le signale et le bouton « Quitter la démo » revient
au vrai historique, qui n'est jamais mélangé aux données simulées.

![Bilan après la démo en un clic](images/ecrans/bilan_demo.jpg)

*Figure 11 — Page Bilan après « Démo en un clic » : conversion 40 %, panier moyen, tickets lus, vidéo analysée (2 entrées, 1 sortie), historique de la semaine et affluence par heure (pointe 17 h – 18 h).*

![Page Bilan](images/ecrans/bilan.jpg)

*Figure 10 — Page Bilan : nombre de clients, dépôt de plusieurs tickets, bouton « Exemple ».*

## 6. Qualité logicielle

- **178 tests automatiques** : métriques MOT calculées à la main, garde d'identité,
  petits visages, photo de deux personnes, ligne de comptage (sens, tremblement,
  fragments), floutage, règles OCR (dates abîmées, total arbitré, enseigne mal lue,
  dirham et arabe), lecture de bout en bout de tickets générés, chargement de chaque
  page de l'interface, clic réel sur « Lancer l'analyse », sur l'exemple du bilan et
  sur « Démo en un clic », zones chaudes, conversion, panier moyen, historique SQLite
  et export Excel.
- **Intégration continue** GitHub Actions : vérification du style (ruff) et tests à
  chaque push, sur Linux avec Tesseract ; l'image Docker y est aussi construite, puis
  l'interface et le suivi sont lancés dans le conteneur.
- **Docker** : `docker build -t projet-vision .` puis `docker run -p 8501:8501 projet-vision`
  (Tesseract, Poppler et modèles inclus), vérifié à chaque push par l'intégration continue.
- **Licence MIT**, README détaillé par application, configuration YAML commentée.
- **Vidéos de démonstration** reproductibles : `python scripts/make_demo_videos.py`
  (MP4 H.264, lisibles par PowerPoint).

## 7. Vie privée et éthique

- Tout le calcul est local ; rien n'est envoyé sur Internet.
- Les empreintes de visage restent en mémoire pendant l'analyse et ne sont jamais
  enregistrées ; aucune vidéo n'est sauvegardée par défaut.
- Les visages peuvent être **floutés** dans tout ce qui est exporté (vidéo, GIF, images).
- L'historique ne contient que des nombres et des heures, jamais d'image ni d'empreinte.
- Les vidéos annotées de l'évaluation montrent de vraies personnes : elles ne sont pas
  publiées. La démonstration publique utilise les images d'exemple d'OpenCV.
- Un déploiement réel en magasin demanderait d'informer les clients et de respecter le
  RGPD (l'empreinte de visage est une donnée biométrique, article 9).

## 8. Limites

- Un visage de profil ou très lointain peut recevoir un nouveau numéro.
- L'évaluation du suivi repose sur deux vidéos annotées : il en faudrait davantage, avec
  des volontaires consentants, pour des chiffres plus solides.
- L'OCR ne lit que le texte **imprimé** ; l'arabe est en option et moins fiable que le
  français ; l'écriture manuscrite n'est pas lue.
- La ligne de comptage ne voit que les visages : un client de dos qui la franchit n'est
  pas compté ; le floutage ne couvre que les visages détectés.
- Une image très compressée perd parfois un chiffre que rien ne permet de retrouver
  (`23,58` lu pour 23,50).
- L'adresse exacte mot pour mot reste difficile (54 %) : une seule lettre mal lue suffit
  à la rater.

## 9. Perspectives

Réalisé depuis la première version : affluence par heure, entrées et sorties, historique
SQLite avec export Excel, floutage, tickets marocains, démo en un clic, thème clair et
téléphone. Pistes suivantes :

- **Comptage par silhouette** (détection de personnes) pour les clients de dos, à la
  ligne de comptage notamment.
- **Plus de vidéos annotées** et comparaison avec un suivi de référence (ByteTrack).
- **Jeu de tickets marocains réels annotés** pour mesurer la lecture de l'arabe.
- **Plusieurs caméras** (entrée, caisse) réunies dans le même historique.

## 10. Reproduire les résultats

```bash
# Installation (voir README) puis, depuis la racine :
streamlit run frontend/streamlit_app.py                        # interface
cd backend/face_tracking && python -m pytest -q                   # 75 tests
cd backend/ocr_extraction && python -m pytest -q                  # 86 tests
python -m pytest -q frontend                                      # 17 tests
python backend/ocr_extraction/scripts/score_rules.py              # SROIE (texte officiel)
python backend/ocr_extraction/scripts/score_test_receipts.py      # tickets français générés
python scripts/make_demo_videos.py --out ../Videos_soutenance
```
