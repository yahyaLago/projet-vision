<p align="center"><img src="frontend/assets/logo_icone.png" alt="Logo Projet Vision" height="110"></p>

# Projet Vision par ordinateur

[![tests](https://github.com/yahyaLago/projet-vision/actions/workflows/tests.yml/badge.svg)](https://github.com/yahyaLago/projet-vision/actions/workflows/tests.yml)

**Réalisé par :** Yahya Baid · Wenn Bouka · Ahmed Raoui (2026)  
**Encadrement :** Houda Orchi · École Marocaine des Sciences de l'Ingénieur (EMSI)

**Cas d'usage : l'analyse d'un point de vente.** Une caméra au comptoir **compte les
clients** distincts et mesure leur **temps de présence** ; les **tickets de caisse** sont
lus automatiquement (société, date, total, TVA, articles). Le tout sur un simple PC,
sans carte graphique, et sans qu'aucune image ne quitte la machine.

Ce dépôt regroupe **deux applications de vision par ordinateur**, écrites en Python,
qui tournent entièrement sur **CPU** (aucune carte graphique nécessaire), et une
**interface web** qui permet de les utiliser sans ligne de commande.

![Démonstration du suivi de visages](docs/images/demo_suivi.gif)

| Dossier | Ce que fait l'application | Entrée | Sortie |
| --- | --- | --- | --- |
| [`backend/face_tracking/`](backend/face_tracking/) | **Détecte et suit les visages** dans une vidéo. Chaque visage garde le même numéro (ID) d'une image à l'autre, même après un croisement ou une disparition, et les personnes distinctes sont comptées. | Webcam, fichier vidéo, dossier d'images ou séquence de démonstration | Fenêtre en direct, vidéo annotée `.mp4`, trajectoires `.csv`, résumé par personne `.csv`, graphique `.png` |
| [`backend/ocr_extraction/`](backend/ocr_extraction/) | **Lit un reçu ou une facture** (photo ou PDF) et en extrait les informations utiles : société, date, adresse, total, n° de facture, TVA, moyen de paiement, devise, articles. | Image, PDF, texte `.txt` ou dossier | Une fiche `.json` par document et un récapitulatif `summary.csv` |
| [`frontend/`](frontend/) | **Interface web** (Streamlit) qui regroupe les deux applications dans le navigateur. | Fichiers déposés, photo webcam | Résultats affichés et téléchargeables |

Les deux applications sont **indépendantes** : on peut utiliser l'une sans l'autre.

---


> **Soutenance :** rapport détaillé en [PDF](docs/Rapport_projet_vision.pdf), [Word](docs/Rapport_projet_vision.docx) ou [Markdown](docs/RAPPORT.md) · [guide fichier par fichier](docs/GUIDE_DU_PROJET.md) · [diaporama PowerPoint](docs/soutenance/soutenance_projet_vision.pptx) · [vidéo de démonstration](docs/videos/demo_suivi.mp4)

## Sommaire

1. [Démarrage rapide](#démarrage-rapide)
2. [Application 1 : détection et suivi de visages](#application-1--détection-et-suivi-de-visages)
3. [Application 2 : extraction d'informations par OCR](#application-2--extraction-dinformations-par-ocr)
4. [Interface web](#interface-web)
5. [Installation pas à pas](#installation-pas-à-pas)
6. [Lancer les applications en ligne de commande](#lancer-les-applications-en-ligne-de-commande)
7. [Tests et intégration continue](#tests-et-intégration-continue)
8. [Organisation du code](#organisation-du-code)
9. [Résultats principaux](#résultats-principaux)
10. [Limites connues](#limites-connues)
11. [Vie privée et données personnelles](#vie-privée-et-données-personnelles)
12. [Problèmes fréquents](#problèmes-fréquents)
13. [Licence](#licence)

---

## Démarrage rapide

```bash
git clone https://github.com/yahyaLago/projet-vision.git
cd projet-vision
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt   # les deux applications + l'interface web
streamlit run frontend/streamlit_app.py
```

Le navigateur s'ouvre sur <http://localhost:8501>. Pour l'OCR, il faut aussi
installer Tesseract (voir [étape 4](#4-ocr-uniquement-installer-tesseract-et-poppler)).

---

## Application 1 : détection et suivi de visages

### Le problème

Dans une vidéo, il ne suffit pas de trouver les visages sur chaque image :
il faut savoir **que le visage de l'image 10 est le même que celui de l'image 11**.
C'est ce qui permet de compter les personnes, de reconstruire leur trajet,
ou de suivre quelqu'un qui bouge. Le cas difficile : **deux visages qui se croisent**,
ou un visage qui disparaît puis revient.

### Comment ça marche

```mermaid
flowchart LR
  src["Vidéo / webcam / images"] --> pre["1. Prétraitement"]
  pre --> det["2. Détection"]
  det --> assoc["3. Association"]
  assoc --> reid["4. Doublons et<br/>ré-identification"]
  reid --> trk["5. Suivi + Kalman"]
  trk --> out["6. Sorties"]
```

1. **Prétraitement** : correction optionnelle de l'éclairage (niveaux de gris,
   égalisation d'histogramme, CLAHE).
2. **Détection** : on cherche où sont les visages. Trois détecteurs au choix :
   - **YuNet** (`--detector yunet`, conseillé) : petit réseau de neurones récent (2023),
     le plus rapide (~13 ms par image) et le plus robuste, y compris dans le noir ;
   - **Haar** (`--detector haar`) : méthode classique de Viola-Jones, rapide (~20 ms),
     efficace sur des visages de face bien éclairés ;
   - **DNN** (`--detector dnn`) : réseau SSD ResNet-10, plus lent (~120 ms).

   La détection coûte cher : elle est lancée **toutes les 15 images**, et aussi
   **plus tôt si besoin** (un visage vient d'être perdu, ou aucun visage n'est suivi).
3. **Association** : chaque visage détecté est rattaché à la piste qui lui correspond
   le mieux, avec l'**algorithme hongrois**. Le coût combine le recouvrement des
   rectangles (**IoU**) et la **ressemblance des couleurs** du visage.
4. **Doublons et ré-identification** :
   - deux pistes qui suivent le même visage (cas typique après un croisement) :
     la piste en trop est retirée ;
   - un visage qui (ré)apparaît est comparé aux pistes perdues récemment : s'il leur
     ressemble, il **reprend son ancien numéro** au lieu d'en recevoir un nouveau.
     Avec YuNet, la ressemblance est jugée par une **empreinte du visage (SFace)**,
     qui résiste à l'éclairage ; sur un test réel à la webcam, le nombre de personnes
     comptées est passé de 6 (faux) à 2 (juste) ;
   - une piste dont le cadre a **glissé** à côté du visage (tracker qui dérive sur
     webcam) récupère la détection proche et ressemblante, au lieu qu'un nouveau
     numéro soit créé ;
   - un **nouveau visage est « à l'essai »** (affiché « ID ? ») pendant 30 images :
     une fausse détection ou un visage mal vu ne reçoit pas de numéro ;
   - le numéro affiché est un **numéro de personne** (1, 2, 3… sans trou). Si une
     personne revient et que son empreinte ressemble à celle d'une personne partie
     (jamais vues ensemble), elle **reprend son ancien numéro** (recollage).
5. **Suivi** : entre deux détections, chaque visage est suivi par un **tracker** OpenCV,
   **KCF** (rapide) ou **CSRT** (précis, ~4× plus lent). Un **filtre de Kalman**
   estime en plus la vitesse de chaque visage : si le tracker perd le visage (caché),
   la position continue d'être prédite (cadre **en pointillés** à l'écran).
6. **Sorties** : rectangles et numéros dessinés, vitesse (FPS) et **nombre de personnes**
   affichés ; avec `--save`, vidéo annotée, CSV des positions, **résumé par personne**
   (première/dernière apparition) et graphique des trajectoires. Le journal indique
   le **temps passé dans chaque étape**.
7. **Diagnostic** : si aucun visage n'est trouvé pendant un moment, le journal dit
   **pourquoi** (image trop sombre, surexposée, visage vu mais pas assez sûr, ou
   personne dans le champ) et donne un conseil.

### Ce que l'on obtient

- `outputs/<detecteur>_<tracker>.mp4` : la vidéo avec les rectangles et les ID ;
- `outputs/<detecteur>_<tracker>_trajectories.csv` : une ligne par visage et par image ;
- `outputs/<detecteur>_<tracker>_people.csv` : une ligne par personne (apparition, disparition, durée, comptée ou non) ;
- `outputs/<detecteur>_<tracker>_heatmap.png` et `_zones.csv` : **zones chaudes**, part du temps de présence et nombre de personnes pour chacune des 9 zones de l'image ;
- `outputs/<detecteur>_<tracker>_trajectories.png` : le trajet du centre de chaque visage.

Sur la séquence de démonstration, où deux visages se croisent, les deux visages
gardent **leurs deux numéros** du début à la fin (avant ces améliorations : 3 numéros
pour 2 personnes) :

![Trajectoires](docs/images/trajectoires.png)

Détails, réglages et résultats complets : [`backend/face_tracking/README.md`](backend/face_tracking/README.md).

---

## Application 2 : extraction d'informations par OCR

### Le problème

Une photo de ticket contient du texte, mais un ordinateur ne « sait » pas où se
trouvent la date ou le total. Le but est de transformer l'image en **fiche structurée** :

![Exemple sur un reçu réel](docs/images/exemple_ocr.png)

### Comment ça marche

```mermaid
flowchart LR
  doc["Image ou PDF"] --> pdf["PDF → images"]
  pdf --> pre["Nettoyage"]
  pre --> ocr["Lecture du texte<br/>Tesseract ou EasyOCR"]
  ocr --> rules["Règles"]
  ocr --> ml["Classifieur"]
  rules --> hybrid["Hybride"]
  ml --> hybrid
  hybrid --> json["JSON + CSV"]
```

1. **Conversion** : un PDF est transformé en images (Poppler).
2. **Nettoyage** : niveaux de gris, débruitage, **redressement** d'un ticket photographié
   de travers. (La binarisation est désactivée par défaut : sur de vrais tickets, elle
   efface l'encre pâle — voir les résultats.)
3. **OCR** : deux moteurs au choix (`--engine`) :
   - **Tesseract** (défaut) : rapide et léger ;
   - **EasyOCR** (optionnel) : réseau de neurones, alternative à essayer sur des photos de
     téléphone. Sur les scans de tickets testés, il est **moins bon** (0,50 contre 0,60) et
     4 fois plus lent que Tesseract.
4. **Extraction** : trois stratégies (`--mode`) :
   - **`rules`** : des règles reconnaissent les formes connues (mots-clés de total,
     dates, codes postaux, formes juridiques `SDN BHD`/`SARL`…) ;
   - **`ml`** : un classifieur (TF-IDF + régression logistique) devine le rôle de chaque ligne ;
   - **`hybrid`** (conseillé) : la règle d'abord, le classifieur en secours.
5. **Champs complémentaires** : TVA, moyen de paiement, devise, liste des articles
   (nom lu sur la ligne du dessus quand la caisse n'imprime qu'un code produit).
   Avant l'extraction, les **erreurs de lecture typiques** sont réparées
   (`Tota] 30. 00` → `Total 30.00`).
6. **Dates ambiguës** : `04/05/2024` est lu jour/mois ou mois/jour **selon le ticket**
   (autre date non ambiguë, devise `$` ou `€`, mots `TVA`/`GST`…). La raison est écrite dans le JSON.
7. **Contrôle de cohérence** : articles + remises (+ taxe) doivent redonner le total.
   Si c'est le cas, le total est confirmé ; sinon le ticket est signalé « à vérifier ».

Détails, format du JSON et résultats : [`backend/ocr_extraction/README.md`](backend/ocr_extraction/README.md).

---

## Interface web

```bash
streamlit run frontend/streamlit_app.py
```

Cinq pages, choisies dans la barre en haut. Thèmes **sombre et clair** (l'interface suit
le réglage du système ; choix manuel dans ⋮ > Settings), définis dans
`.streamlit/config.toml`. La mise en page s'adapte au **téléphone**.

| Page | Ce qu'on peut faire |
| --- | --- |
| **Accueil** | Bouton **Démo en un clic** : analyse la vidéo de démonstration (entrées, sorties), lit les 12 tickets de test, crée une semaine d'historique d'exemple (base à part) et ouvre le Bilan complet. Présentation du projet, chiffres clés mesurés, schéma des deux chaînes de traitement, aperçus. |
| **Clients** | Choisir la source : **webcam en direct** (une fenêtre s'ouvre sur le PC, `q` pour arrêter), vidéo envoyée, séquence de démo ou photo. Réglages : détecteur, tracker, fréquence de détection, **taille minimale d'un visage** (ignorer le fond d'une salle). Résultat, un **tableau de bord** : personnes distinctes, **présence moyenne**, maximum de personnes en même temps, retours reconnus ; **présence par personne** (arrivée, départ, durée, nombre de passages) ; **courbe des personnes à l'écran** seconde par seconde ; aperçu animé, trajectoires, **zones chaudes** (carte de chaleur et classement des 9 zones de l'image : où les clients restent le plus), temps de calcul, téléchargement de la vidéo et des CSV. Encadré « Ligne de comptage et vie privée » : **entrées et sorties** à une ligne virtuelle (position, orientation, sens réglables ; KPI Entrées, Sorties, Solde ; export `_passages.csv`) et **floutage des visages** dans la vidéo exportée. |
| **Tickets** | Déposer une image ou un PDF (méthode, moteur OCR et **langue** — français/anglais ou **arabe + français** pour les tickets marocains en dirhams — dans « Réglages avancés » ; l'adresse à ouvrir depuis un **téléphone** sur le même Wi-Fi est affichée). Résultat : le **total** en grand, un badge de cohérence (articles = total), une tuile par champ avec une **barre de confiance** (vert, orange, rouge) et la ligne source, la liste des articles, le texte lu, et le JSON à télécharger. |
| **Bilan** | Les deux outils réunis : le nombre de **clients** (rempli par la dernière analyse de la page Clients) et les **tickets** (lus dans la page Tickets, ou plusieurs déposés d'un coup) donnent le **taux de conversion** (tickets ÷ clients), le **panier moyen**, le chiffre d'affaires, la TVA, le nombre de totaux vérifiés et la répartition des moyens de paiement. Bouton « Exemple » : 12 tickets de test et 30 clients. Le calcul est dans [frontend/store_metrics.py](frontend/store_metrics.py). **Historique** SQLite ([frontend/history.py](frontend/history.py)) : chaque analyse et chaque ticket y sont ajoutés ; bilan par jour, **affluence par heure**, heure de pointe, **export Excel**. |
| **Résultats** | Mesures sur données réelles : IDF1/MOTA du suivi, apport de chaque composant (barres), exactitude de l'OCR par champ sur SROIE, limites et vie privée. |

![Interface](docs/images/interface.png)

L'interface appelle le `main.py` de chaque application dans un sous-processus : les deux
applications ont chacune un paquet `src`, qui entreraient en collision dans un même
processus Python. Chaque application reste ainsi utilisable seule, en ligne de commande.

---

## Installation pas à pas

> **Le plus simple : Docker.** Tout est installé dans l'image (Python, Tesseract,
> Poppler, modèles) :
>
> ```bash
> docker build -t projet-vision .
> docker run -p 8501:8501 projet-vision        # interface web sur http://localhost:8501
> ```
>
> La webcam n'est pas accessible depuis un conteneur sous Windows et macOS : pour le
> suivi en direct, suivez l'installation ci-dessous.

### 1. Prérequis

- **Python 3.10 ou plus récent** (testé avec Python 3.11 et 3.13) ;
- **Git** pour cloner le dépôt ;
- pour l'OCR uniquement : **Tesseract** et **Poppler** (étape 4).

### 2. Récupérer le projet

```bash
git clone https://github.com/yahyaLago/projet-vision.git
cd projet-vision
```

### 3. Créer l'environnement Python et installer les dépendances

Un seul environnement virtuel, à la racine, suffit pour tout le projet.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` (racine) installe les dépendances des deux applications et de
l'interface. On peut aussi n'installer qu'une application :
`pip install -r backend/face_tracking/requirements.txt`.

> ⚠️ **OpenCV** : il faut `opencv-contrib-python` **en version 4.x** (c'est ce que
> demandent les `requirements.txt`). `opencv-python` seul, `opencv-python-headless`,
> ou OpenCV 5 ne contiennent pas les trackers KCF et CSRT. Si l'un d'eux est installé :
> `pip uninstall opencv-python opencv-python-headless` puis réinstallez les dépendances.

### 4. (OCR uniquement) Installer Tesseract et Poppler

Ce sont des programmes externes, ils ne s'installent pas avec `pip`.

**Windows** — le plus simple, avec `winget` :

```powershell
winget install --id UB-Mannheim.TesseractOCR -e --source winget
winget install --id oschwartz10612.Poppler -e --source winget
```

Le programme les trouve tout seul après installation, même sans modifier le `PATH`.
La langue française de Tesseract, souvent absente de l'installateur, est
**téléchargée automatiquement** au premier lancement (dans `backend/ocr_extraction/models/tessdata`,
sans droits administrateur).

**Linux**

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra poppler-utils
```

### 5. (Optionnel) Moteur OCR EasyOCR

> ⚠️ **Ne faites pas `pip install easyocr` tout court** : il installe
> `opencv-python-headless`, qui écrase la version d'OpenCV du suivi de visages.

```bash
pip install --no-deps easyocr
pip install -r backend/ocr_extraction/requirements-easyocr.txt
```

### 6. (Optionnel) Reçus réels pour l'évaluation OCR

```bash
cd backend/ocr_extraction
python scripts/download_sroie.py --count 100
python scripts/download_sroie.py --count 100 --start 100
```

### 7. Modèles du suivi de visages

Les poids de YuNet (~230 Ko) et du SSD (~10 Mo) se téléchargent au premier usage,
ou à la main : `cd backend/face_tracking` puis `python main.py --download-models`.

---

## Lancer les applications en ligne de commande

> Les commandes se lancent **depuis le dossier de l'application** (`cd backend/face_tracking`
> ou `cd backend/ocr_extraction`), avec l'environnement virtuel activé.

### Suivi de visages

```bash
cd backend/face_tracking

# Webcam en direct (fenêtre ouverte, touche « q » pour quitter)
python main.py --source 0 --detector yunet --tracker kcf

# Démo sans caméra : deux visages qui se croisent, résultats dans outputs/
python main.py --source synthetic --detector haar --tracker kcf --save

# Un fichier vidéo, sans fenêtre, avec enregistrement
python main.py --source ma_video.mp4 --detector yunet --save --no-display

# Banc d'essai : compare les 6 combinaisons détecteur × tracker
python main.py --evaluate
```

| Option | Rôle | Valeurs |
| --- | --- | --- |
| `--source` | D'où viennent les images | `synthetic`, `0` (webcam), chemin d'une vidéo ou d'un dossier |
| `--detector` | Détecteur de visages | `yunet` (conseillé), `haar`, `dnn` |
| `--tracker` | Tracker entre deux détections | `kcf` (rapide) ou `csrt` (précis) |
| `--redetect-every N` | Détection toutes les N images (au plus tard) | entier, 15 par défaut |
| `--display` / `--no-display` | Ouvrir ou non la fenêtre | ouverte par défaut |
| `--save` | Enregistrer vidéo, CSV et graphiques dans `outputs/` | — |
| `--max-frames N` | S'arrêter après N images | entier, `0` = pas de limite |
| `--evaluate` | Banc d'essai comparatif | — |
| `--download-models` | Télécharger les poids YuNet, SFace et SSD | — |
| `--config` | Autre fichier de configuration | chemin d'un `.yaml` |

Tous les réglages (Kalman, apparence, ré-identification, détection adaptative,
comptage…) sont commentés dans [`backend/face_tracking/config/config.yaml`](backend/face_tracking/config/config.yaml).

### Extraction OCR

```bash
cd backend/ocr_extraction

python main.py --input recu.jpg --mode hybrid --output outputs/run
python main.py --input factures/ --mode rules --output outputs/lot
python main.py --input document.pdf
python main.py --input photo_telephone.jpg --engine easyocr
python main.py --evaluate
```

| Option | Rôle | Valeurs |
| --- | --- | --- |
| `--input` | Document(s) à traiter | image, PDF, `.txt` ou dossier |
| `--mode` | Stratégie d'extraction | `hybrid` (conseillé), `rules`, `ml` |
| `--engine` | Moteur OCR | `tesseract` (défaut) ou `easyocr` |
| `--output` | Dossier des JSON et du CSV | `outputs/predictions` par défaut |
| `--dpi` | Résolution de conversion des PDF | 150 par défaut |
| `--deskew` / `--no-deskew` | Redressement | activé par défaut |
| `--evaluate` | Banc d'essai comparatif | — |
| `--config` | Autre fichier de configuration | chemin d'un `.yaml` |

---

## Tests et intégration continue

```bash
cd backend/face_tracking  && pytest && ruff check src main.py tests
cd ../ocr_extraction && pytest && ruff check src main.py tests scripts
cd ../.. && pytest frontend               # interface web et calcul du bilan
```

À chaque `git push`, **GitHub Actions** ([`.github/workflows/tests.yml`](.github/workflows/tests.yml))
installe le projet sur Linux avec Python 3.11 et 3.13, installe Tesseract et Poppler,
puis lance `ruff` et `pytest` sur les deux applications et vérifie que l'interface
web se charge. Le badge en haut de cette
page indique si la dernière version passe les tests ; le détail est dans l'onglet
**Actions** du dépôt.

---

## Organisation du code

```text
projet-vision/
├── README.md                    ← ce fichier
├── requirements.txt             ← installe tout le projet
├── .github/workflows/tests.yml  ← tests automatiques sur GitHub
├── Dockerfile                   ← tout le projet dans une image
├── docs/                        ← rapport, guide, diaporama, images, vidéo
├── scripts/make_demo_videos.py  ← vidéos de soutenance
├── frontend/                    ← FRONT-END : interface web, aucun calcul de vision
│   ├── streamlit_app.py         ← les 5 pages
│   ├── store_metrics.py         ← bilan : conversion, panier moyen
│   └── test_*.py                ← tests de l'interface
└── backend/                     ← BACK-END : les deux moteurs, utilisables seuls
    ├── face_tracking/           ← moteur 1 : suivi de visages
    │   ├── main.py                  ← point d'entrée en ligne de commande
    │   ├── config/config.yaml       ← TOUS les réglages, commentés
    │   ├── src/
    │   │   ├── data_loader.py       ← webcam / vidéo / images / séquence synthétique
    │   │   ├── preprocessing.py     ← correction d'éclairage
    │   │   ├── detection.py         ← détecteurs Haar, DNN et YuNet
    │   │   ├── tracking.py          ← pistes, KCF/CSRT, Kalman, apparence, ré-identification
    │   │   ├── face_embedding.py    ← empreinte de visage SFace (ré-identification)
    │   │   ├── diagnostics.py       ← explique les images sans visage
    │   │   ├── inference.py         ← boucle principale, chronométrage, comptage, exports
    │   │   ├── evaluation.py        ← précision, rappel, F1, IoU, changements d'ID
    │   │   └── utils.py             ← rectangles, IoU, configuration, journalisation
    │   ├── tests/                   ← tests pytest
    │   └── notebooks/demo.ipynb     ← démonstration pas à pas
    └── ocr_extraction/          ← application 2 : OCR de reçus et factures
        ├── main.py
        ├── config/config.yaml
        ├── requirements-easyocr.txt ← dépendances du moteur EasyOCR (optionnel)
        ├── scripts/
        │   ├── download_sroie.py    ← télécharge des reçus réels
        │   ├── score_rules.py       ← mesure rapide des règles
        │   ├── compare_engines.py   ← Tesseract contre EasyOCR
        │   └── check_consistency.py ← mesure le contrôle articles + remises = total
        ├── src/
        │   ├── data_loader.py       ← jeu SROIE, corpus synthétique, images et PDF
        │   ├── preprocessing.py     ← PDF → image, binarisation, redressement
        │   ├── ocr.py               ← moteurs Tesseract et EasyOCR
        │   ├── extraction_rules.py  ← règles, réparation OCR, dates, TVA, paiement, articles, cohérence
        │   ├── line_classifier.py   ← classifieur de lignes
        │   ├── extractor.py         ← modes rules / ml / hybrid
        │   ├── evaluation.py        ← exact match, F1, CER/WER, ablation
        │   └── utils.py             ← structures, Tesseract/Poppler, langues
        ├── tests/
        └── notebooks/demo.ipynb
```

**Règle commune** : aucun seuil ni chemin n'est écrit en dur dans le code. Tout se règle
dans le `config/config.yaml` de chaque application.

**Non versionné** (`.gitignore`) : l'environnement `.venv`, les poids des modèles, les
langues Tesseract téléchargées, les vidéos, les sorties générées et les jeux de données.

---

## Résultats principaux

### Suivi de visages (séquence synthétique, 50 images 320×240, CPU)

| Détecteur | Tracker | Succès du suivi | Changements d'ID | Détection | Vitesse |
| --- | --- | --- | --- | --- | --- |
| Haar | KCF | 0,82 | 0 | 23 ms | 18 img/s |
| Haar | CSRT | 0,81 | 4 | 25 ms | 5 img/s |
| DNN | KCF | 0,72 | 2 | 127 ms | 15 img/s |
| DNN | CSRT | 0,83 | 4 | 118 ms | 6 img/s |
| **YuNet** | **KCF** | **0,83** | **0** | **13 ms** | **24 img/s** |
| YuNet | CSRT | 0,81 | 0 | 11 ms | 7 img/s |

- **YuNet + KCF** est la meilleure combinaison : la plus rapide, aucun changement d'ID,
  et un F1 de 0,96 sur la séquence assombrie (contre 0,40 pour le SSD).
- Le Kalman, l'apparence et la ré-identification ont fait tomber les changements d'ID
  de 1 à **0** avec Haar+KCF et de 5–6 à 4 avec CSRT (DNN+KCF : de 1 à 2).

### OCR (reçus réels SROIE, 60 reçus de test)

| Mode | Société | Date | Adresse | Total | Global |
| --- | --- | --- | --- | --- | --- |
| Règles | 0,72 | 0,97 | 0,62 | 0,80 | 0,78 |
| Classifieur | 0,65 | 0,97 | 0,60 | 0,83 | 0,76 |
| **Hybride** | **0,75** | **0,97** | **0,63** | 0,82 | **0,79** |

- Avant les améliorations, les règles atteignaient **0,52** sur des reçus réels jamais
  vus (adresse 0,01, total 0,59) ; elles atteignent **0,77** après, avec le même gain
  sur le lot de réglage et sur le lot de validation.
- Sur les photos réelles, **la binarisation faisait perdre un tiers des champs**
  (F1 0,57 → 0,39) : elle est désormais désactivée par défaut.
- Chaîne complète photo → OCR → champs, sur 10 reçus : **Tesseract 0,60** (6 s par reçu)
  contre EasyOCR 0,50 (25 s). La réparation des erreurs de lecture a fait passer le
  total d'EasyOCR de 0,50 à 0,80. L'écart avec 0,79 est le coût des erreurs de lecture.
- **Contrôle de cohérence** (articles + remises = total) : il confirme 54 % des tickets,
  et sur ces tickets confirmés le total est juste à **94 %**.
- L'ancien score de 1,00 venait d'un corpus synthétique et n'était pas représentatif.

*Mesures du 18/12/2026, CPU. Pour les reproduire : `python main.py --evaluate` dans
chaque dossier (après `scripts/download_sroie.py` pour l'OCR).*

---

## Limites connues

**Suivi de visages**
- Avec Haar ou le SSD, la ré-identification compare des **couleurs**, peu fiables sur
  une vraie webcam. Avec YuNet, l'empreinte SFace est bien plus sûre : 7 sessions
  webcam rejouées sur 9 donnent le bon compte. Les deux autres comptent 1 à 2
  personnes de trop (visages coupés par le bord, de profil) : le seuil a été choisi
  pour qu'une personne ne **vole jamais** le numéro d'une autre, quitte à compter un
  doublon (détails dans `backend/face_tracking/README.md`).
- **KCF ne gère pas le changement de taille** : la détection adaptative rattrape un visage
  qui s'approche, mais seulement une fois que le tracker a décroché.
- La séquence synthétique ne remplace pas une vraie vidéo (profils, coupures, foule).

**OCR**
- Les règles sont réglées sur des tickets malaisiens (SROIE), français et anglais.
  Un autre pays demande d'ajouter ses mots-clés dans `config.yaml`.
- TVA, moyen de paiement et devise ne sont pas annotés dans SROIE : ils sont extraits
  mais **pas évalués**. Les articles ne le sont qu'indirectement, par le contrôle de
  cohérence (54 % des tickets confirmés).
- Sur une photo, une seule lettre mal lue par l'OCR suffit à rater une adresse.

---

## Vie privée et données personnelles

Le suivi de visages traite des **données biométriques** (au sens du RGPD, article 9,
dès qu'elles servent à identifier une personne). Ce que fait le programme :

| Donnée | Où | Durée |
| --- | --- | --- |
| Images de la caméra | En mémoire, image par image | Effacées aussitôt |
| Empreintes de visage SFace (128 nombres) | En mémoire seulement, jamais écrites sur disque | Jusqu'à la fin du programme |
| Vidéo annotée, enregistrement brut `_brut.avi`, CSV de positions | `backend/face_tracking/outputs/`, **seulement avec `--save`** | Jusqu'à suppression manuelle |

- **Tout reste sur la machine** : aucune image ni empreinte n'est envoyée sur
  Internet. Seuls les modèles sont téléchargés (une fois).
- Le numéro d'une personne est **anonyme** et ne vaut que pour une exécution : le
  programme ne sait pas *qui* est la personne, seulement que c'est la même qu'avant.
  Il n'y a ni base de visages connus ni reconnaissance d'une personne nommée.
- `outputs/` et les données sont exclus de Git (`.gitignore`) : les vidéos de test ne
  sont jamais publiées. Les résultats chiffrés du README ont été mesurés sur des
  vidéos restées en local.
- **Avant de filmer quelqu'un, demandez-lui son accord**, et supprimez
  `backend/face_tracking/outputs/` après usage (ou n'utilisez pas `--save`).

## Problèmes fréquents

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| `Tracker kcf indisponible` | `opencv-python`/`-headless` au lieu de `opencv-contrib-python`, ou OpenCV 5 | `pip uninstall opencv-python opencv-python-headless` puis `pip install "opencv-contrib-python>=4.10,<5"` |
| KCF a disparu après `pip install easyocr` | EasyOCR a installé `opencv-python-headless` | Même solution, puis voir [étape 5](#5-optionnel-moteur-ocr-easyocr) |
| Aucune fenêtre ne s'ouvre | `--no-display` ou `inference.display: false` | Retirer l'option ou passer `--display` |
| La webcam ne s'ouvre pas | Caméra utilisée par une autre application, ou accès bloqué par Windows | Fermer Teams/Zoom…, vérifier *Paramètres → Confidentialité → Caméra* |
| `Tesseract OCR est introuvable dans le PATH` | Tesseract non installé | Voir [étape 4](#4-ocr-uniquement-installer-tesseract-et-poppler) |
| `Langue Tesseract fra introuvable` | Pas d'accès Internet au premier lancement | Télécharger `fra.traineddata` dans `backend/ocr_extraction/models/tessdata` |
| Erreur à l'ouverture d'un PDF | Poppler absent | Installer Poppler (étape 4) |
| `EasyOCR n'est pas installe` | Moteur optionnel absent | Voir [étape 5](#5-optionnel-moteur-ocr-easyocr) ou `--engine tesseract` |
| Le premier passage paraît lent | Démarrage à froid (chargement des modèles, ~0,5–1 s) | Normal ; le journal donne la durée de la première image à part |
| `ModuleNotFoundError` | Environnement virtuel non activé | `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` |

## Licence

[MIT](LICENSE) : libre de réutiliser, modifier et redistribuer le code, en gardant
la mention de copyright. Les modèles téléchargés (YuNet, SFace, SSD) et le jeu SROIE
gardent leur propre licence.
