# Projet Vision par ordinateur

Ce dépôt regroupe **deux applications de vision par ordinateur**, écrites en Python,
qui tournent entièrement sur **CPU** (aucune carte graphique nécessaire) :

| Dossier | Ce que fait l'application | Entrée | Sortie |
| --- | --- | --- | --- |
| [`face_tracking/`](face_tracking/) | **Détecte et suit les visages** dans une vidéo, en donnant à chaque visage un numéro (ID) qui reste le même d'une image à l'autre. | Webcam, fichier vidéo, dossier d'images ou séquence de démonstration générée | Fenêtre en direct, vidéo annotée `.mp4`, trajectoires `.csv`, graphique `.png` |
| [`ocr_extraction/`](ocr_extraction/) | **Lit un reçu ou une facture** (photo ou PDF) et en extrait automatiquement les informations importantes. | Image (`.jpg`, `.png`…), PDF, texte `.txt` ou dossier | Une fiche `.json` par document et un récapitulatif `summary.csv` |

Les deux projets sont **indépendants** : on peut utiliser l'un sans l'autre.
Ils suivent la même organisation (voir [Organisation du code](#organisation-du-code)).

---

## Sommaire

1. [Application 1 : détection et suivi de visages](#application-1--détection-et-suivi-de-visages)
2. [Application 2 : extraction d'informations par OCR](#application-2--extraction-dinformations-par-ocr)
3. [Installation pas à pas](#installation-pas-à-pas)
4. [Lancer les applications](#lancer-les-applications)
5. [Lancer les tests](#lancer-les-tests)
6. [Organisation du code](#organisation-du-code)
7. [Résultats principaux](#résultats-principaux)
8. [Limites connues](#limites-connues)
9. [Problèmes fréquents](#problèmes-fréquents)

---

## Application 1 : détection et suivi de visages

### Le problème

Dans une vidéo, il ne suffit pas de trouver les visages sur chaque image :
il faut savoir **que le visage de l'image 10 est le même que celui de l'image 11**.
C'est ce qui permet de compter les personnes, de reconstruire leur trajet,
ou de suivre quelqu'un qui bouge.

### Comment ça marche

Chaque image de la vidéo passe par cinq étapes :

```mermaid
flowchart LR
  src["Vidéo / webcam / images"] --> pre["1. Prétraitement"]
  pre --> det["2. Détection"]
  det --> assoc["3. Association"]
  assoc --> trk["4. Suivi"]
  trk --> out["5. Sorties"]
```

1. **Prétraitement** : correction optionnelle de l'éclairage (niveaux de gris,
   égalisation d'histogramme, CLAHE) pour aider le détecteur dans les images sombres.
2. **Détection** : on cherche où sont les visages. Deux détecteurs au choix :
   - **Haar** (`--detector haar`) : méthode classique de Viola-Jones, très rapide (~18 ms par image),
     efficace sur des visages de face et bien éclairés ;
   - **DNN** (`--detector dnn`) : petit réseau de neurones SSD ResNet-10, plus lent (~70–105 ms)
     mais plus robuste aux visages de profil, petits ou mal éclairés.
3. **Association** : la détection coûte cher, elle n'est donc faite que **toutes les 15 images**
   (réglable). À ce moment-là, chaque visage détecté est rattaché à la piste existante qui lui
   correspond le mieux, en mesurant le recouvrement des rectangles (**IoU**) et en résolvant
   l'appariement avec l'**algorithme hongrois**. Les pistes qui se retrouvent en double sur un
   même visage (cas typique après un croisement) sont supprimées.
4. **Suivi** : entre deux détections, chaque visage est suivi par son propre **tracker**
   OpenCV, beaucoup plus rapide qu'une détection :
   - **KCF** (`--tracker kcf`) : très rapide (~22 images/s), adapté aux mouvements réguliers ;
   - **CSRT** (`--tracker csrt`) : plus lent (~6,3 images/s) mais plus précis quand le visage
     tourne, se déforme ou est partiellement caché.
   Une piste qui échoue 8 fois de suite est abandonnée.
5. **Sorties** : rectangles verts et numéros dessinés sur l'image, vitesse (FPS) affichée,
   et, avec `--save`, export de la vidéo annotée, du CSV des positions et d'un graphique des trajectoires.

### Ce que l'on obtient

- `outputs/<detecteur>_<tracker>.mp4` : la vidéo avec les rectangles et les ID ;
- `outputs/<detecteur>_<tracker>_trajectories.csv` : une ligne par visage et par image,
  colonnes `frame, track_id, x, y, w, h, cx, cy` ;
- `outputs/<detecteur>_<tracker>_trajectories.png` : le trajet du centre de chaque visage.

---

## Application 2 : extraction d'informations par OCR

### Le problème

Une photo de ticket de caisse contient du texte, mais un ordinateur ne « sait » pas
où se trouvent la date ou le total. Le but est de transformer une image en **fiche structurée** :

```json
{
  "company": "SUPERMARCHE DU CENTRE",
  "date": "2024-03-15",
  "address": "12 RUE DE LA PAIX 75002 PARIS",
  "total": 42.5,
  "invoice_number": "F-10028"
}
```

*(exemple simplifié : dans le vrai fichier `document_0000.json`, chaque champ est accompagné
de son score de confiance et de la ligne du ticket d'où il a été tiré)*

Champs extraits : **société, date, adresse, total, numéro de facture**.
La date est normalisée au format `AAAA-MM-JJ` et le total en nombre décimal.

### Comment ça marche

```mermaid
flowchart LR
  doc["Image ou PDF"] --> pdf["PDF → images"]
  pdf --> pre["Nettoyage de l'image"]
  pre --> ocr["Lecture du texte (Tesseract)"]
  ocr --> rules["Règles"]
  ocr --> ml["Classifieur"]
  rules --> hybrid["Hybride"]
  ml --> hybrid
  hybrid --> json["JSON + CSV"]
```

1. **Conversion** : un PDF est transformé en images (150 DPI par défaut) grâce à Poppler.
2. **Nettoyage** : passage en niveaux de gris, débruitage, **redressement** automatique d'un
   ticket photographié de travers (*deskew*), puis **binarisation** (noir et blanc).
3. **OCR** : le logiciel **Tesseract** lit le texte, mot par mot, avec un score de confiance.
   Les mots sont regroupés en lignes.
4. **Extraction** : trois stratégies au choix (`--mode`) :
   - **`rules`** (règles) : des expressions régulières reconnaissent les formes connues
     (`TOTAL 42,50`, `15/03/2024`, code postal à 5 chiffres, `FACTURE N°`…) ;
   - **`ml`** (classifieur) : un modèle d'apprentissage automatique (TF-IDF sur les caractères
     + régression logistique) devine le rôle de chaque ligne : société, date, adresse, total ou autre ;
   - **`hybrid`** (recommandé) : le classifieur choisit **la bonne ligne**, puis la règle en
     extrait **la valeur propre** et refuse un candidat qui n'a pas la bonne forme.
5. **Export** : un fichier JSON par document et un `summary.csv` qui récapitule
   la valeur et la confiance de chaque champ.

---

## Installation pas à pas

### 1. Prérequis

- **Python 3.10 ou plus récent** (le projet a été testé avec Python 3.13) ;
- **Git** pour cloner le dépôt ;
- pour l'application OCR uniquement : **Tesseract** et **Poppler** (voir étape 4).

### 2. Récupérer le projet

```bash
git clone https://github.com/yahyaLago/projet-vision.git
cd projet-vision
```

### 3. Créer l'environnement Python et installer les dépendances

Un seul environnement virtuel, à la racine, suffit pour les deux applications.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r face_tracking/requirements.txt
pip install -r ocr_extraction/requirements.txt
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r face_tracking/requirements.txt
pip install -r ocr_extraction/requirements.txt
```

> ⚠️ **Important** : il faut le paquet `opencv-contrib-python` **en version 4.x**
> (c'est ce que demandent les `requirements.txt`). Le paquet `opencv-python` seul,
> ou OpenCV 5, ne contient pas les trackers KCF et CSRT.
> Si `opencv-python` est déjà installé, désinstallez-le d'abord : `pip uninstall opencv-python`.

### 4. (OCR uniquement) Installer Tesseract et Poppler

Ce sont des programmes externes, ils ne s'installent pas avec `pip`.

**Windows**

- **Tesseract** : installateur UB Mannheim → <https://github.com/UB-Mannheim/tesseract/wiki>.
  Pendant l'installation, cochez les langues **English** et **French**, puis ajoutez le dossier
  d'installation (ex. `C:\Program Files\Tesseract-OCR`) au `PATH`.
- **Poppler** (pour lire les PDF) : <https://github.com/oschwartz10612/poppler-windows/releases>.
  Décompressez l'archive et ajoutez son dossier `Library\bin` au `PATH`.

Si vous ne voulez pas toucher au `PATH`, indiquez les chemins dans
`ocr_extraction/config/config.yaml` (`runtime.tesseract_cmd` et `runtime.poppler_path`).

**Linux**

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra poppler-utils
```

Le programme vérifie la présence de ces deux outils au démarrage et explique quoi faire s'il en manque un.

### 5. (Suivi de visages, détecteur DNN uniquement) Télécharger les poids

Les poids du réseau (~10 Mo) ne sont pas dans le dépôt. Ils se téléchargent tout seuls
au premier lancement avec `--detector dnn`, ou à la main :

```bash
cd face_tracking
python main.py --download-models
```

---

## Lancer les applications

> Les commandes se lancent **depuis le dossier de l'application** (`cd face_tracking`
> ou `cd ocr_extraction`), avec l'environnement virtuel activé.

### Suivi de visages

```bash
cd face_tracking

# Démo sans caméra : deux visages animés, résultats enregistrés dans outputs/
python main.py --source synthetic --detector haar --tracker kcf --save

# Webcam en direct (appuyer sur « q » pour quitter)
python main.py --source 0 --detector haar --tracker kcf

# Webcam avec le détecteur neuronal et le tracker précis, détection toutes les 10 images
python main.py --source 0 --detector dnn --tracker csrt --redetect-every 10

# Un fichier vidéo, limité aux 200 premières images, avec enregistrement
python main.py --source ma_video.mp4 --detector dnn --tracker kcf --max-frames 200 --save

# Banc d'essai : compare les 4 combinaisons détecteur × tracker
python main.py --evaluate
```

| Option | Rôle | Valeurs |
| --- | --- | --- |
| `--source` | D'où viennent les images | `synthetic`, `0` (webcam), chemin d'une vidéo ou d'un dossier |
| `--detector` | Détecteur de visages | `haar` (rapide) ou `dnn` (robuste) |
| `--tracker` | Tracker entre deux détections | `kcf` (rapide) ou `csrt` (précis) |
| `--redetect-every N` | Relancer la détection toutes les N images | entier, 15 par défaut |
| `--save` | Enregistrer vidéo, CSV et graphique dans `outputs/` | — |
| `--no-display` | Ne pas ouvrir de fenêtre | — |
| `--max-frames N` | S'arrêter après N images | entier, `0` = pas de limite |
| `--evaluate` | Lancer le banc d'essai comparatif | — |
| `--download-models` | Télécharger les poids du détecteur DNN | — |
| `--config` | Utiliser un autre fichier de configuration | chemin d'un `.yaml` |

> ℹ️ Dans `config/config.yaml`, l'affichage est désactivé par défaut (`inference.display: false`).
> Passez-le à `true` pour que la fenêtre s'ouvre sans option supplémentaire.

### Extraction OCR

```bash
cd ocr_extraction

# Un reçu, en mode hybride
python main.py --input recu.jpg --mode hybrid --output outputs/run

# Tout un dossier de factures, en mode règles, sans redressement
python main.py --input factures/ --mode rules --dpi 150 --no-deskew --output outputs/lot

# Un PDF
python main.py --input document.pdf --mode hybrid --deskew

# Banc d'essai : compare règles, classifieur et hybride
python main.py --evaluate
```

| Option | Rôle | Valeurs |
| --- | --- | --- |
| `--input` | Document(s) à traiter | image, PDF, `.txt` ou dossier |
| `--mode` | Stratégie d'extraction | `rules`, `ml` ou `hybrid` |
| `--output` | Dossier où écrire les JSON et le CSV | chemin, `outputs/predictions` par défaut |
| `--dpi` | Résolution de conversion des PDF | entier, 150 par défaut |
| `--deskew` / `--no-deskew` | Activer / désactiver le redressement | — |
| `--evaluate` | Lancer le banc d'essai comparatif | — |
| `--config` | Utiliser un autre fichier de configuration | chemin d'un `.yaml` |

Un fichier `.txt` contenant du texte déjà reconnu peut être traité **sans Tesseract**.

---

## Lancer les tests

Chaque application a ses propres tests automatiques (`pytest`) et se vérifie avec `ruff` :

```bash
cd face_tracking
pytest
ruff check src main.py tests

cd ../ocr_extraction
pytest
ruff check src main.py tests
```

---

## Organisation du code

```text
projet-vision/
├── README.md                  ← ce fichier
├── .gitignore
├── face_tracking/             ← application 1 : suivi de visages
│   ├── main.py                ← point d'entrée en ligne de commande
│   ├── config/config.yaml     ← TOUS les réglages (seuils, chemins, couleurs…)
│   ├── src/
│   │   ├── data_loader.py     ← lecture webcam / vidéo / images / séquence synthétique
│   │   ├── preprocessing.py   ← correction d'éclairage
│   │   ├── detection.py       ← détecteurs Haar et DNN
│   │   ├── tracking.py        ← pistes, trackers KCF/CSRT, association hongroise
│   │   ├── inference.py       ← boucle principale, dessin, exports
│   │   ├── evaluation.py      ← précision, rappel, F1, IoU, changements d'ID
│   │   └── utils.py           ← rectangles, IoU, configuration, journalisation
│   ├── tests/                 ← tests pytest
│   ├── notebooks/demo.ipynb   ← démonstration pas à pas
│   ├── models/                ← poids DNN (téléchargés, non versionnés)
│   └── outputs/               ← résultats générés (non versionnés)
└── ocr_extraction/            ← application 2 : OCR de reçus et factures
    ├── main.py
    ├── config/config.yaml
    ├── src/
    │   ├── data_loader.py     ← jeu SROIE, corpus synthétique, images et PDF
    │   ├── preprocessing.py   ← PDF → image, binarisation, redressement
    │   ├── ocr.py             ← appel à Tesseract, regroupement en lignes
    │   ├── extraction_rules.py← expressions régulières et normalisation
    │   ├── line_classifier.py ← classifieur de lignes (TF-IDF + régression logistique)
    │   ├── extractor.py       ← modes rules / ml / hybrid
    │   ├── evaluation.py      ← exact match, F1, CER/WER, ablation
    │   └── utils.py
    ├── tests/
    ├── notebooks/demo.ipynb
    ├── models/                ← classifieur entraîné (généré, non versionné)
    └── outputs/
```

**Règle commune** : aucun seuil ni chemin n'est écrit en dur dans le code. Tout se règle dans
le `config/config.yaml` de chaque application.

**Non versionné** (voir `.gitignore`) : l'environnement `.venv`, les poids des modèles,
les vidéos, les sorties générées et les jeux de données (`data/`).

---

## Résultats principaux

Les détails, tableaux complets et analyses sont dans les README de chaque application :
[`face_tracking/README.md`](face_tracking/README.md) et [`ocr_extraction/README.md`](ocr_extraction/README.md).

### Suivi de visages (séquence synthétique, 50 images 320×240, CPU)

| Détecteur | Tracker | F1 détection | IoU moyen | Succès du suivi | Changements d'ID | Temps de détection | Vitesse du pipeline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Haar | KCF | 0,93 | 0,83 | 0,85 | 1 | ~18 ms | ~23 img/s |
| Haar | CSRT | 0,93 | 0,83 | 0,81 | 5 | ~18 ms | ~7 img/s |
| DNN | KCF | 0,93 | 0,74 | 0,73 | 1 | ~103 ms | ~23 img/s |
| DNN | CSRT | 0,93 | 0,74 | 0,83 | 6 | ~73 ms | ~8 img/s |

À retenir :
- **Haar + KCF** est la combinaison la plus rapide et la plus stable sur des visages de face bien éclairés ;
- **DNN** et **CSRT** deviennent intéressants sur des visages de profil, petits, mal éclairés ou partiellement cachés ;
- l'égalisation d'histogramme **n'aide pas** sur la séquence assombrie testée, surtout pour le DNN.

- la suppression des pistes en double a **divisé par deux les changements d'ID avec CSRT**
  (de 10 à 5–6).

*Mesures du 16/12/2026 sur CPU, après la suppression des pistes en double.
Pour les reproduire : `cd face_tracking` puis `python main.py --evaluate`
(résultats dans `outputs/evaluation/`).*

### OCR (72 reçus synthétiques de test)

Les trois modes atteignent un F1 de **1,00** sur le corpus synthétique. Ce score montre que
le pipeline fonctionne de bout en bout sur un texte propre ; **ce n'est pas un score sur de vrais
tickets** (jeu SROIE), qui seront plus difficiles. Les mesures OCR réelles (taux d'erreur
caractère/mot) nécessitent Tesseract installé.

---

## Limites connues

**Suivi de visages**
- Quand deux visages **se croisent**, le détecteur n'en voit parfois plus qu'un : la piste en double
  est supprimée, mais le visage caché **reçoit un nouveau numéro** quand il réapparaît.
  Corriger cela demanderait de reconnaître l'apparence des visages (ReID).
- **KCF ne gère pas le changement de taille** : un visage qui s'approche beaucoup peut être perdu.
- La séquence synthétique ne remplace pas une vraie vidéo (profils, coupures, foule).

**OCR**
- Le **numéro de facture** n'est trouvé que si un mot-clé est présent (`FACTURE`, `INVOICE`, `N°`).
- Une date comme `04/05/2024` est **ambiguë** : elle est lue jour d'abord (format français).
- Un libellé de total inconnu (`AMT`, `NETTO`…) ou un ticket **froissé / taché** fait échouer l'extraction.

---

## Problèmes fréquents

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| `Tracker kcf indisponible` | `opencv-python` au lieu de `opencv-contrib-python`, ou OpenCV 5 | `pip uninstall opencv-python` puis `pip install "opencv-contrib-python>=4.10,<5"` |
| Aucune fenêtre ne s'ouvre | `display: false` dans la config ou `--no-display` | Mettre `inference.display: true` dans `face_tracking/config/config.yaml` |
| La webcam ne s'ouvre pas | Caméra utilisée par une autre application, ou accès bloqué par Windows | Fermer Teams/Zoom…, vérifier *Paramètres → Confidentialité → Caméra* |
| `Tesseract OCR est introuvable dans le PATH` | Tesseract non installé ou absent du `PATH` | Voir [étape 4](#4-ocr-uniquement-installer-tesseract-et-poppler) |
| Erreur à l'ouverture d'un PDF | Poppler absent | Installer Poppler et ajouter `Library\bin` au `PATH` |
| `ModuleNotFoundError` | Environnement virtuel non activé | `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` |
