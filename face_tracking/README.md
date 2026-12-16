# Face Detection and Tracking in Video

Projet de détection et de suivi de visages en vidéo, exécutable sur CPU.
Le pipeline enchaîne un prétraitement d'éclairage, un détecteur (Haar ou SSD ResNet-10),
un suivi multi-objets (KCF ou CSRT) et l'export des trajectoires.

## Objectif

Associer à chaque visage un identifiant stable et reconstruire sa trajectoire
image par image, puis comparer les quatre combinaisons détecteur × tracker.

## Architecture

```mermaid
flowchart LR
  src["Vidéo, webcam, dossier ou séquence synthétique"] --> pre["Prétraitement"]
  pre --> det["FaceDetector : Haar ou DNN"]
  det --> assoc["Association IoU + algorithme hongrois"]
  assoc --> trk["Une piste KCF ou CSRT par visage"]
  trk --> out["Boîtes, ID, FPS, CSV, MP4, graphique"]
```

| Module | Rôle |
| --- | --- |
| `src/data_loader.py` | Vidéo, webcam, dossier d'images + CSV, CelebA `list_bbox_celeba.txt`, séquence synthétique |
| `src/preprocessing.py` | Niveaux de gris, `equalizeHist`, CLAHE, figures avant/après |
| `src/detection.py` | Classe abstraite `FaceDetector`, Haar, SSD, téléchargement des poids |
| `src/tracking.py` | `MultiFaceTracker`, KCF/CSRT via `cv2` ou `cv2.legacy`, suppression après K échecs |
| `src/inference.py` | Boucle temps réel, CSV des centres, vidéo annotée, tracé matplotlib |
| `src/evaluation.py` | Précision, rappel, F1, IoU, succès du suivi, changements d'ID, ablation |

Les seuils, périodes et chemins sont dans `config/config.yaml`.

## Installation

Python 3.10 ou plus récent. **OpenCV 5 a retiré KCF et CSRT** : il faut
`opencv-contrib-python` 4.x, pas le paquet `opencv-python` seul.

```bash
cd face_tracking
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Linux, remplacez l'activation par `source .venv/bin/activate`.

Les poids SSD sont téléchargés au premier usage de `--detector dnn`, ou à la demande :

```bash
python main.py --download-models
```

## Données

Le chargeur accepte :

- `--source 0` : webcam
- `--source video.mp4` : fichier vidéo
- un dossier d'images triées, avec `boxes.csv` (`frame,x,y,w,h`) ou `list_bbox_celeba.txt`
- `--source synthetic` : visage frontal recollé sur un fond fixe (fichier Lena d'OpenCV, téléchargé dans `data/`)

YouTube Faces (Kaggle) se prépare en un dossier de frames par séquence et un `boxes.csv`
dans le même dossier. Pointez ensuite `--source` vers ce dossier. CelebA se place dans
`paths.celeba_dir` avec `list_bbox_celeba.txt`. Un dossier annoté supplémentaire,
`paths.annotated_dir`, est évalué automatiquement par `--evaluate` s'il existe.

## Utilisation

```bash
python main.py --source synthetic --detector haar --tracker kcf --save --no-display
python main.py --source 0 --detector dnn --tracker csrt --redetect-every 10
python main.py --source ma_video.mp4 --detector dnn --tracker kcf --max-frames 200 --save
python main.py --evaluate
```

`--save` écrit dans `outputs/` la vidéo annotée, le CSV `frame,track_id,x,y,w,h,cx,cy`
et les figures de trajectoires. La touche `q` interrompt l'affichage.

```bash
pytest
ruff check src main.py tests
black src main.py tests
```

## Résultats

Protocole mesuré sur cette machine (CPU, OpenCV 4.14) : 50 frames de 320×240,
deux copies d'un visage frontal en mouvement sans occlusion, ré-détection toutes
les 15 frames, succès si IoU > 0.5. `detect_ms` est le temps moyen d'un appel
au détecteur. La colonne oracle donne la vérité terrain au tracker toutes les
15 frames, pour isoler KCF de CSRT.

| Détecteur | Tracker | Précision | Rappel | F1 | IoU moyen | Succès suivi | Changements d'ID | Détection (ms) | FPS oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Haar | KCF | 1.00 | 0.88 | 0.93 | 0.83 | 0.85 | 1 | 18 | 21.8 |
| Haar | CSRT | 1.00 | 0.88 | 0.93 | 0.83 | 0.81 | 5 | 18 | 6.3 |
| DNN | KCF | 1.00 | 0.88 | 0.93 | 0.74 | 0.73 | 1 | 103 | 21.8 |
| DNN | CSRT | 1.00 | 0.88 | 0.93 | 0.74 | 0.83 | 6 | 73 | 6.3 |

Ablation sur la même séquence assombrie à 40 %, détection à chaque frame :

| Détecteur | Égalisation | F1 | Rappel | IoU moyen | Détection (ms) |
| --- | --- | --- | --- | --- | --- |
| Haar | non | 0.96 | 0.93 | 0.82 | 15 |
| Haar | oui | 0.94 | 0.88 | 0.78 | 21 |
| DNN | non | 0.40 | 0.25 | 0.68 | 56 |
| DNN | oui | 0.17 | 0.09 | 0.73 | 58 |

### Lecture

KCF est environ trois fois et demie plus rapide que CSRT (21,8 images/s contre 6,3
en mode oracle). Sur ce mouvement régulier, sans occlusion ni changement
d'échelle, il est aussi plus stable : un seul changement d'identifiant, contre
cinq à six quand CSRT est réassocié aux détections (dix avant la suppression
des pistes en double). CSRT estime une carte de fiabilité
spatiale et se recalibre mieux quand le visage se déforme, tourne ou passe
derrière un obstacle. Ce coût ne se justifie pas tant que la cible reste
frontale et nette. L'avantage classique de CSRT apparaît sur des croisements
et des occultations, que cette séquence ne contient pas.

Haar et le SSD obtiennent ici le même F1 (0,93) sur les frames de ré-détection,
avec une précision de 1 : pas de fausse alarme. L'IoU de Haar est meilleur
(0,83 contre 0,74) et son appel dure environ 18 ms, contre 70 à 105 ms pour le
réseau. Le visage collé est frontal, bien cadré et plus grand que `min_size`.
C'est le régime favorable de la cascade de Viola-Jones. Le SSD ResNet-10,
entraîné sur des visages plus variés, reste pertinent dès que le visage est de
profil, petit, ou pris dans un éclairage que la cascade n'a pas vu. YouTube Faces
et CelebA servent à mesurer ce régime : déposez le dossier annoté et relancez
`--evaluate`.

L'égalisation d'histogramme n'améliore pas cette séquence assombrie. Elle fait
baisser le rappel de Haar (0,93 à 0,88) et surtout celui du DNN (0,25 à 0,09).
`equalizeHist` étire les niveaux de façon globale et peut écraser le contraste
local sur lequel le réseau a été entraîné. Elle reste utile pour une cascade
sur un visage vraiment sous-exposé, et se désactive dans `config.yaml`.

## Limites

- KCF ne gère pas le changement d'échelle. Un visage qui s'approche finit par
  sortir du filtre.
- La ré-association par IoU échoue si deux visages se croisent : le tracker
  d'une piste peut sauter sur l'autre visage. La piste en double est supprimée
  à la ré-détection suivante, mais le visage caché reçoit un nouvel identifiant
  quand il réapparaît. Un appariement par apparence (ReID) réduirait ces échanges.
- Le banc synthétique n'est pas YouTube Faces. Il fixe le protocole et donne
  des chiffres reproductibles ; il ne remplace pas les profils et les coupures
  du jeu réel.
- Le SSD télécharge environ 10 Mo de poids Caffe au premier lancement.

## Pistes

- ByteTrack ou OC-SORT à la place de l'association IoU seule.
- Un détecteur ONNX plus récent (YuNet, YOLO-face) si le CPU le permet.
- Un terme d'apparence dans le coût hongrois pour limiter les échanges d'ID.
- Une évaluation sur le split complet de YouTube Faces une fois le CSV de boîtes préparé.
