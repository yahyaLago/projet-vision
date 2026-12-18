# Face Detection and Tracking in Video

Projet de détection et de suivi de visages en vidéo, exécutable sur CPU.
Le pipeline enchaîne un prétraitement d'éclairage, un détecteur (Haar, SSD ResNet-10
ou YuNet), un suivi multi-objets (KCF ou CSRT) renforcé par un filtre de Kalman et
une mémoire d'apparence, puis l'export des trajectoires et le comptage des personnes.

![Démonstration](../docs/images/demo_suivi.gif)

## Objectif

Associer à chaque visage un identifiant stable, **y compris quand deux visages se
croisent ou qu'un visage disparaît puis revient**, reconstruire sa trajectoire image
par image, compter les personnes distinctes, et comparer les combinaisons
détecteur × tracker.

## Architecture

```mermaid
flowchart LR
  src["Vidéo, webcam, dossier ou séquence synthétique"] --> pre["Prétraitement"]
  pre --> det["Détecteur : Haar, DNN ou YuNet<br/>(toutes les N images, ou plus tôt si besoin)"]
  det --> assoc["Association hongroise<br/>IoU + apparence couleur"]
  assoc --> dup["Suppression des doublons"]
  dup --> reid["Ré-identification<br/>des visages qui reviennent"]
  reid --> trk["Une piste KCF/CSRT + Kalman par visage"]
  trk --> out["Boîtes, ID, FPS, personnes,<br/>CSV, MP4, graphique"]
```

| Module | Rôle |
| --- | --- |
| `src/data_loader.py` | Vidéo, webcam, dossier d'images + CSV, CelebA `list_bbox_celeba.txt`, séquence synthétique |
| `src/preprocessing.py` | Niveaux de gris, `equalizeHist`, CLAHE, figures avant/après |
| `src/detection.py` | Classe abstraite `FaceDetector`, Haar, SSD, **YuNet**, téléchargement des poids |
| `src/diagnostics.py` | Explique les séries d'images sans visage (sombre, surexposé, visage pas assez sûr…) |
| `src/tracking.py` | `MultiFaceTracker` : KCF/CSRT, **Kalman**, **apparence**, **recalage**, **doublons**, **ré-identification**, **détection adaptative** |
| `src/inference.py` | Boucle temps réel, **chronométrage par étape**, **comptage des personnes**, CSV, vidéo annotée, tracé |
| `src/evaluation.py` | Précision, rappel, F1, IoU, succès du suivi, changements d'ID, ablation |

Les seuils, périodes et chemins sont dans `config/config.yaml`, commentés.

## Comment le suivi garde les bons numéros

Le suivi « naïf » (un tracker par visage, recalé par IoU toutes les N images) casse
dans un cas précis : **quand deux visages se croisent**. Le tracker de l'un saute sur
l'autre, deux pistes suivent le même visage, et le visage caché reçoit un nouveau
numéro quand il réapparaît. Cinq mécanismes, tous réglables dans `config.yaml`
(section `tracking`), corrigent cela :

| Mécanisme | Ce qu'il fait | Réglage |
| --- | --- | --- |
| **Filtre de Kalman** | Estime la position *et la vitesse* de chaque visage. Si le tracker OpenCV décroche (visage caché), la boîte continue sur sa trajectoire au lieu de rester figée. Elle est alors dessinée **en pointillés**. | `kalman.enabled`, `process_noise`, `measurement_noise` |
| **Apparence** | Chaque visage a une signature de couleurs (histogramme teinte × saturation, insensible à la luminosité). Le coût d'association mélange recouvrement (IoU) et ressemblance : quand deux pistes recouvrent la même détection, la bonne couleur départage. | `appearance.enabled`, `weight` (0 = IoU seule) |
| **Suppression des doublons** | À chaque détection, une piste sans détection qui recouvre une piste confirmée suit le même visage qu'elle : elle est retirée. | `iou_threshold` |
| **Recalage d'un cadre qui a glissé** | Sur une vraie webcam, KCF dérive parfois (mouvement rapide, visage qui se rapproche) : son cadre ne recouvre plus assez le visage, et la détection ouvrait une **nouvelle** piste, donc un nouveau numéro pour la même personne. Désormais, une piste non associée récupère une détection proche (moins d'une taille de cadre) et ressemblante. Défaut trouvé lors d'un test réel à la webcam (le numéro passait de 1 à 3). | `rescue.enabled`, `rescue.max_distance` |
| **Ré-identification (ReID)** | Une piste perdue reste en mémoire `max_age` images. Un visage qui (ré)apparaît est comparé à cette mémoire : s'il ressemble assez (`min_similarity`) et n'est pas trop loin (`max_distance`), il **reprend son ancien numéro**. | `reid.enabled`, `max_age`, `min_similarity`, `max_distance` |
| **Détection adaptative** | En plus des N images, la détection est relancée dès qu'un tracker décroche ou qu'aucun visage n'est suivi (au plus toutes les `min_redetect_gap` images). Cela rattrape un visage qui grossit (KCF a une taille fixe) et repère vite un nouveau venu. | `adaptive_redetect`, `min_redetect_gap` |

Sur la séquence de démonstration (deux visages qui se croisent), on passe de
**3 identifiants pour 2 personnes** à **2 identifiants pour 2 personnes** :

![Trajectoires](../docs/images/trajectoires.png)

> **Limite de la signature couleur** : deux personnes habillées et éclairées de la
> même façon ont des histogrammes proches. Le seuil `max_distance` évite alors de
> rendre un numéro à un visage apparu à l'autre bout de l'image, mais un vrai ReID
> par réseau de neurones (embedding de visage) serait plus fiable.

## Installation

Python 3.10 ou plus récent. **OpenCV 5 a retiré KCF et CSRT** : il faut
`opencv-contrib-python` 4.x, pas le paquet `opencv-python` seul. YuNet demande
OpenCV ≥ 4.5.4.

```bash
cd face_tracking
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Linux, remplacez l'activation par `source .venv/bin/activate`.

Les poids du SSD (~10 Mo) et de YuNet (~230 Ko) sont téléchargés au premier usage,
ou à la demande :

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
python main.py --source 0 --detector yunet --tracker kcf               # webcam, fenêtre ouverte
python main.py --source synthetic --detector haar --tracker kcf --save  # démo + exports
python main.py --source ma_video.mp4 --detector yunet --max-frames 200 --save --no-display
python main.py --evaluate                                               # banc d'essai complet
```

| Option | Rôle |
| --- | --- |
| `--source` | `synthetic`, `0` (webcam), vidéo ou dossier d'images |
| `--detector` | `haar`, `dnn` ou `yunet` (conseillé) |
| `--tracker` | `kcf` (rapide) ou `csrt` (précis, ~3× plus lent) |
| `--redetect-every N` | Période de détection (15 par défaut) |
| `--display` / `--no-display` | Ouvre ou non la fenêtre (ouverte par défaut, touche `q` pour quitter) |
| `--save` | Écrit vidéo, CSV, graphique et résumé dans `outputs/` |
| `--max-frames N` | S'arrête après N images |
| `--evaluate` | Banc d'essai des 6 combinaisons + ablation |
| `--download-models` | Télécharge les poids SSD et YuNet |

À l'écran : un cadre plein par visage suivi, un cadre **en pointillés** pour un
visage dont la position est estimée par Kalman, le numéro de chaque visage, la
vitesse (FPS) et le **nombre de personnes distinctes**.

Avec `--save`, `outputs/` contient :

| Fichier | Contenu |
| --- | --- |
| `<det>_<trk>.mp4` | Vidéo annotée |
| `<det>_<trk>_trajectories.csv` | Une ligne par visage et par image : `frame,track_id,x,y,w,h,cx,cy,confidence` |
| `<det>_<trk>_people.csv` | **Une ligne par personne** : `track_id, first_frame, last_frame, frames_seen, counted` |
| `<det>_<trk>_trajectories.png` | Graphique des trajets |
| `<det>_<trk>_overlay.png` | Dernière image avec les trajectoires |

Une personne n'est **comptée** que si elle a été vue au moins `inference.count_min_frames`
images (5 par défaut) : une fausse détection isolée ne gonfle pas le compte.

En fin d'exécution, le journal donne **le temps moyen de chaque étape**
(prétraitement, détection, suivi, dessin, affichage, écriture vidéo) et la durée de
la **première image**, qui inclut le chargement des modèles (démarrage à froid,
~0,4 à 1 s). C'est ce démarrage qui fait paraître lent un passage très court.

### Pourquoi aucun visage n'est détecté ? (diagnostic)

Lors d'un test réel à la webcam, aucun visage n'a été détecté pendant ~50 secondes,
sans que le programme dise pourquoi. Désormais, après `inference.diagnose_after`
détections vides consécutives (30 par défaut), le journal écrit **la cause probable
et un conseil** (`src/diagnostics.py`) :

| Indice mesuré sur l'image | Message |
| --- | --- |
| Luminosité moyenne < 50/255 | image trop sombre : éclairez le visage |
| Luminosité moyenne > 210/255 | image surexposée : contre-jour ou lumière directe |
| YuNet voit un candidat **sous le seuil** | visage vu mais pas assez sûr (profil, flou) ; seuil conseillé |
| Écart-type des gris < 20 | image sans contraste : caméra masquée ou floue |
| Rien de tout cela | aucun candidat : personne dans le champ, visage trop près, trop loin ou coupé |

Exemple de message :

```
WARNING | Aucun visage depuis 30 detections (image 412) : un visage est vu dans 80% des
images, mais pas assez sur (meilleur score 0.48 < seuil 0.60) : profil, flou ou
contre-jour. Essayez detection.yunet.score_threshold: 0.43.
```

Pour le cas « pas assez sûr », YuNet tourne en interne avec un seuil plus bas
(`detection.yunet.diagnostic_floor`, 0,3) : les candidats entre 0,3 et le vrai seuil
ne sont **jamais** rendus comme visages, seul leur meilleur score est gardé. En fin
d'exécution, le journal donne la part des détections sans visage et les causes
rencontrées.

Sur une vraie photo de visage assombrie, YuNet tient jusqu'à 8 % de la luminosité
normale (score 0,70) ; en dessous, le diagnostic « image trop sombre » apparaît.
Le conseil n'est **pas** d'activer l'égalisation d'histogramme : elle fait chuter
YuNet (voir les résultats).

```bash
pytest
ruff check src main.py tests
```

## Résultats

Protocole (CPU, OpenCV 4.14, mesuré le 18/12/2026) : 50 images 320×240, deux copies
d'un visage frontal qui se déplacent et **se croisent**, détection toutes les 15 images
(plus la détection adaptative), succès si IoU > 0,5. `Détection (ms)` est la durée
moyenne d'un appel au détecteur. La colonne oracle donne la vérité terrain au
tracker toutes les 15 images, pour comparer KCF et CSRT seuls.

| Détecteur | Tracker | Précision | Rappel | F1 | IoU moyen | Succès suivi | Changements d'ID | Détection (ms) | FPS pipeline | FPS oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Haar | KCF | 1.00 | 0.80 | 0.89 | 0.83 | 0.82 | **0** | 23 | 18.4 | 17.7 |
| Haar | CSRT | 1.00 | 0.88 | 0.93 | 0.83 | 0.81 | 4 | 25 | 5.3 | 4.1 |
| DNN | KCF | 1.00 | 0.80 | 0.89 | 0.72 | 0.72 | 2 | 127 | 15.4 | 17.7 |
| DNN | CSRT | 1.00 | 0.88 | 0.93 | 0.74 | 0.83 | 4 | 118 | 5.7 | 4.1 |
| **YuNet** | **KCF** | 1.00 | 0.80 | 0.89 | 0.80 | **0.83** | **0** | **13** | **24.3** | 17.7 |
| YuNet | CSRT | 1.00 | 0.88 | 0.93 | 0.80 | 0.81 | **0** | **11** | 7.0 | 4.1 |

Changements d'identifiant **avant** les améliorations du suivi (même protocole) :
Haar+KCF 1, Haar+CSRT 5, DNN+KCF 1, DNN+CSRT 6. Aucune piste n'est plus perdue
définitivement (1 auparavant). Le rappel des combinaisons KCF passe de 0,88 à 0,80 :
la détection adaptative ajoute des images de détection *pendant* le croisement, où
un des deux visages est caché ; ce n'est pas une perte de qualité du suivi.

Ablation sur la même séquence assombrie à 40 %, détection à chaque image :

| Détecteur | Égalisation | F1 | Rappel | IoU moyen | Détection (ms) |
| --- | --- | --- | --- | --- | --- |
| Haar | non | 0.96 | 0.93 | 0.82 | 22 |
| Haar | oui | 0.94 | 0.88 | 0.78 | 28 |
| DNN | non | 0.40 | 0.25 | 0.68 | 85 |
| DNN | oui | 0.17 | 0.09 | 0.73 | 99 |
| **YuNet** | **non** | **0.96** | **0.92** | 0.79 | **13** |
| YuNet | oui | 0.13 | 0.07 | 0.82 | 13 |

### Lecture

**YuNet + KCF est la meilleure combinaison** : le détecteur le plus rapide (13 ms,
contre 23 pour Haar et 120 pour le SSD), aucun changement d'identifiant, le meilleur
taux de succès, et le pipeline le plus fluide (24 images/s). Dans le noir, YuNet
garde un F1 de 0,96 quand le SSD tombe à 0,40.

**KCF reste environ quatre fois plus rapide que CSRT** (17,7 images/s contre 4,1 en
mode oracle). CSRT estime une carte de fiabilité spatiale et se recale mieux quand le
visage se déforme ou tourne ; ce coût ne se justifie pas sur des visages de face.

**Les mécanismes de suivi suppriment les changements d'ID** avec Haar et YuNet, et
réduisent ceux de CSRT (5–6 → 4). Une exception : DNN+KCF passe de 1 à 2. Les boîtes
du SSD sont moins bien centrées (IoU 0,72) ; la signature couleur, calculée sur une
boîte décalée, contient plus de fond, et la ré-identification est moins sûre.

**L'égalisation d'histogramme dégrade les deux réseaux** (YuNet 0,96 → 0,13,
SSD 0,40 → 0,17) : elle étire les niveaux de gris de façon globale et produit une
image très différente de celles vues à l'entraînement. Elle est désactivée par défaut.

> Les temps dépendent de la charge de la machine : mesurés avec d'autres calculs en
> parallèle, ils peuvent doubler. Seuls les rapports entre combinaisons sont stables.

## Limites

- **La signature d'apparence est une couleur moyenne**, pas une identité : deux
  personnes en tenue similaire peuvent être confondues lors d'une ré-identification.
- KCF ne gère pas le changement d'échelle ; la détection adaptative rattrape le
  décrochage, mais pas avant que le tracker ait échoué.
- Le banc synthétique n'est pas YouTube Faces. Il fixe le protocole et donne des
  chiffres reproductibles ; il ne remplace pas les profils et les coupures du jeu réel.
- La séquence de test contient deux copies **du même visage** : la couleur ne peut
  pas les distinguer, c'est la distance (`max_distance`) qui fait le travail.

## Pistes

- Remplacer l'histogramme par un embedding de visage (SFace d'OpenCV Zoo,
  `cv2.FaceRecognizerSF`) pour une vraie ré-identification.
- ByteTrack ou OC-SORT (association en deux passes, détections faibles comprises).
- Une évaluation sur le split complet de YouTube Faces une fois le CSV de boîtes préparé.
