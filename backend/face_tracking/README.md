# Face Detection and Tracking in Video

Projet de détection et de suivi de visages en vidéo, exécutable sur CPU.
Le pipeline enchaîne un prétraitement d'éclairage, un détecteur (Haar, SSD ResNet-10
ou YuNet), un suivi multi-objets (KCF ou CSRT) renforcé par un filtre de Kalman et
une mémoire d'apparence, puis l'export des trajectoires et le comptage des personnes.

![Démonstration](../../docs/images/demo_suivi.gif)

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
| `src/face_embedding.py` | Empreinte de visage **SFace** pour la ré-identification |
| `src/diagnostics.py` | Explique les séries d'images sans visage (sombre, surexposé, visage pas assez sûr…) |
| `src/tracking.py` | `MultiFaceTracker` : KCF/CSRT, **Kalman**, **apparence**, **recalage**, **doublons**, **ré-identification**, **détection adaptative** |
| `src/inference.py` | Boucle temps réel, **chronométrage par étape**, **comptage des personnes**, CSV, vidéo annotée, tracé |
| `src/evaluation.py` | Précision, rappel, F1, IoU, succès du suivi, changements d'ID, ablation |

Les seuils, périodes et chemins sont dans `config/config.yaml`, commentés.

## Comment le suivi garde les bons numéros

Le suivi « naïf » (un tracker par visage, recalé par IoU toutes les N images) casse
dans un cas précis : **quand deux visages se croisent**. Le tracker de l'un saute sur
l'autre, deux pistes suivent le même visage, et le visage caché reçoit un nouveau
numéro quand il réapparaît. Plusieurs mécanismes, tous réglables dans `config.yaml`
(section `tracking`), corrigent cela :

| Mécanisme | Ce qu'il fait | Réglage |
| --- | --- | --- |
| **Filtre de Kalman** | Estime la position *et la vitesse* de chaque visage. Si le tracker OpenCV décroche (visage caché), la boîte continue sur sa trajectoire au lieu de rester figée. Elle est alors dessinée **en pointillés**. | `kalman.enabled`, `process_noise`, `measurement_noise` |
| **Apparence** | Chaque visage a une signature de couleurs (histogramme teinte × saturation, insensible à la luminosité). Le coût d'association mélange recouvrement (IoU) et ressemblance : quand deux pistes recouvrent la même détection, la bonne couleur départage. | `appearance.enabled`, `weight` (0 = IoU seule) |
| **Suppression des doublons** | À chaque détection, une piste sans détection qui recouvre une piste confirmée suit le même visage qu'elle : elle est retirée. | `iou_threshold` |
| **Recalage d'un cadre qui a glissé** | Sur une vraie webcam, KCF dérive parfois (mouvement rapide, visage qui se rapproche) : son cadre ne recouvre plus assez le visage, et la détection ouvrait une **nouvelle** piste, donc un nouveau numéro pour la même personne. Désormais, une piste non associée récupère une détection proche (moins d'une taille de cadre) et ressemblante. Défaut trouvé lors d'un test réel à la webcam (le numéro passait de 1 à 3). | `rescue.enabled`, `rescue.max_distance` |
| **Ré-identification (ReID)** | Une piste perdue reste en mémoire. Un visage qui (ré)apparaît est comparé à cette mémoire : s'il ressemble assez et n'est pas trop loin (`max_distance`), il **reprend son ancien numéro**. Chaque refus est expliqué dans le journal (« ressemblance 0.33 < 0.60 »). | `reid.enabled`, `max_age`, `min_similarity`, `max_distance` |
| **Empreinte du visage (SFace)** | Avec YuNet, la ressemblance n'est plus jugée sur les couleurs mais sur une **empreinte du visage** (réseau SFace d'OpenCV Zoo, 128 nombres calculés sur le visage aligné grâce aux 5 points fournis par YuNet). Elle résiste à l'éclairage, à une tête qui tourne, à un visage coupé par le bord. Seuil 0,363 (publié avec le modèle) ; une piste avec empreinte reste en mémoire 300 images. Avec Haar ou le SSD (pas de points du visage), la couleur reste utilisée. | `reid.embedding.enabled`, `min_similarity`, `max_age`, `refresh_every` |
| **Piste à l'essai** | Un nouveau visage n'a **pas encore de numéro** (affiché « ID ? ») tant qu'il n'a pas été vu `late_window` images (30 ; mesuré : 20 recrée un doublon, 30 donne le même résultat que 45 sur 8 sessions). Une fausse détection, un reflet ou un visage revenu mal vu ne consomme donc aucun numéro. Pendant l'essai, chaque nouvelle empreinte est comparée à la mémoire : si elle reconnaît une personne partie, la piste reprend son numéro. | `reid.late_window` |
| **Recollage des personnes** | Chaque fois que la galerie d'une personne confirmée s'enrichit (toutes les 30 images), elle est comparée aux personnes **parties**. Si les deux ne se sont jamais vues en même temps (au plus 10 images communes) et que leurs empreintes se ressemblent (cosinus ≥ 0,40), c'est la même personne : elle reprend son ancien numéro. | `reid.embedding.stitch` |
| **Numéros sans trou** | Le numéro affiché est un **numéro de personne** (1, 2, 3…), donné à la confirmation. Après un recollage, le dernier numéro prend la place libérée. Le numéro interne de piste (`track_id`) reste dans les CSV pour le débogage. | — |
| **Galerie d'empreintes** | Chaque personne garde ses 10 dernières empreintes prises sur de **bonnes** images (score ≥ 0,8, visage non coupé par le bord) ; la comparaison prend le meilleur cosinus. Une seule mauvaise empreinte ne fait plus échouer la reconnaissance. | `gallery_size`, `gallery_min_score` |
| **Éclaircissement automatique** | Une image très sombre (gris moyen < 12) est éclaircie par une courbe gamma avant la détection. Mesuré : YuNet sur une image à 4 % de luminosité passe de 0 à 0,80 de F1 ; sans effet sur les images normales. | `preprocessing.auto_brighten`, `dark_threshold`, `brighten_target` |
| **Suivi sur image réduite** | Les trackers travaillent sur une copie de 320 px de large. Le suivi passe de 13 à 29 images/s sur une session webcam, pour le même résultat. | `tracking.max_track_width` |
| **Détection adaptative** | En plus des N images, la détection est relancée dès qu'un tracker décroche ou qu'aucun visage n'est suivi (au plus toutes les `min_redetect_gap` images). Cela rattrape un visage qui grossit (KCF a une taille fixe) et repère vite un nouveau venu. | `adaptive_redetect`, `min_redetect_gap` |

Sur la séquence de démonstration (deux visages qui se croisent), on passe de
**3 identifiants pour 2 personnes** à **2 identifiants pour 2 personnes** :

![Trajectoires](../../docs/images/trajectoires.png)

### Sur une vraie webcam : pourquoi SFace

Un test réel à la webcam (deux personnes, ~70 s) a compté **6 personnes**. Les
trajectoires montraient deux zones distinctes : chaque visage, en revenant, recevait
un nouveau numéro. Le journal des refus donnait la cause : visage revenu **au même
endroit** (distance 0,05 à 0,14 de la diagonale), mais ressemblance des couleurs de
0,33 à 0,54, sous le seuil de 0,6. Sur une vraie caméra, la couleur varie avec la
lumière, l'angle de la tête et le bord de l'image.

Même session rejouée (la vidéo enregistrée, qui reste sur la machine) :

| Ressemblance utilisée | Personnes comptées | Numéros créés | Ré-identifications |
| --- | --- | --- | --- |
| Couleurs (avant) | 6 | 6 | 1 |
| Empreinte SFace, mémoire 90 images | 3 | 3 | 4 |
| **Empreinte SFace, mémoire 300 images** | **2** | **2** | **5** |

Les empreintes de la même personne ont donné un cosinus de 0,40 à 0,85 (seuil 0,363),
et les deux personnes n'ont jamais été confondues. Sur un même visage sous un autre
éclairage (test `test_sface_recognizes_a_face_under_other_lighting`), SFace donne
**0,92** quand la couleur tombe à **0,03**.

Coût : ~30 ms par empreinte sur CPU. Elle n'est calculée que sur les images de
détection, au plus une fois toutes les 30 images par piste (`refresh_every`) : la
vitesse du banc d'essai est inchangée (YuNet + KCF : 24 images/s).

> **Prudence** : ce résultat vient d'**une** session, qui a aussi servi à trouver le
> problème. Le seuil SFace (0,363) n'a pas été réglé dessus (c'est celui du modèle),
> mais la mémoire de 300 images l'a été. Le modèle (~37 Mo) est téléchargé au premier
> visage, ou par `python main.py --download-models`.

### Pourquoi les numéros sautaient (1, 2, 4, 7…)

Lors d'un test réel, l'écran affichait les numéros 1, 2, 4 et 7 pour deux personnes.
Le numéro affiché était alors le **numéro interne de piste** : chaque fausse détection,
chaque fragment de visage vu quelques images et chaque piste ensuite rattachée à une
autre consommaient un numéro, même s'ils n'étaient jamais comptés. Les numéros 3, 5 et
6 avaient été pris par ces fragments.

Désormais, le numéro affiché est un **numéro de personne** donné à la confirmation (la
piste a été vue 30 images), et le recollage réunit deux morceaux d'une même personne.
Sessions webcam enregistrées (restées sur la machine), rejouées avec YuNet + KCF :

| Session | Personnes réelles | Comptées |
| --- | --- | --- |
| webcam_session et ses 4 variantes (sombre, bruitée, réduite, originale) | 2 | **2** |
| session2 | 2 | 3 |
| session3 (visage souvent coupé en haut) | 2 | 4 |
| salle, `--min-face 60` (21/12) | 3 au premier plan | **3** |
| salle, autre session, `--min-face 60` | au moins 3 au premier plan | 3 |

### Le numéro volé, et le choix du seuil

Lors d'un test réel (21/12), un homme est sorti du champ et une femme est entrée
presque au même endroit. Le programme l'a « reconnue » comme lui (empreinte 0,37,
juste au-dessus du seuil publié 0,363) : **elle a pris son numéro**, et ses empreintes
ont pollué la galerie de l'homme.

Sur ces webcams, SFace a une **zone ambiguë entre 0,363 et 0,40** : on y trouve des
vraies reconnaissances (0,37-0,39) et cette fausse (0,37). Deux réglages ont été
comparés sur toutes les sessions :

| Réglage | session2 (2 réelles) | session3 (2 réelles) | Salle (3 réelles) |
| --- | --- | --- | --- |
| Seuil unique 0,363 | 2 | 3 | 2 : **numéro volé** |
| **0,40, ou 0,363 si le visage revient au même endroit** (retenu) | 3 | 4 | **3** |

Le réglage strict est retenu : un numéro en double peut être réparé plus tard par le
recollage, alors qu'un numéro volé met deux personnes sous le même numéro, pollue la
galerie et ne se corrige jamais. **Contrepartie mesurée** : sur session2 et session3,
une à deux personnes de plus sont comptées. Une **garde d'identité** complète ce
réglage : si, sur une bonne image, l'empreinte d'une piste ne ressemble plus du tout à
sa galerie (cosinus < 0,15, deux fois de suite), son cadre a sauté sur un autre visage
et la piste est coupée.

**Un visage entier, de face et éclairé est la condition d'un bon comptage** : les
erreurs restantes viennent de visages coupés par le bord, de profil ou très petits.

Test de croisement : `src/crossing.py` fabrique une vidéo où deux **vrais visages
différents** (photos d'exemple d'OpenCV) se croisent, ou se rencontrent et repartent.
Sur 12 configurations (couleurs, IoU, SFace ; détection toutes les 5 ou 15 images),
**aucun échange de numéro**. `scripts/stress_test.py` rejoue une vidéo sous 8
variantes (sombre, surexposée, réduite, saccadée, miroir, bruitée…).

## Installation

Python 3.10 ou plus récent. **OpenCV 5 a retiré KCF et CSRT** : il faut
`opencv-contrib-python` 4.x, pas le paquet `opencv-python` seul. YuNet demande
OpenCV ≥ 4.5.4.

```bash
cd backend/face_tracking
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
| `--min-face N` | Ignore les visages de moins de N pixels de large (ex. 60 : seules les personnes proches de la caméra, pas le fond d'une salle) |
| `--evaluate` | Banc d'essai des 6 combinaisons + ablation |
| `--download-models` | Télécharge les poids SSD, YuNet, SFace et les photos d'exemple |

À l'écran : un cadre plein par visage suivi, un cadre **en pointillés** pour un
visage dont la position est estimée par Kalman, le numéro de chaque visage (« ID ? »
pendant la période d'essai), la vitesse (FPS) et deux compteurs :

- **A l'ecran** : visages visibles maintenant ;
- **Personnes vues** : personnes différentes depuis le début. Une personne qui
  sort et revient garde son numéro et n'augmente pas ce total ; s'il augmente
  quand quelqu'un revient, c'est qu'elle n'a pas été reconnue.

Arrêt avec `q`, `Échap`, la croix de la fenêtre ou Ctrl+C : les résultats sont
toujours écrits. Avec la webcam et `--save`, les images brutes sont aussi
enregistrées dans `outputs/<det>_<trk>_brut.avi` (lisible même si le programme est
coupé) pour rejouer une session et analyser un problème ; ce fichier reste sur la
machine (`outputs/` n'est pas versionné).

Dans une salle avec du monde, **tous les visages sont comptés**, y compris au fond.
Lors d'un test réel, 6 « personnes vues » étaient bien 6 personnes différentes
(jusqu'à 5 visages en même temps). Les visages de moins de 40 px n'ont pas
d'empreinte SFace (trop floue) ; `--min-face 60` ignore le fond.

Avec `--save`, `outputs/` contient :

| Fichier | Contenu |
| --- | --- |
| `<det>_<trk>.mp4` | Vidéo annotée |
| `<det>_<trk>_trajectories.csv` | Une ligne par visage et par image : `frame,time_s,person_id,track_id,x,y,w,h,cx,cy,confidence` (`person_id` vide pour un fragment non confirmé) |
| `<det>_<trk>_people.csv` | Une ligne par piste, personnes d'abord : `person_id, track_id, first_frame, last_frame, frames_seen, first_s, last_s, presence_s, counted` (secondes : horloge réelle pour la webcam, position dans la vidéo sinon) |
| `<det>_<trk>_trajectories.png` | Graphique des trajets |
| `<det>_<trk>_overlay.png` | Dernière image avec les trajectoires |
| `<det>_<trk>_heatmap.png` | **Zones chaudes** : chaleur là où les visages numérotés restent (une tache par image vue, de la taille du visage), sur la première image de la scène, grille 3 × 3 avec le pourcentage du temps |
| `<det>_<trk>_zones.csv` | Les 9 zones, de la plus fréquentée à la moins fréquentée : `zone, part_du_temps, personnes` ([src/heatmap.py](src/heatmap.py)) |
| `<det>_<trk>_passages.csv` | Passages de la ligne de comptage (section `counting_line` de la config, `enabled: true`) : `person_id, track_id, frame, time_s, sens` (entree / sortie) ([src/line_counter.py](src/line_counter.py)). Option `inference.blur_faces: true` : visages pixellisés dans toutes les sorties ([src/privacy.py](src/privacy.py)). Source `--source scene` : vidéo de démonstration ([src/demo_scene.py](src/demo_scene.py)). |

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

> **Mise à jour du 19/12/2026** (pistes à l'essai, numéros de personne, recollage) :
> les changements de numéro sont maintenant mesurés sur le **numéro affiché**. Résultat :
> **0 changement sur les 6 combinaisons** (Haar, DNN, YuNet × KCF, CSRT), et le succès
> du suivi passe à 0,95 avec YuNet + KCF. **Contrepartie mesurée** : sur ce banc
> de 50 images, où les visages sont « à l'essai » presque tout le temps, la détection
> tourne toutes les 3 images pendant l'essai ; YuNet + KCF passe d'environ 11 à
> 5 images/s (mesures alternées avec l'ancienne version, machine chargée). Les
> FPS du tableau ci-dessous datent d'avant ce changement. Réduire ce coût est la
> prochaine étape.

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

- **Sans YuNet, la ré-identification repose sur la couleur**, peu fiable sur une vraie
  webcam (voir plus haut). Avec YuNet, l'empreinte SFace est bien plus sûre, mais deux
  jumeaux ou deux visages très flous peuvent encore être confondus.
- KCF ne gère pas le changement d'échelle ; la détection adaptative rattrape le
  décrochage, mais pas avant que le tracker ait échoué.
- Le banc synthétique n'est pas YouTube Faces. Il fixe le protocole et donne des
  chiffres reproductibles ; il ne remplace pas les profils et les coupures du jeu réel.
- La séquence de test contient deux copies **du même visage** : la couleur ne peut
  pas les distinguer, c'est la distance (`max_distance`) qui fait le travail.

## Pistes

- Un visage coupé par le bord ou de profil donne une empreinte peu fiable : la même
  personne peut alors recevoir deux numéros (session3 ci-dessus).
- Un nouveau visage affiche « ID ? » pendant ~30 images (1 s à 30 img/s, ~3 s à
  9 img/s) avant de recevoir son numéro.
- Mesurer la ré-identification sur plusieurs vraies vidéos, avec des personnes
  différentes de celles qui ont servi à régler la mémoire.
- ByteTrack ou OC-SORT (association en deux passes, détections faibles comprises).
- Une évaluation sur le split complet de YouTube Faces une fois le CSV de boîtes préparé.
