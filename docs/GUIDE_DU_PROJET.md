# Guide du projet : organisation et rôle de chaque fichier

**Auteurs :** Yahya Baid · Wenn Bouka · Ahmed Raoui · 2026  
**Encadrement :** Houda Orchi · EMSI

Ce guide explique comment le dépôt est rangé, puis à quoi sert **chaque fichier**.
Pour les résultats et la méthode, voir le [rapport](RAPPORT.md) ; pour installer et lancer,
voir le [README](../README.md).

---

## 1. Organisation générale : back-end et front-end séparés

```
projet-vision/
├── backend/                  LE CALCUL (aucune interface graphique)
│   ├── face_tracking/        moteur 1 : compter et suivre les clients (visages)
│   └── ocr_extraction/       moteur 2 : lire les tickets de caisse (OCR)
├── frontend/                 L'INTERFACE WEB (Streamlit), aucun calcul de vision
├── docs/                     rapport, guide, diaporama, images, vidéo de démonstration
├── scripts/                  fabrication des vidéos de soutenance
├── .github/workflows/        intégration continue (tests et Docker à chaque envoi)
├── .streamlit/               thème sombre de l'interface
├── Dockerfile                tout le projet dans une image, lancé en une commande
├── requirements.txt          installe back-end et front-end d'un coup
└── LICENSE, README.md
```

**Le principe : chaque partie fonctionne seule.**

- Chaque moteur du **back-end** est un programme complet : il se lance en ligne de
  commande (`python main.py ...`), a sa configuration, ses tests et son README. Il ne
  sait rien de l'interface.
- Le **front-end** ne fait aucun calcul de vision. Il appelle les moteurs comme on le
  ferait dans un terminal (un sous-processus par analyse), dans un dossier temporaire,
  puis lit les fichiers qu'ils produisent (CSV, JSON, images, vidéo) et les met en forme.
- Pourquoi des sous-processus ? Les deux moteurs ont chacun un paquet Python nommé `src` ;
  importés dans le même programme, ils entreraient en collision. Le sous-processus les
  isole, et le contrat entre back et front se résume à des **fichiers de sortie**
  documentés.

Chaque moteur suit le même plan :

| Dossier ou fichier | Rôle |
| --- | --- |
| `main.py` | point d'entrée en ligne de commande |
| `config/config.yaml` | tous les réglages, commentés (aucun nombre magique dans le code) |
| `src/` | le code, un module par étape |
| `tests/` | tests automatiques (`pytest -q`) |
| `scripts/` | outils d'évaluation et de génération de données |
| `notebooks/demo.ipynb` | démonstration pas à pas |
| `models/`, `outputs/`, `data/` | modèles téléchargés, résultats, données : **non versionnés** |
| `requirements.txt`, `pyproject.toml`, `pytest.ini` | dépendances, style (ruff), tests |

---

## 2. Back-end, moteur 1 : `backend/face_tracking/` (clients)

Lancement : `cd backend/face_tracking && python main.py --source 0` (webcam), une vidéo,
une photo, un dossier d'images, ou `synthetic` (séquence de démonstration).

### Code (`src/`)

| Fichier | Rôle |
| --- | --- |
| `data_loader.py` | Ouvre la source : webcam, vidéo, **photo seule**, dossier d'images, séquence synthétique. Donne les images une à une. |
| `preprocessing.py` | Prépare l'image : gris, égalisation d'histogramme, CLAHE (contraste local), utile en faible lumière. |
| `detection.py` | Trois détecteurs de visages au choix : **YuNet** (conseillé, donne aussi 5 points du visage), Haar (très rapide), SSD ResNet-10. Téléchargement des modèles. |
| `association.py` | Briques du suivi : **algorithme hongrois** (relier détections et pistes), coût IoU + apparence, **filtre de Kalman** (prédire la position), trackers OpenCV KCF / CSRT. |
| `face_embedding.py` | **Empreinte SFace** : 128 nombres par visage, alignés sur les yeux ; deux empreintes proches (cosinus ≥ 0,363) = même personne. |
| `identity.py` | Mémoire des identités : galeries d'empreintes, **ré-identification** d'une personne qui revient, **garde d'identité** (empêche de voler le numéro d'un autre), **recollage** des pistes en double. |
| `tracking.py` | Chef d'orchestre du suivi : à chaque image, détecte (toutes les N images), suit, associe, gère la **période d'essai** (un visage n'est numéroté qu'après 30 images, d'où des numéros sans trou). |
| `inference.py` | Boucle principale : lit la source, appelle le suivi, dessine les cadres, mesure le temps, écrit les **sorties** (vidéo annotée, CSV, graphiques, zones chaudes). Sur une photo, chaque visage est compté directement. |
| `line_counter.py` | **Ligne de comptage** : une ligne virtuelle (verticale ou horizontale) ; chaque visage confirmé qui la franchit compte une **entrée** ou une **sortie** selon le sens, avec une marge contre les tremblements. |
| `privacy.py` | **Floutage** : pixellise les visages suivis dans tout ce qui est exporté (option `inference.blur_faces`). |
| `demo_scene.py` | Fabrique la **vidéo de démonstration** (`--source scene`) avec deux visages publics d'OpenCV : une personne reste, l'autre entre, ressort et revient. |
| `heatmap.py` | **Zones chaudes** : carte de chaleur des endroits où les clients restent, et classement des 9 zones de l'image (part du temps, nombre de personnes). |
| `diagnostics.py` | Explique **pourquoi** aucun visage n'est trouvé (trop sombre, flou, visage trop petit…), affiché à l'utilisateur. |
| `mot_metrics.py` | Mesures standard du suivi : **MOTA**, **IDF1**, changements d'identité, sans dépendance externe. |
| `evaluation.py` | Évaluation : détection, suivi, vitesse, ablation d'éclairage. |
| `crossing.py` | Séquence de test où deux vrais visages différents se croisent (vérifie qu'ils ne s'échangent pas leur numéro). |
| `utils.py` | Outils communs : configuration, journal, géométrie des boîtes, structure `Track` (une piste). |

### Sorties (dossier `outputs/`), le contrat avec le front-end

| Fichier | Contenu |
| --- | --- |
| `<det>_<trk>.mp4` | vidéo annotée |
| `<det>_<trk>_trajectories.csv` | une ligne par visage et par image |
| `<det>_<trk>_people.csv` | une ligne par personne : arrivée, départ, présence |
| `<det>_<trk>_trajectories.png`, `_overlay.png` | graphiques des trajets |
| `<det>_<trk>_heatmap.png`, `_zones.csv` | zones chaudes |
| `<det>_<trk>_passages.csv` | passages de la ligne : personne, image, instant, sens (si `counting_line.enabled`) |

### Outils (`scripts/`) et tests

| Fichier | Rôle |
| --- | --- |
| `scripts/annotate.py` | Fabrique la vérité terrain d'une vraie vidéo (semi-automatique, étiquetage humain). |
| `scripts/evaluate_real.py` | Mesure MOTA, IDF1 et personnes comptées sur une vidéo annotée ; ablation des briques. |
| `scripts/stress_test.py` | Rejoue une vidéo sous perturbations (flou, bruit, sombre) et vérifie le comptage. |
| `tests/` (75 tests) | métriques calculées à la main, association, Kalman, détection, garde d'identité, photo de deux personnes, zones chaudes… |

---

## 3. Back-end, moteur 2 : `backend/ocr_extraction/` (tickets)

Lancement : `cd backend/ocr_extraction && python main.py --input ticket.jpg` (image, PDF,
texte ou dossier entier). Résultat : une fiche JSON par document et un CSV récapitulatif.

### Code (`src/`)

| Fichier | Rôle |
| --- | --- |
| `data_loader.py` | Charge les images, PDF et textes ; charge le jeu de tickets réels SROIE. |
| `preprocessing.py` | PDF → images, gris, débruitage, **redressement** (Hough), **agrandissement des petites images** (WhatsApp). |
| `ocr.py` | Moteurs OCR : **Tesseract** (français + anglais, par défaut) ou EasyOCR ; texte ligne par ligne avec positions ; **relecture** avec d'autres réglages si le total n'est pas prouvé. |
| `extraction_rules.py` | Toutes les **règles** : réparation des erreurs d'OCR (`O`→`0`, `T0TAL`), dates (y compris abîmées), total (mots-clés, espèces − monnaie rendue), TVA, société (enseignes connues, même mal lues), adresse, paiement, articles. |
| `line_classifier.py` | Petit modèle appris sur SROIE (TF-IDF + régression logistique) : devine le rôle d'une ligne quand une règle ne trouve rien. |
| `extractor.py` | Chef d'orchestre : prétraitement → OCR → règles → classifieur → **contrôles** (articles = total, total prouvé par le paiement) → fiche finale. |
| `evaluation.py` | Mesure l'exactitude par champ sur SROIE et compare les trois méthodes (règles, modèle, hybride). |
| `utils.py` | Structures (champ, fiche), configuration, vérification de Tesseract et Poppler. |

### Outils (`scripts/`), données et tests

| Fichier | Rôle |
| --- | --- |
| `scripts/download_sroie.py` | Télécharge un échantillon du jeu public SROIE (tickets réels). |
| `scripts/score_rules.py` | Note rapide des règles sur SROIE (texte officiel, sans OCR). |
| `scripts/check_consistency.py` | Mesure le contrôle « articles = total » sur SROIE. |
| `scripts/compare_engines.py` | Compare Tesseract et EasyOCR sur de vraies photos. |
| `scripts/make_test_receipts.py` | Génère 12 tickets français × 3 qualités (scan, photo, WhatsApp) avec leur vérité. |
| `scripts/score_test_receipts.py` | Lit ces tickets générés et les compare à la vérité. |
| `data/test_receipts/` | Les 36 tickets générés et `verite.json` (aucune donnée personnelle). |
| `tests/` (86 tests) | règles (dates, total, enseignes, **dirham et arabe**), chaîne complète, qualité, lecture de bout en bout de tickets générés. |

---

## 4. Front-end : `frontend/` (interface web)

Lancement, depuis la racine : `streamlit run frontend/streamlit_app.py`, puis
http://localhost:8501.

| Fichier | Rôle |
| --- | --- |
| `streamlit_app.py` | L'interface entière, en cinq pages : **Accueil** (présentation, chiffres, aperçu en onglets), **Clients** (webcam, vidéo, photo, démo → tableau de bord : personnes, présence, courbe, zones chaudes, exports), **Tickets** (dépôt → fiche avec total, badge de vérification, tuiles par champ), **Bilan** (conversion, panier moyen, chiffre d'affaires, historique, affluence par heure, export Excel), **Résultats** (mesures et limites). Bouton **Démo en un clic**, ligne de comptage et floutage, langue arabe, adresse pour téléphone. Contient aussi le style (thèmes clair et sombre, téléphone, animations). |
| `history.py` | **Historique SQLite** (`frontend/data/historique.sqlite`, non versionné) : analyses, visiteurs avec heure d'arrivée, tickets ; bilan par jour, affluence par heure, export Excel, semaine simulée pour la démo (base à part). |
| `store_metrics.py` | Calcul du **bilan du point de vente** : taux de conversion, panier moyen, chiffre d'affaires, TVA, moyens de paiement. Séparé de l'affichage pour être testé seul. |
| `test_app.py` | Tests de l'interface : chaque page se charge, clic réel sur « Lancer l'analyse », sur l'exemple du Bilan et sur « Démo en un clic ». |
| `test_history.py`, `conftest.py` | Tests de l'historique ; chaque test écrit dans sa propre base. |
| `test_store_metrics.py` | Tests du calcul du bilan. |
| `assets/` | Logo du site : icône (onglet du navigateur, barre du haut) et logo avec le nom. |
| `requirements.txt` | Dépendances de l'interface (Streamlit, openpyxl pour l'export Excel). |

Les thèmes sombre et clair sont dans `.streamlit/config.toml` (racine), lus au lancement ; l'interface suit le réglage du système.

---

## 5. Documentation, démonstration et outillage

| Fichier | Rôle |
| --- | --- |
| `README.md` | Présentation, installation, utilisation de chaque partie, résultats. |
| `docs/RAPPORT.md` | Rapport détaillé (source) : méthodes, problèmes rencontrés et solutions, évaluation, limites, captures d'écran. |
| `docs/Rapport_projet_vision.pdf`, `.docx` | Le même rapport en PDF et en Word, avec page de titre et figures. |
| `docs/make_logo.py` | Dessine le logo du projet (icône et versions avec le nom). |
| `docs/images/logos/` | Logo du projet pour fond clair et logos de l'EMSI (vert et blanc). |
| `docs/make_report.py` | Régénère le Word et le PDF à partir de `RAPPORT.md` (Windows, Word installé). |
| `docs/GUIDE_DU_PROJET.md` | Ce guide. |
| `docs/soutenance/soutenance_projet_vision.pptx` | Diaporama de soutenance (12 diapositives, notes de l'orateur). |
| `docs/soutenance/make_deck.js` | Programme qui fabrique le diaporama (pptxgenjs), pour le refaire après une modification. |
| `docs/images/` (dont `ecrans/`, captures de l'interface), `docs/videos/demo_suivi.mp4` | Illustrations et vidéo de démonstration, faites uniquement avec des images publiques (exemples d'OpenCV, tickets générés). |
| `scripts/make_demo_videos.py` | Fabrique les vidéos de soutenance (suivi, webcam, OCR, interface) en MP4 lisible par PowerPoint. |
| `.github/workflows/tests.yml` | À chaque envoi sur GitHub : style et tests des deux moteurs (Python 3.11 et 3.13), tests de l'interface, construction de l'image Docker et lancement dans le conteneur. |
| `Dockerfile`, `.dockerignore` | Image unique (Tesseract, Poppler, modèles inclus) : `docker build -t projet-vision .` puis `docker run -p 8501:8501 projet-vision`. |
| `requirements.txt` | `pip install -r requirements.txt` installe les deux moteurs et l'interface. |
| `.gitignore` | Exclut l'environnement Python, les modèles, les sorties et les données (dont les vidéos avec de vrais visages). |
| `LICENSE` | Licence MIT. |

---

## 6. Ce qui a été construit, étape par étape

1. **Suivi de visages** : détection (YuNet), suivi (KCF + Kalman), association
   (hongrois), puis ré-identification par empreinte SFace. Les essais à la webcam ont
   révélé des défauts, corrigés un à un : doublons (2 personnes affichées 5), numéros
   avec trous (1, 2, 4, 7), numéro volé, photo à 0 personne, visages lointains.
2. **Évaluation réelle du suivi** : deux vidéos annotées image par image, MOTA et IDF1
   implémentés, ablation (IDF1 0,74 ; 14 → 3 personnes comptées grâce à la
   ré-identification).
3. **OCR des tickets** : chaîne Tesseract + règles + classifieur, puis améliorations
   sur un vrai petit ticket envoyé par WhatsApp : agrandissement, relecture, total
   **prouvé par le paiement** (espèces − monnaie rendue), dates abîmées réparées,
   enseigne mal lue reconnue.
4. **Évaluation de l'OCR** : 200 tickets réels SROIE (total 89 %) et 36 tickets français
   générés (100 % en scan et photo).
5. **Interface web** : quatre pages, thème sombre, animations, tableau de bord, fiche
   de ticket ; puis la page **Bilan** et les **zones chaudes**.
6. **Qualité** : 178 tests, intégration continue, Docker vérifié automatiquement,
   documentation, rapport, diaporama, vidéos de soutenance.
7. **Organisation finale** : séparation `backend/` / `frontend/`.
8. **Dernières fonctions** : entrées/sorties à une ligne virtuelle, floutage des visages, historique SQLite (bilan par jour, affluence par heure, export Excel), tickets marocains (arabe, dirham), démo en un clic, thème clair et version téléphone.

## 7. Vie privée

Tout le calcul reste sur l'ordinateur. Les empreintes de visage ne sont jamais
enregistrées. Aucune vidéo, photo de visage réel ou document personnel n'est dans le
dépôt : seules des images publiques (exemples d'OpenCV) et des tickets générés y sont.
