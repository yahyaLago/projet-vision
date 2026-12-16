# OCR-Based Information Extraction from Images and PDFs

Extraction structurée de reçus et de factures : société, date, adresse, total,
et numéro de facture. Le numéro de facture n'existe pas dans SROIE (ICDAR 2019) ;
il est ajouté comme extension, évaluée à part. Tout le calcul tourne sur CPU.

## Objectif

Partir d'une image ou d'un PDF, lire le texte avec Tesseract, puis remplir une
fiche JSON. Trois stratégies sont comparées : des règles, un classifieur de
lignes, et un hybride qui fait choisir la ligne par le modèle puis normalise
la valeur par une expression régulière.

## Architecture

```mermaid
flowchart LR
  doc["Image ou PDF"] --> pdf["PDF vers images, 150 DPI"]
  pdf --> pre["Gris, débruitage, deskew, binarisation"]
  pre --> ocr["Tesseract : texte, mots, confiance"]
  ocr --> rules["Règles : date, total, facture, société, adresse"]
  ocr --> ml["TF-IDF caractères + régression logistique"]
  rules --> hybrid["Hybride"]
  ml --> hybrid
  hybrid --> json["JSON par document et CSV de lot"]
```

| Module | Rôle |
| --- | --- |
| `src/data_loader.py` | SROIE (`img`, `box`, `entities`), corpus synthétique, images et PDF |
| `src/preprocessing.py` | Poppler / pdf2image, Otsu ou seuillage adaptatif, redressement |
| `src/ocr.py` | `image_to_string`, `image_to_data`, regroupement en lignes, filtre de confiance |
| `src/extraction_rules.py` | Expressions documentées et normalisation ISO / float |
| `src/line_classifier.py` | Étiquettes `company`, `date`, `address`, `total`, `other`, export joblib |
| `src/extractor.py` | Modes `rules`, `ml`, `hybrid` |
| `src/evaluation.py` | Exact match, F1, matrice de confusion, CER/WER, ablation |

Aucun seuil n'est écrit dans le code : `config/config.yaml`.

## Installation

```bash
cd ocr_extraction
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tesseract et Poppler ne sont pas des paquets pip.

### Windows

- Tesseract : installateur UB Mannheim, <https://github.com/UB-Mannheim/tesseract/wiki>.
  Cochez les langues English et French, puis ajoutez le dossier d'installation au `PATH`,
  ou renseignez `runtime.tesseract_cmd`.
- Poppler : <https://github.com/oschwartz10612/poppler-windows/releases>.
  Ajoutez `Library\bin` au `PATH`, ou renseignez `runtime.poppler_path`.

### Linux

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra poppler-utils
```

Au démarrage d'une image ou d'un PDF, le programme vérifie les deux binaires et
affiche cette procédure s'il en manque un. Un fichier `.txt` déjà reconnu peut
être traité sans Tesseract.

## Données

SROIE (Kaggle, ICDAR 2019) se place dans `paths.sroie_dir`. Le chargeur reconnaît
`train/img`, `train/box`, `train/entities` (et `test`). Les boîtes du jeu sont
le texte OCR officiel : elles servent à entraîner le classifieur en alignant
chaque ligne sur la vérité terrain. Les images du jeu peuvent aussi repasser
par Tesseract.

Sans ce dossier, `--evaluate` construit 240 reçus synthétiques (société, date
sous plusieurs formats, adresse, total, numéro de facture, parfois un sous-total).
Ce corpus vérifie le pipeline. Ce n'est pas un score SROIE.

## Utilisation

```bash
python main.py --input recu.jpg --mode hybrid --output outputs/run
python main.py --input factures/ --mode rules --dpi 150 --no-deskew --output outputs/lot
python main.py --input document.pdf --mode hybrid --deskew
python main.py --evaluate
```

Chaque document produit un JSON. `summary.csv` reprend la valeur et la confiance
de chaque champ. La date est en `AAAA-MM-JJ`, le total est un flottant.

```bash
pytest
ruff check src main.py tests
black src main.py tests
```

## Résultats

Jeu de test : 72 reçus synthétiques tenus à l'écart de l'entraînement
(240 documents, graine 42, 1 107 lignes d'apprentissage). Protocole à un champ
par document : exact match, puis précision, rappel et F1.

| Mode | Société | Date | Adresse | Total | Facture | Micro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Règles | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Classifieur | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Hybride | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Ces 1,00 ne se lisent pas comme un résultat SROIE. Les reçus sont engendrés
avec les mêmes formes que les règles (dates `JJ/MM/AAAA`, `JJ-MM-AA`,
`12 Jan 2024`, totaux `TOTAL` / `AMOUNT DUE` / `NET A PAYER`). Ils prouvent que
les trois chemins se rejoignent quand le texte est propre. Le classifieur voit
des classes bien séparées : capitale en tête de page, date, voie, montant.

### Erreur corrigée pendant la validation

Une première mesure donnait un F1 d'adresse de **0,71** et un F1 micro de **0,94**.
La ligne `FACTURE N F-10028` était collée à l'adresse. Le motif « cinq chiffres »
du code postal acceptait `10028` dans l'identifiant `F-10028`. Le motif exige
maintenant que ces cinq chiffres ne soient pas collés à un tiret ou à une lettre,
et une ligne déjà reconnue comme facture n'entre plus dans l'adresse. C'est
exactement le genre de collision qu'un reçu réel produit : un numéro interne
ressemble à un code postal, un sous-total ressemble au total.

Sur un vrai ticket, les règles restent fragiles dès que le libellé change
(`AMT`, `NETTO`, total écrit à la main). Le classifieur rattrape une partie de
ces variantes s'il a vu SROIE, mais il se trompe de ligne quand plusieurs
montants coexistent. L'hybride est fait pour ce cas : le modèle propose la
ligne, l'expression régulière refuse un candidat qui n'a pas la forme attendue,
et la date ou le total reviennent à la règle si les deux désaccordent.

### OCR et ablation

Tesseract n'était pas installé sur la machine de mesure. Le CER, le WER et
l'ablation deskew / binarisation / `--psm` sont donc marqués `tesseract_absent`
dans `outputs/evaluation/`. Le redressement lui-même est testé : une page de
lignes tournée de 8 degrés est réestimée à moins de 1,5 degré près. Dès que
Tesseract est dans le `PATH`, `python main.py --evaluate` remplit ces tableaux.

Le deskew aide les photos de tickets posés de travers et blesse une page déjà
droite si l'angle estimé est instable : il est borné par `max_deskew_degrees`.
La binarisation d'Otsu aide un scan contraste et supprime les gris utiles d'une
photo. Le mode `--psm 6` suppose un bloc de texte ; un reçu très aéré se lit
mieux en `--psm 4` ou `11`. L'ablation sert à choisir, pas à figer un réglage.

## Limites

- SROIE n'annote pas le numéro de facture. Le champ est une extension : le
  classifieur ne l'apprend pas, seule la règle le remplit. Sans le mot
  `FACTURE`, `INVOICE` ou `N°`, il reste vide.
- Une date `04/05/2024` est ambiguë. Le défaut est le jour d'abord
  (`date_day_first`), le format français. Un ticket américain sera lu à l'envers
  tant que les deux nombres sont inférieurs ou égaux à 12.
- Plusieurs montants : le mot-clé le plus prioritaire gagne (`GRAND TOTAL`
  avant `TOTAL`, `SUBTOTAL` traité à part pour ne pas contenir `TOTAL`).
  Un libellé inconnu fait manquer le total.
- Reçu froissé, tampon, logo : Tesseract casse les mots, les règles ne
  retrouvent plus la forme, et l'alignement SROIE qui a entraîné le modèle
  ne ressemble plus à la ligne lue.

## Pistes

- LayoutLM ou Donut si une GPU est disponible : ils lisent la mise en page,
  pas seulement la ligne.
- PaddleOCR à la place de Tesseract sur les tickets froissés, toujours sur CPU.
- Un champ facture appris, à condition d'annoter un échantillon à la main :
  SROIE ne suffit pas.
- Une validation croisée du classifieur sur le split officiel SROIE Task 3
  une fois le jeu Kaggle en place.
