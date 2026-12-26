# OCR-Based Information Extraction from Images and PDFs

Extraction structurée de reçus et de factures : société, date, adresse, total,
numéro de facture, et champs complémentaires (TVA, moyen de paiement, devise, liste
des articles). Tout le calcul tourne sur CPU. Les résultats sont mesurés sur de
**vrais tickets** du jeu SROIE (ICDAR 2019).

![Exemple sur un reçu réel](../../docs/images/exemple_ocr.png)

## Objectif

Partir d'une image ou d'un PDF, lire le texte (Tesseract ou EasyOCR), puis remplir
une fiche JSON. Trois stratégies sont comparées : des règles, un classifieur de
lignes, et un hybride qui combine les deux.

## Architecture

```mermaid
flowchart LR
  doc["Image ou PDF"] --> pdf["PDF vers images, 150 DPI"]
  pdf --> pre["Gris, débruitage, redressement"]
  pre --> ocr["OCR : Tesseract ou EasyOCR"]
  ocr --> rules["Règles : date, total, facture, société, adresse"]
  ocr --> ml["TF-IDF caractères + régression logistique"]
  rules --> hybrid["Hybride"]
  ml --> hybrid
  hybrid --> extra["TVA, paiement, devise, articles"]
  extra --> json["JSON par document et CSV de lot"]
```

| Module | Rôle |
| --- | --- |
| `src/data_loader.py` | SROIE (`img`, `box`, `entities`/`key`), corpus synthétique, images et PDF |
| `src/preprocessing.py` | Poppler / pdf2image, Otsu ou seuillage adaptatif, redressement |
| `src/ocr.py` | Moteurs **Tesseract** et **EasyOCR** derrière une même interface, regroupement en lignes |
| `src/extraction_rules.py` | Expressions documentées, normalisation ISO / float, **ordre des dates**, **TVA, paiement, devise, articles** |
| `src/line_classifier.py` | Étiquettes `company`, `date`, `address`, `total`, `other`, export joblib |
| `src/extractor.py` | Modes `rules`, `ml`, `hybrid` |
| `src/evaluation.py` | Exact match, F1, matrice de confusion, CER/WER, ablation (sur les vraies photos) |
| `scripts/download_sroie.py` | Télécharge un échantillon de reçus réels SROIE |
| `scripts/score_rules.py` | Mesure les règles en quelques secondes (sans OCR) |
| `scripts/compare_engines.py` | Compare Tesseract et EasyOCR sur de vraies photos |
| `scripts/check_consistency.py` | Mesure le contrôle de cohérence sur les reçus SROIE |

Aucun seuil n'est écrit dans le code : tout est dans `config/config.yaml`, commenté.

## Installation

```bash
cd backend/ocr_extraction
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tesseract et Poppler ne sont pas des paquets pip.

### Windows

Le plus simple, avec `winget` (inclus dans Windows 10/11) :

```powershell
winget install --id UB-Mannheim.TesseractOCR -e --source winget
winget install --id oschwartz10612.Poppler -e --source winget
```

Ou à la main :

- Tesseract : installateur UB Mannheim, <https://github.com/UB-Mannheim/tesseract/wiki>.
- Poppler : <https://github.com/oschwartz10612/poppler-windows/releases>, dossier `Library\bin`.

Le programme trouve Tesseract dans `C:\Program Files\Tesseract-OCR` et Poppler dans le
dossier d'installation de winget même s'ils ne sont pas dans le `PATH`. Sinon,
renseignez `runtime.tesseract_cmd` et `runtime.poppler_path`.

**Langues** : l'installateur Windows n'installe souvent que l'anglais, et son dossier
n'est pas modifiable sans droits administrateur. Les langues manquantes (le français,
`fra`) sont donc **téléchargées automatiquement** dans `models/tessdata` au premier
lancement, sans droits particuliers.

### Linux

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra poppler-utils
```

### Moteur EasyOCR (optionnel)

EasyOCR est un réseau de neurones (détection CRAFT + reconnaissance CRNN). Il est
fourni comme **alternative** à essayer sur des photos prises au téléphone
(perspective, ombres). Sur les scans SROIE, il est **moins bon et 4 fois plus lent**
que Tesseract (voir [les résultats](#reçus-réels--chaîne-complète-photo--ocr--champs)) :
Tesseract reste le moteur par défaut.

> ⚠️ **Ne faites pas `pip install easyocr` tout court** : il installe
> `opencv-python-headless`, qui écrase `opencv-contrib-python` et supprime les
> trackers KCF/CSRT du projet de suivi de visages. Installez-le ainsi :

```bash
pip install --no-deps easyocr
pip install -r requirements-easyocr.txt
```

PyTorch (CPU) pèse quelques centaines de Mo ; EasyOCR télécharge ses modèles
(~100 Mo) au premier lancement. EasyOCR reçoit l'image **d'origine** : il a été
entraîné sur des photos naturelles, et la binarisation lui fait perdre du texte.

## Données

### Reçus réels (SROIE)

```bash
python scripts/download_sroie.py --count 100              # reçus 0 à 99
python scripts/download_sroie.py --count 100 --start 100  # reçus 100 à 199
```

Le script récupère les reçus depuis le miroir public
[zzzDavid/ICDAR-2019-SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE) (licence MIT)
et les range au format officiel dans `data/sroie/train/` : `img/` (photo), `box/`
(texte officiel ligne par ligne) et `key/` (vérité terrain). Le jeu complet est aussi
sur Kaggle (compte requis) ; il se place au même endroit.

`--evaluate` utilise automatiquement ces reçus réels. Sans eux, il construit 240 reçus
synthétiques, qui vérifient le pipeline mais **surestiment largement** la qualité
(F1 de 1,00, contre ~0,79 sur des reçus réels).

## Utilisation

```bash
python main.py --input recu.jpg --mode hybrid --output outputs/run
python main.py --input factures/ --mode rules --dpi 150 --no-deskew --output outputs/lot
python main.py --input document.pdf --mode hybrid --deskew
python main.py --input photo_telephone.jpg --engine easyocr
python main.py --evaluate
```

| Option | Rôle |
| --- | --- |
| `--input` | Image, PDF, `.txt` (texte déjà reconnu) ou dossier |
| `--mode` | `rules`, `ml` ou `hybrid` (conseillé) |
| `--engine` | `tesseract` (défaut) ou `easyocr` |
| `--output` | Dossier des JSON et du CSV |
| `--dpi` | Résolution de conversion des PDF |
| `--deskew` / `--no-deskew` | Active ou non le redressement |
| `--evaluate` | Banc d'essai complet |

Chaque document produit un JSON :

Exemple réel : sortie de `python main.py --input data/sroie/train/img/150.jpg`
(reçu SROIE n° 150, `raw_text` abrégé) :

```json
{
  "source": "data\\sroie\\train\\img\\150.jpg",
  "fields": {
    "company":        {"value": "SWC ENTERPRISE SDN BHD", "confidence": 0.999, "evidence": "SWC ENTERPRISE SDN BHD", "method": "hybrid"},
    "date":           {"value": "2018-03-28", "confidence": 0.9654, "evidence": "002 28/03/2018 10:36:13", "method": "hybrid"},
    "address":        {"value": "5-7, JALAN HAHAGONI 7/1 SEKSYEN 4, BANDAR UTAMA, 44300 BATANG KALI, SELANGOR", "confidence": 0.957, "evidence": "5-7, JALAN HAHAGONI 7/1", "method": "hybrid"},
    "total":          {"value": 30.0, "confidence": 0.98, "evidence": "Total 30.00", "method": "hybrid"},
    "invoice_number": {"value": "00518087100028", "confidence": 0.85, "evidence": "Tax Invoice No : 00518087100028", "method": "hybrid"},
    "vat":            {"value": null, "confidence": 0.0, "evidence": "", "method": "hybrid"},
    "payment_method": {"value": "cash", "confidence": 0.7, "evidence": "Cash 50.00", "method": "hybrid"},
    "currency":       {"value": "MYR", "confidence": 0.7, "evidence": "651 Sunnary Amount (RM) Tax (RH)", "method": "hybrid"}
  },
  "items": [
    {"label": "0025679",               "code": "0025679", "quantity": 3, "price": 24.0},
    {"label": "0025679",               "code": "0025679", "quantity": 1, "price": 7.0},
    {"label": "STAR 12X13 (1X180)",    "code": "0020323", "quantity": 1, "price": 1.0},
    {"label": "STAR 15K16 AA (1K120)", "code": "0020324", "quantity": 1, "price": 1.8}
  ],
  "date_order": "date non ambigue dans le document (28/03/2018)",
  "checks": {
    "status": "ok", "items_sum": 33.8, "discounts": -3.8, "expected_total": 30.0,
    "total": 30.0, "difference": 0.0, "rule": "articles + remises",
    "message": "articles + remises = 30.00 = total lu (30.00)"
  },
  "raw_text": "SWC ENTERPRISE SDN BHD\n(1125830-V)\n5-7, JALAN HAHAGONI 7/1\n..."
}
```

Ce qu'il faut remarquer :

- les cinq champs principaux sont justes ;
- `vat` est vide : la TVA est sur la ligne `S(6%) 28.30 1.70`, dans un tableau
  récapitulatif sans mot-clé `GST`/`TAX` sur la même ligne. C'est une limite connue ;
- la devise vient d'une ligne mal lue par l'OCR (`Sunnary Anount (RM)`, réparé en
  `Amount`) : `RM` suffit ;
- les articles 3 et 4 ont leur **nom lu sur la ligne du dessus** (`STAR 12X13 (1X180)`),
  et leur code produit rangé dans `code`. Les deux premiers n'ont que leur code :
  la ligne au-dessus est l'en-tête de colonnes `OPEN CODE-SR ITEM`, pas un nom.
  `STAR 15K16` au lieu de `15X16` est une erreur de lecture de Tesseract ;
- la quantité (`3x8.00` ⇒ 3) et le prix de ligne (24,00) sont corrects ; la remise
  `-3.80` est mise de côté pour le contrôle ;
- **contrôle de cohérence** : 24 + 7 + 1 + 1,80 − 3,80 = 30,00 = total imprimé. Les
  deux sources se confirment, la confiance du total passe de 0,91 à **0,98**.

- `confidence` : score entre 0 et 1 ; `evidence` : la ligne du ticket d'où vient la valeur.
- `date` est au format `AAAA-MM-JJ`, `total` et `vat` sont des nombres.
- `payment_method` vaut `card`, `cash`, `cheque` ou `mobile`.
- `currency` : code ISO (`EUR`, `USD`, `GBP`, `MYR`).
- `items` : articles achetés, entre l'en-tête et la ligne de total ; `code` est le code
  produit quand le ticket en imprime un (sinon `null`).
- `date_order` explique **pourquoi** la date a été lue jour/mois ou mois/jour.
- `checks` : contrôle articles + remises = total. `status` vaut `ok` (confirmé),
  `ecart` (à vérifier : un article ou le total est mal lu) ou `incomplet` (pas de
  total ou pas d'articles).

`summary.csv` reprend une ligne par document (valeur et confiance de chaque champ,
nombre d'articles, résultat du contrôle de cohérence). Pour vérifier un lot de
tickets à la main, triez sur la colonne `consistency` : les `ecart` d'abord.

```bash
pytest
ruff check src main.py tests scripts
```

## Comment sont extraits les champs

| Champ | Règle |
| --- | --- |
| **Société** | Une ligne de l'en-tête qui porte une forme juridique (`SDN BHD`, `ENTERPRISE`, `SARL`, `LTD`…) ; sinon les premières lignes en capitales. Les numéros d'enregistrement accolés (`(SA0264195-T)`) sont retirés. |
| **Date** | Première date valide. L'ordre jour/mois est **déduit du ticket** (voir ci-dessous). |
| **Adresse** | La ligne du code postal **et les lignes d'adresse qui la précèdent** (numéro, rue, quartier), plus la région si elle suit. On s'arrête aux téléphones, numéros d'enregistrement, etc. |
| **Total** | Ligne avec le mot-clé le plus fiable (`GRAND TOTAL` > `NETT TOTAL` > `TOTAL ROUNDED` > … > `TOTAL`). Sont écartés : `TOTAL QTY` (quantité), `SUB TOTAL`, `TOTAL EXCL GST`, `TOTAL GST` (taxe seule), remises. À égalité, le plus grand montant. Le sous-total ne sert qu'en dernier recours. |
| **N° de facture** | Jeton qui suit `FACTURE`, `INVOICE`, `N°`… et **contient un chiffre** (`NO. 5, JALAN…` est un numéro de rue). |
| **TVA** | Montant d'une ligne `TVA`, `GST`, `VAT`, `TAX`, le taux (`20 %`) étant ignoré. |
| **Paiement** | Mots-clés `VISA`, `CB`, `CARTE`, `CASH`, `ESPECES`, `CHEQUE`, `E-WALLET`… |
| **Devise** | Symboles et codes : `€`/`EUR`, `$`/`USD`, `£`/`GBP`, `RM`/`MYR`. |
| **Articles** | Lignes avec un prix positif avant la ligne de total, hors taxe/paiement/rendu/remise. Le prix est le **dernier** montant de la ligne (total de ligne) ; la quantité est lue dans `2 x`, `x2` ou `3x8.00`. Si le libellé n'est qu'un code produit, le nom est pris sur la ligne du dessus (voir ci-dessous). |

### Réparation des erreurs de lecture

Avant l'extraction, chaque ligne passe par `repair_ocr_text`
(`extraction.repair_ocr`). Les corrections sont **étroites** : elles ne visent que
des formes impossibles dans un texte normal, vues sur de vrais tickets.

| Lu par l'OCR | Corrigé en | Pourquoi |
| --- | --- | --- |
| `Tota] 30. 00` | `Total 30.00` | `l` lu `]`, espace dans le nombre : le total était perdu |
| `28. 30`, `3x8. 00` | `28.30`, `3x8.00` | espace avant les centimes |
| `Ix7.00` | `1x7.00` | `1` lu `I` devant une quantité |
| `1O5.00` | `105.00` | `0` lu `O` entre deux chiffres |
| `TOTA1`, `T0TAL`, `Ca5h`, `Anount` | `TOTAL`, `CASH`, `Amount` | mots-clés abîmés |

Des tests vérifient aussi que du texte normal (`12 RUE DE LA PAIX`, `Total: 1,234.56`,
`TOTALE`) n'est **pas** modifié.

### Nom des articles sur deux lignes

Beaucoup de caisses impriment le nom sur une ligne sans prix, puis le code et le
prix dessous :

```
STAR 12X13 (1X180)              <- nom, sans prix
0020323 PKT 1x1.00 1.00 S       <- code produit, quantité, prix
```

Quand le libellé commence par un code produit (5 chiffres ou plus) et que la ligne
précédente est un texte sans montant, ce texte devient le libellé. Les en-têtes de
colonnes (`ITEM`, `QTY`, `PRICE`, `CODE`…) ne sont jamais pris pour un nom.

### Contrôle de cohérence

Un contrôle gratuit et très parlant : les articles et les remises doivent redonner le
total imprimé. Trois formules sont essayées, car selon les pays les prix des
articles sont TTC ou hors taxe :

1. `articles + remises` (prix TTC, cas français) ;
2. `articles + remises + taxe lue` ;
3. `(articles + remises) × (1 + taux)` quand un taux est imprimé (`GST 6%`).

Un écart de 5 centimes est toléré (`extraction.consistency_tolerance`, arrondis).
Si le contrôle passe, le total et les articles se confirment : la confiance du total
monte à 0,98. Sinon, le ticket est signalé (`ecart`), sans rien changer : un écart ne
dit pas *lequel* des deux est faux.

### Petites images et total prouvé par le calcul

Une photo renvoyée par une messagerie fait souvent moins de 400 pixels de large :
les lettres y font 8 pixels, Tesseract en veut 20 à 30, et il ne lit presque rien.

1. **Agrandissement** : une image de moins de `preprocessing.upscale_below_pixels`
   (250 000) pixels est agrandie, au plus 4 fois. Aucune image SROIE n'est concernée.
2. **Trois sources pour le total** : la ligne du total (`TOTAL A PAYER 35,69`), le
   paiement (`ESPECES 50,00` − `A RENDRE 14,31` = 35,69) et la somme des articles.
   Si les deux premières se contredisent, la somme des articles tranche ; une ligne
   de **sous-total** ne peut pas l'emporter ainsi (hors taxe, elle égale souvent les
   articles sans être le montant payé).
3. **Relecture** (`ocr.reread`) : si le total n'est prouvé ni par les articles ni par
   le paiement, et qu'il manque ou que l'image est petite, l'image est relue avec
   d'autres réglages (agrandissement ×3 ou ×4, contours renforcés, découpage psm 4
   ou 6). La première relecture où la ligne du total et le paiement concordent est
   retenue ; un seul chiffre parasite est toléré (`365-69.` pour 35,69). Sinon, le
   montant le plus souvent lu l'emporte s'il l'est au moins deux fois.
4. **Dates abîmées** : années hors 1990-2099 refusées (`2923`) ; une date invalide
   est réparée en remplaçant les chiffres confondus avec 0 (4, 6, 8, 9), deux au
   plus : `67-12-2025` → 07/12/2025. Si deux réparations sont possibles
   (`13.21.2025` : mois 01 ou 11), rien n'est proposé plutôt qu'une date fausse.
5. **Enseignes connues** (`extraction.known_companies`) cherchées dans tout le
   ticket, avec une lettre fausse tolérée (`LTDL` → Lidl), et « monnaie rendue »
   ⇒ paiement en espèces.

Sur un vrai ticket Carrefour de 387 × 516 pixels (photo WhatsApp), on passe de
« rien » à la fiche complète : Carrefour, 13/12/2023, 35,69 €, TVA 1,61, espèces.

### Ordre jour/mois des dates

`04/05/2024` est le 4 mai en France et le 5 avril aux États-Unis. Le programme décide
ticket par ticket (`extraction.infer_date_order`) :

1. une autre date du même ticket **non ambiguë** tranche (`25/12/2018` ⇒ jour d'abord) ;
2. sinon la **devise et les mots de taxe** : `$`/`USD` ⇒ mois d'abord ; `€`, `TVA`, `RM`, `GST` ⇒ jour d'abord ;
3. sinon la valeur par défaut `date_day_first`.

La raison du choix est écrite dans le JSON (`date_order`).

### Mode hybride

Si règle et classifieur sont d'accord, la confiance augmente. En cas de désaccord, la
**règle l'emporte** sur les champs listés dans `extraction.hybrid_rule_first` ; le
classifieur reste un filet de sécurité quand la règle ne trouve rien. Sur les reçus
réels, les règles améliorées sont plus exactes que le classifieur sur la société et
l'adresse : tous les champs sont donc en « règle d'abord ».

## Résultats

### Reçus réels SROIE — extraction des champs

200 reçus réels (graine 42) : 140 pour entraîner le classifieur, **60 tenus à
l'écart pour le test**. Exact match par champ, sur le texte officiel SROIE (ce qui
isole la qualité de l'extraction de celle de l'OCR).

| Mode | Société | Date | Adresse | Total | Global |
| --- | --- | --- | --- | --- | --- |
| Règles | 0.72 | 0.97 | 0.62 | 0.80 | 0.78 |
| Classifieur | 0.65 | 0.97 | 0.60 | 0.83 | 0.76 |
| **Hybride** | **0.75** | **0.97** | **0.63** | 0.82 | **0.79** |

#### Ce qui a changé, et comment on sait que ce n'est pas du sur-ajustement

Les règles ont été retravaillées en regardant leurs erreurs sur les reçus 0 à 99,
puis **validées sur les reçus 100 à 199, jamais consultés pendant le réglage** :

| Règles seules | Société | Date | Adresse | Total | Moyenne |
| --- | --- | --- | --- | --- | --- |
| Réglage (0–99), avant | 0.46 | 0.96 | 0.02 | 0.54 | 0.49 |
| Réglage (0–99), après | 0.72 | 0.96 | 0.58 | 0.82 | 0.77 |
| **Validation (100–199), avant** | 0.54 | 0.94 | 0.01 | 0.59 | 0.52 |
| **Validation (100–199), après** | **0.76** | 0.94 | **0.49** | **0.87** | **0.77** |

Le gain est le même sur les deux lots : les règles généralisent.

Les erreurs corrigées : adresses sur plusieurs lignes (seule la ligne du code postal
était prise), `SUB TOTAL` avec un espace non reconnu comme sous-total, ligne de taxe
prise pour le total, `TOTAL QTY` pris pour un montant, nom d'une personne en tête de
ticket pris pour la société, numéros d'enregistrement accolés au nom.

### Reçus réels — chaîne complète (photo → OCR → champs)

Ici tout est réel : la photo passe par l'OCR, puis par l'extraction hybride. 10 reçus
(n° 150 à 159), `python scripts/compare_engines.py` → `outputs/evaluation/engines.csv` :

| Moteur | Société | Date | Adresse | Total | Moyenne | Temps / reçu |
| --- | --- | --- | --- | --- | --- | --- |
| **Tesseract** | **0.50** | 0.60 | **0.30** | **1.00** | **0.60** | **4 s** |
| EasyOCR, sans réparation | 0.40 | 0.60 | 0.20 | 0.50 | 0.42 | 26 s |
| EasyOCR, avec réparation | 0.40 | 0.60 | 0.20 | **0.80** | 0.50 | 25 s |

À lire ainsi :

- **Tesseract gagne nettement** sur ces scans : plus juste et 4 fois plus rapide.
  Exemple sur le reçu 150 : EasyOCR lit `Tota] 30. 00` (un `l` pris pour `]`, un
  espace dans le nombre) ; le mot-clé et le montant étaient perdus, et le total
  extrait devenait 3,80. Tesseract lit `Total 30.00`.
- **La [réparation des erreurs de lecture](#réparation-des-erreurs-de-lecture) fait
  passer le total d'EasyOCR de 0,50 à 0,80** (3 tickets sur 10 récupérés). Elle ne
  change rien pour Tesseract, qui lisait déjà tous les totaux, et ne dégrade aucun
  autre champ.
- L'écart avec le tableau précédent (0,79 sur le texte officiel, 0,60 ici) est le
  **coût de l'OCR** : une seule lettre mal lue dans une adresse suffit à rater
  l'exact match.
- 10 reçus, c'est peu : un reçu vaut 0,10. Les tendances sont nettes, les décimales
  ne le sont pas.
- Les temps comprennent le chargement des modèles et ont été mesurés sur un CPU
  occupé ; ils sont surtout utiles pour comparer les deux moteurs entre eux.
- EasyOCR n'a **pas été mesuré sur des photos de téléphone** (pas de vérité terrain
  disponible) : son intérêt sur ce type d'image reste à vérifier.

### Contrôle de cohérence sur 200 reçus réels

SROIE n'annote pas les articles : ce contrôle est la meilleure mesure indirecte de leur
extraction. `python scripts/check_consistency.py` (texte officiel, mode `rules`) :

| Résultat du contrôle | Reçus | Total juste dans ce groupe |
| --- | --- | --- |
| `ok` : articles et total se confirment | 107 (54 %) | **94 %** |
| `ecart` : à vérifier | 36 (18 %) | 81 % |
| `incomplet` : pas d'articles lus | 57 (28 %) | 68 % |

- **Quand le contrôle passe, le total est juste 94 fois sur 100.** C'est ce qui justifie
  de monter sa confiance à 0,98. Les 6 % restants sont des tickets où articles et
  total sont faux de la même façon (par exemple, un sous-total pris pour le total
  *et* une ligne d'article manquante).
- Un ticket sur deux est entièrement confirmé, sans aucune annotation : c'est aussi un
  bon indicateur que la liste des articles est complète sur ces tickets.
- Les `ecart` viennent surtout des taxes : sur beaucoup de reçus malaisiens, les prix
  sont hors taxe et le total inclut 6 % de GST. Dans le texte officiel SROIE, le taux
  est coupé en cellules séparées (`%` et `6` sur deux lignes) et ne peut pas être lu.
  Sur la sortie de Tesseract, qui garde la ligne entière, la formule « × (1 + taux) »
  s'applique.
- Le contrôle ne corrige rien, il **signale** : pour vérifier un lot à la main,
  commencez par les `ecart` de `summary.csv`.

### Prétraitement : ablation sur 12 photos réelles

| Variante | F1 des champs |
| --- | --- |
| Sans redressement, sans binarisation | **0.57** |
| Redressement, sans binarisation | 0.54 |
| Redressement + binarisation (Otsu), psm 6 | 0.39 |
| Redressement + binarisation, psm 4 | 0.42 |
| Redressement + binarisation, psm 11 | 0.36 |

**La binarisation fait perdre près d'un tiers des champs** : les tickets thermiques
ont une encre pâle et inégale, que le seuillage d'Otsu efface. Elle est donc
**désactivée par défaut** (`preprocessing.binarize: false`). Le redressement n'aide
pas ces scans déjà droits ; il reste actif pour les photos de travers, borné par
`max_deskew_degrees`.

Taux d'erreur de lecture de Tesseract sur ces photos (sans binarisation) : CER ≈ 0,41,
WER ≈ 0,80 (`outputs/evaluation/ocr_quality.csv`). Ces taux sont pessimistes : ils
comparent le texte ligne à ligne et pénalisent un ordre de lignes différent de celui
de l'annotation, même quand les mots sont bien lus.

### Tickets français générés (photo, image compressée)

`scripts/make_test_receipts.py` fabrique 12 tickets français (6 enseignes, 3 formats
de date, espèces ou carte) en trois qualités : **scan** net, **photo** de téléphone
(inclinaison, flou, éclairage inégal, JPEG 70) et **whatsapp** (340 pixels de large,
encre pâlie, JPEG 25). Les images et la vérité (`verite.json`) sont dans
`data/test_receipts`. `scripts/score_test_receipts.py` les lit et compare :

| Qualité | Société | Date | Total | Paiement | Secondes par ticket |
| --- | --- | --- | --- | --- | --- |
| scan | 100 % | 100 % | 100 % | 100 % | 3,4 |
| photo | 100 % | 100 % | 100 % | 100 % | 4,4 |
| whatsapp | 100 % | 83 % | 92 % | 100 % | 19 (relectures) |

Erreurs restantes (whatsapp) : un total lu `23,58` pour 23,50 (le 0 est vraiment
illisible), et deux dates laissées vides plutôt que fausses (`13.21.2825` : mois 01
ou 11 ?). Avant ces améliorations, sur les mêmes images whatsapp : société 83 %,
date 17 %, total 83 %.

`tests/test_receipts_ocr.py` en lit quatre à chaque lancement des tests.

### Corpus synthétique

Sans SROIE, `--evaluate` utilise 240 reçus synthétiques : les trois modes y obtiennent
1,00. Ce score vérifie que le pipeline fonctionne ; il **n'est pas représentatif** :
les reçus synthétiques sont engendrés avec les mêmes formes que les règles.

## Limites

- Le jeu SROIE est malaisien : les mots-clés d'adresse (`JALAN`, `TAMAN`…) et de
  société (`SDN BHD`) y sont adaptés, à côté des mots français et anglais. Un autre
  pays demandera d'enrichir `address_keywords` et `company_suffixes`.
- SROIE n'annote ni le numéro de facture, ni la TVA, ni le paiement, ni les articles :
  ces champs sont extraits mais **pas évalués**.
- La TVA n'est trouvée que si la ligne porte un mot-clé de taxe : un tableau
  récapitulatif `S(6%) 28.30 1.70` lui échappe.
- La qualité de l'OCR reste le goulot d'étranglement sur les photos : une lettre mal
  lue (`HAHAGONI` au lieu de `MAHAGONI`) suffit à rater l'exact match d'une adresse.

## Pistes

- LayoutLM ou Donut si une GPU est disponible : ils lisent la mise en page, pas
  seulement la ligne.
- Un exact match « tolérant » (distance d'édition) pour mesurer séparément les
  erreurs d'OCR et les erreurs d'extraction.
- Annoter TVA, paiement et articles sur un échantillon pour les évaluer.
