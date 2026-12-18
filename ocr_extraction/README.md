# OCR-Based Information Extraction from Images and PDFs

Extraction structurée de reçus et de factures : société, date, adresse, total,
numéro de facture, et champs complémentaires (TVA, moyen de paiement, devise, liste
des articles). Tout le calcul tourne sur CPU. Les résultats sont mesurés sur de
**vrais tickets** du jeu SROIE (ICDAR 2019).

![Exemple sur un reçu réel](../docs/images/exemple_ocr.png)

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

Aucun seuil n'est écrit dans le code : tout est dans `config/config.yaml`, commenté.

## Installation

```bash
cd ocr_extraction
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
    "total":          {"value": 30.0, "confidence": 0.9064, "evidence": "Total 30.00", "method": "hybrid"},
    "invoice_number": {"value": "00518087100028", "confidence": 0.85, "evidence": "Tax Invoice No : 00518087100028", "method": "hybrid"},
    "vat":            {"value": null, "confidence": 0.0, "evidence": "", "method": "hybrid"},
    "payment_method": {"value": "cash", "confidence": 0.7, "evidence": "Cash 50.00", "method": "hybrid"},
    "currency":       {"value": "MYR", "confidence": 0.7, "evidence": "651 Sunnary Anount (RM) Tax (RH)", "method": "hybrid"}
  },
  "items": [
    {"label": "0025679", "quantity": 3, "price": 24.0},
    {"label": "0025679", "quantity": 1, "price": 7.0},
    {"label": "0020323 PKT", "quantity": 1, "price": 1.0},
    {"label": "0020324 PKT", "quantity": 1, "price": 1.8}
  ],
  "date_order": "date non ambigue dans le document (28/03/2018)",
  "raw_text": "SWC ENTERPRISE SDN BHD\n(1125830-V)\n5-7, JALAN HAHAGONI 7/1\n..."
}
```

Ce qu'il faut remarquer :

- les cinq champs principaux sont justes ;
- `vat` est vide : la TVA est sur la ligne `S(6%) 28.30 1.70`, dans un tableau
  récapitulatif sans mot-clé `GST`/`TAX` sur la même ligne. C'est une limite connue ;
- la devise vient d'une ligne mal lue par l'OCR (`Sunnary Anount (RM)`) : `RM` suffit ;
- les libellés d'articles sont des **codes produit** : sur ce ticket, le nom
  (`STAR 12X13`) est sur la ligne au-dessus, sans prix. La quantité (`3x8.00` ⇒ 3) et
  le prix de ligne (24,00) sont corrects ; la remise `-3.80` et la ligne `Spec. Disc
  0.00` sont écartées.

- `confidence` : score entre 0 et 1 ; `evidence` : la ligne du ticket d'où vient la valeur.
- `date` est au format `AAAA-MM-JJ`, `total` et `vat` sont des nombres.
- `payment_method` vaut `card`, `cash`, `cheque` ou `mobile`.
- `currency` : code ISO (`EUR`, `USD`, `GBP`, `MYR`).
- `items` : articles achetés, entre l'en-tête et la ligne de total.
- `date_order` explique **pourquoi** la date a été lue jour/mois ou mois/jour.

`summary.csv` reprend une ligne par document (valeur et confiance de chaque champ,
nombre d'articles).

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
| **Articles** | Lignes avec un prix positif avant la ligne de total, hors taxe/paiement/rendu/remise. Le prix est le **dernier** montant de la ligne (total de ligne) ; la quantité est lue dans `2 x`, `x2` ou `3x8.00`. |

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
| **Tesseract** | **0.50** | 0.60 | **0.30** | **1.00** | **0.60** | **6 s** |
| EasyOCR | 0.40 | 0.60 | 0.20 | 0.50 | 0.42 | 26 s |

À lire ainsi :

- **Tesseract gagne nettement** sur ces scans : plus juste et 4 fois plus rapide.
  Exemple sur le reçu 150 : EasyOCR lit `Tota] 30. 00` (un `l` pris pour `]`, un
  espace dans le nombre) ; le mot-clé et le montant sont perdus, et le total
  extrait devient 3,80. Tesseract lit `Total 30.00`.
- L'écart avec le tableau précédent (0,79 sur le texte officiel, 0,60 ici) est le
  **coût de l'OCR** : une seule lettre mal lue dans une adresse suffit à rater
  l'exact match.
- 10 reçus, c'est peu : un reçu vaut 0,10. Les tendances sont nettes, les décimales
  ne le sont pas.
- Les temps comprennent le chargement des modèles et ont été mesurés sur un CPU
  occupé ; ils sont surtout utiles pour comparer les deux moteurs entre eux.
- EasyOCR n'a **pas été mesuré sur des photos de téléphone** (pas de vérité terrain
  disponible) : son intérêt sur ce type d'image reste à vérifier.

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
