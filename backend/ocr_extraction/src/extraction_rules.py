"""Règles d'extraction : date, total, numéro de facture, société, adresse,
et champs complémentaires (TVA, moyen de paiement, devise, articles).

Chaque expression est documentée avec ce qu'elle capture et des exemples
positifs et négatifs. SROIE n'annote pas de numéro de facture : ce champ
est une extension, évaluée à part.

Example:
    >>> from src.extraction_rules import normalize_amount
    >>> normalize_amount("1.234,50")
    '1234.50'
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from src.utils import ExtractedField, OcrLine

# Date numérique : jour, mois et année séparés par / - ou .
# Positifs : "12/03/2024", "3-1-24", "07.11.2023".
# Négatifs : "2024", "12/2024", "page 12".
DATE_NUMERIC = re.compile(r"\b(?P<day>\d{1,2})[\/\-.](?P<month>\d{1,2})[\/\-.](?P<year>\d{2,4})\b")

# Date écrite : "12 Jan 2024", "3 janvier 2024", "1er mars 2024".
# Positifs : "12 Jan 2024", "07 novembre 2023".
# Négatifs : "Janvier seulement", "12 2024", "Total Jan".
DATE_TEXT = re.compile(
    r"\b(?P<day>\d{1,2})(?:er|st|nd|rd|th)?\s+(?P<month>[A-Za-zÀ-ÿ]{3,9})\.?\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)

# Montant : séparateurs de milliers espace, point ou virgule, et décimales.
# Positifs : "12.50", "1,234.56", "1.234,50", "99,90".
# Négatifs : "12", "2024", "INV-100".
AMOUNT = re.compile(
    r"(?<!\d)(?P<amount>\d{1,3}(?:[ \u00a0.]\d{3})+(?:[.,]\d{2})|\d{1,3}(?:,\d{3})+(?:\.\d{2})|\d+[.,]\d{2})(?!\d)"
)

# Mot-clé de facture. Le numéro lui-même est le jeton qui suit.
# Positifs : "FACTURE N INV-2024-015", "Invoice No: A/1842", "N° F-10028".
# Négatifs : "TOTAL 12.50", "12/03/2024", "12 RUE DE LA PAIX".
INVOICE_KEYWORD = re.compile(
    r"(?<![A-Za-z0-9])(?:facture|invoice|inv(?:oice)?|n[°o]|no|num(?:ero|\.)?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
INVOICE_TOKEN = re.compile(r"\b[A-Z0-9][A-Z0-9\-\/]{2,}\b", re.IGNORECASE)

# Code postal français ou bloc d'adresse anglaise, utilisé avec les mots-clés.
# Positifs : "75002", "69006". Négatifs : "12.50", "2024" (4 chiffres).
# Heure : "8:13:39", "20:15", "8.13 PM", "813,39 PM" (OCR qui a perdu les ":").
TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\b\d{1,4}[.,:]\d{2}\s?(?:AM|PM)\b", re.IGNORECASE)

POSTAL = re.compile(r"(?<![\w\-])\d{5}\b")

MONTHS = {
    "jan": 1,
    "janv": 1,
    "janvier": 1,
    "january": 1,
    "feb": 2,
    "fev": 2,
    "fevr": 2,
    "fevrier": 2,
    "february": 2,
    "mar": 3,
    "mars": 3,
    "march": 3,
    "apr": 4,
    "avr": 4,
    "avril": 4,
    "april": 4,
    "may": 5,
    "mai": 5,
    "jun": 6,
    "juin": 6,
    "june": 6,
    "jul": 7,
    "juil": 7,
    "juillet": 7,
    "july": 7,
    "aug": 8,
    "aout": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "septembre": 9,
    "september": 9,
    "oct": 10,
    "octobre": 10,
    "october": 10,
    "nov": 11,
    "novembre": 11,
    "november": 11,
    "dec": 12,
    "decembre": 12,
    "december": 12,
}


@dataclass(frozen=True)
class RegexSpec:
    """Documentation exécutable d'une expression régulière.

    Attributes:
        name: Nom court.
        description: Ce que l'expression capture.
        positive: Exemples qui doivent matcher.
        negative: Exemples qui ne doivent pas matcher.
    """

    name: str
    description: str
    positive: tuple[str, ...]
    negative: tuple[str, ...]


REGEX_SPECS: tuple[RegexSpec, ...] = (
    RegexSpec(
        name="date_numeric",
        description="Jour, mois et année sur deux ou quatre chiffres, séparateurs / - ou point.",
        positive=("12/03/2024", "3-1-24", "07.11.2023"),
        negative=("2024", "page 3", "TOTAL 12.50"),
    ),
    RegexSpec(
        name="date_text",
        description="Jour, mois en lettres français ou anglais, année sur quatre chiffres.",
        positive=("12 Jan 2024", "3 janvier 2024", "1er mars 2024"),
        negative=("Janvier", "12 2024"),
    ),
    RegexSpec(
        name="amount",
        description="Montant à deux décimales, avec milliers européens ou anglo-saxons.",
        positive=("12.50", "1,234.56", "1.234,50", "99,90"),
        negative=("12", "INV-100", "75002"),
    ),
    RegexSpec(
        name="invoice",
        description="Mot-cle de facture suivi d'un identifiant (lettres, chiffres, tiret ou slash). Extension hors SROIE.",
        positive=("FACTURE N INV-2024-015", "Invoice No: A/1842", "N° F-10028"),
        negative=("TOTAL 12.50", "12/03/2024", "12 RUE DE LA PAIX"),
    ),
)


def normalize_amount(raw: str) -> str | None:
    """Convertit un montant hétérogène en chaîne ``1234.50``.

    Le dernier séparateur est la décimale lorsqu'il y a à la fois des points
    et des virgules. Une virgule suivie de deux chiffres est décimale.
    Une virgule suivie de trois chiffres est un séparateur de milliers.

    Args:
        raw: Fragment textuel, par exemple ``1.234,50``.

    Returns:
        Montant normalisé sur deux décimales, ou ``None`` si rien n'est parsable.

    Raises:
        ValueError: Jamais. Une entrée illisible renvoie ``None``.
    """
    match = AMOUNT.search(raw.replace("\u00a0", " "))
    if match is None:
        return None
    token = match.group("amount").replace(" ", "").replace("\u00a0", "")
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        decimals = token.split(",")[-1]
        token = token.replace(",", ".") if len(decimals) == 2 else token.replace(",", "")
    elif token.count(".") > 1:
        token = token.replace(".", "")
    try:
        return f"{float(token):.2f}"
    except ValueError:
        return None


def normalize_date(raw: str, day_first: bool = True) -> str | None:
    """Normalise une date au format ISO ``AAAA-MM-JJ``.

    Args:
        raw: Ligne ou fragment susceptible de contenir une date.
        day_first: Si vrai, ``03/04/2024`` est le 3 avril. Sinon le 4 mars.
            Lorsque un des deux nombres dépasse 12, l'ordre est forcé.

    Returns:
        Date ISO, ou ``None`` si aucune date valide n'est trouvée.
    """
    text_match = DATE_TEXT.search(raw)
    if text_match:
        month = MONTHS.get(_strip_accents(text_match.group("month").lower()))
        if month is None:
            return None
        return _safe_iso(int(text_match.group("year")), month, int(text_match.group("day")))
    numeric = DATE_NUMERIC.search(raw)
    if numeric is None:
        return None
    first = int(numeric.group("day"))
    second = int(numeric.group("month"))
    year = int(numeric.group("year"))
    if year < 100:
        year += 2000 if year < 70 else 1900
    day, month = (first, second) if day_first else (second, first)
    if first > 12 and second <= 12:
        day, month = first, second
    elif second > 12 and first <= 12:
        day, month = second, first
    return _safe_iso(year, month, day)


def normalize_text(value: str) -> str:
    """Normalise un texte pour la comparaison exacte.

    Args:
        value: Chaîne libre.

    Returns:
        Majuscules, ponctuation retirée, espaces condensés.
    """
    cleaned = _strip_accents(value.upper())
    cleaned = re.sub(r"[^A-Z0-9]+", " ", cleaned)
    return " ".join(cleaned.split())


# Indices de l'ordre jour/mois. Un ticket en dollars US écrit le mois
# d'abord (04/05/2024 = 5 avril) ; un ticket en euros, en ringgit (SROIE)
# ou en livres écrit le jour d'abord (04/05/2024 = 4 mai).
MONTH_FIRST_HINTS = re.compile(r"(?<![A-Z])(?:US\$|USD)(?![A-Z])|\$\s?\d", re.IGNORECASE)
DAY_FIRST_HINTS = re.compile(
    r"€|(?<![A-Z])(?:EUR|TVA|TTC|HT|RM|MYR|GST|SST|GBP|VAT)(?![A-Z])|£",
    re.IGNORECASE,
)

# Devises reconnues, du plus spécifique au plus général.
CURRENCIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EUR", re.compile(r"€|(?<![A-Z])EUR(?:OS?)?(?![A-Z])", re.IGNORECASE)),
    ("MYR", re.compile(r"(?<![A-Z])(?:RM|MYR)(?![A-Z])", re.IGNORECASE)),
    ("GBP", re.compile(r"£|(?<![A-Z])GBP(?![A-Z])", re.IGNORECASE)),
    # Dirham marocain : MAD, DH, DHS, dirham(s), et en arabe درهم ou د.م.
    ("MAD", re.compile(r"(?<![A-Z])(?:MAD|DHS?|DIRHAMS?)(?![A-Z])|درهم|د\.م", re.IGNORECASE)),
    ("USD", re.compile(r"US\$|(?<![A-Z])USD(?![A-Z])|\$", re.IGNORECASE)),
)

# Taxe : TVA (France), GST/SST (Malaisie, SROIE), VAT, TAX.
# Positifs : "TVA 20% 3.40", "GST 6% 0.54", "TAX 1.20".
# Négatifs : "TOTAL TTC 20.40" (TTC n'est pas une ligne de taxe), "SUBTOTAL 5.00".
VAT_KEYWORD = re.compile(
    r"(?<![A-Z])(?:TVA|GST|SST|VAT|TAX(?:E)?)(?![A-Z])"
    r"|الضريبة|ض\.?\s?ق\.?\s?م",  # arabe : « la taxe », abréviation de la TVA
    re.IGNORECASE,
)
PERCENT = re.compile(r"\d{1,2}(?:[.,]\d{1,2})?\s?%")

# Moyens de paiement : mot-clé -> valeur normalisée.
PAYMENT_METHODS: tuple[tuple[str, str], ...] = (
    ("VISA", "card"),
    ("MASTERCARD", "card"),
    ("MASTER CARD", "card"),
    ("AMEX", "card"),
    ("CREDIT CARD", "card"),
    ("DEBIT CARD", "card"),
    ("CARTE BANCAIRE", "card"),
    ("CARTE", "card"),
    ("CB", "card"),
    ("CARD", "card"),
    ("ESPECES", "cash"),
    ("CASH", "cash"),
    ("CHEQUE", "cheque"),
    ("CHECK", "cheque"),
    ("E-WALLET", "mobile"),
    ("EWALLET", "mobile"),
    ("APPLE PAY", "mobile"),
    ("GOOGLE PAY", "mobile"),
    # Tickets marocains en arabe : « نقدا » (en espèces), « بطاقة » (carte).
    ("نقدا", "cash"),
    ("نقدًا", "cash"),
    ("بطاقة", "card"),
)

# Lignes qui ne sont jamais des articles, même si elles portent un montant.
NOT_ITEM = re.compile(
    r"(?<![A-Z])(?:TOTAL|SUBTOTAL|SOUS[- ]?TOTAL|TVA|GST|SST|VAT|TAX|CHANGE|RENDU|"
    r"MONNAIE|CASH|ESPECES|CARD|CARTE|CB|VISA|MASTERCARD|ROUNDING|ARRONDI|"
    r"AMOUNT|MONTANT|NET|PAYE|PAID|TENDER|BALANCE|REMISE|DISCOUNT|DISC|"
    r"RENDRE|PAYER|ARTICLES?|PAIEMENT|TTC)(?![A-Z])",
    re.IGNORECASE,
)
# Quantité : "2 x CROISSANT", "CROISSANT x2", "3x8.00" (3 à 8,00 l'unité).
QUANTITY = re.compile(
    r"(?<![\d.,])(?P<qty>\d{1,3})\s?[xX*]\s?(?=\d|[A-Za-z]|$)|(?<![A-Za-z])[xX](?P<qty2>\d{1,3})\b"
)
# Ce qui n'appartient pas au libellé d'un article : montants, prix unitaires
# "x8.00", montants négatifs (remises). Un code produit seul ("0025679")
# est gardé comme libellé.
LABEL_NOISE = re.compile(r"-?\d+\s?[.,]\s?\d{2}\b|(?<![A-Za-z])[xX*]\s?\d+(?:[.,]\s?\d+)?")


# -- Réparation des erreurs typiques de l'OCR ----------------------------------
#
# Erreurs vues sur de vrais tickets, qui cassent une règle entière :
#   "Tota] 30. 00"  -> "Total 30.00"   (l lu ], espace dans le nombre)
#   "28. 30", "3x8. 00" -> "28.30", "3x8.00"
#   "Ix7.00"        -> "1x7.00"        (1 lu I ou l devant une quantité)
#   "1O5.00"        -> "105.00"        (0 lu O entre deux chiffres)
# Les corrections sont volontairement étroites : elles ne touchent que des
# formes qui ne peuvent pas être du texte normal.
SPLIT_DECIMAL = re.compile(r"(?<=\d)\s?([.,])\s(?=\d{2}(?!\d))|(?<=\d)\s([.,])(?=\d{2}(?!\d))")
LETTER_ZERO = re.compile(r"(?<=\d)[Oo](?=\d)")
LETTER_ONE_QTY = re.compile(r"(?<![A-Za-z0-9])[Il|](?=[xX]\s?\d)")
BROKEN_KEYWORDS = (
    # « T0TAL », « TOTAl », « Tetel », « Totel » (ticket thermique pâle).
    (
        re.compile(r"(?<![A-Za-z])(SUB\s?)?T[O0E]T[AE][L1I\]|](?![A-Za-z])", re.IGNORECASE),
        "TOTAL",
    ),
    (re.compile(r"(?<![A-Za-z])A[MN][O0]UNT(?![A-Za-z])", re.IGNORECASE), "AMOUNT"),
    (re.compile(r"(?<![A-Za-z])CA[S5]H(?![A-Za-z])", re.IGNORECASE), "CASH"),
)


def repair_ocr_text(text: str) -> str:
    """Corrige les erreurs de lecture typiques d'une ligne OCR.

    Exemples:
        >>> repair_ocr_text("Tota] 30. 00")
        'Total 30.00'
        >>> repair_ocr_text("0025679 U Ix7.00 7.00")
        '0025679 U 1x7.00 7.00'
    """
    repaired = SPLIT_DECIMAL.sub(lambda match: match.group(1) or match.group(2), text)
    repaired = LETTER_ZERO.sub("0", repaired)
    repaired = LETTER_ONE_QTY.sub("1", repaired)
    for pattern, word in BROKEN_KEYWORDS:
        repaired = pattern.sub(lambda match, word=word: _same_case(match, word), repaired)
    return repaired


def _same_case(match: re.Match[str], word: str) -> str:
    """Mot corrigé dans la casse du mot lu (``Tota]`` -> ``Total``)."""
    original = match.group(0)
    prefix = match.group(1) if match.re.groups and match.group(1) else ""
    fixed = (prefix.upper() if prefix else "") + word
    if original[:1].isupper() and original[1:2].islower():
        return fixed[:1] + fixed[1:].lower()
    if original.islower():
        return fixed.lower()
    return fixed


def repair_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """Applique :func:`repair_ocr_text` à chaque ligne (positions conservées)."""
    repaired: list[OcrLine] = []
    for line in lines:
        text = repair_ocr_text(line.text)
        if text == line.text:
            repaired.append(line)
            continue
        repaired.append(
            OcrLine(
                text=text,
                confidence=line.confidence,
                x=line.x,
                y=line.y,
                w=line.w,
                h=line.h,
                words=line.words,
            )
        )
    return repaired


def infer_day_first(lines: list[OcrLine], default: bool = True) -> tuple[bool, str]:
    """Devine si les dates du document s'écrivent jour d'abord.

    Ordre des indices, du plus sûr au moins sûr :

    1. une date du document où un nombre dépasse 12 tranche directement
       (``25/12/2018`` est forcément jour/mois) ;
    2. la devise et les mots de taxe : ``$`` / ``USD`` → mois d'abord ;
       ``€``, ``TVA``, ``RM``, ``GST``… → jour d'abord ;
    3. sinon, la valeur par défaut de la configuration.

    Args:
        lines: Lignes du document.
        default: Ordre par défaut (``extraction.date_day_first``).

    Returns:
        ``(jour_d_abord, raison)``. La raison est écrite dans le JSON pour
        expliquer le choix.
    """
    for line in lines:
        for match in DATE_NUMERIC.finditer(line.text):
            first, second = int(match.group("day")), int(match.group("month"))
            if first > 31 or second > 31:
                continue  # « 07-49-2023 » : chiffre mal lu, pas un indice d'ordre
            if first > 12 >= second:
                return True, f"date non ambigue dans le document ({match.group(0)})"
            if second > 12 >= first:
                return False, f"date non ambigue dans le document ({match.group(0)})"
    text = "\n".join(line.text for line in lines)
    month_first = MONTH_FIRST_HINTS.search(text)
    day_first = DAY_FIRST_HINTS.search(text)
    if month_first and not day_first:
        return False, f"indice de format americain ({month_first.group(0).strip()})"
    if day_first and not month_first:
        return True, f"indice de format jour/mois ({day_first.group(0).strip()})"
    return default, "valeur par defaut de la configuration"


def extract_extra_fields(lines: list[OcrLine], method: str = "rules") -> dict[str, ExtractedField]:
    """Champs complémentaires : TVA, moyen de paiement, devise.

    Ces champs ne sont pas annotés dans SROIE : ils ne sont pas évalués,
    seulement extraits.

    Args:
        lines: Lignes du document.
        method: Nom de méthode écrit dans les champs.

    Returns:
        ``vat``, ``payment_method`` et ``currency``.
    """
    vat, vat_evidence = _vat(lines)
    payment, payment_evidence = _payment(lines)
    currency, currency_evidence = _currency(lines)
    found = {
        "vat": (vat, vat_evidence),
        "payment_method": (payment, payment_evidence),
        "currency": (currency, currency_evidence),
    }
    return {
        name: ExtractedField(
            name=name,
            value=value,
            confidence=0.7 if value else 0.0,
            evidence=evidence,
            method=method,
        )
        for name, (value, evidence) in found.items()
    }


# En-tête de colonnes d'un ticket ("CODE ITEM QTY PRICE") : pas un nom d'article.
ITEM_HEADER = re.compile(
    r"(?<![A-Z])(?:ITEM|ITEMS|QTY|PRICE|PRIX|DESCRIPTION|DESIGNATION|ARTICLE|CODE|"
    r"AMOUNT|AMT|UNIT|AUTHORI[SZ]E|CASHIER|CAISSIER|MEMBER|TABLE)(?![A-Z])",
    re.IGNORECASE,
)
# Libellé réduit à un code produit ("0020323 PKT") : le nom est ailleurs.
PRODUCT_CODE = re.compile(r"^\s*(?P<code>\d{5,})\b")


def extract_items(lines: list[OcrLine]) -> list[dict[str, object]]:
    """Liste des articles achetés : libellé, code, quantité, prix.

    Voir :func:`extract_items_and_discounts`, dont c'est un raccourci.
    """
    return extract_items_and_discounts(lines)[0]


def extract_items_and_discounts(
    lines: list[OcrLine],
) -> tuple[list[dict[str, object]], list[float]]:
    """Articles achetés et remises, lus avant la ligne de total.

    Un article est une ligne qui porte un montant positif et aucun mot-clé
    de total, taxe ou paiement. Le prix retenu est le **dernier** montant de
    la ligne (le total de la ligne : sur ``3x8.00 24.00``, c'est 24,00). La
    quantité est lue dans ``2 x``, ``x2`` ou ``3x8.00``.

    **Nom sur deux lignes.** Beaucoup de caisses impriment le nom de
    l'article sur une ligne sans prix, puis le code produit et le prix
    dessous::

        STAR 12X13 (1X180)
        0020323 PKT 1x1.00 1.00

    Quand le libellé commence par un code produit (5 chiffres ou plus) et
    que la ligne précédente est un texte sans montant, ce texte devient le
    libellé et le code est rangé dans ``code``.

    **Remises.** Une ligne dont le dernier montant est négatif (``-3.80``)
    n'est pas un article : son montant est rendu à part, pour le contrôle
    de cohérence.

    Args:
        lines: Lignes du document, de haut en bas.

    Returns:
        ``(articles, remises)`` : une entrée ``{"label", "code", "quantity",
        "price"}`` par article, et la liste des remises (nombres négatifs).
    """
    items: list[dict[str, object]] = []
    discounts: list[float] = []
    previous_name: str | None = None
    for line in lines:
        name_candidate = previous_name
        previous_name = None
        folded = _strip_accents(line.text.upper())
        if _contains_keyword(folded, "TOTAL") and not _contains_keyword(folded, "SUBTOTAL"):
            break
        matches = list(AMOUNT.finditer(line.text))
        if not matches:
            previous_name = _item_name(line.text, folded)
            continue
        if NOT_ITEM.search(folded):
            continue
        if normalize_date(line.text) or POSTAL.search(line.text):
            continue
        last = matches[-1]
        price = normalize_amount(last.group(0))
        if price is None:
            continue
        if line.text[: last.start()].rstrip().endswith("-"):
            discounts.append(-float(price))  # montant négatif : une remise
            continue
        quantity = 1
        qty_match = QUANTITY.search(line.text)
        if qty_match:
            quantity = int(qty_match.group("qty") or qty_match.group("qty2"))
        label = LABEL_NOISE.sub(" ", QUANTITY.sub(" ", line.text))
        label = re.sub(r"[^\w\s.&'/-]", " ", label)
        # Codes de taxe d'une lettre en bout de ligne ("S", "SR", "Z") retirés.
        words = [word for word in label.split() if len(word) > 1 or word.isdigit()]
        label = " ".join(words).strip(" .-/")
        if len([char for char in label if char.isalnum()]) < 2 or float(price) <= 0:
            continue
        code = None
        code_match = PRODUCT_CODE.match(label)
        if code_match:
            code = code_match.group("code")
            if name_candidate:
                label = name_candidate
        items.append({"label": label, "code": code, "quantity": quantity, "price": float(price)})
    return items, discounts


def _item_name(text: str, folded: str) -> str | None:
    """Ligne sans prix qui peut être le nom de l'article suivant."""
    if ITEM_HEADER.search(folded) or NOT_ITEM.search(folded):
        return None
    if normalize_date(text) or POSTAL.search(text) or TIME.search(text):
        return None
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^\w\s.&'/()-]", " ", text)).strip()
    if len([char for char in cleaned if char.isalpha()]) < 3:
        return None
    return cleaned


def tax_rate(lines: list[OcrLine]) -> float | None:
    """Taux de taxe imprimé sur une ligne de taxe (``GST @6%``, ``TVA 5,5%``).

    Returns:
        Le taux en fraction (``0.06``), ou ``None`` s'il n'est pas lu.
    """
    for line in lines:
        folded = _strip_accents(line.text.upper())
        match = PERCENT.search(line.text)
        if not match:
            continue
        if not (VAT_KEYWORD.search(folded) or re.match(r"^\s*[A-Z]{1,2}\s?\(", folded)):
            continue
        value = float(match.group(0).rstrip("% ").replace(",", "."))
        if 0 < value < 30:
            return value / 100
    return None


def check_consistency(
    items: list[dict[str, object]],
    discounts: list[float],
    total: str | float | None,
    tolerance: float = 0.05,
    vat: str | float | None = None,
    rate: float | None = None,
) -> dict[str, object]:
    """Vérifie que articles et remises redonnent le total.

    Le contrôle est gratuit et très parlant : si les articles et le total
    imprimé donnent le même montant, ils se confirment mutuellement. Trois
    façons de retomber sur le total sont essayées, car selon les pays les
    prix des articles sont TTC ou hors taxe :

    1. ``articles + remises`` (prix TTC, cas français) ;
    2. ``articles + remises + TVA lue`` (prix hors taxe, taxe imprimée) ;
    3. ``(articles + remises) × (1 + taux)`` (prix hors taxe, taux imprimé,
       cas malaisien : ``GST 6%``).

    Un écart ne dit pas *lequel* est faux, mais signale un ticket à vérifier.

    Args:
        items: Articles extraits.
        discounts: Remises (montants négatifs).
        total: Total extrait.
        tolerance: Écart toléré (arrondi des centimes).
        vat: Montant de taxe extrait, s'il existe.
        rate: Taux de taxe lu (``0.06``), s'il existe.

    Returns:
        Un dictionnaire : ``status`` (``ok``, ``ecart`` ou ``incomplet``),
        ``items_sum``, ``discounts``, ``expected_total``, ``total``,
        ``difference``, ``rule`` (la formule qui a marché) et un ``message``.
    """
    items_sum = round(sum(float(item["price"]) for item in items), 2)
    discount_sum = round(sum(discounts), 2)
    base = round(items_sum + discount_sum, 2)
    report: dict[str, object] = {
        "status": "incomplet",
        "items_sum": items_sum,
        "discounts": discount_sum,
        "expected_total": base,
        "total": None,
        "difference": None,
        "rule": None,
        "message": "",
    }
    total_value = _as_float(total)
    if total_value is None or not items:
        report["message"] = "controle impossible : total ou articles absents"
        return report
    candidates: list[tuple[str, float]] = [("articles + remises", base)]
    vat_value = _as_float(vat)
    if vat_value:
        candidates.append(("articles + remises + taxe", round(base + vat_value, 2)))
    if rate:
        candidates.append(
            (
                f"(articles + remises) x {1 + rate:.4g} (taxe {rate:.0%})",
                round(base * (1 + rate), 2),
            )
        )
    report["total"] = total_value
    rule, expected = min(candidates, key=lambda item: abs(total_value - item[1]))
    difference = round(total_value - expected, 2)
    report["expected_total"] = expected
    report["difference"] = difference
    if abs(difference) <= tolerance:
        report["status"] = "ok"
        report["rule"] = rule
        report["message"] = f"{rule} = {expected:.2f} = total lu ({total_value:.2f})"
    else:
        report["status"] = "ecart"
        report["message"] = (
            f"articles + remises = {base:.2f}, mais total lu = {total_value:.2f} "
            f"(ecart {total_value - base:+.2f}) : un article ou le total est mal lu"
        )
    return report


def _as_float(value: str | float | None) -> float | None:
    """Nombre, ou ``None`` si la valeur est vide ou illisible."""
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _vat(lines: list[OcrLine]) -> tuple[str | None, str]:
    """Montant de taxe : ligne avec TVA/GST/VAT/TAX, hors ligne de total TTC."""
    for line in lines:
        folded = _strip_accents(line.text.upper())
        if not VAT_KEYWORD.search(folded):
            continue
        if _contains_keyword(folded, "TOTAL") and not PERCENT.search(line.text):
            continue
        # Retire le taux (20 %, 6 %) pour ne pas le prendre pour le montant.
        without_rate = PERCENT.sub(" ", line.text)
        amounts = list(AMOUNT.finditer(without_rate))
        if not amounts:
            continue
        value = normalize_amount(amounts[-1].group(0))
        if value is not None:
            return value, line.text
    return None, ""


def _payment(lines: list[OcrLine]) -> tuple[str | None, str]:
    """Moyen de paiement : premier mot-clé reconnu, du plus précis au plus vague."""
    for keyword, value in PAYMENT_METHODS:
        for line in lines:
            if _contains_keyword(_strip_accents(line.text.upper()), keyword):
                return value, line.text
    # Mot « Espèces » illisible : rendre de la monnaie prouve un paiement en
    # espèces (« A RENDRE 14,31 », « RENDU », « MONNAIE »).
    for line in lines:
        folded = _strip_accents(line.text.upper())
        if re.search(r"(?<![A-Z])(?:A RENDRE|RENDU|MONNAIE RENDUE)(?![A-Z])", folded) and (
            _last_amount(line.text) is not None
        ):
            return "cash", line.text
    return None, ""


def _currency(lines: list[OcrLine]) -> tuple[str | None, str]:
    """Devise du ticket, d'après les symboles et codes ISO."""
    for code, pattern in CURRENCIES:
        for line in lines:
            if pattern.search(line.text):
                return code, line.text
    return None, ""


def extract_fields(
    lines: list[OcrLine], config: dict, method: str = "rules"
) -> dict[str, ExtractedField]:
    """Applique les règles à un document déjà découpé en lignes.

    Args:
        lines: Lignes OCR ou transcript.
        config: Configuration complète.
        method: Nom de méthode écrit dans les champs.

    Returns:
        Les cinq champs cibles. ``value`` vaut ``None`` lorsqu'aucune règle
        n'a abouti.
    """
    day_first, _reason = date_order(lines, config)
    company = _company(lines, config)
    date_field = _date(lines, day_first)
    address = _address(lines, config)
    total = _total(lines, config)
    invoice = _invoice(lines)
    found = {
        "company": company,
        "date": date_field,
        "address": address,
        "total": total,
        "invoice_number": invoice,
    }
    return {
        name: ExtractedField(
            name=name,
            value=value,
            confidence=0.75 if value else 0.0,
            evidence=evidence,
            method=method,
        )
        for name, (value, evidence) in found.items()
    }


def date_order(lines: list[OcrLine], config: dict) -> tuple[bool, str]:
    """Ordre jour/mois à utiliser pour ce document.

    Si ``extraction.infer_date_order`` est actif, l'ordre est déduit du
    document (``infer_day_first``) ; sinon la valeur fixe de la
    configuration s'applique.

    Returns:
        ``(jour_d_abord, raison)``.
    """
    default = bool(config["extraction"]["date_day_first"])
    if not bool(config["extraction"].get("infer_date_order", False)):
        return default, "valeur fixe de la configuration"
    return infer_day_first(lines, default)


# Numéro d'enregistrement accolé au nom : "(SA0264195-T)", "JM0325955-V",
# "(CO REG :860671-D)", "(001451637-M)".
COMPANY_REGISTRATION = re.compile(
    r"\(?\s*(?:CO\.?\s*REG\.?\s*(?:NO\.?)?\s*:?\s*)?[A-Z]{0,3}\d{5,}-[A-Z]\s*\)?",
    re.IGNORECASE,
)


def _company(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Nom de la société.

    1. Parmi les premières lignes (``company_search_lines``), une ligne qui
       porte une forme juridique (``SDN BHD``, ``ENTERPRISE``, ``SARL``,
       ``LTD``…) est le nom de la société. Si la ligne précédente ouvre une
       parenthèse non fermée, le nom était coupé en deux : on les réunit.
    2. Sinon, une enseigne connue (``known_companies``) citée n'importe où.
    3. Sinon, premières lignes majoritairement en capitales, hors date,
       montant et code postal.

    Les numéros d'enregistrement accolés au nom sont retirés.
    """
    section = config["extraction"]
    suffixes = [str(item).upper() for item in section.get("company_suffixes", [])]
    search = int(section.get("company_search_lines", 6))
    for index, line in enumerate(lines[:search]):
        folded = _strip_accents(line.text.upper())
        if not any(_contains_keyword(folded, suffix) for suffix in suffixes):
            continue
        if ADDRESS_STOP.search(folded.replace("SDN", "").replace("BHD", "")):
            continue
        parts = [line.text.strip()]
        if index > 0 and lines[index - 1].text.count("(") > lines[index - 1].text.count(")"):
            parts.insert(0, lines[index - 1].text.strip())
        name = _clean_company(" ".join(parts))
        if name:
            return name, line.text
    # Pas de forme juridique : une enseigne connue citée dans le ticket bat la
    # première ligne en capitales (souvent un slogan ou un logo mal lu).
    brand = _known_company(lines, section.get("known_companies", []))
    if brand is not None:
        return brand
    return _company_by_case(lines, config)


def _known_company(lines: list[OcrLine], brands: list) -> tuple[str, str] | None:
    """Enseigne connue citée n'importe où dans le ticket (mot entier).

    Si aucune n'est écrite exactement, une enseigne d'un seul mot d'au moins
    4 lettres est acceptée avec une lettre fausse (« LTDL » pour LIDL).
    """
    folded_lines = [_strip_accents(line.text.upper()) for line in lines]
    for brand in brands:
        folded_brand = _strip_accents(str(brand).upper())
        for line, folded in zip(lines, folded_lines, strict=True):
            if _contains_keyword(folded, folded_brand):
                return str(brand), line.text
    for brand in brands:
        folded_brand = _strip_accents(str(brand).upper())
        if " " in folded_brand or len(folded_brand) < 4:
            continue
        for line, folded in zip(lines, folded_lines, strict=True):
            for word in re.findall(r"[A-Z0-9']+", folded):
                if len(word) == len(folded_brand) and (
                    sum(x != y for x, y in zip(word, folded_brand, strict=True)) == 1
                ):
                    return str(brand), line.text
    return None


def _clean_company(text: str) -> str:
    """Retire les numéros d'enregistrement et les espaces superflus."""
    return " ".join(COMPANY_REGISTRATION.sub(" ", text).split()).strip(" -:")


def _company_by_case(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Premières lignes majoritairement en capitales, hors date et montant."""
    ratio = float(config["extraction"]["uppercase_ratio"])
    limit = int(config["extraction"]["company_max_lines"])
    chosen: list[str] = []
    street_words = [
        _strip_accents(str(item).upper()) for item in config["extraction"].get("address_keywords", [])
    ]
    for line in lines:
        if len(chosen) >= limit:
            break
        if not _is_company_line(line.text, ratio):
            break
        folded = _strip_accents(line.text.upper())
        if ADDRESS_START.search(line.text) and any(
            _contains_keyword(folded, word) for word in street_words
        ):
            break  # « 45 BOULEVARD VOLTAIRE » : déjà l'adresse
        chosen.append(line.text.strip())
    if not chosen:
        return None, ""
    return _clean_company(" ".join(chosen)) or None, chosen[0]


def _is_company_line(text: str, ratio: float) -> bool:
    """Vrai si la ligne ressemble à un en-tête de société."""
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 3:
        return False
    if normalize_date(text) or AMOUNT.search(text) or POSTAL.search(text):
        return False
    # Une ligne "N° ..." / "INVOICE ..." n'est pas un nom de société.
    if INVOICE_KEYWORD.search(text):
        return False
    upper = sum(char.isupper() for char in letters) / len(letters)
    return upper >= ratio


def _date(lines: list[OcrLine], day_first: bool) -> tuple[str | None, str]:
    """Première date valide du document."""
    for line in lines:
        iso = normalize_date(line.text, day_first=day_first)
        if iso:
            return iso, line.text
    for line in lines:
        iso = _repaired_date(line.text, day_first)
        if iso:
            return iso, line.text
    return None, ""


# Chiffres que l'OCR lit à la place d'un 0 sur une image floue ou compressée.
ZERO_LOOKALIKES = {"4": "0", "6": "0", "8": "0", "9": "0"}
# Séparateurs mélangés acceptés ici seulement (« 13:02,2024 ») : la forme n'est
# essayée que si aucune date valide n'a été trouvée.
DATE_SHAPE = re.compile(r"(?<!\d)(\d{2})[-/.:,](\d{2})[-/.:,](\d{4})(?!\d)")


def _repaired_date(text: str, day_first: bool) -> str | None:
    """Date invalide réparée : « 67-12-2025 » -> 07/12/2025, « 23-92-2623 » -> 23/02/2023.

    Seule une forme complète jj-mm-aaaa est essayée, et seuls les chiffres
    souvent confondus avec 0 (6, 8, 9) sont remplacés, le moins possible.
    """
    match = DATE_SHAPE.search(text)
    if match is None:
        return None
    if normalize_date(f"{match.group(1)}/{match.group(2)}/{match.group(3)}", day_first):
        return normalize_date(f"{match.group(1)}/{match.group(2)}/{match.group(3)}", day_first)
    digits = match.group(1) + match.group(2) + match.group(3)
    positions = [index for index, digit in enumerate(digits) if digit in ZERO_LOOKALIKES]
    best: tuple[int, str] | None = None
    for mask in range(1, 1 << len(positions)):
        chars = list(digits)
        for bit, position in enumerate(positions):
            if mask >> bit & 1:
                chars[position] = "0"
        candidate = "".join(chars)
        iso = normalize_date(
            f"{candidate[:2]}/{candidate[2:4]}/{candidate[4:]}", day_first=day_first
        )
        changes = bin(mask).count("1")
        if iso and changes <= 2 and (best is None or changes < best[0]):
            best = (changes, iso)
    return None if best is None else best[1]


# Une ligne qui contient l'un de ces mots n'appartient pas à l'adresse
# (téléphone, numéro d'enregistrement, identifiant fiscal, e-mail…).
ADDRESS_STOP = re.compile(
    r"(?<![A-Z])(?:TEL|TEL NO|PHONE|FAX|H/P|GST|SST|REG|ROC|CO NO|COMPANY NO|"
    r"SDN|BHD|ENTERPRISE|TRADING|INVOICE|FACTURE|RECEIPT|CASHIER|EMAIL|WWW|"
    r"SIRET|SIREN|TVA|DATE|TIME)(?![A-Z])|@",
    re.IGNORECASE,
)
DOCUMENT_WORD = re.compile(
    r"(?<![A-Z])(?:FACTURE|INVOICE|INV|RECEIPT|RECU|DOCUMENT|BILL|ORDER)(?![A-Z])"
)
# Numéro d'enregistrement d'entreprise collé en tête de ligne : "789417-W".
REGISTRATION_PREFIX = re.compile(r"^\s*\(?\d{5,9}-[A-Z]\)?(?:\s+|$)")
# Début typique d'une adresse : "NO 37,", "LOT 12", "12, JALAN", "12 RUE".
ADDRESS_START = re.compile(r"^\s*(?:NO\.?\s*\d|LOT\s*\d|\d+[A-Z]?\s*[,\-/ ])", re.IGNORECASE)


def _address(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Bloc d'adresse : la ligne du code postal et les lignes d'adresse qui la précèdent.

    Sur un ticket, l'adresse occupe souvent plusieurs lignes consécutives
    (numéro et rue, quartier, code postal et ville). On repère la ligne qui
    porte le code postal, puis on remonte tant que les lignes ressemblent à
    une adresse (mot-clé de voie, numéro de rue, virgule finale) et ne
    contiennent pas de mot d'arrêt (téléphone, n° d'enregistrement…). Une
    région connue sur la ligne suivante est ajoutée.

    Sans code postal, on retombe sur les lignes qui portent un mot-clé de voie.
    """
    keywords = tuple(str(item).upper() for item in config["extraction"]["address_keywords"])
    regions = tuple(str(item).upper() for item in config["extraction"].get("address_regions", []))
    max_lines = int(config["extraction"].get("address_max_lines", 4))
    folded_lines = [_strip_accents(line.text.upper()) for line in lines]

    def has_keyword(index: int) -> bool:
        return any(_contains_keyword(folded_lines[index], key) for key in keywords)

    def looks_like_address(index: int) -> bool:
        text = lines[index].text
        if ADDRESS_STOP.search(folded_lines[index]) or normalize_date(text):
            return False
        if _ends_with_price(text):
            return False  # « 10706 ASS PRESTIGE 16.49 » : un article
        return (
            has_keyword(index)
            or ADDRESS_START.search(text) is not None
            or text.rstrip().endswith(",")
        )

    postal_index = None
    for index, line in enumerate(lines):
        if POSTAL.search(line.text) is None or _ends_with_price(line.text):
            continue
        # "NO. 53, JALAN..." est un numéro de rue, pas de facture : seul un
        # mot explicite (facture, reçu, document) exclut la ligne.
        if DOCUMENT_WORD.search(folded_lines[index]) or normalize_date(line.text):
            continue
        if re.search(r"(?<![A-Z])(?:TEL|FAX|PHONE)(?![A-Z])", folded_lines[index]):
            continue
        postal_index = index
        break

    if postal_index is not None:
        start = postal_index
        while start > 0 and postal_index - start + 1 < max_lines and looks_like_address(start - 1):
            start -= 1
        end = postal_index
        following = postal_index + 1
        if following < len(lines) and any(
            _contains_keyword(folded_lines[following], region) for region in regions
        ):
            if not ADDRESS_STOP.search(folded_lines[following]):
                end = following
        chosen = [_clean_address_line(lines[index].text) for index in range(start, end + 1)]
        return " ".join(part for part in chosen if part), lines[postal_index].text

    return _address_by_keywords(lines, config)


def _clean_address_line(text: str) -> str:
    """Retire d'une ligne d'adresse ce qui n'en fait pas partie.

    Le texte d'une même rangée du ticket est parfois fusionné en une ligne
    (``45600 BATANG BERJUNTAI RECEIPT NO. : CS1801 DATE : ...``) : on coupe au
    premier mot d'arrêt. Un numéro d'enregistrement en tête est retiré.
    """
    cleaned = REGISTRATION_PREFIX.sub("", text)
    stop = ADDRESS_STOP.search(_strip_accents(cleaned.upper()))
    if stop is not None and stop.start() > 0:
        cleaned = cleaned[: stop.start()]
    return cleaned.strip()


def _address_by_keywords(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Repli : lignes qui contiennent un mot-clé de voie ou un code postal."""
    keywords = tuple(str(item).upper() for item in config["extraction"]["address_keywords"])
    chosen = []
    for line in lines:
        folded = _strip_accents(line.text.upper())
        has_postal = POSTAL.search(line.text) is not None
        has_keyword = any(_contains_keyword(folded, keyword) for keyword in keywords)
        if find_invoice(line.text) and not has_postal:
            continue
        if _ends_with_price(line.text):
            continue
        if has_postal or has_keyword:
            if normalize_date(line.text) and not POSTAL.search(line.text):
                continue
            if normalize_date(line.text) and re.search(r"\b\d{1,2}:\d{2}\b", line.text):
                continue  # « 13.12.2023 13:14 ... 01352 » : date et heure de caisse
            chosen.append(line.text.strip())
    if not chosen:
        return None, ""
    return " ".join(chosen), chosen[0]


def _total(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Total payé.

    1. Les lignes candidates portent un mot-clé de total (``total_keywords``,
       du plus fiable au moins fiable : ``GRAND TOTAL``, ``NETT TOTAL``,
       ``TOTAL ROUNDED``… puis ``TOTAL`` seul).
    2. Les pièges sont écartés (``total_exclude``) : ``TOTAL QTY`` est une
       quantité, ``TOTAL EXCL GST`` un montant hors taxe, ``TOTAL GST`` la
       taxe seule, ``TOTAL SAVINGS`` une remise…
    3. Le mot-clé le plus fiable l'emporte ; à égalité, le plus grand montant
       (le total final est au moins égal aux montants intermédiaires).
    4. Sans candidat, un sous-total (``total_keywords_weak``) sert de repli.

    Le montant retenu est le dernier de la ligne : sur ``TOTAL QTY 3
    TOTAL 12.50`` ou ``TOTAL INCL GST 6% 53.55``, c'est lui le total.
    """
    line_total = _total_from_keywords(lines, config)
    paid = _total_from_change(lines)
    if paid is None:
        return line_total
    if line_total[0] is None:
        return paid  # ligne du total illisible : le paiement la remplace
    if abs(float(line_total[0]) - float(paid[0])) <= 0.10:
        return line_total
    # Les deux sources se contredisent : l'une est mal lue (« 365-69. » pour
    # 35,69 sur la ligne du total, ou « 48,00 » pour 40,00 donnés en espèces).
    # La somme des articles, troisième source, tranche ; sans elle, le
    # paiement l'emporte (deux montants imprimés, rarement mal lus ensemble).
    # Un sous-total (hors taxe) égale souvent la somme des articles sans être
    # le total payé : seule une vraie ligne de total peut l'emporter ainsi.
    weak = [str(item).upper() for item in config["extraction"]["total_keywords_weak"]]
    folded = _strip_accents(line_total[1].upper())
    if any(_contains_keyword(folded, keyword) for keyword in weak):
        return paid
    items, discounts = extract_items_and_discounts(lines)
    tolerance = float(config["extraction"].get("consistency_tolerance", 0.05))
    if len(items) >= 2:
        for candidate in (line_total, paid):
            if check_consistency(items, discounts, candidate[0], tolerance)["status"] == "ok":
                return candidate
    # Sans arbitre : on paie presque toujours en billets ronds (50,00 ; 20,00).
    # Un montant donné qui n'est pas un multiple de 5 (« 48,00 », « 30,60 »)
    # est sans doute mal lu : le total imprimé est gardé.
    payment = _cash_and_change(lines)
    if payment is not None and round(payment[0] * 100) % 500 == 0:
        return paid
    return line_total


def confirmed_total(lines: list[OcrLine], config: dict) -> tuple[str, str] | None:
    """Total prouvé par deux sources indépendantes, ou ``None``.

    La ligne du total (``TOTAL A PAYER 35,69``) et le paiement (``Espèces
    50,00`` moins ``A RENDRE 14,31``) donnent le même montant : une erreur de
    lecture qui tomberait juste des deux côtés est très improbable.
    """
    amount, evidence = _total_from_keywords(lines, config)
    paid = _total_from_change(lines)
    if amount is None or paid is None:
        return None
    if abs(float(amount) - float(paid[0])) <= 0.011:
        return amount, f"{evidence.strip()} = {paid[1]}"
    if _one_digit_apart(amount, paid[0]):
        # « 365-69. » lu pour 35,69 : un chiffre parasite sur la ligne du total,
        # le calcul espèces - monnaie tranche.
        return paid[0], f"{evidence.strip()} ~ {paid[1]}"
    return None


def _one_digit_apart(left: str, right: str) -> bool:
    """Vrai si deux montants ne diffèrent que d'un chiffre (ajouté, ôté ou changé)."""
    a = left.replace(".", "")
    b = right.replace(".", "")
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    return any(long[:index] + long[index + 1 :] == short for index in range(len(long)))


def line_total(lines: list[OcrLine], config: dict) -> str | None:
    """Montant lu sur la ligne du total (sans le calcul espèces - monnaie)."""
    return _total_from_keywords(lines, config)[0]


def _total_from_keywords(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Total d'après les mots-clés (voir ``_total``)."""
    section = config["extraction"]
    strong = [str(item).upper() for item in section["total_keywords"]]
    weak = [str(item).upper() for item in section["total_keywords_weak"]]
    exclude = [str(item).upper() for item in section.get("total_exclude", [])]
    best: tuple[int, float, str, str] | None = None
    fallback: tuple[float, str, str] | None = None
    for line in lines:
        folded = _strip_accents(line.text.upper())
        amount = _last_amount(line.text) or _dashed_amount(line.text)
        if amount is None or float(amount) <= 0.0:
            continue
        if any(_contains_keyword(folded, keyword) for keyword in weak):
            if fallback is None or float(amount) > fallback[0]:
                fallback = (float(amount), amount, line.text)
            continue
        if any(_contains_keyword(folded, keyword) for keyword in exclude):
            continue
        rank = next(
            (index for index, keyword in enumerate(strong) if _contains_keyword(folded, keyword)),
            None,
        )
        if rank is None:
            continue
        candidate = (rank, -float(amount), amount, line.text)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is not None:
        return best[2], best[3]
    if fallback is not None:
        return fallback[1], fallback[2]
    return None, ""


def _dashed_amount(text: str) -> str | None:
    """Montant en fin de ligne dont la virgule est lue comme un tiret.

    Ticket thermique pâle : ``TOTAL A PAYER 36-69.`` pour 36,69. Seulement
    en fin de ligne, pour ne pas prendre une date ou un code (``12-2023``).
    """
    match = re.search(r"(?<![\d-])(\d{1,5})\s?[-~]\s?(\d{2})\.?\s*$", text.strip())
    if match is None:
        return None
    return f"{match.group(1)}.{match.group(2)}"


def _ends_with_price(text: str) -> bool:
    """Vrai si la ligne se termine par un prix (``... 16.49``, ``4,90 €``)."""
    return re.search(r"\d[.,]\d{2}\s*(?:[A-Z€$*]{1,3})?\s*$", text.strip()) is not None


def _cash_and_change(lines: list[OcrLine]) -> tuple[float, float, str, str] | None:
    """Montant donné en espèces et monnaie rendue, avec leurs lignes."""
    cash: float | None = None
    change: float | None = None
    cash_line = change_line = ""
    previous: tuple[float, str] | None = None  # dernière ligne avec un montant
    for line in lines:
        folded = _strip_accents(line.text.upper())
        amount = _last_amount(line.text)
        if amount is None:
            continue
        value = float(amount)
        if re.search(r"(?<![A-Z])(?:A RENDRE|RENDU|MONNAIE|CHANGE)(?![A-Z])", folded):
            change, change_line = value, line.text
            # Mot « Espèces » illisible (« Eareces ») : le montant donné est
            # sur la ligne juste au-dessus de la monnaie rendue.
            if cash is None and previous is not None and previous[0] > value:
                cash, cash_line = previous
            previous = (value, line.text)
        elif re.search(r"(?<![A-Z])(?:ESPECES|CASH)(?![A-Z])", folded) and not re.search(
            r"ROUNDING|ARRONDI", folded
        ):
            if cash is None or value > cash:
                cash, cash_line = value, line.text
        previous = (value, line.text)
    if cash is None or change is None or cash <= change:
        return None
    return cash, change, cash_line, change_line


def _total_from_change(lines: list[OcrLine]) -> tuple[str, str] | None:
    """Total déduit du paiement : montant donné en espèces moins la monnaie rendue.

    ``Espèces 50,00`` et ``A RENDRE 14,31`` donnent 35,69. C'est une preuve
    indépendante de la ligne du total, souvent abîmée par l'OCR.
    """
    payment = _cash_and_change(lines)
    if payment is None:
        return None
    cash, change, cash_line, change_line = payment
    total = round(cash - change, 2)
    return f"{total:.2f}", f"{cash_line.strip()} - {change_line.strip()}"


def total_from_line(text: str) -> str | None:
    """Montant total d'une ligne choisie par le classifieur.

    Une ligne qui contient une date ou une heure n'est pas une ligne de
    total : ``25/12/2018 8:13:39 PM`` ne doit pas donner ``813.39``.
    """
    if normalize_date(text) or TIME.search(text):
        return None
    return _last_amount(text)


def _last_amount(text: str) -> str | None:
    """Dernier montant à deux décimales d'une ligne, taux en % exclus."""
    matches = list(AMOUNT.finditer(PERCENT.sub(" ", text.replace("\u00a0", " "))))
    if not matches:
        return None
    return normalize_amount(matches[-1].group(0))


def _keyword_rank(folded: str, strong: list[str], weak: list[str]) -> int | None:
    """Rang du meilleur mot-clé. Un petit rang gagne.

    La comparaison se fait sur des mots entiers : ``TOTAL`` ne doit pas
    s'activer à l'intérieur de ``SUBTOTAL``.
    """
    best: int | None = None
    for index, keyword in enumerate(strong):
        if _contains_keyword(folded, keyword) and (best is None or index < best):
            best = index
    if best is not None:
        return best
    for keyword in weak:
        if _contains_keyword(folded, keyword):
            return len(strong) + 1
    return None


def _contains_keyword(text: str, keyword: str) -> bool:
    """Vrai si ``keyword`` apparaît comme un bloc, pas comme un fragment."""
    pattern = r"(?<![A-Z0-9])" + re.escape(keyword) + r"(?![A-Z0-9])"
    return re.search(pattern, text) is not None


def find_invoice(text: str) -> str | None:
    """Retourne l'identifiant de facture d'une ligne, sinon ``None``.

    Args:
        text: Une ligne OCR.

    Returns:
        Identifiant en majuscules, ou ``None``.
    """
    keyword = INVOICE_KEYWORD.search(text)
    if keyword is None:
        return None
    tail = text[keyword.end() :]
    tokens = INVOICE_TOKEN.findall(tail) or INVOICE_TOKEN.findall(text)
    for token in tokens:
        if token.upper() in {"FACTURE", "INVOICE", "INV", "NO", "NUMERO"}:
            continue
        # Un identifiant de facture contient au moins un chiffre : "JALAN"
        # dans "NO. 5, JALAN..." est un nom de rue.
        if not any(char.isdigit() for char in token):
            continue
        if normalize_date(token) or normalize_amount(token):
            continue
        return token.upper()
    return None


def _invoice(lines: list[OcrLine]) -> tuple[str | None, str]:
    """Identifiant de facture. Extension absente de la vérité terrain SROIE."""
    for line in lines:
        ident = find_invoice(line.text)
        if ident:
            return ident, line.text
    return None, ""


def _safe_iso(year: int, month: int, day: int) -> str | None:
    """Valide un calendrier grégorien et retourne la date ISO.

    Les années hors de 1990-2099 sont refusées : « 2923 » est un 0 lu 9.
    """
    if not 1990 <= year <= 2099:
        return None
    try:
        return datetime(year, month, day).date().isoformat()
    except ValueError:
        return None


def _strip_accents(text: str) -> str:
    """Retire les accents pour les comparaisons de mots-clés."""
    replacements = str.maketrans("ÀÂÄÉÈÊËÎÏÔÖÙÛÜÇàâäéèêëîïôöùûüç", "AAAEEEEIIOOUUUCaaaeeeeiioouuuc")
    return text.translate(replacements)
