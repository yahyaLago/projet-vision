"""Règles d'extraction : date, total, numéro de facture, société, adresse.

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
DATE_NUMERIC = re.compile(
    r"\b(?P<day>\d{1,2})[\/\-.](?P<month>\d{1,2})[\/\-.](?P<year>\d{2,4})\b"
)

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
        token = (
            token.replace(",", ".") if len(decimals) == 2 else token.replace(",", "")
        )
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
        return _safe_iso(
            int(text_match.group("year")), month, int(text_match.group("day"))
        )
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
    day_first = bool(config["extraction"]["date_day_first"])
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


def _company(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Premières lignes majoritairement en capitales, hors date et montant."""
    ratio = float(config["extraction"]["uppercase_ratio"])
    limit = int(config["extraction"]["company_max_lines"])
    chosen: list[str] = []
    for line in lines:
        if len(chosen) >= limit:
            break
        if not _is_company_line(line.text, ratio):
            break
        chosen.append(line.text.strip())
    if not chosen:
        return None, ""
    return " ".join(chosen), chosen[0]


def _is_company_line(text: str, ratio: float) -> bool:
    """Vrai si la ligne ressemble à un en-tête de société."""
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 3:
        return False
    if normalize_date(text) or AMOUNT.search(text) or POSTAL.search(text):
        return False
    if find_invoice(text):
        return False
    upper = sum(char.isupper() for char in letters) / len(letters)
    return upper >= ratio


def _date(lines: list[OcrLine], day_first: bool) -> tuple[str | None, str]:
    """Première date valide du document."""
    for line in lines:
        iso = normalize_date(line.text, day_first=day_first)
        if iso:
            return iso, line.text
    return None, ""


def _address(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Lignes qui contiennent un mot-clé de voie ou un code postal."""
    keywords = tuple(
        str(item).upper() for item in config["extraction"]["address_keywords"]
    )
    chosen = []
    for line in lines:
        folded = _strip_accents(line.text.upper())
        has_postal = POSTAL.search(line.text) is not None
        has_keyword = any(_contains_keyword(folded, keyword) for keyword in keywords)
        if find_invoice(line.text) and not has_postal:
            continue
        if has_postal or has_keyword:
            if normalize_date(line.text) and not POSTAL.search(line.text):
                continue
            chosen.append(line.text.strip())
    if not chosen:
        return None, ""
    return " ".join(chosen), chosen[0]


def _total(lines: list[OcrLine], config: dict) -> tuple[str | None, str]:
    """Montant porté par le mot-clé le plus prioritaire, en dernier recours le dernier total."""
    strong = [str(item).upper() for item in config["extraction"]["total_keywords"]]
    weak = [str(item).upper() for item in config["extraction"]["total_keywords_weak"]]
    best: tuple[int, str, str] | None = None
    for line in lines:
        folded = _strip_accents(line.text.upper())
        amount = normalize_amount(line.text)
        if amount is None:
            continue
        rank = _keyword_rank(folded, strong, weak)
        if rank is None:
            continue
        if best is None or rank < best[0]:
            best = (rank, amount, line.text)
    if best is None:
        return None, ""
    return best[1], best[2]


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
    """Valide un calendrier grégorien et retourne la date ISO."""
    try:
        return datetime(year, month, day).date().isoformat()
    except ValueError:
        return None


def _strip_accents(text: str) -> str:
    """Retire les accents pour les comparaisons de mots-clés."""
    replacements = str.maketrans(
        "ÀÂÄÉÈÊËÎÏÔÖÙÛÜÇàâäéèêëîïôöùûüç", "AAAEEEEIIOOUUUCaaaeeeeiioouuuc"
    )
    return text.translate(replacements)
