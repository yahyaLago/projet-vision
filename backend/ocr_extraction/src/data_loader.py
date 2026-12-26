"""Chargement SROIE, corpus synthétique et fichiers image / PDF.

Example:
    >>> from src.data_loader import make_synthetic_documents
    >>> from src.utils import load_config
    >>> docs = make_synthetic_documents(load_config(), count=2)
    >>> set(docs[0].truth) >= {"company", "date", "address", "total", "invoice_number"}
    True
"""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.extraction_rules import normalize_amount, normalize_date, normalize_text
from src.utils import OcrLine, resolve_path

LOGGER = logging.getLogger(__name__)

# .jfif/.jpe : JPEG enregistrés par Windows et les navigateurs ; .webp : photos web.
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".jfif",
    ".jpe",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}
COMPANIES = (
    "ACME CORPORATION",
    "BOULANGERIE MARTIN",
    "NORDIC SUPPLY SAS",
    "ATELIER LUMIERE",
    "CAFE DES ARTS",
    "LIBRAIRIE DU PORT",
)
STREETS = (
    "12 RUE DE LA PAIX 75002 PARIS",
    "45 AVENUE VICTOR HUGO 69006 LYON",
    "8 BOULEVARD SAINT GERMAIN 75005 PARIS",
    "3 CHEMIN DES OLIVIERS 13008 MARSEILLE",
    "18 PLACE BELLECOUR 69002 LYON",
)
DATES = (
    ("12/03/2024", "2024-03-12"),
    ("3-1-24", "2024-01-03"),
    ("07.11.2023", "2023-11-07"),
    ("12 Jan 2024", "2024-01-12"),
    ("3 janvier 2024", "2024-01-03"),
    ("28/02/2022", "2022-02-28"),
)
TOTALS = (
    (12.5, "TOTAL 12.50"),
    (99.9, "NET A PAYER 99,90"),
    (1234.56, "AMOUNT DUE 1,234.56"),
    (48.0, "TOTAL TTC 48,00"),
    (7.8, "MONTANT 7,80 EUR"),
)
INVOICES = ("INV-2024-015", "F-10028", "A/1842", "FAC-8831")
NOISE = (
    "MERCI DE VOTRE VISITE",
    "CARTE VISA",
    "QTE 2 ARTICLE PAIN",
    "CAISSIER 04",
    "TICKET CLIENT",
)


@dataclass
class SampleDocument:
    """Document étiqueté, image facultative.

    Attributes:
        source: Identifiant.
        lines: Lignes dans l'ordre de lecture.
        line_labels: Étiquette de ligne alignée sur ``lines``.
        truth: Valeurs de référence. Date ISO, total sur deux décimales.
        image: Page rendue ou chargée, si elle existe.
        score_invoice: Faux pour SROIE, qui n'annote pas ce champ.
    """

    source: str
    lines: list[OcrLine]
    line_labels: list[str]
    truth: dict[str, str]
    image: np.ndarray | None = None
    score_invoice: bool = False
    extras: dict[str, str] = field(default_factory=dict)


def make_synthetic_documents(config: dict, count: int | None = None) -> list[SampleDocument]:
    """Fabrique des reçus texte dont la vérité terrain est connue.

    Args:
        config: Configuration. ``project.seed`` fixe le tirage.
        count: Nombre de documents. Défaut : ``classifier.synthetic_documents``.

    Returns:
        Documents avec étiquettes de ligne. Le numéro de facture est connu :
        c'est l'extension évaluée qualitativement, ici de façon exacte.
    """
    total = int(config["classifier"]["synthetic_documents"] if count is None else count)
    rng = np.random.default_rng(int(config["project"]["seed"]))
    documents: list[SampleDocument] = []
    for index in range(total):
        company = str(rng.choice(COMPANIES))
        street = str(rng.choice(STREETS))
        date_raw, date_iso = DATES[int(rng.integers(0, len(DATES)))]
        amount, total_line = TOTALS[int(rng.integers(0, len(TOTALS)))]
        invoice = str(rng.choice(INVOICES))
        noise = str(rng.choice(NOISE))
        rows: list[tuple[str, str]] = [
            (company, "company"),
            (f"FACTURE N {invoice}", "other"),
            (date_raw, "date"),
            (street, "address"),
            (noise, "other"),
        ]
        if int(rng.integers(0, 2)) == 0:
            rows.append((f"SUBTOTAL {amount - 1:.2f}", "other"))
        rows.append((total_line, "total"))
        lines = [
            OcrLine(
                text=text,
                confidence=100.0,
                x=20,
                y=30 + 28 * row,
                w=max(40, 12 * len(text)),
                h=22,
            )
            for row, (text, _label) in enumerate(rows)
        ]
        documents.append(
            SampleDocument(
                source=f"synthetic-{index:04d}",
                lines=lines,
                line_labels=[label for _text, label in rows],
                truth={
                    "company": company,
                    "date": date_iso,
                    "address": street,
                    "total": f"{amount:.2f}",
                    "invoice_number": invoice,
                },
                score_invoice=True,
            )
        )
    return documents


def load_corpus(config: dict) -> list[SampleDocument]:
    """Charge SROIE s'il est présent, sinon le corpus synthétique.

    Args:
        config: Configuration. ``paths.sroie_dir`` pointe vers le jeu Kaggle.

    Returns:
        Documents étiquetés. Le choix effectué est journalisé.
    """
    root = resolve_path(config["paths"]["sroie_dir"])
    documents = load_sroie(root) if root.exists() else []
    if len(documents) >= 10:
        LOGGER.info("Corpus SROIE : %s documents (%s).", len(documents), root)
        return documents
    LOGGER.info("SROIE absent ou trop petit (%s). Corpus synthetique.", root)
    return make_synthetic_documents(config)


def split_documents(
    documents: list[SampleDocument], config: dict
) -> tuple[list[SampleDocument], list[SampleDocument]]:
    """Découpe un corpus par document, sans mélanger les lignes d'un même reçu.

    Args:
        documents: Corpus complet.
        config: ``classifier.test_size`` et ``project.seed``.

    Returns:
        Couple (entraînement, test).

    Raises:
        ValueError: S'il y a moins de deux documents.
    """
    if len(documents) < 2:
        raise ValueError("Au moins deux documents sont necessaires pour un split.")
    rng = np.random.default_rng(int(config["project"]["seed"]))
    order = rng.permutation(len(documents))
    cut = max(1, int(round(len(documents) * (1.0 - float(config["classifier"]["test_size"])))))
    cut = min(cut, len(documents) - 1)
    train = [documents[int(index)] for index in order[:cut]]
    test = [documents[int(index)] for index in order[cut:]]
    return train, test


def load_sroie(root: Path) -> list[SampleDocument]:
    """Lit les images, boîtes OCR et entités SROIE.

    Args:
        root: Dossier du jeu ou d'un split (``train`` / ``test``).

    Returns:
        Documents. Liste vide si l'arborescence n'est pas reconnue.
        ``score_invoice`` est faux : SROIE n'annote pas ce champ.
    """
    documents: list[SampleDocument] = []
    for split in _sroie_splits(root):
        entities = _child(split, ("entities", "entity", "key"))
        boxes = _child(split, ("box", "boxes"))
        images = _child(split, ("img", "images"))
        if entities is None:
            continue
        for entity_path in sorted(entities.glob("*.txt")):
            truth_raw = _read_entity(entity_path)
            if not truth_raw:
                continue
            box_path = boxes / f"{entity_path.stem}.txt" if boxes else None
            lines = parse_box_file(box_path) if box_path and box_path.is_file() else []
            if not lines:
                continue
            truth = {
                "company": str(truth_raw.get("company", "")).strip(),
                "date": normalize_date(str(truth_raw.get("date", "")))
                or str(truth_raw.get("date", "")).strip(),
                "address": str(truth_raw.get("address", "")).strip(),
                "total": normalize_amount(str(truth_raw.get("total", "")))
                or str(truth_raw.get("total", "")).strip(),
                "invoice_number": "",
            }
            image = _read_image_if_any(images, entity_path.stem) if images else None
            documents.append(
                SampleDocument(
                    source=str(entity_path),
                    lines=lines,
                    line_labels=label_sroie_lines(lines, truth),
                    truth=truth,
                    image=image,
                    score_invoice=False,
                )
            )
    return documents


def parse_box_file(path: Path) -> list[OcrLine]:
    """Convertit un fichier ``box`` SROIE en lignes de lecture.

    Chaque ligne source contient huit coordonnées puis le texte, qui peut
    lui-même contenir des virgules.

    Args:
        path: Fichier ``.txt`` du dossier ``box``.

    Returns:
        Lignes regroupées par proximité verticale.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Fichier box introuvable : {path}")
    words: list[tuple[int, int, int, int, str]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split(",", 8)
        if len(parts) < 9 or not parts[8].strip():
            continue
        try:
            coords = [int(float(parts[index])) for index in range(8)]
        except ValueError:
            continue
        xs = coords[0::2]
        ys = coords[1::2]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        words.append((left, top, max(1, right - left), max(1, bottom - top), parts[8].strip()))
    words.sort(key=lambda item: (item[1], item[0]))
    buckets: list[list[tuple[int, int, int, int, str]]] = []
    for word in words:
        if buckets and abs(word[1] - buckets[-1][0][1]) <= 12:
            buckets[-1].append(word)
        else:
            buckets.append([word])
    lines: list[OcrLine] = []
    for bucket in buckets:
        bucket.sort(key=lambda item: item[0])
        text = " ".join(item[4] for item in bucket)
        left = min(item[0] for item in bucket)
        top = min(item[1] for item in bucket)
        right = max(item[0] + item[2] for item in bucket)
        bottom = max(item[1] + item[3] for item in bucket)
        lines.append(
            OcrLine(
                text=text,
                confidence=100.0,
                x=left,
                y=top,
                w=right - left,
                h=bottom - top,
            )
        )
    return lines


def label_sroie_lines(lines: list[OcrLine], truth: dict[str, str]) -> list[str]:
    """Aligne les lignes OCR sur la vérité terrain SROIE.

    Priorité : date, total, société, adresse, puis ``other``. Une ligne peut
    porter une société ou une adresse même si le champ s'étend sur plusieurs
    lignes : le recouvrement de mots décide.

    Args:
        lines: Lignes issues du fichier box ou de Tesseract.
        truth: Champs normalisés autant que possible.

    Returns:
        Une étiquette par ligne.
    """
    company = normalize_text(truth.get("company", ""))
    address = normalize_text(truth.get("address", ""))
    labels: list[str] = []
    for line in lines:
        folded = normalize_text(line.text)
        parsed_date = normalize_date(line.text)
        parsed_total = normalize_amount(line.text)
        if truth.get("date") and parsed_date == truth.get("date"):
            labels.append("date")
        elif truth.get("total") and parsed_total == truth.get("total"):
            labels.append("total")
        elif company and (folded in company or company in folded) and len(folded) >= 3:
            labels.append("company")
        elif address and _token_overlap(folded, address) >= 0.5 and len(folded.split()) >= 2:
            labels.append("address")
        else:
            labels.append("other")
    return labels


def list_inputs(path: str | Path) -> list[Path]:
    """Liste un fichier ou les images et PDF d'un dossier.

    Args:
        path: Fichier ou dossier.

    Returns:
        Chemins triés.

    Raises:
        FileNotFoundError: Si le chemin n'existe pas.
        ValueError: Si le dossier ne contient aucun document supporté.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Entree introuvable : {source}")
    if source.is_file():
        return [source]
    files = [
        item
        for item in sorted(source.rglob("*"))
        if item.suffix.lower() in IMAGE_EXTENSIONS or item.suffix.lower() == ".pdf"
    ]
    if not files:
        raise ValueError(f"Aucun JPG, PNG ou PDF dans {source}")
    return files


def read_image(path: str | Path) -> np.ndarray:
    """Lit une image couleur.

    Args:
        path: Fichier image.

    Returns:
        Image BGR.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si OpenCV ne peut pas le décoder.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable : {image_path}")
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise ValueError(f"Image illisible : {image_path}")
    return image


def render_receipt(document: SampleDocument) -> np.ndarray:
    """Dessine un reçu synthétique pour mesurer Tesseract.

    Args:
        document: Document texte.

    Returns:
        Image BGR. Une police système est utilisée lorsqu'elle existe.
    """
    from PIL import Image, ImageDraw, ImageFont

    width, height = 900, max(420, 80 + 48 * len(document.lines))
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.is_file():
            font = ImageFont.truetype(str(candidate), 32)
            break
    y_pos = 36
    for line in document.lines:
        draw.text((40, y_pos), line.text, fill=(0, 0, 0), font=font)
        y_pos += 48
    rgb = np.array(canvas)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _sroie_splits(root: Path) -> list[Path]:
    """Repère les dossiers qui contiennent un sous-dossier d'entités."""
    candidates = [
        root,
        root / "train",
        root / "test",
        root / "SROIE2019" / "train",
        root / "SROIE2019" / "test",
    ]
    if root.is_dir():
        candidates.extend(path for path in root.iterdir() if path.is_dir())
    found: list[Path] = []
    for candidate in candidates:
        if candidate.is_dir() and _child(candidate, ("entities", "entity", "key")) is not None:
            if candidate not in found:
                found.append(candidate)
    return found


def _child(directory: Path, names: tuple[str, ...]) -> Path | None:
    """Retourne le premier sous-dossier dont le nom est dans ``names``."""
    for name in names:
        candidate = directory / name
        if candidate.is_dir():
            return candidate
    return None


def _read_entity(path: Path) -> dict:
    """Lit un JSON d'entités, avec repli sur ``literal_eval``."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        try:
            loaded = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            LOGGER.warning("Entite illisible : %s", path)
            return {}
    return loaded if isinstance(loaded, dict) else {}


def _read_image_if_any(directory: Path, stem: str) -> np.ndarray | None:
    """Charge ``stem.jpg`` ou une autre extension connue."""
    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            try:
                return read_image(candidate)
            except ValueError:
                return None
    return None


def _token_overlap(left: str, right: str) -> float:
    """Recouvrement de mots de ``left`` dans ``right``."""
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)
