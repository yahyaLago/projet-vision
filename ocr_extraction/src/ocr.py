"""Moteurs OCR : Tesseract (défaut) ou EasyOCR (optionnel).

Les deux moteurs exposent la même méthode ``extract(image, psm)`` qui
renvoie le texte brut et les lignes reconnues, filtrées par confiance.
``create_ocr_engine`` choisit le moteur d'après ``ocr.engine``.

- **Tesseract** : rapide, léger, excellent sur un scan propre.
- **EasyOCR** : réseau de neurones (détection CRAFT + reconnaissance CRNN),
  plus lent sur CPU mais plus robuste aux photos froissées, inclinées ou mal
  éclairées. Installation : ``pip install easyocr`` (télécharge PyTorch et
  ~100 Mo de modèles au premier lancement).

Example:
    >>> from src.ocr import group_words
    >>> from src.utils import OcrWord
    >>> lines = group_words([
    ...     OcrWord("TOTAL", 90, 0, 10, 40, 12),
    ...     OcrWord("12.50", 88, 50, 10, 40, 12),
    ... ])
    >>> lines[0].text
    'TOTAL 12.50'
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from src.utils import OcrLine, OcrWord, ensure_tesseract

LOGGER = logging.getLogger(__name__)


def group_words(words: list[OcrWord], y_tolerance: int = 8) -> list[OcrLine]:
    """Regroupe des mots en lignes, de haut en bas puis de gauche à droite.

    Args:
        words: Mots déjà filtrés.
        y_tolerance: Écart vertical maximal, en pixels, pour rester sur la
            même ligne lorsque les mots ne portent pas d'indice Tesseract.

    Returns:
        Lignes triées. La confiance d'une ligne est la moyenne de ses mots.
    """
    if not words:
        return []
    ordered = sorted(words, key=lambda word: (word.y, word.x))
    buckets: list[list[OcrWord]] = [[ordered[0]]]
    for word in ordered[1:]:
        anchor = buckets[-1][0]
        if abs(word.y - anchor.y) <= y_tolerance:
            buckets[-1].append(word)
        else:
            buckets.append([word])
    lines: list[OcrLine] = []
    for bucket in buckets:
        bucket.sort(key=lambda word: word.x)
        x_pos = min(word.x for word in bucket)
        y_pos = min(word.y for word in bucket)
        right = max(word.x + word.w for word in bucket)
        bottom = max(word.y + word.h for word in bucket)
        confidence = sum(word.confidence for word in bucket) / len(bucket)
        lines.append(
            OcrLine(
                text=" ".join(word.text for word in bucket),
                confidence=confidence,
                x=x_pos,
                y=y_pos,
                w=right - x_pos,
                h=bottom - y_pos,
                words=bucket,
            )
        )
    return lines


def lines_from_text(text: str) -> list[OcrLine]:
    """Transforme un texte déjà segmenté en lignes, sans coordonnées.

    Args:
        text: Texte multiligne.

    Returns:
        Une ``OcrLine`` par ligne non vide, confiance 100.
    """
    lines = []
    for index, raw in enumerate(text.splitlines()):
        cleaned = " ".join(raw.split())
        if not cleaned:
            continue
        lines.append(
            OcrLine(
                text=cleaned,
                confidence=100.0,
                x=0,
                y=index * 20,
                w=len(cleaned) * 8,
                h=16,
            )
        )
    return lines


class OcrEngine(Protocol):
    """Interface commune des moteurs OCR.

    Attributes:
        wants_preprocessing: Vrai si le moteur lit mieux l'image nettoyée et
            binarisée (Tesseract). Faux pour un réseau de neurones entraîné
            sur des photos naturelles (EasyOCR), qui reçoit l'image d'origine.
    """

    wants_preprocessing: bool

    def extract(
        self, image: np.ndarray, psm: int | None = None
    ) -> tuple[str, list[OcrLine]]:
        """Reconnaît une page et renvoie ``(texte brut, lignes)``."""
        ...


def create_ocr_engine(config: dict) -> OcrEngine:
    """Crée le moteur OCR demandé par ``ocr.engine``.

    Args:
        config: Configuration complète.

    Returns:
        ``TesseractOcr`` ou ``EasyOcr``.

    Raises:
        ValueError: Si le moteur est inconnu.
        RuntimeError: Si le moteur demandé n'est pas installé.
    """
    name = str(config["ocr"].get("engine", "tesseract")).strip().lower()
    if name == "tesseract":
        return TesseractOcr(config)
    if name == "easyocr":
        return EasyOcr(config)
    raise ValueError(f"Moteur OCR inconnu : {name}. Choisir tesseract ou easyocr.")


class EasyOcr:
    """Enveloppe ``easyocr.Reader`` avec la même interface que Tesseract."""

    wants_preprocessing = False

    def __init__(self, config: dict) -> None:
        """Charge le lecteur EasyOCR (CPU).

        Args:
            config: Configuration complète (``ocr.easyocr_languages``,
                ``ocr.min_confidence``).

        Raises:
            RuntimeError: Si le paquet ``easyocr`` n'est pas installé.
        """
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR n'est pas installe : pip install easyocr "
                "(ou repassez ocr.engine a tesseract)."
            ) from exc
        languages = [str(lang) for lang in config["ocr"].get("easyocr_languages", ["en"])]
        # Les scores d'EasyOCR sont plus bas que ceux de Tesseract : seuil propre.
        self.min_confidence = float(
            config["ocr"].get("easyocr_min_confidence", config["ocr"]["min_confidence"])
        )
        self._reader = easyocr.Reader(languages, gpu=False, verbose=False)
        LOGGER.info("EasyOCR charge (%s).", "+".join(languages))

    def extract(
        self, image: np.ndarray, psm: int | None = None
    ) -> tuple[str, list[OcrLine]]:
        """Reconnaît une page.

        Args:
            image: Image BGR ou gris.
            psm: Ignoré (propre à Tesseract), gardé pour l'interface commune.

        Returns:
            Texte brut et lignes. EasyOCR renvoie des fragments ; ils sont
            regroupés en lignes par proximité verticale.

        Raises:
            ValueError: Si l'image est vide.
        """
        if image is None or image.size == 0:
            raise ValueError("Image vide : OCR impossible.")
        words: list[OcrWord] = []
        for box, text, score in self._reader.readtext(image):
            confidence = float(score) * 100.0
            cleaned = str(text).strip()
            if not cleaned or confidence < self.min_confidence:
                continue
            xs = [int(point[0]) for point in box]
            ys = [int(point[1]) for point in box]
            words.append(
                OcrWord(
                    text=cleaned,
                    confidence=confidence,
                    x=min(xs),
                    y=min(ys),
                    w=max(1, max(xs) - min(xs)),
                    h=max(1, max(ys) - min(ys)),
                )
            )
        tolerance = int(np.median([word.h for word in words]) * 0.5) if words else 8
        lines = group_words(words, y_tolerance=max(4, tolerance))
        LOGGER.info("%s lignes EasyOCR conservees.", len(lines))
        return "\n".join(line.text for line in lines), lines


class TesseractOcr:
    """Enveloppe ``pytesseract`` paramétrée par la configuration."""

    wants_preprocessing = True

    def __init__(self, config: dict) -> None:
        """Vérifie que Tesseract est installé.

        Args:
            config: Configuration complète.

        Raises:
            RuntimeError: Si le binaire est absent.
        """
        self.config = config
        self.executable = ensure_tesseract(config)
        self.languages = str(config["ocr"]["languages"])
        self.psm = int(config["ocr"]["psm"])
        self.oem = int(config["ocr"]["oem"])
        self.min_confidence = float(config["ocr"]["min_confidence"])

    def extract(
        self, image: np.ndarray, psm: int | None = None
    ) -> tuple[str, list[OcrLine]]:
        """Reconnaît une page.

        Args:
            image: Image prétraitée ou brute, BGR ou gris.
            psm: Mode de segmentation. Défaut : valeur de configuration.

        Returns:
            Texte brut et lignes filtrées par confiance.

        Raises:
            ValueError: Si l'image est vide.
            RuntimeError: Si Tesseract échoue.
        """
        if image is None or image.size == 0:
            raise ValueError("Image vide : OCR impossible.")
        import pytesseract

        mode = self.psm if psm is None else psm
        config_line = f"--oem {self.oem} --psm {mode}"
        try:
            raw_text = pytesseract.image_to_string(
                image, lang=self.languages, config=config_line
            )
            data = pytesseract.image_to_data(
                image,
                lang=self.languages,
                config=config_line,
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractError as exc:
            raise RuntimeError(f"Echec Tesseract : {exc}") from exc
        words = self._words_from_data(data)
        lines = self._lines_from_data(data, words)
        LOGGER.info("%s lignes OCR conservees (psm=%s).", len(lines), mode)
        return raw_text, lines

    def _words_from_data(self, data: dict) -> list[OcrWord]:
        """Filtre les mots sous le seuil de confiance. ``-1`` est ignoré."""
        words: list[OcrWord] = []
        for index, text in enumerate(data["text"]):
            cleaned = str(text).strip()
            if not cleaned:
                continue
            try:
                confidence = float(data["conf"][index])
            except (TypeError, ValueError):
                continue
            if confidence < 0 or confidence < self.min_confidence:
                continue
            words.append(
                OcrWord(
                    text=cleaned,
                    confidence=confidence,
                    x=int(data["left"][index]),
                    y=int(data["top"][index]),
                    w=int(data["width"][index]),
                    h=int(data["height"][index]),
                )
            )
        return words

    def _lines_from_data(self, data: dict, words: list[OcrWord]) -> list[OcrLine]:
        """Regroupe par ``block/par/line`` Tesseract, sinon par proximité."""
        if not words:
            return []
        groups: dict[tuple[int, int, int], list[OcrWord]] = {}
        word_index = 0
        selected: list[tuple[tuple[int, int, int], OcrWord]] = []
        for index, text in enumerate(data["text"]):
            cleaned = str(text).strip()
            if not cleaned:
                continue
            try:
                confidence = float(data["conf"][index])
            except (TypeError, ValueError):
                continue
            if confidence < 0 or confidence < self.min_confidence:
                continue
            if word_index >= len(words):
                break
            key = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
            selected.append((key, words[word_index]))
            word_index += 1
        if word_index != len(words):
            return group_words(words)
        for key, word in selected:
            groups.setdefault(key, []).append(word)
        lines: list[OcrLine] = []
        for key in sorted(groups):
            bucket = sorted(groups[key], key=lambda word: word.x)
            x_pos = min(word.x for word in bucket)
            y_pos = min(word.y for word in bucket)
            right = max(word.x + word.w for word in bucket)
            bottom = max(word.y + word.h for word in bucket)
            lines.append(
                OcrLine(
                    text=" ".join(word.text for word in bucket),
                    confidence=sum(word.confidence for word in bucket) / len(bucket),
                    x=x_pos,
                    y=y_pos,
                    w=max(1, right - x_pos),
                    h=max(1, bottom - y_pos),
                    words=bucket,
                )
            )
        lines.sort(key=lambda line: (line.y, line.x))
        return lines
