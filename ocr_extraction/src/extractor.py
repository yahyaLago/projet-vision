"""Inférence hybride : le classifieur propose, les règles normalisent.

Example:
    >>> from src.extractor import InformationExtractor
    >>> from src.utils import load_config
    >>> extractor = InformationExtractor(load_config())
    >>> result = extractor.extract_text("ACME CORPORATION\\n12/03/2024\\nTOTAL 12.50", "demo")
    >>> result.fields["total"].value
    '12.50'
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from src.data_loader import (
    SampleDocument,
    list_inputs,
    load_corpus,
    read_image,
    split_documents,
)
from src.extraction_rules import (
    extract_fields,
    normalize_amount,
    normalize_date,
    normalize_text,
)
from src.line_classifier import LineClassifier, LineExample, LinePrediction
from src.ocr import TesseractOcr, lines_from_text
from src.preprocessing import Preprocessor
from src.utils import DocumentResult, ExtractedField, OcrLine, ensure_dir, resolve_path

LOGGER = logging.getLogger(__name__)

TARGET_FIELDS = ("company", "date", "address", "total", "invoice_number")


class InformationExtractor:
    """Pipeline d'inférence règles, classifieur ou hybride."""

    def __init__(self, config: dict, classifier: LineClassifier | None = None) -> None:
        """Prépare prétraitement, OCR et classifieur.

        Args:
            config: Configuration complète.
            classifier: Modèle déjà entraîné. S'il est absent, il est chargé
                ou entraîné au premier appel d'un mode ``ml`` ou ``hybrid``.
        """
        self.config = config
        self.preprocessor = Preprocessor(config)
        self._ocr: TesseractOcr | None = None
        self.classifier = classifier
        self.mode = str(config["extraction"]["mode"])

    def extract_text(
        self, text: str, source: str = "text", mode: str | None = None
    ) -> DocumentResult:
        """Extrait les champs d'un texte déjà découpé en lignes.

        Args:
            text: Texte brut.
            source: Identifiant du document.
            mode: ``rules``, ``ml`` ou ``hybrid``.

        Returns:
            Document structuré.
        """
        return self.extract_lines(
            lines_from_text(text), source=source, mode=mode, raw_text=text
        )

    def extract_lines(
        self,
        lines: list[OcrLine],
        source: str,
        mode: str | None = None,
        raw_text: str | None = None,
    ) -> DocumentResult:
        """Extrait les champs depuis des lignes OCR.

        Args:
            lines: Lignes ordonnées.
            source: Identifiant.
            mode: Mode d'extraction.
            raw_text: Texte brut si déjà connu.

        Returns:
            ``DocumentResult`` avec un score de confiance par champ.

        Raises:
            ValueError: Si le mode est inconnu.
        """
        selected = (mode or self.mode).lower()
        if selected not in {"rules", "ml", "hybrid"}:
            raise ValueError(f"Mode inconnu : {selected}")
        rules = extract_fields(lines, self.config, method="rules")
        if selected == "rules":
            return DocumentResult(
                source=source, fields=rules, raw_text=raw_text or _join(lines)
            )
        predictions = self._model().predict(lines)
        learned = self._from_predictions(lines, predictions, rules)
        if selected == "ml":
            return DocumentResult(
                source=source, fields=learned, raw_text=raw_text or _join(lines)
            )
        return DocumentResult(
            source=source,
            fields=_hybrid(rules, learned),
            raw_text=raw_text or _join(lines),
        )

    def extract_image(
        self,
        image: np.ndarray,
        source: str,
        mode: str | None = None,
        psm: int | None = None,
    ) -> DocumentResult:
        """Prétraite une page, lance Tesseract, puis l'extracteur.

        Args:
            image: Image BGR ou gris.
            source: Identifiant.
            mode: Mode d'extraction.
            psm: Mode de segmentation Tesseract.

        Returns:
            Document structuré.

        Raises:
            RuntimeError: Si Tesseract n'est pas installé.
            ValueError: Si l'image est vide.
        """
        prepared = self.preprocessor.apply(image)
        raw_text, lines = self._tesseract().extract(prepared, psm=psm)
        return self.extract_lines(lines, source=source, mode=mode, raw_text=raw_text)

    def extract_path(
        self, path: str | Path, mode: str | None = None
    ) -> list[DocumentResult]:
        """Traite un fichier ou chaque document d'un dossier.

        Args:
            path: Image, PDF, texte ou dossier.
            mode: Mode d'extraction.

        Returns:
            Un résultat par fichier. Les pages d'un PDF sont fusionnées.

        Raises:
            FileNotFoundError: Si l'entrée n'existe pas.
            RuntimeError: Si un PDF est demandé sans Poppler, ou une image sans Tesseract.
            ValueError: Si l'extension n'est pas supportée.
        """
        results: list[DocumentResult] = []
        for item in list_inputs(path):
            suffix = item.suffix.lower()
            if suffix == ".txt":
                results.append(
                    self.extract_text(
                        item.read_text(encoding="utf-8"), source=str(item), mode=mode
                    )
                )
            elif suffix == ".pdf":
                pages = self.preprocessor.pdf_to_images(item)
                lines: list[OcrLine] = []
                texts: list[str] = []
                for page in pages:
                    raw_text, page_lines = self._tesseract().extract(
                        self.preprocessor.apply(page)
                    )
                    texts.append(raw_text)
                    lines.extend(page_lines)
                results.append(
                    self.extract_lines(
                        lines, source=str(item), mode=mode, raw_text="\n".join(texts)
                    )
                )
            elif suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                results.append(
                    self.extract_image(read_image(item), source=str(item), mode=mode)
                )
            else:
                raise ValueError(f"Extension non supportee : {item.suffix}")
        return results

    def write(self, results: list[DocumentResult], directory: str | Path) -> Path:
        """Écrit un JSON par document et un CSV récapitulatif.

        Args:
            results: Documents extraits.
            directory: Dossier de sortie.

        Returns:
            Chemin du CSV récapitulatif.
        """
        import csv

        output = ensure_dir(directory)
        summary = output / "summary.csv"
        with summary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            header = ["source"]
            for name in TARGET_FIELDS:
                header.extend([name, f"{name}_confidence"])
            writer.writerow(header)
            for index, result in enumerate(results):
                payload_path = output / f"document_{index:04d}.json"
                payload_path.write_text(
                    json.dumps(result.as_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                row: list[str] = [result.source]
                for name in TARGET_FIELDS:
                    field = result.fields[name]
                    row.append("" if field.value is None else str(field.value))
                    row.append(f"{field.confidence:.4f}")
                writer.writerow(row)
        LOGGER.info("Resultats ecrits dans %s", output)
        return summary

    def _model(self) -> LineClassifier:
        """Charge le modèle, ou l'entraîne sur le corpus disponible."""
        if self.classifier is not None:
            return self.classifier
        configured = resolve_path(self.config["paths"]["classifier_path"])
        if configured.is_file():
            self.classifier = LineClassifier.load(self.config)
            return self.classifier
        documents, _test = split_documents(load_corpus(self.config), self.config)
        examples = examples_from_documents(documents)
        self.classifier = LineClassifier(self.config).fit(examples)
        self.classifier.save()
        return self.classifier

    def _tesseract(self) -> TesseractOcr:
        """Crée le client Tesseract au premier usage."""
        if self._ocr is None:
            self._ocr = TesseractOcr(self.config)
        return self._ocr

    def _from_predictions(
        self,
        lines: list[OcrLine],
        predictions: list[LinePrediction],
        rules: dict[str, ExtractedField],
    ) -> dict[str, ExtractedField]:
        """Construit les champs à partir des lignes choisies par le classifieur."""
        threshold = float(self.config["extraction"]["ml_min_probability"])
        grouped: dict[str, list[tuple[OcrLine, LinePrediction]]] = {
            name: [] for name in TARGET_FIELDS
        }
        for line, prediction in zip(lines, predictions, strict=True):
            if prediction.confidence < threshold:
                continue
            if prediction.label in grouped:
                grouped[prediction.label].append((line, prediction))
        fields: dict[str, ExtractedField] = {}
        fields["company"] = _value_from_lines(
            "company", grouped["company"], lambda text: text.strip()
        )
        fields["date"] = _value_from_lines(
            "date",
            grouped["date"],
            lambda text: normalize_date(
                text, day_first=bool(self.config["extraction"]["date_day_first"])
            )
            or "",
        )
        fields["address"] = _join_class(grouped["address"])
        fields["total"] = _value_from_lines(
            "total", grouped["total"], lambda text: normalize_amount(text) or ""
        )
        invoice = rules["invoice_number"]
        fields["invoice_number"] = ExtractedField(
            name="invoice_number",
            value=invoice.value,
            confidence=invoice.confidence,
            evidence=invoice.evidence,
            method="ml",
        )
        return fields


def examples_from_documents(documents: list[SampleDocument]) -> list[LineExample]:
    """Aplatit les étiquettes de ligne d'un corpus.

    Args:
        documents: Documents étiquetés.

    Returns:
        Exemples d'entraînement.

    Raises:
        ValueError: Si un document a des étiquettes mal alignées.
    """
    examples: list[LineExample] = []
    for document in documents:
        if len(document.lines) != len(document.line_labels):
            raise ValueError(f"Etiquettes non alignees : {document.source}")
        max_y = max((line.y + line.h) for line in document.lines) or 1
        total = max(len(document.lines) - 1, 1)
        for index, (line, label) in enumerate(
            zip(document.lines, document.line_labels, strict=True)
        ):
            position = (line.y / max_y) if line.y else index / total
            examples.append(
                LineExample(text=line.text, label=label, position=float(position))
            )
    return examples


def _value_from_lines(
    name: str, pairs: list[tuple[OcrLine, LinePrediction]], normalizer
) -> ExtractedField:
    """Prend la ligne la plus probable et normalise sa valeur."""
    if not pairs:
        return ExtractedField(name, None, 0.0, "", "ml")
    line, prediction = max(pairs, key=lambda item: item[1].confidence)
    value = normalizer(line.text)
    if not value:
        return ExtractedField(name, None, prediction.confidence, line.text, "ml")
    return ExtractedField(name, value, prediction.confidence, line.text, "ml")


def _join_class(pairs: list[tuple[OcrLine, LinePrediction]]) -> ExtractedField:
    """Concatène toutes les lignes d'adresse retenues."""
    if not pairs:
        return ExtractedField("address", None, 0.0, "", "ml")
    ordered = sorted(pairs, key=lambda item: item[0].y)
    text = " ".join(line.text.strip() for line, _prediction in ordered)
    confidence = sum(prediction.confidence for _line, prediction in ordered) / len(
        ordered
    )
    return ExtractedField("address", text, confidence, ordered[0][0].text, "ml")


def _hybrid(
    rules: dict[str, ExtractedField], learned: dict[str, ExtractedField]
) -> dict[str, ExtractedField]:
    """Fusionne règles et classifieur.

    Pour la date et le total, la valeur normalisée par une règle prime en cas
    de désaccord : la forme est contrainte. Pour la société et l'adresse, la
    ligne proposée par le classifieur prime. L'accord des deux augmente la
    confiance.
    """
    merged: dict[str, ExtractedField] = {}
    for name in TARGET_FIELDS:
        rule = rules[name]
        learned_field = learned[name]
        same = _same(name, rule.value, learned_field.value)
        if rule.value and learned_field.value and same:
            merged[name] = ExtractedField(
                name,
                rule.value,
                min(1.0, (rule.confidence + learned_field.confidence) / 2 + 0.1),
                learned_field.evidence or rule.evidence,
                "hybrid",
            )
        elif name in {"date", "total", "invoice_number"} and rule.value:
            merged[name] = ExtractedField(
                name, rule.value, rule.confidence, rule.evidence, "hybrid"
            )
        elif learned_field.value:
            merged[name] = ExtractedField(
                name,
                learned_field.value,
                learned_field.confidence,
                learned_field.evidence,
                "hybrid",
            )
        else:
            merged[name] = ExtractedField(
                name, rule.value, rule.confidence, rule.evidence, "hybrid"
            )
    return merged


def _same(name: str, left: str | None, right: str | None) -> bool:
    """Compare deux valeurs après la normalisation du champ."""
    if not left or not right:
        return False
    if name in {"date", "total", "invoice_number"}:
        return left.strip().upper() == right.strip().upper()
    return normalize_text(left) == normalize_text(right)


def _join(lines: list[OcrLine]) -> str:
    """Reconstitue le texte brut à partir des lignes."""
    return "\n".join(line.text for line in lines)
