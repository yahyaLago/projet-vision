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
    IMAGE_EXTENSIONS,
    SampleDocument,
    list_inputs,
    load_corpus,
    read_image,
    split_documents,
)
from src.extraction_rules import (
    _contains_keyword as contains_keyword,
)
from src.extraction_rules import (
    _strip_accents as strip_accents,
)
from src.extraction_rules import (
    check_consistency,
    confirmed_total,
    date_order,
    extract_extra_fields,
    extract_fields,
    extract_items_and_discounts,
    line_total,
    normalize_date,
    normalize_text,
    repair_lines,
    tax_rate,
    total_from_line,
)
from src.line_classifier import LineClassifier, LineExample, LinePrediction
from src.ocr import OcrEngine, create_ocr_engine, lines_from_text
from src.preprocessing import Preprocessor
from src.utils import DocumentResult, ExtractedField, OcrLine, ensure_dir, resolve_path

LOGGER = logging.getLogger(__name__)

TARGET_FIELDS = ("company", "date", "address", "total", "invoice_number")
# Champs complémentaires, extraits par règles dans tous les modes (non évalués).
EXTRA_FIELDS = ("vat", "payment_method", "currency")
ALL_FIELDS = TARGET_FIELDS + EXTRA_FIELDS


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
        self._ocr: OcrEngine | None = None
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
        return self.extract_lines(lines_from_text(text), source=source, mode=mode, raw_text=text)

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
        if self.config["extraction"].get("repair_ocr", True):
            lines = repair_lines(lines)
        rules = extract_fields(lines, self.config, method="rules")
        if selected == "rules":
            fields = rules
        else:
            predictions = self._model().predict(lines)
            learned = self._from_predictions(lines, predictions, rules)
            rule_first = set(
                self.config["extraction"].get(
                    "hybrid_rule_first", ["date", "total", "invoice_number"]
                )
            )
            learned = _drop_implausible(learned, self.config)
            fields = learned if selected == "ml" else _hybrid(rules, learned, rule_first)
        fields.update(extract_extra_fields(lines, method=selected))
        _day_first, reason = date_order(lines, self.config)
        items, discounts = extract_items_and_discounts(lines)
        total = fields.get("total")
        checks = check_consistency(
            items,
            discounts,
            total.value if total else None,
            tolerance=float(self.config["extraction"].get("consistency_tolerance", 0.05)),
            vat=fields["vat"].value if "vat" in fields else None,
            rate=tax_rate(lines),
        )
        proof = confirmed_total(lines, self.config)
        if total is not None and proof is not None and _same_amount(total.value, proof[0]):
            checks = _payment_checks(proof, checks)
        if total is not None and checks["status"] == "ok":
            # Deux sources indépendantes (le total imprimé et la somme des
            # articles) donnent le même montant : le total est quasi certain.
            total.confidence = max(total.confidence, 0.98)
        return DocumentResult(
            source=source,
            fields=fields,
            raw_text=raw_text or _join(lines),
            items=items,
            date_order=reason,
            checks=checks,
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
        engine = self._engine()
        prepared = self.preprocessor.apply(image) if engine.wants_preprocessing else image
        raw_text, lines = engine.extract(prepared, psm=psm)
        result = self.extract_lines(lines, source=source, mode=mode, raw_text=raw_text)
        if engine.wants_preprocessing and self._should_reread(image, result, lines):
            result = self._reread(image, result, lines, source, mode)
        return result

    def _should_reread(
        self, image: np.ndarray, result: DocumentResult, lines: list[OcrLine]
    ) -> bool:
        """Relire l'image avec d'autres réglages ?

        Oui si la relecture est active et que le total n'est pas prouvé (ni
        articles = total, ni ligne du total = espèces - monnaie), quand il
        manque ou que l'image est petite
        (photo compressée : chaque réglage lit des chiffres différents).
        """
        settings = self.config["ocr"].get("reread", {})
        if not settings.get("enabled", False) or not settings.get("variants"):
            return False
        if (result.checks or {}).get("status") == "ok":
            return False  # articles = total : déjà prouvé
        if confirmed_total(repair_lines(lines), self.config) is not None:
            return False
        return result.fields["total"].value is None or self.preprocessor.is_small(image)

    def _reread(
        self,
        image: np.ndarray,
        first: DocumentResult,
        first_lines: list[OcrLine],
        source: str,
        mode: str | None,
    ) -> DocumentResult:
        """Relit l'image avec chaque réglage de ``ocr.reread.variants``.

        1. Une relecture dont le total est prouvé (ligne du total = espèces -
           monnaie rendue) est retenue ; on s'arrête là.
        2. Sinon, le montant de la ligne du total le plus souvent lu l'emporte,
           s'il est lu au moins deux fois.
        3. Sinon, la première lecture est gardée.

        Les champs que la lecture retenue n'a pas trouvés sont repris de la
        première lecture.
        """
        engine = self._engine()
        votes: dict[str, int] = {}
        first_amount = line_total(repair_lines(first_lines), self.config)
        if first_amount:
            votes[first_amount] = 1
        candidates: list[tuple[DocumentResult, str | None]] = []
        for variant in self.config["ocr"]["reread"]["variants"]:
            prepared = self.preprocessor.apply(
                image,
                factor=variant.get("scale"),
                sharpen=bool(variant.get("sharpen", False)),
            )
            raw_text, lines = engine.extract(prepared, psm=variant.get("psm"))
            repaired = repair_lines(lines)
            proof = confirmed_total(repaired, self.config)
            result = self.extract_lines(lines, source=source, mode=mode, raw_text=raw_text)
            if proof is not None:
                LOGGER.info("Relecture %s : total prouve %s (%s).", variant, proof[0], proof[1])
                result.fields["total"] = ExtractedField("total", proof[0], 0.97, proof[1], "rules")
                result.checks = _payment_checks(proof, result.checks or {})
                return _fill_missing(result, first)
            amount = line_total(repaired, self.config)
            if amount:
                votes[amount] = votes.get(amount, 0) + 1
            candidates.append((result, amount))
        if votes:
            best, count = max(votes.items(), key=lambda item: item[1])
            if count >= 2 and best != first.fields["total"].value:
                LOGGER.info("Relecture : total %s lu %s fois sur la ligne du total.", best, count)
                for result, amount in candidates:
                    if amount == best:
                        return _fill_missing(result, first)
        return first

    def extract_path(self, path: str | Path, mode: str | None = None) -> list[DocumentResult]:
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
                    self.extract_text(item.read_text(encoding="utf-8"), source=str(item), mode=mode)
                )
            elif suffix == ".pdf":
                pages = self.preprocessor.pdf_to_images(item)
                lines: list[OcrLine] = []
                texts: list[str] = []
                engine = self._engine()
                for page in pages:
                    raw_text, page_lines = engine.extract(
                        self.preprocessor.apply(page) if engine.wants_preprocessing else page
                    )
                    texts.append(raw_text)
                    lines.extend(page_lines)
                results.append(
                    self.extract_lines(
                        lines, source=str(item), mode=mode, raw_text="\n".join(texts)
                    )
                )
            elif suffix in IMAGE_EXTENSIONS:
                results.append(self.extract_image(read_image(item), source=str(item), mode=mode))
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
            for name in ALL_FIELDS:
                header.extend([name, f"{name}_confidence"])
            header.extend(["items", "consistency"])
            writer.writerow(header)
            for index, result in enumerate(results):
                payload_path = output / f"document_{index:04d}.json"
                payload_path.write_text(
                    json.dumps(result.as_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                row: list[str] = [result.source]
                for name in ALL_FIELDS:
                    field = result.fields.get(name)
                    value = None if field is None else field.value
                    row.append("" if value is None else str(value))
                    row.append(f"{0.0 if field is None else field.confidence:.4f}")
                row.append(str(len(result.items)))
                row.append(str(result.checks.get("status", "")))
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

    def _engine(self) -> OcrEngine:
        """Crée le moteur OCR (Tesseract ou EasyOCR) au premier usage."""
        if self._ocr is None:
            self._ocr = create_ocr_engine(self.config)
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
        day_first, _reason = date_order(lines, self.config)
        fields["date"] = _value_from_lines(
            "date",
            grouped["date"],
            lambda text: normalize_date(text, day_first=day_first) or "",
        )
        fields["address"] = _join_class(grouped["address"])
        fields["total"] = _value_from_lines(
            "total", grouped["total"], lambda text: total_from_line(text) or ""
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
            examples.append(LineExample(text=line.text, label=label, position=float(position)))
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
    confidence = sum(prediction.confidence for _line, prediction in ordered) / len(ordered)
    return ExtractedField("address", text, confidence, ordered[0][0].text, "ml")


def _same_amount(left: str | None, right: str | None) -> bool:
    """Deux montants égaux au centime près."""
    try:
        return left is not None and right is not None and abs(float(left) - float(right)) < 0.005
    except ValueError:
        return False


def _payment_checks(proof: tuple[str, str], checks: dict) -> dict:
    """Contrôle réussi par le paiement (espèces - monnaie rendue = total).

    La somme des articles peut rester fausse (un prix mal lu) : elle est
    signalée dans le message, mais le total, lui, est prouvé.
    """
    message = f"total prouve par le paiement ({proof[1]})"
    if checks.get("status") == "ecart":
        message += " ; la somme des articles differe : un prix est mal lu"
    return {**checks, "status": "ok", "message": message, "source": "paiement"}


def _fill_missing(result: DocumentResult, first: DocumentResult) -> DocumentResult:
    """Complète une relecture avec les champs que seule la première a trouvés."""
    for name, field in first.fields.items():
        current = result.fields.get(name)
        if field.value not in (None, "") and (current is None or current.value in (None, "")):
            result.fields[name] = field
    return result


def _drop_implausible(fields: dict[str, ExtractedField], config: dict) -> dict[str, ExtractedField]:
    """Écarte les choix du classifieur que les règles savent faux.

    Le classifieur n'a vu que des tickets SROIE. Sur un ticket français il peut
    prendre « TOTAL TVA 2,42 » pour le total, ou la ligne de date pour
    l'adresse : ces lignes sont exactement celles que les règles excluent.
    """
    exclude = [str(item).upper() for item in config["extraction"].get("total_exclude", [])]
    cleaned = dict(fields)
    total = fields.get("total")
    if total is not None and total.value:
        folded = strip_accents(total.evidence.upper())
        if any(contains_keyword(folded, keyword) for keyword in exclude):
            cleaned["total"] = ExtractedField("total", None, 0.0, "", total.method)
    address = fields.get("address")
    if address is not None and address.value and normalize_date(address.value):
        cleaned["address"] = ExtractedField("address", None, 0.0, "", address.method)
    return cleaned


def _hybrid(
    rules: dict[str, ExtractedField],
    learned: dict[str, ExtractedField],
    rule_first: set[str] | None = None,
) -> dict[str, ExtractedField]:
    """Fusionne règles et classifieur.

    - Les deux sont d'accord : la valeur est retenue avec une confiance accrue.
    - Désaccord sur un champ de ``rule_first`` : la règle l'emporte si elle a
      trouvé une valeur. Sur les autres champs, le classifieur l'emporte.
    - Un seul des deux a trouvé une valeur : elle est retenue (le classifieur
      sert alors de filet de sécurité quand la règle échoue).

    Sur les reçus réels SROIE, les règles améliorées sont plus exactes que le
    classifieur sur la société et l'adresse : la configuration met donc tous
    les champs dans ``rule_first`` (``extraction.hybrid_rule_first``).
    """
    rule_first = rule_first if rule_first is not None else {"date", "total", "invoice_number"}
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
        elif name in rule_first and rule.value:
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
