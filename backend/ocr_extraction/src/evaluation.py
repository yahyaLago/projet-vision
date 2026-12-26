"""Évaluation : exact match SROIE, comparaison des trois modes, qualité OCR.

Example:
    >>> from src.evaluation import exact_match
    >>> exact_match("total", "12.50", "12.50")
    True
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.data_loader import SampleDocument, load_corpus, render_receipt, split_documents
from src.extraction_rules import normalize_text
from src.extractor import InformationExtractor, examples_from_documents
from src.line_classifier import LineClassifier
from src.preprocessing import Preprocessor
from src.utils import ensure_dir, locate_tesseract

LOGGER = logging.getLogger(__name__)

FIELDS = ("company", "date", "address", "total")


def exact_match(field: str, predicted: str | None, truth: str | None) -> bool:
    """Compare une prédiction et la vérité après normalisation.

    Args:
        field: Nom du champ.
        predicted: Valeur extraite.
        truth: Valeur de référence.

    Returns:
        Vrai si les deux valeurs sont présentes et équivalentes.
    """
    if not predicted or not truth:
        return False
    if field in {"date", "total", "invoice_number"}:
        return predicted.strip().upper() == truth.strip().upper()
    return normalize_text(predicted) == normalize_text(truth)


def score_documents(
    documents: list[SampleDocument],
    extractor: InformationExtractor,
    mode: str,
    fields: tuple[str, ...] = FIELDS,
) -> dict[str, dict[str, float]]:
    """Calcule exact match, précision, rappel et F1 par champ.

    Une prédiction correcte est un vrai positif. Une prédiction non vide et
    fausse est un faux positif. Une vérité non retrouvée est un faux négatif.

    Args:
        documents: Jeu de test.
        extractor: Extracteur déjà équipé de son classifieur.
        mode: ``rules``, ``ml`` ou ``hybrid``.
        fields: Champs évalués. Le numéro de facture se ajoute à part.

    Returns:
        Métriques par champ, plus une clé ``micro``.
    """
    scores = {field: {"tp": 0, "fp": 0, "fn": 0, "n": 0} for field in fields}
    errors: list[dict[str, str]] = []
    for document in documents:
        result = extractor.extract_lines(
            document.lines, source=document.source, mode=mode
        )
        for field in fields:
            if field == "invoice_number" and not document.score_invoice:
                continue
            truth = document.truth.get(field, "")
            predicted = result.fields[field].value
            bucket = scores.setdefault(field, {"tp": 0, "fp": 0, "fn": 0, "n": 0})
            if truth:
                bucket["n"] += 1
            if exact_match(field, predicted, truth):
                bucket["tp"] += 1
            else:
                if predicted:
                    bucket["fp"] += 1
                if truth:
                    bucket["fn"] += 1
                if len(errors) < 12:
                    errors.append(
                        {
                            "source": document.source,
                            "field": field,
                            "truth": truth,
                            "predicted": predicted or "",
                            "evidence": result.fields[field].evidence,
                        }
                    )
    metrics: dict[str, dict[str, float] | list] = {
        field: _rates(bucket)
        for field, bucket in scores.items()
        if bucket["n"] or bucket["tp"] or bucket["fp"]
    }
    metrics["micro"] = _rates(
        _sum_buckets(
            [
                scores[field]
                for field in scores
                if field in metrics or scores[field]["n"]
            ]
        )
    )
    metrics["errors"] = errors
    return metrics  # type: ignore[return-value]


def run_evaluation(config: dict) -> dict[str, Path]:
    """Compare les trois modes, la matrice de confusion et les ablations.

    Args:
        config: Configuration complète.

    Returns:
        Chemins des CSV et des figures.
    """
    output = ensure_dir(Path(config["paths"]["outputs_dir"]) / "evaluation")
    documents = load_corpus(config)
    train, test = split_documents(documents, config)
    classifier = LineClassifier(config).fit(examples_from_documents(train))
    classifier.save(output / "line_classifier.joblib")
    extractor = InformationExtractor(config, classifier=classifier)

    rows: list[dict[str, str | float]] = []
    error_dump: dict[str, list] = {}
    for mode in ("rules", "ml", "hybrid"):
        fields = FIELDS + (
            ("invoice_number",) if any(doc.score_invoice for doc in test) else ()
        )
        metrics = score_documents(test, extractor, mode, fields=fields)
        error_dump[mode] = metrics.pop("errors")  # type: ignore[arg-type]
        for field, values in metrics.items():
            rows.append({"mode": mode, "field": field, **values})
    (output / "errors.json").write_text(
        json.dumps(error_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields_path = output / "fields.csv"
    _write_dicts(fields_path, rows)

    labels, matrix = _confusion(test, classifier)
    figure_path = output / "confusion_matrix.png"
    _plot_confusion(figure_path, labels, matrix)
    _plot_f1(output / "f1_modes.png", rows)
    ablation_path = output / "ablation.csv"
    _write_dicts(ablation_path, _ablation(config, test, classifier))
    ocr_path = output / "ocr_quality.csv"
    _write_dicts(ocr_path, _ocr_quality(config, test[: min(8, len(test))]))
    LOGGER.info("Evaluation OCR ecrite dans %s", output)
    return {
        "fields": fields_path,
        "confusion": figure_path,
        "ablation": ablation_path,
        "ocr": ocr_path,
        "f1": output / "f1_modes.png",
    }


def _confusion(
    documents: list[SampleDocument], classifier: LineClassifier
) -> tuple[list[str], np.ndarray]:
    """Matrice de confusion du classifieur de lignes sur le jeu de test."""
    y_true: list[str] = []
    y_pred: list[str] = []
    for document in documents:
        predictions = classifier.predict(document.lines)
        y_true.extend(document.line_labels)
        y_pred.extend(prediction.label for prediction in predictions)
    labels = ["company", "date", "address", "total", "other"]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return labels, matrix


def page_image(document: SampleDocument) -> np.ndarray:
    """Image à lire : la vraie photo du reçu si elle existe, sinon un rendu.

    Les reçus SROIE ont une photo réelle (``img/``) : c'est elle qu'il faut
    lire pour mesurer l'effet du redressement ou de la binarisation. Un reçu
    synthétique n'a pas de photo ; il est alors dessiné proprement, et les
    variantes de prétraitement n'ont presque rien à corriger.
    """
    if document.image is not None and document.image.size > 0:
        return document.image
    return render_receipt(document)


def _ablation(
    config: dict,
    documents: list[SampleDocument],
    classifier: LineClassifier,
) -> list[dict[str, str | float]]:
    """Mesure l'effet du deskew, de la binarisation et du PSM si Tesseract est là.

    Args:
        config: Configuration complète.
        documents: Documents de test, dont le texte sert de vérité.
        classifier: Modèle déjà entraîné sur les transcriptions propres.

    Returns:
        Une ligne de métriques par variante. Une note explicite si Tesseract
        n'est pas installé.
    """
    if locate_tesseract(config) is None:
        LOGGER.warning("Ablation OCR ignoree : Tesseract n'est pas installe.")
        return [{"note": "tesseract_absent"}]
    rendered = []
    for document in documents[: int(config["evaluation"].get("ablation_documents", 12))]:
        rendered.append(
            SampleDocument(
                source=document.source,
                lines=document.lines,
                line_labels=document.line_labels,
                truth=document.truth,
                image=page_image(document),
                score_invoice=document.score_invoice,
            )
        )
    variants = (
        {
            "name": "sans_deskew_sans_binaire_psm6",
            "deskew": False,
            "binarize": False,
            "psm": 6,
        },
        {
            "name": "deskew_sans_binaire_psm6",
            "deskew": True,
            "binarize": False,
            "psm": 6,
        },
        {"name": "deskew_binaire_psm6", "deskew": True, "binarize": True, "psm": 6},
        {"name": "deskew_binaire_psm4", "deskew": True, "binarize": True, "psm": 4},
        {"name": "deskew_binaire_psm11", "deskew": True, "binarize": True, "psm": 11},
    )
    rows: list[dict[str, str | float]] = []
    for variant in variants:
        local = json.loads(json.dumps(config))
        local["preprocessing"]["deskew"] = bool(variant["deskew"])
        local["preprocessing"]["binarize"] = bool(variant["binarize"])
        extractor = InformationExtractor(local, classifier=classifier)
        metrics = {"tp": 0, "fp": 0, "fn": 0, "n": 0}
        try:
            for document in rendered:
                assert document.image is not None
                result = extractor.extract_image(
                    document.image,
                    source=document.source,
                    mode="hybrid",
                    psm=int(variant["psm"]),
                )
                for field in FIELDS:
                    truth = document.truth.get(field, "")
                    predicted = result.fields[field].value
                    if truth:
                        metrics["n"] += 1
                    if exact_match(field, predicted, truth):
                        metrics["tp"] += 1
                    else:
                        if predicted:
                            metrics["fp"] += 1
                        if truth:
                            metrics["fn"] += 1
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning("Variante %s interrompue : %s", variant["name"], exc)
            rows.append({"variant": str(variant["name"]), "f1": 0.0, "note": str(exc)})
            continue
        rows.append({"variant": str(variant["name"]), **_rates(metrics)})
    return rows


def _ocr_quality(
    config: dict, documents: list[SampleDocument]
) -> list[dict[str, str | float]]:
    """CER et WER entre le texte de référence et Tesseract, sur les vraies photos."""
    if locate_tesseract(config) is None:
        return [{"note": "tesseract_absent"}]
    try:
        import jiwer
    except ImportError:
        return [{"note": "jiwer_absent"}]
    from src.ocr import TesseractOcr

    preprocessor = Preprocessor(config)
    ocr = TesseractOcr(config)
    rows: list[dict[str, str | float]] = []
    for document in documents:
        reference = "\n".join(line.text for line in document.lines)
        try:
            hypothesis, _lines = ocr.extract(preprocessor.apply(page_image(document)))
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning("OCR qualite ignore %s : %s", document.source, exc)
            continue
        rows.append(
            {
                "source": document.source,
                "cer": float(jiwer.cer(reference, hypothesis)),
                "wer": float(jiwer.wer(reference, hypothesis)),
            }
        )
    return rows


def _rates(bucket: dict[str, int]) -> dict[str, float]:
    """Transforme des comptes en précision, rappel, F1 et exact match."""
    tp, fp, fn, n_items = bucket["tp"], bucket["fp"], bucket["fn"], bucket["n"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": (tp / n_items) if n_items else 0.0,
        "support": float(n_items),
    }


def _sum_buckets(buckets: list[dict[str, int]]) -> dict[str, int]:
    """Additionne les comptes de plusieurs champs."""
    total = {"tp": 0, "fp": 0, "fn": 0, "n": 0}
    for bucket in buckets:
        for key in total:
            total[key] += int(bucket[key])
    return total


def _write_dicts(path: Path, rows: list[dict[str, str | float]]) -> None:
    """Écrit une liste de dictionnaires hétérogènes en CSV."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format(row.get(key, "")) for key in fieldnames})


def _format(value: object) -> str:
    """Formate un nombre pour le CSV."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def _plot_confusion(path: Path, labels: list[str], matrix: np.ndarray) -> None:
    """Enregistre la matrice de confusion."""
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=30)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predit")
    axis.set_ylabel("Verite")
    axis.set_title("Matrice de confusion des lignes")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _plot_f1(path: Path, rows: list[dict[str, str | float]]) -> None:
    """Compare le F1 micro et par champ des trois modes."""
    modes = ["rules", "ml", "hybrid"]
    fields = [
        field
        for field in ("company", "date", "address", "total", "invoice_number", "micro")
        if any(row["field"] == field for row in rows)
    ]
    figure, axis = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(fields))
    width = 0.25
    for offset, mode in enumerate(modes):
        values = []
        for field in fields:
            match = [
                row for row in rows if row["mode"] == mode and row["field"] == field
            ]
            values.append(float(match[0]["f1"]) if match else 0.0)
        axis.bar(positions + (offset - 1) * width, values, width, label=mode)
    axis.set_xticks(positions, fields, rotation=20)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("F1")
    axis.set_title("Regles, classifieur et hybride")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
