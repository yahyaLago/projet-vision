"""Compare Tesseract et EasyOCR sur de vraies photos de reçus SROIE.

Chaîne complète pour chaque image : OCR → extraction (mode choisi) →
comparaison à la vérité terrain. Affiche l'exact match par champ et le temps
moyen par reçu. Écrit aussi ``outputs/evaluation/engines.csv``.

Usage (depuis ``ocr_extraction``) :

    python scripts/compare_engines.py --count 10
    python scripts/compare_engines.py --count 20 --first 150 --mode rules
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_sroie, read_image  # noqa: E402
from src.evaluation import exact_match  # noqa: E402
from src.extractor import InformationExtractor  # noqa: E402
from src.utils import ensure_dir, load_config, setup_logging  # noqa: E402

FIELDS = ("company", "date", "address", "total")


def main() -> int:
    """Lance la comparaison et affiche le tableau."""
    parser = argparse.ArgumentParser(description="Tesseract contre EasyOCR.")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--first", type=int, default=150, help="Premier recu (validation).")
    parser.add_argument("--mode", default="hybrid", choices=["rules", "ml", "hybrid"])
    parser.add_argument("--engines", default="tesseract,easyocr")
    args = parser.parse_args()

    config = load_config()
    setup_logging({**config, "logging": {**config["logging"], "level": "WARNING"}})
    root = ROOT / "data" / "sroie"
    documents = [
        document
        for document in load_sroie(root)
        if Path(document.source).stem.isdigit()
        and int(Path(document.source).stem) >= args.first
    ][: args.count]
    if not documents:
        print("Aucun recu : lancez d'abord scripts/download_sroie.py")
        return 1

    rows = []
    for engine in [name.strip() for name in args.engines.split(",") if name.strip()]:
        config["ocr"]["engine"] = engine
        extractor = InformationExtractor(config)
        hits = {field: 0 for field in FIELDS}
        elapsed = 0.0
        done = 0
        for document in documents:
            image_path = root / "train" / "img" / f"{Path(document.source).stem}.jpg"
            if not image_path.is_file():
                continue
            image = read_image(image_path)
            started = time.perf_counter()
            result = extractor.extract_image(image, source=str(image_path), mode=args.mode)
            if done > 0:  # la 1re image inclut le chargement du modèle
                elapsed += time.perf_counter() - started
            done += 1
            for field in FIELDS:
                hits[field] += exact_match(
                    field, result.fields[field].value, document.truth.get(field, "")
                )
        row = {"engine": engine, "receipts": done}
        row.update({field: round(hits[field] / max(done, 1), 2) for field in FIELDS})
        row["mean"] = round(sum(hits.values()) / max(done * len(FIELDS), 1), 2)
        row["seconds_per_receipt"] = round(elapsed / max(done - 1, 1), 1)
        rows.append(row)
        print(row)

    output = ensure_dir(Path(config["paths"]["outputs_dir"]) / "evaluation") / "engines.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Ecrit : {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
