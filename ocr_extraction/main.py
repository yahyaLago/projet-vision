"""Point d'entrée : extraction sur un fichier ou un dossier, ou évaluation.

Examples:
    python main.py --input recu.jpg --mode hybrid --output outputs/run
    python main.py --input dossier --mode rules --dpi 150 --no-deskew
    python main.py --input ticket_froisse.jpg --engine easyocr
    python main.py --evaluate
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.evaluation import run_evaluation
from src.extractor import InformationExtractor
from src.utils import ensure_tesseract, load_config, setup_logging

LOGGER = logging.getLogger("main")


def build_parser() -> argparse.ArgumentParser:
    """Construit le parseur.

    Returns:
        Parseur. Les valeurs omises restent celles de ``config.yaml``.
    """
    parser = argparse.ArgumentParser(description="Extraction d'informations par OCR.")
    parser.add_argument("--config", default=None, help="YAML alternatif.")
    parser.add_argument("--input", default=None, help="Image, PDF, texte ou dossier.")
    parser.add_argument("--mode", choices=["rules", "ml", "hybrid"], default=None)
    parser.add_argument(
        "--engine",
        choices=["tesseract", "easyocr"],
        default=None,
        help="Moteur OCR : tesseract (defaut) ou easyocr (pip install easyocr).",
    )
    parser.add_argument("--dpi", type=int, default=None)
    parser.add_argument("--deskew", dest="deskew", action="store_true")
    parser.add_argument("--no-deskew", dest="deskew", action="store_false")
    parser.add_argument("--output", default=None, help="Dossier JSON et CSV.")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compare regles, classifieur et hybride.",
    )
    parser.set_defaults(deskew=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Lance l'extraction ou l'évaluation.

    Args:
        argv: Arguments. ``None`` utilise la ligne de commande.

    Returns:
        0 si le traitement se termine.

    Raises:
        FileNotFoundError: Entrée ou configuration introuvable.
        RuntimeError: Tesseract ou Poppler manquant lorsque le fichier l'exige.
        ValueError: Mode ou image illisible.
    """
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    if args.dpi is not None:
        config["preprocessing"]["dpi"] = args.dpi
    if args.deskew is not None:
        config["preprocessing"]["deskew"] = args.deskew
    if args.mode is not None:
        config["extraction"]["mode"] = args.mode
    if args.engine is not None:
        config["ocr"]["engine"] = args.engine
    if args.evaluate:
        outputs = run_evaluation(config)
        for name, path in outputs.items():
            LOGGER.info("Sortie %s : %s", name, path)
        return 0
    if not args.input:
        raise ValueError("Precisez --input ou --evaluate.")
    suffix = Path(args.input).suffix.lower()
    if suffix != ".txt" and config["ocr"].get("engine", "tesseract") == "tesseract":
        ensure_tesseract(config)
    extractor = InformationExtractor(config)
    results = extractor.extract_path(args.input, mode=args.mode)
    destination = args.output or str(
        Path(config["paths"]["outputs_dir"]) / "predictions"
    )
    summary = extractor.write(results, destination)
    LOGGER.info("%s document(s). Recapitulatif : %s", len(results), summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
