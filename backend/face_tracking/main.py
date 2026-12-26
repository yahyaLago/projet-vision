"""Interface en ligne de commande du suivi de visages.

Examples:
    python main.py --source synthetic --detector haar --tracker kcf --save
    python main.py --source 0 --detector yunet --tracker kcf
    python main.py --source 0 --detector dnn --tracker csrt --redetect-every 10
    python main.py --source video.mp4 --no-display --save
    python main.py --evaluate
    python main.py --download-models
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.detection import ensure_dnn_models, ensure_sface_model, ensure_yunet_model
from src.evaluation import run_evaluation
from src.inference import run_inference
from src.utils import download_file, load_config, resolve_path, setup_logging

LOGGER = logging.getLogger("main")


def build_parser() -> argparse.ArgumentParser:
    """Construit le parseur d'arguments.

    Returns:
        Parseur configuré. Les valeurs par défaut viennent de ``config.yaml``
        lorsque l'argument est omis.
    """
    parser = argparse.ArgumentParser(
        description="Detection et suivi de visages en video."
    )
    parser.add_argument(
        "--config", default=None, help="Chemin alternatif du fichier YAML."
    )
    parser.add_argument(
        "--source", default=None, help="synthetic, scene (demonstration), indice webcam, video ou dossier."
    )
    parser.add_argument(
        "--detector",
        choices=["haar", "dnn", "yunet"],
        default=None,
        help="haar (rapide), dnn (SSD) ou yunet (recent, le plus robuste).",
    )
    parser.add_argument("--tracker", choices=["kcf", "csrt"], default=None)
    parser.add_argument(
        "--redetect-every", type=int, default=None, dest="redetect_every"
    )
    parser.add_argument(
        "--save", action="store_true", help="Exporte video, CSV et figures."
    )
    display = parser.add_mutually_exclusive_group()
    display.add_argument(
        "--display",
        dest="display",
        action="store_true",
        default=None,
        help="Ouvre la fenetre video (touche q pour quitter).",
    )
    display.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        help="N'ouvre pas de fenetre (serveur, traitement par lot).",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--min-face",
        type=int,
        default=None,
        dest="min_face",
        help="Ignore les visages plus etroits (pixels), ex. 60 : fond d'une salle.",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Telecharge les poids SSD et YuNet.",
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Lance le banc d'essai comparatif."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée.

    Args:
        argv: Arguments. ``None`` lit la ligne de commande.

    Returns:
        Code de sortie, 0 si le traitement aboutit.

    Raises:
        FileNotFoundError: Configuration, source ou poids introuvables.
        ValueError: Argument ou frame incompatible avec le pipeline.
    """
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    if args.download_models:
        prototxt, weights = ensure_dnn_models(config)
        yunet = ensure_yunet_model(config)
        sface = ensure_sface_model(config)
        for key in ("sample_image", "second_face_image"):
            download_file(str(config["paths"][f"{key}_url"]), resolve_path(config["paths"][key]))
        LOGGER.info("Poids prets : %s | %s | %s | %s", prototxt, weights, yunet, sface)
        return 0
    if args.evaluate:
        outputs = run_evaluation(config)
        for name, path in outputs.items():
            LOGGER.info("Sortie %s : %s", name, path)
        return 0
    if args.min_face is not None:
        config["detection"]["min_face_width"] = max(0, args.min_face)
    save = True if args.save else None
    result = run_inference(
        config,
        source=args.source,
        detector_name=args.detector,
        tracker_name=args.tracker,
        redetect_every=args.redetect_every,
        save=save,
        display=args.display,
        max_frames=args.max_frames,
    )
    LOGGER.info(
        "Termine : %s frames, %.2f FPS, %s personne(s) distincte(s).",
        result.frames,
        result.mean_fps,
        result.people_count,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
