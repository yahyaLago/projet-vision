"""Rejoue une vidéo sous plusieurs perturbations et vérifie le comptage.

Une vraie session webcam ne se rejoue pas à l'identique devant la caméra ;
une vidéo enregistrée, si. Ce script la transforme (plus sombre, plus
claire, plus petite, saccadée, en miroir, bruitée) et relance le suivi sur
chaque version : le nombre de personnes doit rester le même, et aucun
numéro ne doit passer d'une personne à l'autre.

Usage (depuis ``face_tracking``) ::

    python main.py --source 0 --save          # enregistre outputs/yunet_kcf.mp4
    python scripts/stress_test.py --source ma_video.mp4 --expected 2

La vidéo d'entrée doit être **brute** ou annotée : les cadres dessinés
biaisent un peu les couleurs, pas l'empreinte SFace. Les vidéos
transformées sont écrites dans un dossier temporaire puis supprimées.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import run_inference  # noqa: E402
from src.utils import load_config  # noqa: E402

Transform = Callable[[np.ndarray, int], np.ndarray | None]


def _gamma(image: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _noise(image: np.ndarray, index: int) -> np.ndarray:
    rng = np.random.default_rng(index)
    noisy = image.astype(np.int16) + rng.normal(0, 12, image.shape).astype(np.int16)
    return np.clip(noisy, 0, 255).astype(np.uint8)


VARIANTS: dict[str, Transform] = {
    "originale": lambda image, _index: image,
    "sombre (x0.45)": lambda image, _index: _gamma(image, 0.45),
    "tres sombre (x0.2)": lambda image, _index: _gamma(image, 0.2),
    "claire (x1.5)": lambda image, _index: _gamma(image, 1.5),
    "petite (320 px)": lambda image, _index: cv2.resize(
        image, (320, int(image.shape[0] * 320 / image.shape[1])), interpolation=cv2.INTER_AREA
    ),
    "saccadee (1 image sur 2)": lambda image, index: image if index % 2 == 0 else None,
    "miroir": lambda image, _index: cv2.flip(image, 1),
    "bruitee": _noise,
}


def write_variant(source: Path, target: Path, transform: Transform) -> int:
    """Écrit la vidéo transformée ; renvoie le nombre d'images écrites."""
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) or 15.0
    writer: cv2.VideoWriter | None = None
    written = 0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        image = transform(frame, index)
        index += 1
        if image is None:
            continue
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(target), fourcc, fps, (image.shape[1], image.shape[0]))
        writer.write(image)
        written += 1
    capture.release()
    if writer is not None:
        writer.release()
    return written


def zone_swaps(tracks: list, split: float) -> int:
    """Pistes vues des deux côtés de ``split`` (signe d'un numéro qui change de personne)."""
    swaps = 0
    for track in tracks:
        sides = {center_x < split for _frame, center_x, _y in track.trajectory}
        swaps += int(len(sides) > 1)
    return swaps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="Vidéo à rejouer.")
    parser.add_argument("--expected", type=int, default=None, help="Nombre de personnes attendu.")
    parser.add_argument("--detector", default="yunet", choices=["haar", "dnn", "yunet"])
    parser.add_argument("--tracker", default="kcf", choices=["kcf", "csrt"])
    parser.add_argument(
        "--split",
        type=float,
        default=None,
        help="Abscisse (fraction de la largeur) qui sépare deux personnes "
        "restées chacune de leur côté ; active le contrôle d'échange de numéro.",
    )
    parser.add_argument("--output", default="outputs/evaluation/stress_test.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as folder:
        for name, transform in VARIANTS.items():
            video = Path(folder) / "variant.mp4"
            frames = write_variant(Path(args.source), video, transform)
            width = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_WIDTH))
            config = load_config()
            config["paths"]["outputs_dir"] = folder
            result = run_inference(
                config,
                source=str(video),
                detector_name=args.detector,
                tracker_name=args.tracker,
                display=False,
                save=False,
            )
            # En miroir, la personne de gauche passe à droite : la ligne aussi.
            split = (1 - args.split if name == "miroir" else args.split) if args.split else None
            swaps = zone_swaps(result.tracks, split * width) if split else ""
            ok = (args.expected is None or result.people_count == args.expected) and not swaps
            rows.append(
                {
                    "variante": name,
                    "images": frames,
                    "personnes": result.people_count,
                    "id_crees": result.tracks_seen,
                    "re_identifications": result.revived,
                    "echanges_de_numero": swaps,
                    "fps": round(result.mean_fps, 1),
                    "sans_visage": result.no_face_summary or "",
                    "resultat": "OK" if ok else "ECHEC",
                }
            )
            print(
                f"{name:<26} {result.people_count} personne(s), {result.tracks_seen} ID, "
                f"{result.revived} reid, echanges {swaps or 0}, {result.mean_fps:5.1f} img/s"
                f"  {'OK' if ok else 'ECHEC'}"
            )
            video.unlink(missing_ok=True)

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResultats : {output}")


if __name__ == "__main__":
    main()
