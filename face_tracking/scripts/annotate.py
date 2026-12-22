"""Vérité terrain semi-automatique pour mesurer le suivi sur une vraie vidéo.

Annoter des boîtes à la main sur des milliers d'images est long. Ici :

1. ``morceaux`` : YuNet détecte les visages à **chaque** image ; les
   détections sont reliées en **morceaux sûrs** (recouvrement IoU >= 0,5
   d'une image à la suivante, sans trou). Une planche de vignettes
   (``planche_*.jpg``) montre chaque morceau.
2. Un humain regarde la planche et écrit ``etiquettes.json`` :
   ``{"<morceau>": "<personne>"}`` (ex. ``{"0": "A", "1": "B", "2": "A"}``) ;
   ``"ignorer"`` pour une fausse détection.
3. ``verite`` : écrit ``verite.csv`` (image, personne, boîte).

Limite assumée : les boîtes réelles sont celles du détecteur, pas dessinées à
la main ; un visage que YuNet ne voit jamais n'est pas dans la vérité. Les
**identités**, elles, sont vérifiées par un humain : c'est ce que mesure IDF1.

Les vidéos, planches et annotations restent sur la machine (visages de
personnes réelles) ; seuls les chiffres sont publiés.

Usage :
    python scripts/annotate.py morceaux VIDEO DOSSIER [--min-face 60]
    python scripts/annotate.py verite DOSSIER
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.association import associate_tracks  # noqa: E402
from src.detection import create_detector  # noqa: E402
from src.utils import BBox, load_config  # noqa: E402


def build_tracklets(video: str, min_face: int) -> list[list[tuple[int, BBox]]]:
    """Détecte à chaque image et relie les détections en morceaux sûrs."""
    detector = create_detector("yunet", load_config())
    capture = cv2.VideoCapture(video)
    tracklets: list[list[tuple[int, BBox]]] = []
    open_ids: list[int] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        boxes = [box for box in detector.detect(frame) if box.w >= min_face]
        previous = [tracklets[t][-1][1] for t in open_ids]
        matches, _lost, fresh = associate_tracks(previous, boxes, 0.5)
        still_open = []
        for prev_index, box_index in matches:
            tracklets[open_ids[prev_index]].append((index, boxes[box_index]))
            still_open.append(open_ids[prev_index])
        for box_index in fresh:
            tracklets.append([(index, boxes[box_index])])
            still_open.append(len(tracklets) - 1)
        open_ids = still_open
        index += 1
    capture.release()
    return tracklets


def contact_sheets(video: str, tracklets: list, folder: Path, per_sheet: int = 48) -> None:
    """Planches de vignettes : début, milieu et fin de chaque morceau."""
    capture = cv2.VideoCapture(video)

    def crop(frame_index: int, box: BBox) -> np.ndarray:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        _ok, frame = capture.read()
        x0, y0 = max(0, int(box.x)), max(0, int(box.y))
        face = frame[y0 : int(box.y + box.h), x0 : int(box.x + box.w)]
        return cv2.resize(face, (90, 105)) if face.size else np.zeros((105, 90, 3), np.uint8)

    tiles = []
    for number, tracklet in enumerate(tracklets):
        picks = [tracklet[0], tracklet[len(tracklet) // 2], tracklet[-1]]
        row = cv2.hconcat([crop(f, b) for f, b in picks])
        label = f"{number}: {tracklet[0][0]}-{tracklet[-1][0]}"
        cv2.putText(row, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
        tiles.append(row)
    capture.release()
    blank = np.zeros_like(tiles[0]) if tiles else None
    for sheet, start in enumerate(range(0, len(tiles), per_sheet)):
        chunk = tiles[start : start + per_sheet]
        while len(chunk) % 4:
            chunk.append(blank)
        rows = [cv2.hconcat(chunk[i : i + 4]) for i in range(0, len(chunk), 4)]
        cv2.imwrite(str(folder / f"planche_{sheet}.jpg"), cv2.vconcat(rows))


def save_tracklets(tracklets: list, folder: Path) -> None:
    data = [[[f, b.x, b.y, b.w, b.h] for f, b in t] for t in tracklets]
    (folder / "morceaux.json").write_text(json.dumps(data), encoding="utf-8")


def write_ground_truth(folder: Path) -> Path:
    """Écrit verite.csv à partir des morceaux et des étiquettes humaines."""
    tracklets = json.loads((folder / "morceaux.json").read_text(encoding="utf-8"))
    labels = json.loads((folder / "etiquettes.json").read_text(encoding="utf-8"))
    missing = [str(i) for i in range(len(tracklets)) if str(i) not in labels]
    if missing:
        raise SystemExit(f"Morceaux sans etiquette : {', '.join(missing)}")
    path = folder / "verite.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "person", "x", "y", "w", "h"])
        for number, tracklet in enumerate(tracklets):
            person = labels[str(number)]
            if person == "ignorer":
                continue
            for frame, x, y, w, h in tracklet:
                writer.writerow([frame, person, x, y, w, h])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pieces = sub.add_parser("morceaux")
    pieces.add_argument("video")
    pieces.add_argument("folder")
    pieces.add_argument("--min-face", type=int, default=0)
    truth = sub.add_parser("verite")
    truth.add_argument("folder")
    args = parser.parse_args()
    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    if args.command == "morceaux":
        tracklets = build_tracklets(args.video, args.min_face)
        save_tracklets(tracklets, folder)
        contact_sheets(args.video, tracklets, folder)
        print(f"{len(tracklets)} morceaux -> {folder}")
    else:
        print(f"Verite terrain : {write_ground_truth(folder)}")


if __name__ == "__main__":
    main()
