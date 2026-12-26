"""Scène de démonstration : deux visages publics, une sortie, un retour.

Source ``--source scene`` : une petite vidéo fabriquée à partir de deux photos
publiques des exemples d'OpenCV (``lena.jpg`` et ``messi5.jpg``, téléchargées
au besoin). La personne A reste à gauche. La personne B entre par la droite,
ressort, disparaît deux secondes, puis revient : elle doit retrouver **son**
numéro (ré-identification SFace) et franchir deux fois la ligne de comptage
(une sortie puis une entrée).

Aucun visage réel d'une personne filmée : la démonstration est publiable.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from src.utils import download_file, resolve_path

LOGGER = logging.getLogger(__name__)
WIDTH, HEIGHT, FPS = 960, 540, 25
# Boîtes (x, y, largeur, hauteur) des têtes dans les deux photos d'OpenCV.
HEAD_A = (180, 150, 200, 260)
HEAD_B = (205, 72, 72, 82)


def _sample(config: dict, key: str) -> Path:
    path = resolve_path(config["paths"][key])
    if not path.is_file():
        download_file(str(config["paths"][f"{key}_url"]), path, timeout=60)
    return path


def _head(path: Path, box: tuple[int, int, int, int], height: int) -> np.ndarray:
    x_pos, y_pos, width, box_h = box
    crop = cv2.imread(str(path))[y_pos : y_pos + box_h, x_pos : x_pos + width]
    return cv2.resize(crop, (int(width * height / box_h), height), interpolation=cv2.INTER_CUBIC)


def position_of_b(t: float, parked: int = 600) -> int:
    """Abscisse de B à l'instant ``t`` (secondes) ; ``WIDTH`` = hors de l'image.

    Entre par la droite (1-3 s), reste, ressort (4,5-5,6 s), absent 2 s,
    revient (7,5-9 s) et reste.
    """
    if 1.0 <= t < 3.0:
        return int(WIDTH - (WIDTH - parked) * (t - 1.0) / 2.0)
    if 3.0 <= t < 4.5 or t >= 9.0:
        return parked
    if 4.5 <= t < 5.6:
        return int(parked + (WIDTH - parked) * (t - 4.5) / 1.1)
    if 7.5 <= t < 9.0:
        return int(WIDTH - (WIDTH - parked) * (t - 7.5) / 1.5)
    return WIDTH


def build_scene(config: dict, path: Path, seconds: float = 12.0) -> Path:
    """Écrit la scène (MJPG) dans ``path`` et le renvoie."""
    person_a = _head(_sample(config, "sample_image"), HEAD_A, 200)
    person_b = _head(_sample(config, "second_face_image"), HEAD_B, 200)
    y_grid, x_grid = np.mgrid[0:HEIGHT, 0:WIDTH]
    room = np.dstack([
        40 + 30 * y_grid / HEIGHT, 45 + 20 * x_grid / WIDTH, 55 + 25 * y_grid / HEIGHT
    ]).astype(np.uint8)
    cv2.rectangle(room, (0, 430), (WIDTH, HEIGHT), (60, 70, 80), -1)  # sol
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    for index in range(int(seconds * FPS)):
        t = index / FPS
        frame = room.copy()
        ax = int(90 + 10 * t)  # A avance très lentement et ne croise jamais B
        frame[170 : 170 + person_a.shape[0], ax : ax + person_a.shape[1]] = person_a
        bx = position_of_b(t)
        right = min(bx + person_b.shape[1], WIDTH)
        if right - bx > 40:
            frame[150 : 150 + person_b.shape[0], bx:right] = person_b[:, : right - bx]
        writer.write(frame)
    writer.release()
    LOGGER.info("Scene de demonstration ecrite : %s", path)
    return path
