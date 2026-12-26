"""Séquence de croisement de deux **vrais visages différents**.

La séquence de démonstration croise deux copies du même visage : elle ne
peut pas montrer si deux personnes *différentes* échangent leur numéro.
Ici, deux photos publiques d'OpenCV (``lena.jpg``, ``messi5.jpg``) se
croisent ; le visage B passe **devant** le visage A et le cache un moment.
La vérité terrain (centre de chaque visage à chaque image) permet de
compter les échanges de numéro.

Exemple:
    >>> frames, truth = make_crossing(face_a, face_b)       # doctest: +SKIP
    >>> report = count_swaps(result.tracks, truth)           # doctest: +SKIP
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def crop_face(image: np.ndarray, box, margin: float = 0.35, size: int = 140) -> np.ndarray:
    """Découpe un visage avec une marge et le met à l'échelle ``size`` (hauteur)."""
    height, width = image.shape[:2]
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    half_w, half_h = box.w * (0.5 + margin), box.h * (0.5 + margin)
    x1, y1 = int(max(cx - half_w, 0)), int(max(cy - half_h, 0))
    x2, y2 = int(min(cx + half_w, width)), int(min(cy + half_h, height))
    crop = image[y1:y2, x1:x2]
    scale = size / crop.shape[0]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def make_crossing(
    face_a: np.ndarray,
    face_b: np.ndarray,
    frames: int = 80,
    size: tuple[int, int] = (640, 480),
    turn_back: bool = False,
) -> tuple[list[np.ndarray], list[dict[str, tuple[float, float]]]]:
    """Fait se croiser deux visages ; B passe devant A.

    Avec ``turn_back``, les visages se rejoignent au centre, restent
    superposés un moment, puis **repartent chacun de leur côté** : le cas le
    plus piégeux, car un tracker qui suit le mouvement part avec le mauvais
    visage.

    Returns:
        Les images, et pour chaque image le centre ``{"A": (x, y), "B": (x, y)}``.
    """
    width, height = size
    rng = np.random.default_rng(7)
    background = rng.integers(70, 110, size=(height, width, 3)).astype(np.uint8)
    background = cv2.GaussianBlur(background, (0, 0), 3)
    images: list[np.ndarray] = []
    truth: list[dict[str, tuple[float, float]]] = []
    margin = 20
    for index in range(frames):
        t = index / (frames - 1)
        if turn_back:
            # 0 -> 0.5 (centre) -> pause -> 0
            t = min(1.0, 2.4 * t) * 0.5 if t < 0.5 else min(1.0, 2.4 * (1 - t)) * 0.5
        frame = background.copy()
        centers = {}
        for name, face, start, end, bob in (
            ("A", face_a, margin + face_a.shape[1] / 2, width - margin - face_a.shape[1] / 2, 0.0),
            ("B", face_b, width - margin - face_b.shape[1] / 2, margin + face_b.shape[1] / 2, 1.0),
        ):
            cx = start + (end - start) * t
            cy = height / 2 + 12 * math.sin(2 * math.pi * t + bob)
            x1 = int(round(cx - face.shape[1] / 2))
            y1 = int(round(cy - face.shape[0] / 2))
            frame[y1 : y1 + face.shape[0], x1 : x1 + face.shape[1]] = face
            centers[name] = (cx, cy)
        images.append(frame)
        truth.append(centers)
    return images, truth


def count_swaps(tracks: list, truth: list[dict[str, tuple[float, float]]], gap: float = 60.0) -> dict:
    """Compte les échanges de numéro par rapport à la vérité terrain.

    Une observation n'est attribuée à un visage que si elle est nettement
    plus proche de lui que de l'autre (``gap`` pixels), pour ignorer les
    images où les deux visages se superposent.

    Returns:
        ``{"swaps", "ids_per_face", "faces_per_id"}``.
    """
    faces_per_id: dict[int, set[str]] = {}
    ids_per_face: dict[str, set[int]] = {"A": set(), "B": set()}
    for track in tracks:
        if not getattr(track, "confirmed", True):
            continue
        for frame_index, cx, cy in track.trajectory:
            if frame_index >= len(truth):
                continue
            distances = {
                name: math.hypot(cx - x, cy - y) for name, (x, y) in truth[frame_index].items()
            }
            nearest = min(distances, key=distances.get)
            other = max(distances, key=distances.get)
            if distances[other] - distances[nearest] < gap or distances[nearest] > 80:
                continue
            faces_per_id.setdefault(track.track_id, set()).add(nearest)
            ids_per_face[nearest].add(track.track_id)
    swaps = sum(len(faces) > 1 for faces in faces_per_id.values())
    return {"swaps": swaps, "ids_per_face": ids_per_face, "faces_per_id": faces_per_id}
