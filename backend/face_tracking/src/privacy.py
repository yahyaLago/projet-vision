"""Vie privée : flouter les visages dans les images exportées.

Avec ``inference.blur_faces: true``, chaque visage suivi est remplacé par une
mosaïque (pixellisation) dans la vidéo annotée, l'image de synthèse et le fond
de la carte des zones chaudes. Le calcul, lui, se fait sur l'image nette : la
détection et l'empreinte du visage ne changent pas, seules les images
**enregistrées** sont anonymisées.

La mosaïque est préférée au flou gaussien : un flou léger se « déflouterait »
en partie, une mosaïque de gros blocs ne garde aucun détail du visage.
"""

from __future__ import annotations

import cv2
import numpy as np

# Marge autour de la boîte du détecteur, qui coupe souvent le front et le menton.
MARGIN = 0.15
# Nombre de blocs sur la largeur du visage : 8 suffit à le rendre méconnaissable.
BLOCKS = 8


def pixelate(image: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Remplace la zone ``(x, y, largeur, hauteur)`` par une mosaïque (sur place)."""
    x_pos, y_pos, width, height = box
    if width <= 0 or height <= 0:
        return
    pad_w, pad_h = int(width * MARGIN), int(height * MARGIN)
    x1, y1 = max(0, x_pos - pad_w), max(0, y_pos - pad_h)
    x2 = min(image.shape[1], x_pos + width + pad_w)
    y2 = min(image.shape[0], y_pos + height + pad_h)
    if x2 <= x1 or y2 <= y1:
        return
    region = image[y1:y2, x1:x2]
    blocks_w = max(1, min(BLOCKS, region.shape[1]))
    blocks_h = max(1, round(blocks_w * region.shape[0] / max(region.shape[1], 1)))
    small = cv2.resize(region, (blocks_w, blocks_h), interpolation=cv2.INTER_AREA)
    image[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def blur_faces(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Copie de l'image où chaque boîte est pixellisée."""
    result = image.copy()
    for box in boxes:
        pixelate(result, box)
    return result
