"""Empreinte de visage SFace pour la ré-identification.

La signature de couleurs (histogramme HSV) suffit sur la séquence de
démonstration, mais pas sur une vraie webcam : lors d'un test réel, des
visages revenus **au même endroit** ont été refusés avec une ressemblance de
couleurs de 0,33 à 0,54 (lumière qui change, tête qui tourne, visage coupé
par le bord). Chaque refus créait un nouveau numéro.

SFace (OpenCV Zoo) calcule une empreinte de 128 nombres à partir du visage
**aligné** sur ses cinq points (yeux, nez, coins de la bouche), que YuNet
fournit. Deux empreintes de la même personne ont un cosinus élevé, quelle
que soit la couleur de l'éclairage ; 0,363 est le seuil publié avec le
modèle.

Exemple:
    >>> embedder = FaceEmbedder(load_config())          # doctest: +SKIP
    >>> vector = embedder.embed(frame, detection)       # doctest: +SKIP
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from src.detection import ensure_sface_model
from src.utils import BBox

LOGGER = logging.getLogger(__name__)


class FaceEmbedder:
    """Calcule et compare des empreintes SFace.

    Args:
        config: Configuration complète (chemins du modèle).

    Raises:
        RuntimeError: Si OpenCV ne fournit pas ``FaceRecognizerSF``.
        FileNotFoundError: Si le modèle ne peut pas être téléchargé.
    """

    def __init__(self, config: dict) -> None:
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("SFace demande OpenCV 4.5.4 ou plus recent.")
        model = ensure_sface_model(config)
        self._recognizer = cv2.FaceRecognizerSF.create(str(model), "")
        LOGGER.info("Empreintes de visage SFace chargees : %s", model)

    def embed(self, frame: np.ndarray, box: BBox) -> np.ndarray | None:
        """Empreinte du visage de ``box``, ou ``None`` sans ses cinq points.

        Args:
            frame: Image BGR (ou grise) d'où vient la détection.
            box: Détection YuNet, avec ``landmarks``.

        Returns:
            Vecteur normalisé, ou ``None`` si l'alignement est impossible.
        """
        if box.landmarks is None or len(box.landmarks) != 10 or box.w < 8 or box.h < 8:
            return None
        image = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        row = np.array(
            [[box.x, box.y, box.w, box.h, *box.landmarks, box.confidence]], dtype=np.float32
        )
        try:
            aligned = self._recognizer.alignCrop(image, row)
            feature = self._recognizer.feature(aligned)
        except cv2.error as exc:
            LOGGER.debug("Empreinte impossible : %s", exc)
            return None
        return feature.copy()

    def similarity(self, first: np.ndarray | None, second: np.ndarray | None) -> float | None:
        """Cosinus entre deux empreintes, ou ``None`` s'il en manque une."""
        if first is None or second is None:
            return None
        return float(
            self._recognizer.match(first, second, cv2.FaceRecognizerSF_FR_COSINE)
        )
