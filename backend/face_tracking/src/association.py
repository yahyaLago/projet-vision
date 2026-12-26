"""Briques du suivi : association hongroise, apparence, Kalman, trackers OpenCV.

Fonctions sans état utilisées par ``src.tracking.MultiFaceTracker``.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.utils import BBox, iou

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Association
# --------------------------------------------------------------------------


def associate_tracks(
    tracks: list[BBox],
    detections: list[BBox],
    iou_threshold: float,
    similarity: np.ndarray | None = None,
    appearance_weight: float = 0.0,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associe des pistes à des détections par l'algorithme hongrois.

    Args:
        tracks: Boîtes prédites des pistes, dans l'ordre des pistes.
        detections: Détections de la frame courante.
        iou_threshold: IoU minimal pour accepter un appariement.
        similarity: Matrice optionnelle ``(pistes, détections)`` de
            ressemblance d'apparence dans [0, 1].
        appearance_weight: Poids de l'apparence dans le coût, dans [0, 1].
            0 revient à une association par IoU seule.

    Returns:
        Triplet ``(paires (indice piste, indice détection), pistes libres,
        détections libres)``.

    Raises:
        ValueError: Si le seuil ou le poids n'est pas dans [0, 1], ou si la
            matrice de similarité n'a pas la bonne forme.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"Seuil IoU hors de [0, 1] : {iou_threshold}")
    if not 0.0 <= appearance_weight <= 1.0:
        raise ValueError(f"Poids d'apparence hors de [0, 1] : {appearance_weight}")
    if not tracks:
        return [], [], list(range(len(detections)))
    if not detections:
        return [], list(range(len(tracks))), []

    overlap = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    for row, track_box in enumerate(tracks):
        for col, detection in enumerate(detections):
            overlap[row, col] = iou(track_box, detection)
    score = overlap
    if similarity is not None and appearance_weight > 0.0:
        if similarity.shape != overlap.shape:
            raise ValueError(f"Similarite de forme {similarity.shape}, attendu {overlap.shape}")
        score = (1.0 - appearance_weight) * overlap + appearance_weight * similarity
    rows, cols = linear_sum_assignment(1.0 - score)

    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    for row, col in zip(rows, cols, strict=True):
        # L'IoU reste la condition d'acceptation : l'apparence départage
        # des candidats proches, elle ne rapproche pas deux boîtes éloignées.
        if overlap[row, col] >= iou_threshold:
            matches.append((int(row), int(col)))
            matched_tracks.add(int(row))
            matched_dets.add(int(col))
    free_tracks = [index for index in range(len(tracks)) if index not in matched_tracks]
    free_dets = [index for index in range(len(detections)) if index not in matched_dets]
    return matches, free_tracks, free_dets


# --------------------------------------------------------------------------
# Apparence
# --------------------------------------------------------------------------


def appearance_histogram(
    frame: np.ndarray, box: BBox, h_bins: int = 16, s_bins: int = 16
) -> np.ndarray | None:
    """Calcule la signature couleur d'un visage (histogramme teinte-saturation).

    La luminosité (V) est ignorée pour rester stable quand l'éclairage change.

    Args:
        frame: Image BGR (ou gris, auquel cas aucune signature n'est calculée).
        box: Zone du visage.
        h_bins: Nombre de classes de teinte.
        s_bins: Nombre de classes de saturation.

    Returns:
        Histogramme normalisé ``float32``, ou ``None`` si la zone est vide ou
        si l'image n'a pas de couleur.
    """
    if frame is None or frame.ndim != 3:
        return None
    height, width = frame.shape[:2]
    x_pos, y_pos, box_w, box_h = box.clamp(width, height).as_int_tuple()
    if box_w < 2 or box_h < 2:
        return None
    patch = frame[y_pos : y_pos + box_h, x_pos : x_pos + box_w]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def appearance_similarity(first: np.ndarray | None, second: np.ndarray | None) -> float:
    """Ressemblance de deux signatures, dans [0, 1].

    Args:
        first: Histogramme de ``appearance_histogram``.
        second: Idem.

    Returns:
        ``1 - distance de Bhattacharyya``. 1 = couleurs identiques.
        0 si l'une des signatures manque.
    """
    if first is None or second is None:
        return 0.0
    distance = cv2.compareHist(first, second, cv2.HISTCMP_BHATTACHARYYA)
    return float(max(0.0, min(1.0, 1.0 - distance)))


# --------------------------------------------------------------------------
# Kalman
# --------------------------------------------------------------------------


class KalmanCenter:
    """Filtre de Kalman à vitesse constante sur le centre d'une boîte.

    État : ``(cx, cy, vx, vy)``. Mesure : ``(cx, cy)``. La taille de la boîte
    n'est pas filtrée : elle vient de la dernière observation.
    """

    def __init__(
        self, cx: float, cy: float, process_noise: float, measurement_noise: float
    ) -> None:
        """Initialise le filtre sur un centre, vitesse nulle.

        Args:
            cx: Abscisse initiale du centre.
            cy: Ordonnée initiale du centre.
            process_noise: Incertitude du modèle de mouvement. Plus grand =
                le filtre suit plus vite les changements de vitesse.
            measurement_noise: Incertitude des mesures. Plus grand = le
                filtre lisse davantage.
        """
        kalman = cv2.KalmanFilter(4, 2)
        kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        kalman.processNoiseCov = np.eye(4, dtype=np.float32) * float(process_noise)
        kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * float(measurement_noise)
        kalman.errorCovPost = np.eye(4, dtype=np.float32)
        kalman.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        self._kalman = kalman

    def predict(self) -> tuple[float, float]:
        """Avance d'une frame.

        Returns:
            Centre prédit ``(cx, cy)``.
        """
        state = self._kalman.predict()
        return float(state[0, 0]), float(state[1, 0])

    def correct(self, cx: float, cy: float) -> None:
        """Intègre une mesure du centre."""
        self._kalman.correct(np.array([[cx], [cy]], dtype=np.float32))

    @property
    def velocity(self) -> tuple[float, float]:
        """Vitesse estimée ``(vx, vy)`` en pixels par frame."""
        state = self._kalman.statePost
        return float(state[2, 0]), float(state[3, 0])


# --------------------------------------------------------------------------
# Trackers OpenCV
# --------------------------------------------------------------------------


def create_opencv_tracker(name: str) -> Any:
    """Crée un tracker KCF ou CSRT, en gérant ``cv2.legacy``.

    Args:
        name: ``kcf`` ou ``csrt``, insensible à la casse.

    Returns:
        Instance de tracker OpenCV, non initialisée.

    Raises:
        ValueError: Si le nom est inconnu.
        RuntimeError: Si le paquet contrib n'expose pas le tracker.
    """
    key = name.strip().lower()
    catalog = {
        "kcf": ("TrackerKCF_create",),
        "csrt": ("TrackerCSRT_create",),
    }
    if key not in catalog:
        raise ValueError(f"Tracker inconnu : {name}. Choisir kcf ou csrt.")
    legacy = getattr(cv2, "legacy", None)
    errors: list[str] = []
    for factory_name in catalog[key]:
        for namespace in (cv2, legacy):
            if namespace is None or not hasattr(namespace, factory_name):
                continue
            factory = getattr(namespace, factory_name)
            try:
                tracker = factory()
            except cv2.error as exc:
                errors.append(str(exc))
                continue
            LOGGER.debug("Tracker %s cree via %s", key, factory_name)
            return tracker
    raise RuntimeError(
        "Tracker "
        f"{key} indisponible. Installez opencv-contrib-python "
        "(et non opencv-python seul). " + " | ".join(errors)
    )
