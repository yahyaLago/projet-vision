"""Détecteurs de visages : cascade de Haar, SSD ResNet-10 et YuNet.

Les trois détecteurs implémentent ``FaceDetector.detect``. Le seuil de
confiance et la suppression des non-maxima viennent de la configuration.
Les poids Caffe sont téléchargés s'ils sont absents.

Example:
    >>> from src.utils import load_config
    >>> from src.detection import create_detector
    >>> detector = create_detector("haar", load_config())
    >>> hasattr(detector, "detect")
    True
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from src.utils import BBox, download_file, resolve_path

LOGGER = logging.getLogger(__name__)


class FaceDetector(ABC):
    """Contrat commun des détecteurs de visages."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[BBox]:
        """Détecte les visages dans une frame.

        Args:
            frame: Image BGR ou niveaux de gris, ``uint8``.

        Returns:
            Boîtes conservées après seuil de confiance et NMS.

        Raises:
            ValueError: Si la frame est vide.
        """


def filter_confidence(boxes: list[BBox], threshold: float) -> list[BBox]:
    """Retire les boîtes sous le seuil de confiance.

    Args:
        boxes: Détections candidates.
        threshold: Seuil inclusif dans [0, 1].

    Returns:
        Sous-liste des boîtes dont ``confidence`` est au moins ``threshold``.
    """
    return [box for box in boxes if box.confidence >= threshold]


def non_max_suppression(boxes: list[BBox], iou_threshold: float) -> list[BBox]:
    """Supprime les boîtes redondantes par NMS OpenCV.

    Args:
        boxes: Détections déjà filtrées par confiance.
        iou_threshold: Chevauchement au-delà duquel une boîte est écartée.

    Returns:
        Boîtes conservées, dans l'ordre de score décroissant renvoyé par OpenCV.
    """
    if not boxes:
        return []
    rectangles = [box.as_int_tuple() for box in boxes]
    scores = [float(box.confidence) for box in boxes]
    indices = cv2.dnn.NMSBoxes(
        rectangles, scores, score_threshold=0.0, nms_threshold=iou_threshold
    )
    if indices is None or len(indices) == 0:
        return []
    flat = np.array(indices).reshape(-1)
    return [boxes[int(index)] for index in flat]


def _validate_frame(frame: np.ndarray) -> None:
    """Vérifie qu'une frame peut être passée à un détecteur.

    Raises:
        ValueError: Frame absente ou vide.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Frame vide : detection impossible.")


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    """Garantit une image à trois canaux BGR."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def _as_gray(frame: np.ndarray) -> np.ndarray:
    """Garantit une image à un canal."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class HaarFaceDetector(FaceDetector):
    """Détecteur Viola-Jones ``haarcascade_frontalface_default``.

    La cascade ne produit pas une probabilité calibrée. Le poids de rejet
    renvoyé par ``detectMultiScale3`` est passé dans une sigmoïde pour
    obtenir une confiance comparable au seuil commun.
    """

    def __init__(self, config: dict) -> None:
        """Charge la cascade frontale livrée avec OpenCV.

        Args:
            config: Configuration complète.

        Raises:
            FileNotFoundError: Si le fichier XML de la cascade est introuvable.
        """
        filename = str(config["paths"]["cascade_filename"])
        cascade_path = Path(cv2.data.haarcascades) / filename
        if not cascade_path.is_file():
            raise FileNotFoundError(f"Cascade Haar introuvable : {cascade_path}")
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise FileNotFoundError(f"Cascade Haar illisible : {cascade_path}")
        haar_cfg = config["detection"]["haar"]
        self._scale = float(haar_cfg["scale_factor"])
        self._neighbors = int(haar_cfg["min_neighbors"])
        min_size = int(haar_cfg["min_size"])
        self._min_size = (min_size, min_size)
        self._confidence = float(config["detection"]["confidence_threshold"])
        self._nms = float(config["detection"]["nms_threshold"])
        LOGGER.info("Detecteur Haar charge : %s", cascade_path)

    def detect(self, frame: np.ndarray) -> list[BBox]:
        """Détecte les visages frontaux.

        Args:
            frame: Image BGR ou gris.

        Returns:
            Liste de ``BBox`` après seuil et NMS.

        Raises:
            ValueError: Si la frame est vide.
        """
        _validate_frame(frame)
        gray = _as_gray(frame)
        boxes = self._detect_raw(gray)
        kept = filter_confidence(boxes, self._confidence)
        return non_max_suppression(kept, self._nms)

    def _detect_raw(self, gray: np.ndarray) -> list[BBox]:
        """Appelle la cascade et convertit les rectangles en ``BBox``."""
        try:
            rects, _levels, weights = self._cascade.detectMultiScale3(
                gray,
                scaleFactor=self._scale,
                minNeighbors=self._neighbors,
                minSize=self._min_size,
                outputRejectLevels=True,
            )
        except cv2.error:
            LOGGER.warning(
                "detectMultiScale3 indisponible, repli sur detectMultiScale."
            )
            rects = self._cascade.detectMultiScale(
                gray,
                scaleFactor=self._scale,
                minNeighbors=self._neighbors,
                minSize=self._min_size,
            )
            weights = np.ones((len(rects),), dtype=np.float32)

        if rects is None or len(rects) == 0:
            return []
        weight_list = np.array(weights).reshape(-1)
        boxes: list[BBox] = []
        for index, (x_pos, y_pos, width, height) in enumerate(rects):
            raw_weight = float(weight_list[index]) if index < len(weight_list) else 0.0
            confidence = float(1.0 / (1.0 + np.exp(-raw_weight)))
            boxes.append(
                BBox(
                    x=float(x_pos),
                    y=float(y_pos),
                    w=float(width),
                    h=float(height),
                    confidence=confidence,
                )
            )
        return boxes


class DNNFaceDetector(FaceDetector):
    """Détecteur SSD ResNet-10 (Caffe) d'OpenCV.

    Le réseau attend une image 300x300 normalisée par les moyennes BGR
    du jeu d'entraînement d'origine. ``deploy.prototxt`` et le caffemodel
    sont lus depuis ``paths`` et téléchargés si besoin.
    """

    def __init__(self, config: dict) -> None:
        """Charge le réseau Caffe.

        Args:
            config: Configuration complète.

        Raises:
            FileNotFoundError: Si les poids restent introuvables après téléchargement.
            cv2.error: Si OpenCV ne peut pas lire le modèle.
        """
        self._config = config
        prototxt, weights = ensure_dnn_models(config)
        self._net = cv2.dnn.readNetFromCaffe(str(prototxt), str(weights))
        dnn_cfg = config["detection"]["dnn"]
        self._size = int(dnn_cfg["input_size"])
        self._scale = float(dnn_cfg["scale"])
        self._mean = (
            float(dnn_cfg["mean_b"]),
            float(dnn_cfg["mean_g"]),
            float(dnn_cfg["mean_r"]),
        )
        self._swap_rb = bool(dnn_cfg["swap_rb"])
        self._confidence = float(config["detection"]["confidence_threshold"])
        self._nms = float(config["detection"]["nms_threshold"])
        LOGGER.info("Detecteur DNN charge : %s", weights)

    def detect(self, frame: np.ndarray) -> list[BBox]:
        """Détecte les visages avec le SSD.

        Args:
            frame: Image BGR ou gris.

        Returns:
            Boîtes en coordonnées de la frame d'origine.

        Raises:
            ValueError: Si la frame est vide.
        """
        _validate_frame(frame)
        image = _as_bgr(frame)
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=self._scale,
            size=(self._size, self._size),
            mean=self._mean,
            swapRB=self._swap_rb,
            crop=False,
        )
        self._net.setInput(blob)
        detections = self._net.forward()
        boxes: list[BBox] = []
        for index in range(detections.shape[2]):
            confidence = float(detections[0, 0, index, 2])
            if confidence < self._confidence:
                continue
            x1, y1, x2, y2 = detections[0, 0, index, 3:7]
            left = float(x1) * width
            top = float(y1) * height
            right = float(x2) * width
            bottom = float(y2) * height
            boxes.append(
                BBox(
                    x=left,
                    y=top,
                    w=max(0.0, right - left),
                    h=max(0.0, bottom - top),
                    confidence=confidence,
                ).clamp(width, height)
            )
        return non_max_suppression(boxes, self._nms)


class YuNetFaceDetector(FaceDetector):
    """Détecteur YuNet (``cv2.FaceDetectorYN``, OpenCV Zoo).

    Petit réseau ONNX récent (2023), plus rapide et plus précis que le SSD
    Caffe, et plus tolérant aux visages de profil ou petits. Il renvoie aussi
    cinq points du visage (yeux, nez, coins de la bouche), non utilisés ici.
    La taille d'entrée du réseau suit celle de la frame.
    """

    def __init__(self, config: dict) -> None:
        """Charge le modèle ONNX, téléchargé au besoin.

        Args:
            config: Configuration complète.

        Raises:
            RuntimeError: Si OpenCV ne fournit pas ``FaceDetectorYN`` (< 4.5.4).
            FileNotFoundError: Si le modèle reste introuvable.
        """
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("YuNet demande OpenCV 4.5.4 ou plus recent.")
        model = ensure_yunet_model(config)
        yunet_cfg = config["detection"]["yunet"]
        self._score = float(yunet_cfg["score_threshold"])
        self._nms = float(yunet_cfg["nms_threshold"])
        # Le réseau tourne avec un seuil plus bas que celui demandé : les
        # candidats entre les deux sont refusés, mais leur meilleur score est
        # gardé pour le diagnostic (« un visage est vu, mais pas assez sûr »).
        self._floor = min(self._score, float(yunet_cfg.get("diagnostic_floor", 0.3)))
        self.best_rejected: float | None = None
        self._detector = cv2.FaceDetectorYN.create(
            str(model),
            "",
            (320, 320),
            self._floor,
            self._nms,
            int(yunet_cfg["top_k"]),
        )
        self._input_size: tuple[int, int] = (320, 320)
        LOGGER.info("Detecteur YuNet charge : %s", model)

    def detect(self, frame: np.ndarray) -> list[BBox]:
        """Détecte les visages avec YuNet.

        Args:
            frame: Image BGR ou gris.

        Returns:
            Boîtes en coordonnées de la frame.

        Raises:
            ValueError: Si la frame est vide.
        """
        _validate_frame(frame)
        image = _as_bgr(frame)
        height, width = image.shape[:2]
        if self._input_size != (width, height):
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)
        _status, faces = self._detector.detect(image)
        self.best_rejected = None
        if faces is None:
            return []
        rejected = [float(face[-1]) for face in faces if float(face[-1]) < self._score]
        if rejected:
            self.best_rejected = max(rejected)
        faces = [face for face in faces if float(face[-1]) >= self._score]
        boxes = [
            BBox(
                x=float(face[0]),
                y=float(face[1]),
                w=float(face[2]),
                h=float(face[3]),
                confidence=float(face[-1]),
                landmarks=tuple(float(value) for value in face[4:14]),
            ).clamp(width, height)
            for face in faces
        ]
        return [box for box in boxes if box.w > 0 and box.h > 0]


def ensure_yunet_model(config: dict) -> Path:
    """Télécharge le modèle YuNet s'il est absent.

    Args:
        config: Configuration complète (``paths.yunet_model`` et ``_url``).

    Returns:
        Chemin local du fichier ONNX.

    Raises:
        FileNotFoundError: Si le téléchargement échoue.
    """
    destination = resolve_path(config["paths"]["yunet_model"])
    try:
        download_file(str(config["paths"]["yunet_model_url"]), destination)
    except OSError as exc:
        raise FileNotFoundError(f"Modele YuNet introuvable : {destination}") from exc
    return destination


def ensure_sface_model(config: dict) -> Path:
    """Télécharge le modèle d'empreinte de visage SFace s'il est absent.

    Args:
        config: Configuration complète (``paths.sface_model`` et ``_url``).

    Returns:
        Chemin local du fichier ONNX.

    Raises:
        FileNotFoundError: Si le téléchargement échoue.
    """
    destination = resolve_path(config["paths"]["sface_model"])
    try:
        download_file(str(config["paths"]["sface_model_url"]), destination)
    except OSError as exc:
        raise FileNotFoundError(f"Modele SFace introuvable : {destination}") from exc
    return destination


def ensure_dnn_models(config: dict) -> tuple[Path, Path]:
    """Télécharge le prototxt et le caffemodel s'ils sont absents.

    Args:
        config: Configuration complète. Les URL sont dans ``paths``.

    Returns:
        Couple (prototxt, caffemodel).

    Raises:
        FileNotFoundError: Si un téléchargement échoue et que le fichier manque.
        OSError: Si l'écriture disque échoue.
    """
    pairs = (
        ("dnn_prototxt", "dnn_prototxt_url"),
        ("dnn_caffemodel", "dnn_caffemodel_url"),
    )
    resolved: list[Path] = []
    for path_key, url_key in pairs:
        destination = resolve_path(config["paths"][path_key])
        try:
            download_file(str(config["paths"][url_key]), destination)
        except OSError as exc:
            raise FileNotFoundError(f"Poids DNN introuvables : {destination}") from exc
        resolved.append(destination)
    return resolved[0], resolved[1]


def create_detector(name: str, config: dict) -> FaceDetector:
    """Fabrique un détecteur à partir de son nom.

    Args:
        name: ``haar``, ``dnn`` ou ``yunet``.
        config: Configuration complète.

    Returns:
        Instance de ``FaceDetector``.

    Raises:
        ValueError: Si le nom n'est pas reconnu.
    """
    key = name.strip().lower()
    if key == "haar":
        return HaarFaceDetector(config)
    if key == "dnn":
        return DNNFaceDetector(config)
    if key == "yunet":
        return YuNetFaceDetector(config)
    raise ValueError(f"Detecteur inconnu : {name}. Choisir haar, dnn ou yunet.")
