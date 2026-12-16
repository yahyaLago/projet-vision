"""Suivi multi-visages par KCF ou CSRT, avec ré-association par IoU.

Un tracker OpenCV est tenu par visage. Toutes les ``N`` frames, les
détections sont réassociées aux pistes par l'algorithme hongrois
(``scipy.optimize.linear_sum_assignment``). Une piste disparaît après
``K`` échecs consécutifs.

KCF et CSRT vivent dans ``cv2`` ou dans ``cv2.legacy`` selon la version
d'OpenCV. Les deux emplacements sont essayés.

Example:
    >>> from src.utils import BBox
    >>> from src.tracking import associate_tracks
    >>> matches, lost, fresh = associate_tracks(
    ...     [BBox(0, 0, 10, 10)], [BBox(1, 1, 10, 10)], 0.3
    ... )
    >>> matches
    [(0, 0)]
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.utils import BBox, Track, iou

LOGGER = logging.getLogger(__name__)


def associate_tracks(
    tracks: list[BBox],
    detections: list[BBox],
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associe des pistes à des détections par IoU et algorithme hongrois.

    Args:
        tracks: Boîtes prédites des pistes, dans l'ordre des pistes.
        detections: Détections de la frame courante.
        iou_threshold: IoU minimal pour accepter un appariement.

    Returns:
        Triplet ``(paires (indice piste, indice détection), pistes libres,
        détections libres)``.

    Raises:
        ValueError: Si le seuil n'est pas dans [0, 1].
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"Seuil IoU hors de [0, 1] : {iou_threshold}")
    if not tracks:
        return [], [], list(range(len(detections)))
    if not detections:
        return [], list(range(len(tracks))), []

    matrix = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    for row, track_box in enumerate(tracks):
        for col, detection in enumerate(detections):
            matrix[row, col] = iou(track_box, detection)
    cost = 1.0 - matrix
    rows, cols = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    for row, col in zip(rows, cols, strict=True):
        if matrix[row, col] >= iou_threshold:
            matches.append((int(row), int(col)))
            matched_tracks.add(int(row))
            matched_dets.add(int(col))
    free_tracks = [index for index in range(len(tracks)) if index not in matched_tracks]
    free_dets = [index for index in range(len(detections)) if index not in matched_dets]
    return matches, free_tracks, free_dets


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


class MultiFaceTracker:
    """Gère une piste OpenCV par visage et des identifiants stables.

    Entre deux détections, chaque piste est mise à jour par son tracker.
    Le jour d'une ré-détection, les boîtes prédites sont réassociées aux
    détections. Un appariement réinitialise le tracker sur la détection
    (correction de la dérive) sans changer l'identifiant.
    """

    def __init__(self, config: dict, tracker_name: str | None = None) -> None:
        """Prépare le gestionnaire de pistes.

        Args:
            config: Configuration complète.
            tracker_name: ``kcf`` ou ``csrt``. Défaut : valeur de configuration.
        """
        section = config["tracking"]
        self.tracker_name = (tracker_name or str(section["tracker"])).lower()
        self.redetect_every = int(section["redetect_every"])
        self.max_misses = int(section["max_misses"])
        self.iou_threshold = float(section["iou_threshold"])
        self.min_box = int(section["min_box_size"])
        self.tracks: list[Track] = []
        self.archived: list[Track] = []
        self._next_id = 1
        self.removed_ids: list[int] = []
        self._handlers: dict[int, Any] = {}

    def should_detect(self, frame_index: int) -> bool:
        """Indique si cette frame doit déclencher une détection.

        Args:
            frame_index: Indice de frame, à partir de 0.

        Returns:
            Vrai pour la première frame et toutes les ``N`` frames.
        """
        if self.redetect_every <= 1:
            return True
        return frame_index % self.redetect_every == 0

    def step(
        self,
        frame: np.ndarray,
        frame_index: int,
        detections: list[BBox] | None,
    ) -> list[Track]:
        """Avance toutes les pistes d'une frame.

        Args:
            frame: Image sur laquelle les trackers sont mis à jour.
            frame_index: Indice temporel.
            detections: Détections de la frame, ou ``None`` si l'on ne fait
                que propager les trackers.

        Returns:
            Pistes encore actives après cette frame.

        Raises:
            ValueError: Si la frame est vide.
            RuntimeError: Si le tracker demandé n'est pas compilé dans OpenCV.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Frame vide : suivi impossible.")

        self._predict(frame)
        if detections is None:
            for track in self.tracks:
                if not track.alive:
                    track.misses += 1
            self._drop_lost()
            self._record(frame_index)
            return list(self.tracks)

        predicted = [track.bbox for track in self.tracks]
        matches, free_tracks, free_dets = associate_tracks(
            predicted, detections, self.iou_threshold
        )
        matched_track_indexes = {track_index for track_index, _det in matches}
        for track_index, det_index in matches:
            track = self.tracks[track_index]
            self._reinit(track, detections[det_index], frame)
        for track_index in free_tracks:
            if track_index not in matched_track_indexes:
                self.tracks[track_index].misses += 1
        self._drop_duplicates(matched_track_indexes, free_tracks)
        self._drop_lost()
        for det_index in free_dets:
            self._start(detections[det_index], frame, frame_index)
        self._record(frame_index)
        return list(self.tracks)

    def _predict(self, frame: np.ndarray) -> None:
        """Met à jour chaque piste avec son tracker OpenCV."""
        for track in self.tracks:
            handler = self._handlers.get(track.track_id)
            if handler is None:
                track.alive = False
                continue
            try:
                ok, raw_box = handler.update(frame)
            except cv2.error as exc:
                LOGGER.warning(
                    "Echec du tracker %s (id=%s) : %s",
                    self.tracker_name,
                    track.track_id,
                    exc,
                )
                track.alive = False
                continue
            if not ok:
                track.alive = False
                continue
            height, width = frame.shape[:2]
            updated = BBox(
                x=float(raw_box[0]),
                y=float(raw_box[1]),
                w=float(raw_box[2]),
                h=float(raw_box[3]),
                confidence=track.bbox.confidence,
                label=track.bbox.label,
            ).clamp(width, height)
            if updated.w < self.min_box or updated.h < self.min_box:
                track.alive = False
                continue
            track.bbox = updated
            track.alive = True

    def _reinit(self, track: Track, detection: BBox, frame: np.ndarray) -> None:
        """Recale une piste existante sur une détection, en gardant son ID."""
        if not self._init_handler(track.track_id, detection, frame):
            track.misses += 1
            return
        track.bbox = detection
        track.misses = 0
        track.hits += 1
        track.alive = True

    def _start(self, detection: BBox, frame: np.ndarray, frame_index: int) -> None:
        """Ouvre une nouvelle piste si la boîte est initialisable."""
        track_id = self._next_id
        if not self._init_handler(track_id, detection, frame):
            LOGGER.info("Detection ignoree : tracker non initialise.")
            return
        self._next_id += 1
        track = Track(track_id=track_id, bbox=detection, hits=1, misses=0)
        track.append_center(frame_index)
        self.tracks.append(track)

    def _init_handler(self, track_id: int, box: BBox, frame: np.ndarray) -> bool:
        """Crée et initialise le tracker OpenCV d'une piste.

        Returns:
            Vrai si l'initialisation OpenCV a réussi.
        """
        height, width = frame.shape[:2]
        clamped = box.clamp(width, height)
        rect = clamped.as_int_tuple()
        if rect[2] < self.min_box or rect[3] < self.min_box:
            return False
        try:
            handler = create_opencv_tracker(self.tracker_name)
            ok = handler.init(frame, rect)
        except (cv2.error, RuntimeError) as exc:
            LOGGER.warning("Initialisation du tracker impossible : %s", exc)
            return False
        if ok is False:
            return False
        self._handlers[track_id] = handler
        return True

    def _drop_lost(self) -> None:
        """Retire les pistes dont le compteur d'échecs atteint le maximum."""
        kept: list[Track] = []
        for track in self.tracks:
            if track.misses >= self.max_misses:
                self._forget(track)
                continue
            kept.append(track)
        self.tracks = kept

    def _drop_duplicates(
        self, matched_indexes: set[int], free_indexes: list[int]
    ) -> None:
        """Supprime les pistes non associées qui recouvrent une piste confirmée.

        Lorsque deux visages se croisent, le tracker d'une piste peut sauter
        sur l'autre visage : deux pistes suivent alors la même cible. Au
        moment d'une ré-détection, une piste restée sans détection et dont
        l'IoU avec une piste recalée dépasse le seuil est un doublon.
        """
        confirmed = [self.tracks[index].bbox for index in matched_indexes]
        duplicates = {
            index
            for index in free_indexes
            if any(iou(self.tracks[index].bbox, box) >= self.iou_threshold for box in confirmed)
        }
        if not duplicates:
            return
        kept: list[Track] = []
        for index, track in enumerate(self.tracks):
            if index in duplicates:
                LOGGER.info("Piste %s supprimee : doublon d'une autre piste.", track.track_id)
                self._forget(track)
                continue
            kept.append(track)
        self.tracks = kept

    def _forget(self, track: Track) -> None:
        """Marque une piste comme perdue et libère son tracker."""
        track.alive = False
        self.removed_ids.append(track.track_id)
        self.archived.append(track)
        self._handlers.pop(track.track_id, None)
        LOGGER.info("Piste %s perdue apres %s echecs.", track.track_id, track.misses)

    def _record(self, frame_index: int) -> None:
        """Ajoute le centre courant, sans dupliquer une frame déjà écrite."""
        for track in self.tracks:
            if track.trajectory and track.trajectory[-1][0] == frame_index:
                continue
            track.append_center(frame_index)
