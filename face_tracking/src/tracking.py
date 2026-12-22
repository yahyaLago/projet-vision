"""Suivi multi-visages : KCF ou CSRT, Kalman, apparence et ré-identification.

Principe, pour chaque frame :

1. **Prédiction** : chaque piste avance avec son tracker OpenCV (KCF ou
   CSRT). Un filtre de Kalman à vitesse constante suit en parallèle le
   centre de la boîte. Si le tracker OpenCV échoue (visage caché, sorti du
   filtre), la boîte continue sur la trajectoire prévue par Kalman au lieu
   de rester figée.
2. **Association** (frames de détection uniquement) : les détections sont
   rattachées aux pistes par l'algorithme hongrois
   (``scipy.optimize.linear_sum_assignment``). Le coût mélange le
   recouvrement des boîtes (IoU) et la ressemblance des couleurs
   (histogramme HSV). Un appariement n'est accepté que si l'IoU dépasse
   le seuil.
3. **Doublons** : une piste restée sans détection qui recouvre une piste
   confirmée suit le même visage. Elle est retirée.
4. **Ré-identification** : une détection sans piste est d'abord comparée
   aux pistes perdues récemment (mémoire). Si l'apparence correspond, la
   piste reprend **son ancien identifiant** au lieu d'en recevoir un nouveau.
   C'est ce qui garde le même ID à un visage qui réapparaît après un
   croisement.
5. **Détection adaptative** : la détection, coûteuse, est lancée toutes les
   ``N`` frames, mais aussi plus tôt quand un tracker vient d'échouer ou
   quand aucun visage n'est suivi. Cela rattrape notamment un visage dont
   la taille change (KCF garde une taille fixe et finit par décrocher).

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
import math
from typing import Any

import cv2
import numpy as np

from src.association import (
    KalmanCenter,
    appearance_histogram,
    appearance_similarity,
    associate_tracks,
    create_opencv_tracker,
)
from src.identity import IdentityMixin, _Memory
from src.utils import BBox, Track, iou

__all__ = [
    "KalmanCenter",
    "MultiFaceTracker",
    "appearance_histogram",
    "appearance_similarity",
    "associate_tracks",
    "create_opencv_tracker",
]

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Gestionnaire multi-pistes
# --------------------------------------------------------------------------


class MultiFaceTracker(IdentityMixin):
    """Gère une piste OpenCV par visage et des identifiants stables.

    Attributes:
        tracks: Pistes actives.
        archived: Pistes définitivement terminées (pour l'export).
        removed_ids: Identifiants supprimés (perdus ou doublons).
        revived: Nombre de ré-identifications réussies.
        duplicates_removed: Nombre de pistes supprimées comme doublons.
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
        self.adaptive_redetect = bool(section.get("adaptive_redetect", False))
        self.min_redetect_gap = max(1, int(section.get("min_redetect_gap", 1)))
        self.trial_redetect_gap = max(
            1, int(section.get("trial_redetect_gap", self.min_redetect_gap))
        )
        self._trial_only = False  # détection voulue seulement pour l'essai

        kalman_cfg = section.get("kalman", {}) or {}
        self.use_kalman = bool(kalman_cfg.get("enabled", False))
        self.process_noise = float(kalman_cfg.get("process_noise", 0.03))
        self.measurement_noise = float(kalman_cfg.get("measurement_noise", 1.0))

        appearance_cfg = section.get("appearance", {}) or {}
        self.use_appearance = bool(appearance_cfg.get("enabled", False))
        self.appearance_weight = float(appearance_cfg.get("weight", 0.0))
        self.h_bins = int(appearance_cfg.get("h_bins", 16))
        self.s_bins = int(appearance_cfg.get("s_bins", 16))

        reid_cfg = section.get("reid", {}) or {}
        self.use_reid = bool(reid_cfg.get("enabled", False))
        self.reid_max_age = int(reid_cfg.get("max_age", 0))
        self.reid_min_similarity = float(reid_cfg.get("min_similarity", 1.0))
        self.reid_max_distance = float(reid_cfg.get("max_distance", 0.0))

        embedding_cfg = reid_cfg.get("embedding", {}) or {}
        self.use_embedding = self.use_reid and bool(embedding_cfg.get("enabled", False))
        self.embedding_min_similarity = float(embedding_cfg.get("min_similarity", 0.363))
        self.revive_min_similarity = float(
            embedding_cfg.get("revive_min_similarity", self.embedding_min_similarity)
        )
        self.ambiguous_max_distance = float(embedding_cfg.get("ambiguous_max_distance", 1.0))
        self.embedding_max_age = int(embedding_cfg.get("max_age", self.reid_max_age))
        self.embedding_refresh = int(embedding_cfg.get("refresh_every", 0))
        self.embedding_min_face = float(embedding_cfg.get("min_face", 0))
        self.conflict_similarity = float(embedding_cfg.get("conflict_similarity", -1.0))
        self.conflict_count = int(embedding_cfg.get("conflict_count", 0))
        self._conflicts: dict[int, int] = {}
        self.identity_splits = 0  # pistes coupées par la garde d'identité
        self.gallery_size = max(1, int(embedding_cfg.get("gallery_size", 1)))
        self.gallery_min_score = float(embedding_cfg.get("gallery_min_score", 0.0))
        stitch_cfg = embedding_cfg.get("stitch", {}) or {}
        self.stitch_enabled = bool(stitch_cfg.get("enabled", False))
        self.stitch_similarity = float(stitch_cfg.get("min_similarity", 0.40))
        self.stitch_max_overlap = int(stitch_cfg.get("max_overlap", 10))
        # Piste « à l'essai » : une piste créée alors que des visages sont en
        # mémoire peut encore être rattachée à l'un d'eux pendant late_window
        # images, si une détection de meilleure qualité le reconnaît.
        self.late_window = int(reid_cfg.get("late_window", 0)) if self.use_reid else 0
        self._config = config
        self._embedder: Any = None  # créé au premier visage qui a ses 5 points

        # Les trackers tournent sur une copie réduite de l'image : le coût de
        # KCF/CSRT croît avec la taille du visage (75 ms par image mesurés sur
        # une webcam 640x480). 0 = pleine résolution.
        self.max_track_width = int(section.get("max_track_width", 0))
        self._scale = 1.0
        self._small: np.ndarray | None = None
        self._small_source: np.ndarray | None = None

        rescue_cfg = section.get("rescue", {}) or {}
        self.rescue_enabled = bool(rescue_cfg.get("enabled", False))
        self.rescue_distance = float(rescue_cfg.get("max_distance", 1.0))

        self.tracks: list[Track] = []
        self.archived: list[Track] = []
        self.removed_ids: list[int] = []
        self.revived = 0
        self.duplicates_removed = 0
        self._next_id = 1
        self._handlers: dict[int, Any] = {}
        self._kalmans: dict[int, KalmanCenter] = {}
        self._signatures: dict[int, np.ndarray | None] = {}
        # Galerie d'empreintes par piste (plusieurs angles, bonnes images).
        self._embeddings: dict[int, list[np.ndarray]] = {}
        self._embedded_at: dict[int, int] = {}
        self._tentative: dict[int, int] = {}  # piste à l'essai -> image de création
        # Pistes nées alors qu'un visage était en mémoire : elles peuvent être
        # rattachées à ce visage pendant toute leur vie, si l'empreinte le
        # reconnaît (piste -> image de création).
        self._mergeable: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self._frame_size: tuple[int, int] | None = None
        self.merged = 0
        self.stitched = 0  # personnes réunies par recollage (voir _stitch)
        self._next_person = 1
        self._memory: list[_Memory] = []
        self._frame_index = 0
        self._last_detection = -(10**9)
        self._want_detection = True

    @property
    def ids_created(self) -> int:
        """Nombre de numéros de personne attribués (1, 2, 3… sans trou).

        Un fragment ou une piste encore à l'essai n'a pas de numéro.
        """
        return self._next_person - 1

    def _confirm(self, track: Track) -> None:
        """Donne son numéro de personne à une piste confirmée."""
        track.tentative = False
        track.confirmed = True
        if track.person_id is None:
            track.person_id = self._next_person
            self._next_person += 1
            LOGGER.info(
                "Nouvelle personne %s (piste %s, image %s).",
                track.person_id,
                track.track_id,
                self._frame_index,
            )

    def should_detect(self, frame_index: int) -> bool:
        """Indique si cette frame doit déclencher une détection.

        Args:
            frame_index: Indice de frame, à partir de 0.

        Returns:
            Vrai pour la première frame, toutes les ``N`` frames et, en mode
            adaptatif, dès qu'un tracker a échoué ou qu'aucun visage n'est
            suivi (sans descendre sous ``min_redetect_gap`` frames d'écart).
        """
        if self.redetect_every <= 1:
            return True
        if frame_index % self.redetect_every == 0:
            return True
        if not self.adaptive_redetect:
            return False
        waited = frame_index - self._last_detection
        gap = self.trial_redetect_gap if self._trial_only else self.min_redetect_gap
        return self._want_detection and waited >= gap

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
        self._frame_index = frame_index
        self._frame_size = (frame.shape[1], frame.shape[0])
        self._prepare_small(frame)

        self._predict(frame)
        if detections is None:
            for track in self.tracks:
                if not track.alive:
                    track.misses += 1
            self._drop_lost()
            self._finish(frame_index)
            return list(self.tracks)

        self._last_detection = frame_index
        predicted = [track.bbox for track in self.tracks]
        similarity = self._similarity_matrix(frame, detections)
        matches, free_tracks, free_dets = associate_tracks(
            predicted,
            detections,
            self.iou_threshold,
            similarity=similarity,
            appearance_weight=self.appearance_weight if self.use_appearance else 0.0,
        )
        rescued = self._rescue(frame, detections, free_tracks, free_dets)
        matches = list(matches) + rescued
        free_tracks = [index for index in free_tracks if index not in {t for t, _ in rescued}]
        free_dets = [index for index in free_dets if index not in {d for _, d in rescued}]
        matched_track_indexes = {track_index for track_index, _det in matches}
        for track_index, det_index in matches:
            self._reinit(self.tracks[track_index], detections[det_index], frame)
        # Garde d'identité : une piste coupée rend sa détection, qui ouvre
        # tout de suite une piste pour le visage réellement vu.
        for track_index, det_index in matches:
            if self.tracks[track_index].misses >= self.max_misses:
                free_dets.append(det_index)
                matched_track_indexes.discard(track_index)
        for track_index in sorted(matched_track_indexes):
            self._late_revive(track_index, frame_index)
        for track_index in free_tracks:
            self.tracks[track_index].misses += 1
        self._drop_duplicates(matched_track_indexes, free_tracks)
        self._drop_lost()
        for det_index in free_dets:
            detection = detections[det_index]
            if not self._revive(detection, frame, frame_index):
                self._start(detection, frame, frame_index)
        self._finish(frame_index)
        return list(self.tracks)

    # -- étapes internes ---------------------------------------------------

    def _predict(self, frame: np.ndarray) -> None:
        """Met à jour chaque piste avec son tracker, puis avec Kalman."""
        height, width = frame.shape[:2]
        for track in self.tracks:
            predicted_center = None
            kalman = self._kalmans.get(track.track_id)
            if kalman is not None:
                predicted_center = kalman.predict()
            updated = self._update_handler(track, frame)
            if updated is not None:
                track.bbox = updated
                track.alive = True
                if kalman is not None:
                    kalman.correct(*updated.center)
                continue
            track.alive = False
            if predicted_center is not None:
                # Le tracker a décroché : la boîte suit la trajectoire prévue.
                track.bbox = _box_at(track.bbox, predicted_center).clamp(width, height)

    def _update_handler(self, track: Track, frame: np.ndarray) -> BBox | None:
        """Interroge le tracker OpenCV d'une piste.

        Returns:
            Nouvelle boîte, ou ``None`` si le tracker a échoué.
        """
        handler = self._handlers.get(track.track_id)
        if handler is None:
            return None
        try:
            ok, raw_box = handler.update(self._tracker_view(frame))
        except cv2.error as exc:
            LOGGER.warning(
                "Echec du tracker %s (id=%s) : %s",
                self.tracker_name,
                track.track_id,
                exc,
            )
            return None
        if not ok:
            return None
        height, width = frame.shape[:2]
        updated = BBox(
            x=float(raw_box[0]) / self._scale,
            y=float(raw_box[1]) / self._scale,
            w=float(raw_box[2]) / self._scale,
            h=float(raw_box[3]) / self._scale,
            confidence=track.bbox.confidence,
            label=track.bbox.label,
        ).clamp(width, height)
        if updated.w < self.min_box or updated.h < self.min_box:
            return None
        return updated

    def _rescue(
        self,
        frame: np.ndarray,
        detections: list[BBox],
        free_tracks: list[int],
        free_dets: list[int],
    ) -> list[tuple[int, int]]:
        """Rend une détection à une piste dont le cadre a glissé.

        Sur une vraie webcam, le tracker KCF dérive parfois (mouvement
        rapide, changement de taille) : sa boîte ne recouvre plus assez le
        visage pour passer le seuil d'IoU, et la détection ouvrirait une
        nouvelle piste, donc un nouveau numéro pour la même personne. Une
        piste libre récupère donc une détection libre si les centres sont
        proches (moins de ``rescue_distance`` fois la taille de la boîte) et
        si l'apparence est ressemblante.

        Returns:
            Couples ``(indice de piste, indice de détection)`` récupérés.
        """
        if not (self.rescue_enabled and free_tracks and free_dets):
            return []
        signatures = {index: self._signature(frame, detections[index]) for index in free_dets}
        embeddings: dict[int, np.ndarray | None] = {}
        candidates: list[tuple[float, int, int]] = []
        for track_index in free_tracks:
            track = self.tracks[track_index]
            size = max(track.bbox.w, track.bbox.h, 1.0)
            for det_index in free_dets:
                detection = detections[det_index]
                distance = math.hypot(
                    detection.center[0] - track.bbox.center[0],
                    detection.center[1] - track.bbox.center[1],
                )
                if distance > self.rescue_distance * size:
                    continue
                # Empreinte SFace si la piste en a une (calculée seulement pour
                # les détections proches), sinon la couleur.
                if det_index not in embeddings and self._embeddings.get(track.track_id):
                    embeddings[det_index] = self._embed(frame, detection)
                score, threshold, _kind = self._identity_score(
                    track.track_id, signatures[det_index], embeddings.get(det_index)
                )
                if (self.use_appearance or self.use_embedding) and score < threshold:
                    continue
                candidates.append((score - threshold - distance / size, track_index, det_index))
        rescued: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for _score, track_index, det_index in sorted(candidates, reverse=True):
            if track_index in used_tracks or det_index in used_dets:
                continue
            used_tracks.add(track_index)
            used_dets.add(det_index)
            rescued.append((track_index, det_index))
            LOGGER.info(
                "Piste %s recalee sur sa detection (le cadre avait glisse).",
                self.tracks[track_index].track_id,
            )
        return rescued

    def _similarity_matrix(self, frame: np.ndarray, detections: list[BBox]) -> np.ndarray | None:
        """Ressemblance d'apparence entre chaque piste et chaque détection."""
        if not (self.use_appearance and self.tracks and detections):
            return None
        signatures = [self._signature(frame, box) for box in detections]
        matrix = np.zeros((len(self.tracks), len(detections)), dtype=np.float64)
        for row, track in enumerate(self.tracks):
            reference = self._signatures.get(track.track_id)
            for col, signature in enumerate(signatures):
                matrix[row, col] = appearance_similarity(reference, signature)
        if self.use_embedding and self._crossing(detections):
            # Croisement : plusieurs pistes recouvrent la même détection. La
            # position ne départage plus ; l'empreinte du visage, si.
            embeddings = [self._embed(frame, box) for box in detections]
            for row, track in enumerate(self.tracks):
                gallery = self._embeddings.get(track.track_id)
                if not gallery or self._embedder is None:
                    continue
                for col, embedding in enumerate(embeddings):
                    score = self._gallery_similarity(gallery, [embedding])
                    if score is not None:
                        matrix[row, col] = max(0.0, score)
        return matrix

    def _crossing(self, detections: list[BBox]) -> bool:
        """Vrai si une détection recouvre au moins deux pistes (croisement)."""
        if len(self.tracks) < 2:
            return False
        for detection in detections:
            overlapping = sum(iou(track.bbox, detection) > 0.05 for track in self.tracks)
            if overlapping >= 2:
                return True
        return False

    def _signature(self, frame: np.ndarray, box: BBox) -> np.ndarray | None:
        """Signature d'apparence, si l'option est active."""
        if not (self.use_appearance or self.use_reid):
            return None
        return appearance_histogram(frame, box, self.h_bins, self.s_bins)

    def _reinit(self, track: Track, detection: BBox, frame: np.ndarray) -> None:
        """Recale une piste existante sur une détection, en gardant son ID."""
        if not self._init_handler(track.track_id, detection, frame):
            track.misses += 1
            return
        track.bbox = detection
        track.misses = 0
        track.hits += 1
        track.alive = True
        self._last_seen[track.track_id] = self._frame_index
        kalman = self._kalmans.get(track.track_id)
        if kalman is not None:
            kalman.correct(*detection.center)
        # La signature n'est rafraîchie que sur une détection confirmée :
        # un tracker qui a dérivé sur un autre visage ne la pollue pas.
        self._signatures[track.track_id] = self._signature(frame, detection)
        self._store_embedding(track.track_id, frame, detection)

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
        self._last_seen[track_id] = frame_index
        if self.late_window > 0:
            # Toute nouvelle piste est à l'essai : si elle disparaît avant
            # late_window images, c'est un fragment (mauvaise détection), pas
            # une personne.
            self._tentative[track_id] = frame_index
            track.tentative = True
            self._mergeable[track_id] = frame_index
        else:
            self._confirm(track)
        self._attach_state(track_id, detection, frame)

    def _attach_state(self, track_id: int, detection: BBox, frame: np.ndarray) -> None:
        """Crée le filtre de Kalman et la signature d'une piste."""
        if self.use_kalman:
            cx, cy = detection.center
            self._kalmans[track_id] = KalmanCenter(
                cx, cy, self.process_noise, self.measurement_noise
            )
        self._signatures[track_id] = self._signature(frame, detection)
        self._store_embedding(track_id, frame, detection)

    def _prepare_small(self, frame: np.ndarray) -> None:
        """Prépare la copie réduite de la frame pour les trackers."""
        self._small_source = frame
        width = frame.shape[1]
        if self.max_track_width <= 0 or width <= self.max_track_width:
            self._scale = 1.0
            self._small = None
            return
        self._scale = self.max_track_width / width
        self._small = cv2.resize(
            frame, None, fx=self._scale, fy=self._scale, interpolation=cv2.INTER_AREA
        )

    def _tracker_view(self, frame: np.ndarray) -> np.ndarray:
        """Image donnée aux trackers OpenCV : la copie réduite si elle existe."""
        if frame is not self._small_source:
            self._prepare_small(frame)
        if self._small is not None and self._scale != 1.0:
            return self._small
        return frame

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
        view = self._tracker_view(frame)
        if self._scale != 1.0:
            rect = BBox(
                clamped.x * self._scale,
                clamped.y * self._scale,
                clamped.w * self._scale,
                clamped.h * self._scale,
            ).as_int_tuple()
            if rect[2] < 4 or rect[3] < 4:
                return False
        try:
            handler = create_opencv_tracker(self.tracker_name)
            ok = handler.init(view, rect)
        except (cv2.error, RuntimeError) as exc:
            LOGGER.warning("Initialisation du tracker impossible : %s", exc)
            return False
        if ok is False:
            return False
        self._handlers[track_id] = handler
        return True

    def _drop_duplicates(self, matched_indexes: set[int], free_indexes: list[int]) -> None:
        """Supprime les pistes non associées qui recouvrent une piste confirmée.

        Lorsque deux visages se croisent, le tracker d'une piste peut sauter
        sur l'autre visage : deux pistes suivent alors la même cible. Au
        moment d'une ré-détection, une piste restée sans détection et dont
        l'IoU avec une piste recalée dépasse le seuil est un doublon. Elle
        part en mémoire : si son vrai visage réapparaît, elle sera
        ré-identifiée.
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
                LOGGER.info(
                    "Piste %s retiree : elle suivait le meme visage qu'une autre piste.",
                    track.track_id,
                )
                self.duplicates_removed += 1
                self._forget(track, reason=None, duplicate=True)
                continue
            kept.append(track)
        self.tracks = kept

    def _drop_lost(self) -> None:
        """Retire les pistes dont le compteur d'échecs atteint le maximum."""
        kept: list[Track] = []
        for track in self.tracks:
            if track.misses >= self.max_misses:
                self._forget(track, reason=f"perdue apres {track.misses} echecs consecutifs")
                continue
            kept.append(track)
        self.tracks = kept

    def _forget(self, track: Track, reason: str | None, duplicate: bool = False) -> None:
        """Retire une piste active et la place en mémoire de ré-identification.

        Args:
            track: Piste à retirer.
            reason: Message de journal, ou ``None`` si l'appelant a déjà
                expliqué la suppression.
        """
        track.alive = False
        self.removed_ids.append(track.track_id)
        self.archived.append(track)
        self._handlers.pop(track.track_id, None)
        self._kalmans.pop(track.track_id, None)
        self._mergeable.pop(track.track_id, None)
        if self._tentative.pop(track.track_id, None) is not None:
            # Disparue pendant son essai : pas (encore) une personne. Elle
            # n'est pas comptée, mais reste en mémoire : si ce visage revient,
            # il reprend ce numéro et son essai recommence.
            track.confirmed = False
            track.tentative = False
            LOGGER.info(
                "Piste %s non confirmee : disparue pendant sa periode d'essai.",
                track.track_id,
            )
            reason = None
        if self.use_reid:
            self._memory.append(
                _Memory(
                    track=track,
                    lost_at=self._frame_index,
                    duplicate=duplicate,
                    last_seen=self._last_seen.get(track.track_id, self._frame_index),
                )
            )
        if reason:
            LOGGER.info("Piste %s %s.", track.track_id, reason)

    def _finish(self, frame_index: int) -> None:
        """Enregistre les centres et décide si la prochaine frame doit détecter."""
        for track in self.tracks:
            if track.trajectory and track.trajectory[-1][0] == frame_index:
                continue
            track.append_center(frame_index)
        # Une piste est confirmée quand son visage a été vu late_window images
        # au total (même en plusieurs morceaux réunis par ré-identification).
        for track in self.tracks:
            if track.track_id in self._tentative and len(track.trajectory) > self.late_window:
                del self._tentative[track.track_id]
                self._confirm(track)
        lost = not self.tracks or any(not track.alive for track in self.tracks)
        self._want_detection = lost or bool(self._tentative)
        # Pendant l'essai seulement (rien de perdu) : détection moins pressée.
        self._trial_only = not lost and bool(self._tentative)


def _box_at(box: BBox, center: tuple[float, float]) -> BBox:
    """Déplace une boîte pour que son centre soit ``center``."""
    cx, cy = center
    return BBox(
        x=cx - box.w / 2.0,
        y=cy - box.h / 2.0,
        w=box.w,
        h=box.h,
        confidence=box.confidence,
        label=box.label,
    )
