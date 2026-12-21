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
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.utils import BBox, Track, iou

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
            raise ValueError(
                f"Similarite de forme {similarity.shape}, attendu {overlap.shape}"
            )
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
        kalman.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        kalman.processNoiseCov = np.eye(4, dtype=np.float32) * float(process_noise)
        kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * float(
            measurement_noise
        )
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


# --------------------------------------------------------------------------
# Gestionnaire multi-pistes
# --------------------------------------------------------------------------


@dataclass
class _Memory:
    """Piste perdue gardée en mémoire pour une ré-identification."""

    track: Track
    lost_at: int
    # Retirée comme doublon : pendant ses dernières images, elle suivait le
    # visage d'une autre piste, pas le sien.
    duplicate: bool = False
    # Dernière image où une DÉTECTION a confirmé la piste. Le tracker KCF ne
    # compte pas : il peut « réussir » en ayant glissé sur le décor.
    last_seen: int = -1


class MultiFaceTracker:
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
        return self._want_detection and waited >= self.min_redetect_gap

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
        signatures = {
            index: self._signature(frame, detections[index]) for index in free_dets
        }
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

    def _similarity_matrix(
        self, frame: np.ndarray, detections: list[BBox]
    ) -> np.ndarray | None:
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

    def _revive(self, detection: BBox, frame: np.ndarray, frame_index: int) -> bool:
        """Rend son ancien identifiant à un visage qui réapparaît.

        Une piste perdue récemment est candidate si son âge, sa distance au
        nouveau visage et sa ressemblance passent les seuils. La plus
        ressemblante l'emporte.

        Returns:
            Vrai si une piste a été ressuscitée.
        """
        if not self.use_reid or not self._memory:
            return False
        self._expire_memory(frame_index)
        if not self._memory:
            return False
        signature = appearance_histogram(frame, detection, self.h_bins, self.s_bins)
        embedding = self._embed(frame, detection)
        if signature is None and embedding is None:
            return False
        height, width = frame.shape[:2]
        diagonal = math.hypot(width, height)
        best: tuple[float, float, _Memory, str] | None = None
        closest: tuple[float, float, float, int, str] | None = None  # pour expliquer un refus
        for entry in self._memory:
            score, threshold, kind = self._identity_score(
                entry.track.track_id, signature, embedding
            )
            last_x, last_y = entry.track.bbox.center
            new_x, new_y = detection.center
            distance = math.hypot(new_x - last_x, new_y - last_y) / diagonal
            threshold = self._ambiguous_threshold(kind, threshold, distance)
            margin = score - threshold
            if closest is None or margin > closest[0] - closest[1]:
                closest = (score, threshold, distance, entry.track.track_id, kind)
            if score < threshold or distance > self.reid_max_distance:
                continue
            # Une personne confirmée passe avant un fragment.
            margin += 0.0 if entry.track.confirmed else -1.0
            if best is None or margin > best[0] - best[1] + (
                0.0 if best[2].track.confirmed else -1.0
            ):
                best = (score, threshold, entry, kind)
        if best is None:
            if closest is not None:
                score, threshold, distance, track_id, kind = closest
                reasons = []
                if score < threshold:
                    reasons.append(f"ressemblance {score:.3f} < {threshold:.3f}")
                if distance > self.reid_max_distance:
                    reasons.append(f"distance {distance:.2f} > {self.reid_max_distance:.2f}")
                LOGGER.info(
                    "Re-identification refusee (plus proche : piste %s, %s %.2f, "
                    "distance %.2f diagonale ; %s) : nouveau numero.",
                    track_id,
                    kind,
                    score,
                    distance,
                    " et ".join(reasons) or "aucune raison",
                )
            return False
        score, _threshold, entry, kind = best
        track = entry.track
        if not self._init_handler(track.track_id, detection, frame):
            return False
        if not track.confirmed and self.late_window > 0:
            # Un fragment qui revient : nouvel essai pour devenir une personne.
            track.confirmed = True
            track.tentative = True
            self._tentative[track.track_id] = frame_index
        self._memory.remove(entry)
        if track in self.archived:
            self.archived.remove(track)
        if track.track_id in self.removed_ids:
            self.removed_ids.remove(track.track_id)
        track.bbox = detection
        track.misses = 0
        track.hits += 1
        track.alive = True
        self._last_seen[track.track_id] = frame_index
        track.append_center(frame_index)
        self.tracks.append(track)
        if embedding is not None:
            # Déjà calculée pour la comparaison : inutile de la refaire.
            self._add_embedding(track.track_id, embedding, detection)
            self._embedded_at[track.track_id] = frame_index
        self._attach_state(track.track_id, detection, frame)
        self.revived += 1
        LOGGER.info(
            "Piste %s re-identifiee apres %s frames (%s %.2f).",
            track.track_id,
            frame_index - entry.lost_at,
            kind,
            score,
        )
        return True

    def _late_revive(self, track_index: int, frame_index: int) -> None:
        """Rattache une piste à l'essai à une ancienne piste qui la reconnaît.

        La première détection d'un visage qui revient est souvent mauvaise
        (de profil, flou, coupé par le bord) : son empreinte ne ressemble pas
        assez à celle en mémoire, et un nouveau numéro est créé. Mesuré sur
        une vraie webcam : cosinus SFace de 0,21 à 0,32 au retour, alors que
        le visage était revenu au même endroit. Une piste née alors qu'un
        visage était en mémoire est donc comparée à nouveau à chaque
        empreinte rafraîchie (à chaque détection pendant son essai, puis
        toutes les ``refresh_every`` images) ; si l'une la reconnaît, la piste
        reprend l'ancien numéro et son historique est fusionné. Garde-fou :
        l'ancienne piste doit avoir disparu **avant** la naissance de la
        nouvelle (deux pistes simultanées sont deux personnes).
        """
        track = self.tracks[track_index]
        born = self._mergeable.get(track.track_id)
        if born is None or not self._memory:
            return
        self._expire_memory(frame_index)
        signature = self._signatures.get(track.track_id)
        embedding = self._embeddings.get(track.track_id)
        diagonal = math.hypot(*self._frame_size) if self._frame_size else 1.0
        best: tuple[float, _Memory, str, float] | None = None
        for entry in self._memory:
            if entry.last_seen >= born and not entry.duplicate:
                # Les deux pistes ont vu chacune un visage en même temps :
                # deux personnes. Une ancienne piste qui ne voyait plus rien
                # (cachée, seul Kalman la prolongeait) ou qui suivait un
                # autre visage (doublon) ne compte pas.
                continue
            score, threshold, kind = self._identity_score(
                entry.track.track_id, signature, embedding
            )
            last_x, last_y = entry.track.bbox.center
            new_x, new_y = track.bbox.center
            distance = math.hypot(new_x - last_x, new_y - last_y) / diagonal
            threshold = self._ambiguous_threshold(kind, threshold, distance)
            if score < threshold:
                continue  # même seuil que la ré-identification ordinaire
            if distance > self.reid_max_distance:
                continue
            margin = score - threshold + (0.0 if entry.track.confirmed else -1.0)
            if best is None or margin > best[3]:
                best = (score, entry, kind, margin)
        if best is None:
            return
        score, entry, kind, _margin = best
        old = entry.track
        self._memory.remove(entry)
        if old in self.archived:
            self.archived.remove(old)
        if old.track_id in self.removed_ids:
            self.removed_ids.remove(old.track_id)
        old.trajectory.extend(track.trajectory)
        old.observations.extend(track.observations)
        old.bbox = track.bbox
        old.hits += track.hits
        old.misses = 0
        old.alive = track.alive
        # Rattachée à une personne confirmée : plus d'essai. Rattachée à un
        # fragment : l'essai continue, depuis la naissance de la jeune piste.
        young_trial = self._tentative.get(track.track_id)
        if old.person_id is not None or young_trial is None:
            self._confirm(old)
        else:
            old.tentative = True
            self._tentative[old.track_id] = young_trial
            old.confirmed = True
        for store in (self._handlers, self._kalmans, self._signatures):
            if track.track_id in store:
                store[old.track_id] = store.pop(track.track_id)
        # Les deux galeries d'empreintes sont réunies (les plus récentes d'abord gardées).
        merged = self._embeddings.get(old.track_id, []) + self._embeddings.pop(track.track_id, [])
        if merged:
            self._embeddings[old.track_id] = merged[-self.gallery_size :]
        self._embedded_at[old.track_id] = frame_index
        self._embedded_at.pop(track.track_id, None)
        self._tentative.pop(track.track_id, None)
        self._mergeable.pop(track.track_id, None)
        self.tracks[track_index] = old
        self.merged += 1
        self.revived += 1
        LOGGER.info(
            "Piste %s rattachee a la piste %s, %s images apres sa creation (%s %.2f).",
            track.track_id,
            old.track_id,
            frame_index - born,
            kind,
            score,
        )

    def _identity_score(
        self,
        track_id: int,
        signature: np.ndarray | None,
        embedding: np.ndarray | None,
    ) -> tuple[float, float, str]:
        """Ressemblance entre une détection et une piste, avec son seuil.

        L'empreinte SFace est utilisée quand la piste et la détection en ont
        une ; sinon, la signature de couleurs.

        Returns:
            ``(score, seuil, nom de la mesure)``.
        """
        gallery = self._embeddings.get(track_id)
        queries = embedding if isinstance(embedding, list) else [embedding]
        if gallery and self._embedder is not None:
            score = self._gallery_similarity(gallery, queries)
            if score is not None:
                return score, self.embedding_min_similarity, "empreinte SFace"
        score = appearance_similarity(self._signatures.get(track_id), signature)
        return score, self.reid_min_similarity, "couleurs"

    def _embed(self, frame: np.ndarray, detection: BBox) -> np.ndarray | None:
        """Empreinte SFace d'une détection, si elle est possible."""
        if not self.use_embedding or detection.landmarks is None:
            return None
        if detection.w < self.embedding_min_face:
            return None  # visage trop petit : empreinte floue, la couleur sert
        if self._embedder is None:
            try:
                from src.face_embedding import FaceEmbedder

                self._embedder = FaceEmbedder(self._config)
            except (RuntimeError, FileNotFoundError, OSError, cv2.error) as exc:
                LOGGER.warning(
                    "Empreinte SFace indisponible (%s) : la couleur sert seule.", exc
                )
                self.use_embedding = False
                return None
        return self._embedder.embed(frame, detection)

    def _store_embedding(self, track_id: int, frame: np.ndarray, detection: BBox) -> None:
        """Rafraîchit l'empreinte d'une piste sur une détection confirmée.

        Une empreinte coûte ~30 ms sur CPU : elle n'est recalculée qu'une fois
        toutes les ``reid.embedding.refresh_every`` images par piste.
        """
        last = self._embedded_at.get(track_id)
        tentative = track_id in self._tentative
        if not tentative and last is not None and self._frame_index - last < self.embedding_refresh:
            return
        embedding = self._embed(frame, detection)
        if embedding is not None:
            self._add_embedding(track_id, embedding, detection)
            self._embedded_at[track_id] = self._frame_index
            self._stitch(track_id)

    def _add_embedding(self, track_id: int, embedding: np.ndarray, detection: BBox) -> None:
        """Ajoute une empreinte à la galerie d'une piste, si l'image est bonne.

        Une seule empreinte de référence ne suffit pas : prise sur une
        mauvaise image (profil, flou), elle fait échouer toutes les
        comparaisons suivantes. La galerie garde les ``gallery_size``
        dernières empreintes de **bonnes** images (détection sûre, visage non
        coupé par le bord) ; une piste sans galerie accepte la première venue.
        """
        gallery = self._embeddings.setdefault(track_id, [])
        if gallery and not self._good_view(detection):
            return
        if self._identity_conflict(track_id, gallery, embedding):
            return  # visage d'un autre : ne pollue pas la galerie
        gallery.append(embedding)
        del gallery[: -self.gallery_size]

    def _stitch(self, track_id: int) -> None:
        """Redonne son ancien numéro à une personne qui revient.

        La ré-identification ordinaire ne compare un visage qui revient qu'à
        sa première détection et pendant son essai ; une personne mal vue à ce
        moment reçoit un nouveau numéro. Ici, chaque fois que la galerie d'une
        personne confirmée s'enrichit, elle est comparée à toutes les autres
        personnes. Deux numéros sont réunis si :

        * leurs morceaux ne se sont jamais vus en même temps (au plus
          ``stitch.max_overlap`` images communes : deux visages simultanés
          sont deux personnes) ;
        * leurs galeries se ressemblent (cosinus >= ``stitch.min_similarity``).

        Le plus petit numéro est gardé, puis le dernier numéro attribué
        prend la place libérée : les numéros restent 1, 2, 3… sans trou.
        """
        if not self.stitch_enabled or self._embedder is None:
            return
        track = next((t for t in self.tracks if t.track_id == track_id), None)
        if track is None or track.person_id is None:
            return
        pieces: dict[int, list[Track]] = {}
        for piece in [*self.tracks, *self.archived]:
            if piece.person_id is not None:
                pieces.setdefault(piece.person_id, []).append(piece)
        mine = pieces.get(track.person_id, [])
        my_frames = {frame for piece in mine for frame, *_ in piece.trajectory}
        my_gallery = [e for piece in mine for e in self._embeddings.get(piece.track_id, [])]
        best: tuple[float, int] | None = None
        for person, others in pieces.items():
            if person == track.person_id or any(piece in self.tracks for piece in others):
                continue  # encore à l'écran en même temps : une autre personne
            frames = {frame for piece in others for frame, *_ in piece.trajectory}
            if len(frames & my_frames) > self.stitch_max_overlap:
                continue
            gallery = [e for piece in others for e in self._embeddings.get(piece.track_id, [])]
            if not gallery:
                continue
            score = self._gallery_similarity(gallery, my_gallery)
            if score is not None and score >= self.stitch_similarity:
                if best is None or score > best[0]:
                    best = (score, person)
        if best is None:
            return
        score, person = best
        keep, drop = sorted((person, track.person_id))
        LOGGER.info(
            "Personne %s reconnue : c'est la personne %s (empreinte %.3f).",
            drop,
            keep,
            score,
        )
        self._renumber(drop, keep)
        last = self._next_person - 1
        if drop != last:
            self._renumber(last, drop)
            LOGGER.info("Personne %s renumerotee %s (numeros sans trou).", last, drop)
        self._next_person -= 1
        self.stitched += 1

    def _renumber(self, old: int, new: int) -> None:
        """Change le numéro de personne de tous les morceaux d'une personne."""
        for piece in [*self.tracks, *self.archived]:
            if piece.person_id == old:
                piece.person_id = new

    def _ambiguous_threshold(self, kind: str, threshold: float, distance: float) -> float:
        """Seuil SFace selon l'endroit où le visage réapparaît.

        Entre ``min_similarity`` (0,363) et ``revive_min_similarity`` (0,40),
        l'empreinte ne départage pas bien deux personnes sur une webcam :
        mesuré, une vraie reconnaissance à 0,37-0,39 (même personne revenue
        au même endroit) et une fausse à 0,37 (une autre personne entrée
        ailleurs). Dans cette zone, la ressemblance n'est acceptée que si le
        visage réapparaît **près** de l'ancien (``ambiguous_max_distance``,
        en fraction de la diagonale).
        """
        if kind != "empreinte SFace" or distance <= self.ambiguous_max_distance:
            return threshold
        return max(threshold, self.revive_min_similarity)

    def _identity_conflict(
        self, track_id: int, gallery: list[np.ndarray], embedding: np.ndarray
    ) -> bool:
        """Vrai si une bonne image montre un autre visage que celui de la piste.

        Un tracker peut glisser d'un visage à un autre (deux personnes
        proches, l'une qui sort pendant que l'autre entre) : la piste suit
        alors quelqu'un d'autre **sous le même numéro**. L'empreinte le voit :
        deux personnes différentes donnent un cosinus proche de 0. Après
        ``conflict_count`` conflits de suite, la piste est coupée (elle
        retourne en mémoire avec sa galerie intacte) et le visage suivi
        recevra son propre numéro à la détection suivante.
        """
        track = next((t for t in self.tracks if t.track_id == track_id), None)
        if (
            self.conflict_count <= 0
            or track is None
            or track.person_id is None
            or len(gallery) < 3
        ):
            return False
        score = self._gallery_similarity(gallery, [embedding])
        if score is None or score >= self.conflict_similarity:
            self._conflicts.pop(track_id, None)
            return False
        count = self._conflicts.get(track_id, 0) + 1
        self._conflicts[track_id] = count
        if count >= self.conflict_count:
            LOGGER.info(
                "Personne %s (piste %s) : le cadre suit un autre visage "
                "(empreinte %.2f < %.2f) : piste coupee.",
                track.person_id,
                track_id,
                score,
                self.conflict_similarity,
            )
            track.misses = self.max_misses
            track.alive = False
            self._conflicts.pop(track_id, None)
            self.identity_splits += 1
        return True

    def _good_view(self, detection: BBox) -> bool:
        """Vrai si la détection est sûre et que le visage n'est pas coupé."""
        if detection.confidence < self.gallery_min_score:
            return False
        if self._frame_size is None:
            return True
        width, height = self._frame_size
        border = 2.0
        return (
            detection.x > border
            and detection.y > border
            and detection.x + detection.w < width - border
            and detection.y + detection.h < height - border
        )

    def _gallery_similarity(
        self, gallery: list[np.ndarray], queries: list[np.ndarray | None]
    ) -> float | None:
        """Meilleur cosinus entre une galerie et des empreintes à comparer."""
        if self._embedder is None:
            return None
        scores = [
            self._embedder.similarity(reference, query)
            for reference in gallery
            for query in queries
            if query is not None
        ]
        scores = [score for score in scores if score is not None]
        return max(scores) if scores else None

    def _expire_memory(self, frame_index: int) -> None:
        """Oublie les pistes perdues depuis trop longtemps.

        Une piste qui a une empreinte SFace est gardée plus longtemps
        (``reid.embedding.max_age``) : l'empreinte reconnaît le visage lui-même,
        le risque de la donner à quelqu'un d'autre reste faible.
        """
        self._memory = [
            entry
            for entry in self._memory
            if frame_index - entry.lost_at <= self._max_age(entry.track.track_id)
        ]

    def _max_age(self, track_id: int) -> int:
        """Durée de mémoire d'une piste perdue, en images."""
        if self.use_embedding and track_id in self._embeddings:
            return max(self.reid_max_age, self.embedding_max_age)
        return self.reid_max_age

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

    def _drop_duplicates(
        self, matched_indexes: set[int], free_indexes: list[int]
    ) -> None:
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
            if any(
                iou(self.tracks[index].bbox, box) >= self.iou_threshold
                for box in confirmed
            )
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
                self._forget(
                    track, reason=f"perdue apres {track.misses} echecs consecutifs"
                )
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
        self._want_detection = (
            not self.tracks
            or any(not track.alive for track in self.tracks)
            or bool(self._tentative)
        )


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
