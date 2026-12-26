"""Inférence : suivi temps réel, trajectoires, CSV, vidéo annotée.

La boucle applique le prétraitement, déclenche le détecteur toutes les
``N`` frames (ou plus tôt en mode adaptatif), met à jour ``MultiFaceTracker``
et dessine identifiants, boîtes, FPS et nombre de personnes. Les centres sont
exportés en CSV et en graphique, et un résumé par personne (première et
dernière apparition, durée) est écrit dans ``<stem>_people.csv``.

Le temps passé dans chaque étape (prétraitement, détection, suivi, dessin,
affichage, écriture vidéo) est mesuré et journalisé à la fin. La première
frame est chronométrée à part : elle inclut le chargement des modèles et
l'initialisation d'OpenCV, et explique qu'un passage très court paraisse lent.

Example:
    >>> from src.inference import run_inference
    >>> from src.utils import load_config
    >>> result = run_inference(load_config(), source="synthetic", display=False, max_frames=5)
    >>> result.frames
    5
"""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import heatmap, privacy
from src.data_loader import IMAGE_EXTENSIONS, open_source
from src.detection import create_detector
from src.diagnostics import MissDiagnosis
from src.line_counter import LineCounter
from src.preprocessing import Preprocessor
from src.tracking import MultiFaceTracker
from src.utils import Track, ensure_dir

LOGGER = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Produits d'un passage d'inférence.

    Attributes:
        frames: Nombre de frames traitées.
        mean_fps: Cadence moyenne mesurée sur la boucle complète.
        tracks_seen: Nombre d'identifiants créés.
        lost_tracks: Nombre de pistes supprimées.
        video_path: Vidéo annotée, si l'export est actif.
        csv_path: Trajectoires CSV.
        plot_path: Graphique matplotlib des centres.
        overlay_path: Dernière frame avec les trajectoires.
        tracks: Pistes encore actives à la fin, trajectoires comprises.
        people_count: Personnes distinctes vues au moins ``count_min_frames``
            frames.
        revived: Ré-identifications réussies (visage qui retrouve son ID).
        duplicates_removed: Pistes supprimées parce qu'elles suivaient le
            même visage qu'une autre.
        stage_ms: Temps moyen par frame de chaque étape, en millisecondes.
        first_frame_ms: Durée de la toute première frame (démarrage à froid).
        people_path: CSV de résumé par personne.
        no_face_summary: Bilan des détections sans visage, s'il y en a.
        diagnostics: Diagnostics écrits pendant les séries sans visage.
    """

    frames: int
    mean_fps: float
    tracks_seen: int
    lost_tracks: int
    video_path: Path | None = None
    csv_path: Path | None = None
    plot_path: Path | None = None
    overlay_path: Path | None = None
    tracks: list[Track] = field(default_factory=list)
    people_count: int = 0
    revived: int = 0
    duplicates_removed: int = 0
    stage_ms: dict[str, float] = field(default_factory=dict)
    first_frame_ms: float = 0.0
    people_path: Path | None = None
    no_face_summary: str | None = None
    diagnostics: list[str] = field(default_factory=list)


def run_inference(
    config: dict,
    source: str | None = None,
    detector_name: str | None = None,
    tracker_name: str | None = None,
    redetect_every: int | None = None,
    save: bool | None = None,
    display: bool | None = None,
    max_frames: int | None = None,
    on_frame: Callable[[int, list[Track]], None] | None = None,
) -> InferenceResult:
    """Exécute le pipeline complet sur une source.

    Args:
        config: Configuration complète. Les arguments explicites l'emportent.
        source: Webcam, vidéo, dossier ou ``synthetic``.
        detector_name: ``haar`` ou ``dnn``.
        tracker_name: ``kcf`` ou ``csrt``.
        redetect_every: Période de ré-détection, en frames.
        save: Écrit la vidéo, le CSV et les figures.
        display: Ouvre une fenêtre OpenCV. ``q`` interrompt.
        max_frames: Limite. 0 ou ``None`` suit la configuration.
        on_frame: Appelée à chaque image avec ``(indice, pistes actives)`` ;
            sert à l'évaluation sur vérité terrain (``scripts/evaluate_real.py``).

    Returns:
        Chemins et statistiques du passage.

    Raises:
        FileNotFoundError: Source ou poids introuvables.
        ValueError: Frame vide ou détecteur inconnu.
        RuntimeError: Tracker contrib absent.
    """
    source_name = source or str(config["inference"]["source"])
    det_name = (detector_name or str(config["inference"]["detector"])).lower()
    trk_name = (tracker_name or str(config["tracking"]["tracker"])).lower()
    do_save = config["inference"]["save"] if save is None else save
    do_display = config["inference"]["display"] if display is None else display
    limit = int(config["inference"]["max_frames"] if max_frames is None else max_frames)

    if redetect_every is not None:
        config = {
            **config,
            "tracking": {**config["tracking"], "redetect_every": redetect_every},
        }

    if _is_still_source(source_name):
        # Photo(s) : une seule image par scène. La période d'essai (late_window
        # images avant de recevoir un numéro) et le minimum de count_min_frames
        # images ne peuvent jamais être atteints : chaque visage détecté est
        # donc numéroté et compté tout de suite.
        LOGGER.info("Source photo : chaque visage detecte est compte directement.")
        config = {
            **config,
            "tracking": {
                **config["tracking"],
                "reid": {**config["tracking"].get("reid", {}), "late_window": 0},
            },
            "inference": {**config["inference"], "count_min_frames": 1},
        }

    preprocessor = Preprocessor(config)
    detector = create_detector(det_name, config)
    tracker = MultiFaceTracker(config, tracker_name=trk_name)
    output_dir = ensure_dir(config["paths"]["outputs_dir"])
    stem = f"{det_name}_{trk_name}"

    writer: cv2.VideoWriter | None = None
    raw_writer: cv2.VideoWriter | None = None
    video_path = output_dir / f"{stem}.mp4" if do_save else None
    blur = bool(config["inference"].get("blur_faces", False))
    # Images brutes : jamais quand les visages doivent être floutés.
    record_raw = (
        do_save
        and str(source_name).isdigit()
        and bool(config["inference"].get("record_raw", False))
        and not blur
    )
    line_settings = config.get("counting_line") or {}
    counter: LineCounter | None = None
    started = time.perf_counter()
    first_clock: float | None = None
    processed = 0
    last_canvas: np.ndarray | None = None
    background: np.ndarray | None = None  # première image brute : fond des zones chaudes
    window = str(config["inference"]["window_name"])
    min_frames = int(config["inference"].get("count_min_frames", 1))
    min_face = int(config["detection"].get("min_face_width", 0) or 0)
    # Instant de chaque image, en secondes : horloge réelle pour une webcam,
    # position dans la vidéo sinon (indépendante de la vitesse de calcul).
    live = str(source_name).isdigit()
    frame_times: dict[int, float] = {}
    timer = _StageTimer()
    first_frame_ms = 0.0
    detections_run = 0
    diagnosis = MissDiagnosis(config, threshold=_detector_threshold(det_name, config))

    with open_source(source_name, config, max_frames=limit) as frame_source:
        try:
            for item in frame_source:
                frame_started = time.perf_counter()
                if record_raw:
                    if raw_writer is None:
                        raw_path = output_dir / f"{stem}_brut.avi"
                        height, width = item.image.shape[:2]
                        raw_writer = cv2.VideoWriter(
                            str(raw_path),
                            cv2.VideoWriter_fourcc(*"MJPG"),
                            max(frame_source.fps, 1.0),
                            (width, height),
                        )
                        LOGGER.info("Enregistrement brut : %s", raw_path)
                    raw_writer.write(item.image)
                if item.image is None or item.image.size == 0:
                    raise ValueError(f"Frame vide a l'indice {item.index}.")
                with timer("pretraitement"):
                    prepared = (
                        preprocessor.apply(item.image)
                        if config["preprocessing"]["enabled"]
                        else item.image
                    )
                detections = None
                if tracker.should_detect(item.index):
                    with timer("detection"):
                        detections = detector.detect(prepared)
                    if min_face > 0:
                        detections = [box for box in detections if box.w >= min_face]
                    detections_run += 1
                    diagnosis.observe(
                        prepared,
                        detections,
                        item.index,
                        best_rejected=getattr(detector, "best_rejected", None),
                    )
                with timer("suivi"):
                    active = tracker.step(prepared, item.index, detections)
                if on_frame is not None:
                    on_frame(item.index, active)
                if live:
                    # Horloge réelle, comptée depuis la première image reçue : la
                    # webcam met plusieurs secondes à s'ouvrir, qui ne sont pas
                    # du temps de présence.
                    now = time.perf_counter()
                    first_clock = now if first_clock is None else first_clock
                    frame_times[item.index] = now - first_clock
                else:
                    frame_times[item.index] = item.index / max(float(frame_source.fps or 0.0), 1.0)
                if line_settings.get("enabled") and counter is None:
                    counter = LineCounter(line_settings, item.image.shape[1], item.image.shape[0])
                if counter is not None:
                    counter.update(active, item.index)
                with timer("dessin"):
                    people = count_people(list(tracker.archived) + list(tracker.tracks), min_frames)
                    # Floutage : sur l'image enregistrée seulement, le calcul
                    # (détection, empreinte) a déjà été fait sur l'image nette.
                    shown = (
                        privacy.blur_faces(item.image, [t.bbox.as_int_tuple() for t in active])
                        if blur
                        else item.image
                    )
                    canvas = _draw(
                        shown,
                        active,
                        config,
                        _elapsed_fps(started, processed + 1),
                        people=people,
                    )
                    if counter is not None:
                        counter.draw(canvas)
                last_canvas = canvas
                if background is None:
                    background = shown.copy()
                if do_save and writer is None and video_path is not None:
                    writer = _open_writer(
                        video_path,
                        frame_source.fps,
                        canvas.shape[1],
                        canvas.shape[0],
                        config,
                    )
                if writer is not None:
                    with timer("ecriture_video"):
                        writer.write(canvas)
                if do_display:
                    with timer("affichage"):
                        status = _show(window, canvas)
                    if status == "quit":
                        break
                    if status == "hidden":
                        do_display = False
                if processed == 0:
                    first_frame_ms = (time.perf_counter() - frame_started) * 1000.0
                processed += 1
        except KeyboardInterrupt:
            # Ctrl+C : on s'arrête proprement, les résultats sont quand même écrits.
            LOGGER.info("Arret par Ctrl+C : ecriture des resultats.")

    if raw_writer is not None:
        raw_writer.release()
    if writer is not None:
        writer.release()
    if do_display:
        cv2.destroyWindow(window)

    elapsed = max(time.perf_counter() - started, 1e-6)
    exported = sorted(list(tracker.archived) + list(tracker.tracks), key=lambda t: t.track_id)
    result = InferenceResult(
        frames=processed,
        mean_fps=processed / elapsed,
        tracks_seen=tracker.ids_created,
        lost_tracks=len(tracker.removed_ids),
        tracks=exported,
        people_count=count_people(exported, min_frames),
        revived=tracker.revived,
        duplicates_removed=tracker.duplicates_removed,
        stage_ms=timer.mean_ms(processed),
        first_frame_ms=first_frame_ms,
    )
    _log_timings(result, detections_run)
    result.no_face_summary = diagnosis.summary()
    result.diagnostics = list(diagnosis.reports)
    if result.no_face_summary:
        LOGGER.info(result.no_face_summary)
    if do_save and processed > 0:
        result.video_path = video_path
        result.csv_path = _write_csv(
            output_dir / f"{stem}_trajectories.csv", exported, frame_times
        )
        result.plot_path = _plot_trajectories(output_dir / f"{stem}_trajectories.png", exported)
        result.people_path = _write_people(
            output_dir / f"{stem}_people.csv", exported, min_frames, frame_times
        )
        if last_canvas is not None:
            overlay = _draw_full_trajectories(last_canvas, exported, config)
            result.overlay_path = output_dir / f"{stem}_overlay.png"
            cv2.imwrite(str(result.overlay_path), overlay)
        if counter is not None:
            counter.save(output_dir / f"{stem}_passages.csv", frame_times)
            entries, exits = counter.counts()
            LOGGER.info("Passages de la ligne : %s entree(s), %s sortie(s).", entries, exits)
        if background is not None:
            heatmap.save(
                background,
                exported,
                output_dir / f"{stem}_heatmap.png",
                output_dir / f"{stem}_zones.csv",
            )
    LOGGER.info(
        "Inference %s/%s : %.2f FPS, %s personne(s), %s ID crees, "
        "%s re-identification(s), %s doublon(s) retire(s).",
        det_name,
        trk_name,
        result.mean_fps,
        result.people_count,
        result.tracks_seen,
        result.revived,
        result.duplicates_removed,
    )
    return result


def _detector_threshold(name: str, config: dict) -> float | None:
    """Seuil de score du détecteur, cité dans les conseils de diagnostic."""
    detection = config.get("detection", {})
    if name == "dnn":
        value = detection.get("confidence_threshold")
    else:
        value = (detection.get(name) or {}).get("score_threshold")
    return float(value) if value is not None else None


class _StageTimer:
    """Cumule le temps passé dans chaque étape de la boucle."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        """Chronomètre le bloc ``with`` et l'ajoute au total de ``name``."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.totals[name] = self.totals.get(name, 0.0) + (time.perf_counter() - started)

    def mean_ms(self, frames: int) -> dict[str, float]:
        """Temps moyen par frame de chaque étape, en millisecondes."""
        if frames <= 0:
            return {}
        return {name: total * 1000.0 / frames for name, total in self.totals.items()}


def _log_timings(result: InferenceResult, detections_run: int) -> None:
    """Journalise la répartition du temps de calcul."""
    if not result.stage_ms:
        return
    details = ", ".join(f"{name} {value:.1f} ms" for name, value in sorted(result.stage_ms.items()))
    LOGGER.info(
        "Temps moyen par frame : %s. Premiere frame : %.0f ms (demarrage a froid). "
        "Detections lancees : %s/%s frames.",
        details,
        result.first_frame_ms,
        detections_run,
        result.frames,
    )


def _is_still_source(source: str) -> bool:
    """Vrai pour une photo ou un dossier de photos (pas une vidéo ni une webcam)."""
    if str(source).isdigit() or str(source) == "synthetic":
        return False
    path = Path(source)
    return path.is_dir() or path.suffix.lower() in IMAGE_EXTENSIONS


def count_people(tracks: list[Track], min_frames: int = 1) -> int:
    """Compte les personnes distinctes.

    Une piste = un identifiant = une personne, à condition d'avoir été vue
    assez longtemps (une fausse détection isolée ne compte pas) et d'avoir
    été confirmée : une piste encore à l'essai (« ID ? », moins de
    ``late_window`` images) ou disparue pendant son essai (fragment) ne
    compte pas.

    Args:
        tracks: Pistes actives et archivées (sans doublon d'objet).
        min_frames: Nombre minimal de frames observées.

    Returns:
        Nombre d'identifiants distincts vus au moins ``min_frames`` frames.
    """
    seen = {
        track.person_id
        for track in tracks
        if track.person_id is not None
        and track.confirmed
        and not track.tentative
        and len(track.trajectory) >= max(1, min_frames)
    }
    return len(seen)


def _elapsed_fps(started: float, frames: int) -> float:
    """FPS moyen depuis le début de la boucle."""
    return frames / max(time.perf_counter() - started, 1e-6)


def _draw(
    frame: np.ndarray,
    tracks: list[Track],
    config: dict,
    fps: float,
    people: int | None = None,
) -> np.ndarray:
    """Dessine boîtes, identifiants, FPS et nombre de personnes sur une copie BGR.

    Une piste dont le tracker a décroché (position estimée par Kalman) est
    dessinée en pointillés pour la distinguer d'une piste suivie.
    """
    canvas = frame.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    view = config["inference"]
    color = tuple(int(channel) for channel in view["box_color_bgr"])
    text = tuple(int(channel) for channel in view["text_color_bgr"])
    trail = tuple(int(channel) for channel in view["trajectory_color_bgr"])
    scale = float(view["font_scale"])
    thickness = int(view["thickness"])
    history = int(view["trajectory_history"])
    for track in tracks:
        x_pos, y_pos, width, height = track.bbox.as_int_tuple()
        # Visage encore à l'essai (pas de numéro) : cadre orange « Nouveau... »,
        # plus clair qu'un « ID ? » qui ressemble à une erreur.
        pending = track.person_id is None
        box = (0, 165, 255) if pending else color
        if track.alive:
            cv2.rectangle(
                canvas,
                (x_pos, y_pos),
                (x_pos + width, y_pos + height),
                box,
                thickness,
            )
        else:
            _dashed_rectangle(canvas, (x_pos, y_pos), (x_pos + width, y_pos + height), box)
        cv2.putText(
            canvas,
            "Nouveau..." if pending else f"ID {track.label}",
            (x_pos, max(16, y_pos - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            text,
            thickness,
            cv2.LINE_AA,
        )
        points = track.trajectory[-history:]
        for start, end in zip(points, points[1:], strict=False):
            p1 = (int(round(start[1])), int(round(start[2])))
            p2 = (int(round(end[1])), int(round(end[2])))
            cv2.line(canvas, p1, p2, trail, max(1, thickness - 1))
    parts = [f"FPS {fps:.1f}"] if fps >= 0.05 else []
    if people is not None:
        on_screen = sum(1 for track in tracks if track.alive)
        parts += [f"A l'ecran {on_screen}", f"Personnes vues {people}"]
    # Une ligne si elle tient dans l'image, sinon une ligne par information.
    font = cv2.FONT_HERSHEY_SIMPLEX
    one_line = "  |  ".join(parts)
    (width, height), _ = cv2.getTextSize(one_line, font, scale, thickness)
    lines = [one_line] if width + 16 <= canvas.shape[1] else parts
    for row, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (8, 22 + row * (height + 8)),
            font,
            scale,
            text,
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def _dashed_rectangle(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, ...],
    dash: int = 6,
) -> None:
    """Dessine un rectangle en pointillés (piste estimée, non observée)."""
    x1, y1 = top_left
    x2, y2 = bottom_right
    for start in range(x1, x2, dash * 2):
        end = min(start + dash, x2)
        cv2.line(canvas, (start, y1), (end, y1), color, 1)
        cv2.line(canvas, (start, y2), (end, y2), color, 1)
    for start in range(y1, y2, dash * 2):
        end = min(start + dash, y2)
        cv2.line(canvas, (x1, start), (x1, end), color, 1)
        cv2.line(canvas, (x2, start), (x2, end), color, 1)


def _draw_full_trajectories(frame: np.ndarray, tracks: list[Track], config: dict) -> np.ndarray:
    """Redessine l'historique complet des centres sur la dernière frame."""
    return _draw(frame, tracks, config, fps=0.0)


def _show(window: str, canvas: np.ndarray) -> str:
    """Affiche une frame.

    Returns:
        ``ok``, ``hidden`` si la fenêtre est indisponible, ``quit`` si
        l'utilisateur appuie sur ``q`` ou Échap, ou ferme la fenêtre.
    """
    try:
        cv2.imshow(window, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # q ou Échap
            LOGGER.info("Arret demande par l'utilisateur.")
            return "quit"
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            LOGGER.info("Fenetre fermee : arret.")
            return "quit"
    except cv2.error as exc:
        LOGGER.warning("Affichage desactive : %s", exc)
        return "hidden"
    return "ok"


def _open_writer(path: Path, fps: float, width: int, height: int, config: dict) -> cv2.VideoWriter:
    """Ouvre un ``VideoWriter`` MP4.

    Raises:
        RuntimeError: Si OpenCV refuse le codec ou le chemin.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*str(config["inference"]["fourcc"]))
    writer = cv2.VideoWriter(str(path), fourcc, max(fps, 1.0), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Export video impossible : {path}")
    return writer


def _write_csv(
    path: Path, tracks: list[Track], frame_times: dict[int, float] | None = None
) -> Path:
    """Écrit une ligne par centre de trajectoire (``time_s`` : instant en secondes).

    Raises:
        OSError: Si le fichier n'est pas inscriptible.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "time_s",
                "person_id",
                "track_id",
                "x",
                "y",
                "w",
                "h",
                "cx",
                "cy",
                "confidence",
            ]
        )
        times = frame_times or {}
        for track in tracks:
            centers = {frame_index: (cx, cy) for frame_index, cx, cy in track.trajectory}
            for frame_index, x_pos, y_pos, width, height in track.observations:
                cx, cy = centers.get(frame_index, (x_pos + width / 2.0, y_pos + height / 2.0))
                writer.writerow(
                    [
                        frame_index,
                        f"{times[frame_index]:.2f}" if frame_index in times else "",
                        "" if track.person_id is None else track.person_id,
                        track.track_id,
                        f"{x_pos:.2f}",
                        f"{y_pos:.2f}",
                        f"{width:.2f}",
                        f"{height:.2f}",
                        f"{cx:.2f}",
                        f"{cy:.2f}",
                        f"{track.bbox.confidence:.4f}",
                    ]
                )
    LOGGER.info("Trajectoires CSV : %s", path)
    return path


def _write_people(
    path: Path,
    tracks: list[Track],
    min_frames: int,
    frame_times: dict[int, float] | None = None,
) -> Path:
    """Écrit une ligne par personne : apparition, disparition, durée.

    Colonnes : ``person_id, track_id, first_frame, last_frame, frames_seen,
    first_s, last_s, presence_s, counted`` (``person_id`` vide pour un
    fragment, ``track_id`` = numéro interne ; ``presence_s`` = durée entre
    apparition et disparition de ce morceau, en secondes).
    ``counted`` vaut 1 si la piste entre dans le comptage des personnes.

    Raises:
        OSError: Si le fichier n'est pas inscriptible.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "person_id",
                "track_id",
                "first_frame",
                "last_frame",
                "frames_seen",
                "first_s",
                "last_s",
                "presence_s",
                "counted",
            ]
        )
        times = frame_times or {}
        # Les personnes d'abord, dans l'ordre de leur numéro ; puis les
        # fragments (sans numéro de personne), pour le diagnostic.
        ordered = sorted(
            tracks, key=lambda item: (item.person_id is None, item.person_id or 0, item.track_id)
        )
        for track in ordered:
            if not track.trajectory:
                continue
            frames = [point[0] for point in track.trajectory]
            seen = len(track.trajectory)
            first_s = times.get(min(frames))
            last_s = times.get(max(frames))
            presence = (
                f"{last_s - first_s:.1f}" if first_s is not None and last_s is not None else ""
            )
            writer.writerow(
                [
                    "" if track.person_id is None else track.person_id,
                    track.track_id,
                    min(frames),
                    max(frames),
                    seen,
                    "" if first_s is None else f"{first_s:.1f}",
                    "" if last_s is None else f"{last_s:.1f}",
                    presence,
                    int(
                        track.person_id is not None
                        and track.confirmed
                        and not track.tentative
                        and seen >= max(1, min_frames)
                    ),
                ]
            )
    LOGGER.info("Resume par personne : %s", path)
    return path


def _plot_trajectories(path: Path, tracks: list[Track]) -> Path:
    """Trace les centres ``(cx, cy)`` de chaque piste.

    L'axe vertical est inversé pour coïncider avec les coordonnées image.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5))
    for track in tracks:
        if not track.trajectory or track.person_id is None:
            continue  # fragments non tracés
        xs = [point[1] for point in track.trajectory]
        ys = [point[2] for point in track.trajectory]
        axis.plot(xs, ys, marker="o", markersize=2, label=f"ID {track.person_id}")
    axis.set_title("Trajectoires des centres")
    axis.set_xlabel("cx (px)")
    axis.set_ylabel("cy (px)")
    axis.invert_yaxis()
    if tracks:
        axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    LOGGER.info("Graphique des trajectoires : %s", path)
    return path
