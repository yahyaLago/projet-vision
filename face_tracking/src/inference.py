"""Inférence : suivi temps réel, trajectoires, CSV, vidéo annotée.

La boucle applique le prétraitement, déclenche le détecteur toutes les
``N`` frames, met à jour ``MultiFaceTracker`` et dessine identifiants,
boîtes et FPS. Les centres sont exportés en CSV et en graphique.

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
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import open_source
from src.detection import create_detector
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


def run_inference(
    config: dict,
    source: str | None = None,
    detector_name: str | None = None,
    tracker_name: str | None = None,
    redetect_every: int | None = None,
    save: bool | None = None,
    display: bool | None = None,
    max_frames: int | None = None,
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

    preprocessor = Preprocessor(config)
    detector = create_detector(det_name, config)
    tracker = MultiFaceTracker(config, tracker_name=trk_name)
    output_dir = ensure_dir(config["paths"]["outputs_dir"])
    stem = f"{det_name}_{trk_name}"

    writer: cv2.VideoWriter | None = None
    video_path = output_dir / f"{stem}.mp4" if do_save else None
    started = time.perf_counter()
    processed = 0
    last_canvas: np.ndarray | None = None
    window = str(config["inference"]["window_name"])

    with open_source(source_name, config, max_frames=limit) as frame_source:
        for item in frame_source:
            if item.image is None or item.image.size == 0:
                raise ValueError(f"Frame vide a l'indice {item.index}.")
            prepared = (
                preprocessor.apply(item.image)
                if config["preprocessing"]["enabled"]
                else item.image
            )
            detections = (
                detector.detect(prepared) if tracker.should_detect(item.index) else None
            )
            active = tracker.step(prepared, item.index, detections)
            canvas = _draw(
                item.image, active, config, _elapsed_fps(started, processed + 1)
            )
            last_canvas = canvas
            if do_save and writer is None and video_path is not None:
                writer = _open_writer(
                    video_path,
                    frame_source.fps,
                    canvas.shape[1],
                    canvas.shape[0],
                    config,
                )
            if writer is not None:
                writer.write(canvas)
            if do_display:
                status = _show(window, canvas)
                if status == "quit":
                    break
                if status == "hidden":
                    do_display = False
            processed += 1

    if writer is not None:
        writer.release()
    if do_display:
        cv2.destroyWindow(window)

    elapsed = max(time.perf_counter() - started, 1e-6)
    exported = list(tracker.archived) + list(tracker.tracks)
    result = InferenceResult(
        frames=processed,
        mean_fps=processed / elapsed,
        tracks_seen=tracker._next_id - 1,
        lost_tracks=len(tracker.removed_ids),
        tracks=exported,
    )
    if do_save and processed > 0:
        result.video_path = video_path
        result.csv_path = _write_csv(output_dir / f"{stem}_trajectories.csv", exported)
        result.plot_path = _plot_trajectories(
            output_dir / f"{stem}_trajectories.png", exported
        )
        if last_canvas is not None:
            overlay = _draw_full_trajectories(last_canvas, exported, config)
            result.overlay_path = output_dir / f"{stem}_overlay.png"
            cv2.imwrite(str(result.overlay_path), overlay)
        LOGGER.info(
            "Inference %s/%s : %.2f FPS, %s pistes, %s perdues.",
            det_name,
            trk_name,
            result.mean_fps,
            result.tracks_seen,
            result.lost_tracks,
        )
    return result


def _elapsed_fps(started: float, frames: int) -> float:
    """FPS moyen depuis le début de la boucle."""
    return frames / max(time.perf_counter() - started, 1e-6)


def _draw(
    frame: np.ndarray, tracks: list[Track], config: dict, fps: float
) -> np.ndarray:
    """Dessine boîtes, identifiants et FPS sur une copie BGR."""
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
        cv2.rectangle(
            canvas, (x_pos, y_pos), (x_pos + width, y_pos + height), color, thickness
        )
        cv2.putText(
            canvas,
            f"ID {track.track_id}",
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
    cv2.putText(
        canvas,
        f"FPS {fps:.1f}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text,
        thickness,
        cv2.LINE_AA,
    )
    return canvas


def _draw_full_trajectories(
    frame: np.ndarray, tracks: list[Track], config: dict
) -> np.ndarray:
    """Redessine l'historique complet des centres sur la dernière frame."""
    return _draw(frame, tracks, config, fps=0.0)


def _show(window: str, canvas: np.ndarray) -> str:
    """Affiche une frame.

    Returns:
        ``ok``, ``hidden`` si la fenêtre est indisponible, ``quit`` si
        l'utilisateur appuie sur ``q``.
    """
    try:
        cv2.imshow(window, canvas)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            LOGGER.info("Arret demande par l'utilisateur.")
            return "quit"
    except cv2.error as exc:
        LOGGER.warning("Affichage desactive : %s", exc)
        return "hidden"
    return "ok"


def _open_writer(
    path: Path, fps: float, width: int, height: int, config: dict
) -> cv2.VideoWriter:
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


def _write_csv(path: Path, tracks: list[Track]) -> Path:
    """Écrit une ligne par centre de trajectoire.

    Raises:
        OSError: Si le fichier n'est pas inscriptible.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["frame", "track_id", "x", "y", "w", "h", "cx", "cy", "confidence"]
        )
        for track in tracks:
            centers = {
                frame_index: (cx, cy) for frame_index, cx, cy in track.trajectory
            }
            for frame_index, x_pos, y_pos, width, height in track.observations:
                cx, cy = centers.get(
                    frame_index, (x_pos + width / 2.0, y_pos + height / 2.0)
                )
                writer.writerow(
                    [
                        frame_index,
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


def _plot_trajectories(path: Path, tracks: list[Track]) -> Path:
    """Trace les centres ``(cx, cy)`` de chaque piste.

    L'axe vertical est inversé pour coïncider avec les coordonnées image.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5))
    for track in tracks:
        if not track.trajectory:
            continue
        xs = [point[1] for point in track.trajectory]
        ys = [point[2] for point in track.trajectory]
        axis.plot(xs, ys, marker="o", markersize=2, label=f"ID {track.track_id}")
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
