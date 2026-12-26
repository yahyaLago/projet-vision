"""Évaluation détection, suivi, performance et ablation d'éclairage.

Les métriques de détection (précision, rappel, F1, IoU moyen) utilisent
un appariement hongrois au seuil d'IoU demandé. Le suivi est mesuré par
le taux de frames dont l'IoU dépasse 0.5, les changements d'identifiant
et les pistes supprimées. Une colonne « oracle » isole KCF et CSRT en
leur donnant la vérité terrain comme détections.

Example:
    >>> from src.evaluation import score_frame
    >>> from src.utils import BBox
    >>> score = score_frame([BBox(0, 0, 10, 10)], [BBox(0, 0, 10, 10)], 0.5)
    >>> score["f1"]
    1.0
"""

from __future__ import annotations

import copy
import csv
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import FrameItem, build_synthetic_sequence, load_image_directory
from src.detection import create_detector
from src.preprocessing import Preprocessor
from src.tracking import MultiFaceTracker, associate_tracks
from src.utils import BBox, ensure_dir, iou, resolve_path

LOGGER = logging.getLogger(__name__)


def score_frame(
    predictions: list[BBox],
    ground_truth: list[BBox],
    iou_threshold: float,
) -> dict[str, float]:
    """Score une frame : précision, rappel, F1 et IoU moyen des appariements.

    Args:
        predictions: Boîtes prédites.
        ground_truth: Boîtes de référence.
        iou_threshold: Seuil d'un vrai positif.

    Returns:
        Dictionnaire ``tp``, ``fp``, ``fn``, ``precision``, ``recall``,
        ``f1`` et ``mean_iou``.

    Raises:
        ValueError: Si le seuil est hors de [0, 1].
    """
    matches, free_preds, free_gt = associate_tracks(predictions, ground_truth, iou_threshold)
    tp = len(matches)
    fp = len(free_preds)
    fn = len(free_gt)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean = 0.0
    if matches:
        mean = sum(iou(predictions[i], ground_truth[j]) for i, j in matches) / len(matches)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean,
    }


def accumulate_detection(
    frames: list[tuple[list[BBox], list[BBox]]],
    iou_threshold: float,
) -> dict[str, float]:
    """Agrège le score de détection sur une séquence.

    Args:
        frames: Couples (prédictions, vérité) par frame.
        iou_threshold: Seuil d'un vrai positif.

    Returns:
        Mêmes clés que ``score_frame``, sommées puis réduites.
    """
    tp = fp = fn = 0.0
    iou_sum = 0.0
    for predictions, ground_truth in frames:
        frame_score = score_frame(predictions, ground_truth, iou_threshold)
        tp += frame_score["tp"]
        fp += frame_score["fp"]
        fn += frame_score["fn"]
        iou_sum += frame_score["mean_iou"] * frame_score["tp"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": (iou_sum / tp) if tp else 0.0,
    }


def score_tracking(
    predicted: list[list[BBox]],
    ground_truth: list[list[BBox]],
    iou_threshold: float,
    lost_tracks: int,
) -> dict[str, float]:
    """Mesure le succès du suivi, les changements d'ID et les pistes perdues.

    Un changement d'ID est compté lorsqu'un même objet de vérité terrain
    (champ ``label``) est associé à un ``label`` de prédiction différent
    de celui de sa dernière association. Une prédiction ``"?"`` (piste à
    l'essai, sans numéro) compte pour le succès mais pas comme changement.

    Args:
        predicted: Boîtes suivies par frame. ``label`` = identifiant de piste.
        ground_truth: Vérité par frame. ``label`` = identité stable.
        iou_threshold: Seuil de succès.
        lost_tracks: Nombre de pistes supprimées par le tracker.

    Returns:
        ``success_rate``, ``id_switches``, ``lost_tracks``, ``gt_instances``.
    """
    previous: dict[str, str] = {}
    switches = 0
    hits = 0
    total = 0
    for preds, gts in zip(predicted, ground_truth, strict=True):
        total += len(gts)
        matches, _free_p, _free_g = associate_tracks(preds, gts, iou_threshold)
        for pred_index, gt_index in matches:
            hits += 1
            gt_id = gts[gt_index].label
            pred_id = preds[pred_index].label
            if pred_id == "?":
                continue  # piste à l'essai : pas encore de numéro affiché
            if gt_id in previous and previous[gt_id] != pred_id:
                switches += 1
            previous[gt_id] = pred_id
    return {
        "success_rate": (hits / total) if total else 0.0,
        "id_switches": float(switches),
        "lost_tracks": float(lost_tracks),
        "gt_instances": float(total),
    }


def run_evaluation(config: dict) -> dict[str, Path]:
    """Lance le banc d'essai et écrit CSV + graphiques.

    Args:
        config: Configuration complète.

    Returns:
        Chemins des fichiers produits, indexés par un nom court.

    Raises:
        ValueError: Si aucune combinaison détecteur/tracker n'est configurée.
    """
    combinations = config["evaluation"]["combinations"]
    if not combinations:
        raise ValueError("Aucune combinaison dans evaluation.combinations.")
    output_dir = ensure_dir(Path(config["paths"]["outputs_dir"]) / "evaluation")
    sequence = build_synthetic_sequence(config)
    iou_threshold = float(config["evaluation"]["iou_success"])
    rows: list[dict[str, float | str]] = []
    oracle_cache: dict[str, dict[str, float]] = {}

    for combo in combinations:
        detector_name = str(combo["detector"])
        tracker_name = str(combo["tracker"])
        LOGGER.info("Evaluation %s + %s", detector_name, tracker_name)
        if tracker_name not in oracle_cache:
            oracle_cache[tracker_name] = _oracle_tracking(
                sequence, config, tracker_name, iou_threshold
            )
        try:
            row = _evaluate_combo(sequence, config, detector_name, tracker_name, iou_threshold)
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            LOGGER.error("Combinaison %s+%s ignoree : %s", detector_name, tracker_name, exc)
            row = _empty_row(detector_name, tracker_name, str(exc))
        row.update({f"oracle_{key}": value for key, value in oracle_cache[tracker_name].items()})
        rows.append(row)

    ablation_rows = _ablation(sequence, config, iou_threshold)
    annotated_rows = _evaluate_annotated_dir(config, iou_threshold)
    benchmark_path = output_dir / "benchmark.csv"
    brighten_path = output_dir / "ablation_brighten.csv"
    _write_rows(brighten_path, _brighten_ablation(sequence, config, iou_threshold))
    ablation_path = output_dir / "ablation.csv"
    _write_rows(benchmark_path, rows + annotated_rows)
    _write_rows(ablation_path, ablation_rows)
    plots = {
        "benchmark": benchmark_path,
        "ablation": ablation_path,
        "ablation_brighten": brighten_path,
        "fps": _bar(output_dir / "fps_combinations.png", rows, "pipeline_fps", "FPS du pipeline"),
        "f1": _bar(output_dir / "f1_combinations.png", rows, "f1", "F1 detection"),
        "oracle": _bar(
            output_dir / "oracle_success.png",
            rows,
            "oracle_success_rate",
            "Taux de succes du suivi (detections oracle)",
        ),
        "ablation_plot": _grouped_ablation(output_dir / "ablation_f1.png", ablation_rows),
    }
    LOGGER.info("Evaluation terminee : %s", output_dir)
    return plots


def _evaluate_combo(
    sequence: list[FrameItem],
    config: dict,
    detector_name: str,
    tracker_name: str,
    iou_threshold: float,
) -> dict[str, float | str]:
    """Mesure détection, suivi et temps pour une combinaison."""
    local = copy.deepcopy(config)
    local["tracking"]["tracker"] = tracker_name
    preprocessor = Preprocessor(local)
    detector = create_detector(detector_name, local)
    tracker = MultiFaceTracker(local, tracker_name=tracker_name)
    paired: list[tuple[list[BBox], list[BBox]]] = []
    predicted_tracks: list[list[BBox]] = []
    ground_truth: list[list[BBox]] = []
    preprocess_s = detect_s = track_s = 0.0
    n_detect = 0
    started = time.perf_counter()
    for item in sequence:
        t0 = time.perf_counter()
        prepared = preprocessor.apply(item.image)
        t1 = time.perf_counter()
        detections = detector.detect(prepared) if tracker.should_detect(item.index) else None
        t2 = time.perf_counter()
        active = tracker.step(prepared, item.index, detections)
        t3 = time.perf_counter()
        preprocess_s += t1 - t0
        track_s += t3 - t2
        if detections is not None:
            detect_s += t2 - t1
            n_detect += 1
            paired.append((detections, item.ground_truth))
        predicted_tracks.append(_tracks_as_boxes(active))
        ground_truth.append(item.ground_truth)
    elapsed = max(time.perf_counter() - started, 1e-6)
    detection = accumulate_detection(paired, iou_threshold)
    tracking = score_tracking(
        predicted_tracks, ground_truth, iou_threshold, len(tracker.removed_ids)
    )
    n_frames = max(len(sequence), 1)
    row: dict[str, float | str] = {
        "detector": detector_name,
        "tracker": tracker_name,
        "precision": detection["precision"],
        "recall": detection["recall"],
        "f1": detection["f1"],
        "mean_iou": detection["mean_iou"],
        "success_rate": tracking["success_rate"],
        "id_switches": tracking["id_switches"],
        "lost_tracks": tracking["lost_tracks"],
        "pipeline_fps": n_frames / elapsed,
        "preprocess_ms": 1000.0 * preprocess_s / n_frames,
        "detect_ms": 1000.0 * detect_s / max(n_detect, 1),
        "track_ms": 1000.0 * track_s / n_frames,
    }
    return row


def _oracle_tracking(
    sequence: list[FrameItem],
    config: dict,
    tracker_name: str,
    iou_threshold: float,
) -> dict[str, float]:
    """Isole le tracker en lui fournissant les boîtes de vérité terrain."""
    local = copy.deepcopy(config)
    tracker = MultiFaceTracker(local, tracker_name=tracker_name)
    predicted: list[list[BBox]] = []
    ground_truth: list[list[BBox]] = []
    started = time.perf_counter()
    for item in sequence:
        detections = item.ground_truth if tracker.should_detect(item.index) else None
        active = tracker.step(item.image, item.index, detections)
        predicted.append(_tracks_as_boxes(active))
        ground_truth.append(item.ground_truth)
    elapsed = max(time.perf_counter() - started, 1e-6)
    tracking = score_tracking(predicted, ground_truth, iou_threshold, len(tracker.removed_ids))
    tracking["fps"] = len(sequence) / elapsed
    return tracking


def _ablation(
    sequence: list[FrameItem], config: dict, iou_threshold: float
) -> list[dict[str, float | str]]:
    """Compare la détection avec et sans égalisation, sur une copie assombrie."""
    darkened = []
    for item in sequence:
        dark = (item.image.astype("float32") * 0.4).astype("uint8")
        darkened.append(
            FrameItem(
                index=item.index,
                image=dark,
                ground_truth=item.ground_truth,
                name=item.name,
            )
        )
    rows: list[dict[str, float | str]] = []
    for detector_name in config["evaluation"]["ablation_detectors"]:
        for equalize in (False, True):
            local = copy.deepcopy(config)
            local["preprocessing"]["enabled"] = True
            local["preprocessing"]["grayscale"] = False
            local["preprocessing"]["clahe"] = False
            local["preprocessing"]["equalize_hist"] = equalize
            local["preprocessing"]["auto_brighten"] = False  # mesuré à part
            try:
                score = _detection_only(darkened, local, str(detector_name), iou_threshold)
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                LOGGER.error("Ablation %s ignoree : %s", detector_name, exc)
                continue
            rows.append(
                {
                    "detector": str(detector_name),
                    "equalize_hist": str(equalize),
                    "precision": score["precision"],
                    "recall": score["recall"],
                    "f1": score["f1"],
                    "mean_iou": score["mean_iou"],
                    "detect_ms": score["detect_ms"],
                }
            )
    return rows


def _brighten_ablation(
    sequence: list[FrameItem], config: dict, iou_threshold: float
) -> list[dict[str, float | str]]:
    """Éclaircissement automatique : utile seulement dans le très sombre ?

    La séquence est assombrie à trois niveaux ; chaque détecteur est mesuré
    avec et sans ``auto_brighten``.
    """
    rows: list[dict[str, float | str]] = []
    for factor in (0.4, 0.1, 0.04):
        darkened = [
            FrameItem(
                index=item.index,
                image=(item.image.astype("float32") * factor).astype("uint8"),
                ground_truth=item.ground_truth,
                name=item.name,
            )
            for item in sequence
        ]
        for detector_name in config["evaluation"]["ablation_detectors"]:
            for brighten in (False, True):
                local = copy.deepcopy(config)
                local["preprocessing"].update(
                    {
                        "enabled": True,
                        "grayscale": False,
                        "clahe": False,
                        "equalize_hist": False,
                        "auto_brighten": brighten,
                    }
                )
                try:
                    score = _detection_only(darkened, local, str(detector_name), iou_threshold)
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                    LOGGER.error("Ablation %s ignoree : %s", detector_name, exc)
                    continue
                rows.append(
                    {
                        "luminosite": factor,
                        "detector": str(detector_name),
                        "auto_brighten": str(brighten),
                        "precision": score["precision"],
                        "recall": score["recall"],
                        "f1": score["f1"],
                    }
                )
    return rows


def _detection_only(
    sequence: list[FrameItem],
    config: dict,
    detector_name: str,
    iou_threshold: float,
) -> dict[str, float]:
    """Détection frame à frame, sans tracker."""
    preprocessor = Preprocessor(config)
    detector = create_detector(detector_name, config)
    paired: list[tuple[list[BBox], list[BBox]]] = []
    started = time.perf_counter()
    for item in sequence:
        prepared = preprocessor.apply(item.image)
        paired.append((detector.detect(prepared), item.ground_truth))
    elapsed = max(time.perf_counter() - started, 1e-6)
    score = accumulate_detection(paired, iou_threshold)
    score["detect_ms"] = 1000.0 * elapsed / max(len(sequence), 1)
    return score


def _evaluate_annotated_dir(config: dict, iou_threshold: float) -> list[dict[str, float | str]]:
    """Évalue les détecteurs sur un dossier annoté local, s'il existe."""
    directory = resolve_path(config["paths"]["annotated_dir"])
    if not directory.is_dir():
        LOGGER.info("Pas de dossier annote (%s) : evaluation synthetique seule.", directory)
        return []
    frames = load_image_directory(directory)[: int(config["evaluation"]["max_eval_images"])]
    rows: list[dict[str, float | str]] = []
    for detector_name in config["evaluation"]["ablation_detectors"]:
        try:
            score = _detection_only(frames, config, str(detector_name), iou_threshold)
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            LOGGER.error("Jeu annote, detecteur %s ignore : %s", detector_name, exc)
            continue
        rows.append(
            {
                "detector": f"{detector_name}-annotated",
                "tracker": "",
                "precision": score["precision"],
                "recall": score["recall"],
                "f1": score["f1"],
                "mean_iou": score["mean_iou"],
                "success_rate": "",
                "id_switches": "",
                "lost_tracks": "",
                "pipeline_fps": "",
                "preprocess_ms": "",
                "detect_ms": score["detect_ms"],
                "track_ms": "",
            }
        )
    return rows


def _tracks_as_boxes(tracks: list) -> list[BBox]:
    """Copie les boîtes de pistes en plaçant le numéro affiché dans ``label``.

    C'est le numéro de personne (« ? » pendant l'essai) : un changement d'ID
    est ce que l'utilisateur voit changer à l'écran.
    """
    boxes: list[BBox] = []
    for track in tracks:
        boxes.append(
            BBox(
                x=track.bbox.x,
                y=track.bbox.y,
                w=track.bbox.w,
                h=track.bbox.h,
                confidence=track.bbox.confidence,
                label=track.label,
            )
        )
    return boxes


def _empty_row(detector_name: str, tracker_name: str, error: str) -> dict[str, float | str]:
    """Ligne de repli lorsqu'une combinaison ne peut pas être exécutée."""
    return {
        "detector": detector_name,
        "tracker": tracker_name,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "mean_iou": 0.0,
        "success_rate": 0.0,
        "id_switches": 0.0,
        "lost_tracks": 0.0,
        "pipeline_fps": 0.0,
        "preprocess_ms": 0.0,
        "detect_ms": 0.0,
        "track_ms": 0.0,
        "error": error,
    }


def _write_rows(path: Path, rows: list[dict[str, float | str]]) -> None:
    """Écrit un CSV dont les colonnes sont l'union des clés, dans un ordre stable."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format(row.get(key, "")) for key in fieldnames})


def _format(value: float | str | None) -> str:
    """Formate un flottant pour le CSV, laisse le texte tel quel."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def _bar(path: Path, rows: list[dict[str, float | str]], key: str, title: str) -> Path:
    """Histogramme d'une métrique pour les combinaisons détecteur × tracker."""
    labels = [
        f"{row['detector']}+{row['tracker']}" for row in rows if key in row and row.get("tracker")
    ]
    values = [float(row[key]) for row in rows if key in row and row.get("tracker")]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(labels, values, color="#3d7a5a")
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _grouped_ablation(path: Path, rows: list[dict[str, float | str]]) -> Path:
    """Compare le F1 avec et sans égalisation, par détecteur."""
    detectors = []
    for row in rows:
        name = str(row["detector"])
        if name not in detectors:
            detectors.append(name)
    without = []
    with_eq = []
    for name in detectors:
        without.append(_ablation_f1(rows, name, "False"))
        with_eq.append(_ablation_f1(rows, name, "True"))
    positions = np.arange(len(detectors))
    width = 0.35
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(positions - width / 2, without, width, label="sans egalisation")
    axis.bar(positions + width / 2, with_eq, width, label="avec egalisation")
    axis.set_xticks(positions, detectors)
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1")
    axis.set_title("Ablation : egalisation sur frames assombries")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _ablation_f1(rows: list[dict[str, float | str]], detector: str, flag: str) -> float:
    """Retrouve le F1 d'une ligne d'ablation."""
    for row in rows:
        if str(row["detector"]) == detector and str(row["equalize_hist"]) == flag:
            return float(row["f1"])
    return 0.0
