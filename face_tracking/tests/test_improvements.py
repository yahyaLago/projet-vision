"""Tests des améliorations du suivi : apparence, Kalman, ré-identification,
détection adaptative, comptage des personnes et détecteur YuNet."""

import numpy as np
import pytest

from src.inference import count_people
from src.tracking import (
    KalmanCenter,
    MultiFaceTracker,
    appearance_histogram,
    appearance_similarity,
    associate_tracks,
)
from src.utils import BBox, Track, load_config


def _patch_frame(color: tuple[int, int, int], left: int = 40) -> np.ndarray:
    """Fond gris avec un carré texturé de la couleur donnée."""
    frame = np.full((160, 220, 3), 30, dtype=np.uint8)
    patch = np.zeros((48, 48, 3), dtype=np.uint8)
    patch[:] = color
    patch[::6, :] = (255, 255, 255)
    frame[40:88, left : left + 48] = patch
    return frame


# -- apparence ---------------------------------------------------------------


def test_same_colors_are_similar_and_different_colors_are_not() -> None:
    box = BBox(40, 40, 48, 48)
    red = appearance_histogram(_patch_frame((0, 0, 220)), box)
    red_again = appearance_histogram(_patch_frame((0, 0, 220)), box)
    blue = appearance_histogram(_patch_frame((220, 0, 0)), box)
    assert appearance_similarity(red, red_again) > 0.95
    assert appearance_similarity(red, blue) < 0.5


def test_missing_signature_has_zero_similarity() -> None:
    assert appearance_similarity(None, None) == 0.0
    gray = np.zeros((50, 50), dtype=np.uint8)
    assert appearance_histogram(gray, BBox(0, 0, 10, 10)) is None


def test_appearance_breaks_an_iou_tie() -> None:
    # Deux pistes recouvrent la détection autant l'une que l'autre :
    # seule l'apparence peut choisir la bonne.
    tracks = [BBox(0, 0, 20, 20), BBox(0, 0, 20, 20)]
    detections = [BBox(0, 0, 20, 20)]
    similarity = np.array([[0.1], [0.9]])
    matches, _free_tracks, _free_dets = associate_tracks(
        tracks, detections, 0.3, similarity=similarity, appearance_weight=0.5
    )
    assert matches == [(1, 0)]


def test_appearance_weight_must_be_valid() -> None:
    with pytest.raises(ValueError):
        associate_tracks([], [], 0.3, appearance_weight=2.0)


# -- Kalman ------------------------------------------------------------------


def test_kalman_learns_a_constant_velocity() -> None:
    kalman = KalmanCenter(0.0, 0.0, process_noise=0.03, measurement_noise=1.0)
    for step in range(1, 30):
        kalman.predict()
        kalman.correct(5.0 * step, 0.0)
    vx, vy = kalman.velocity
    assert vx == pytest.approx(5.0, abs=0.5)
    assert vy == pytest.approx(0.0, abs=0.5)
    cx, _cy = kalman.predict()
    assert cx == pytest.approx(150.0, abs=3.0)


# -- ré-identification -------------------------------------------------------


def _reid_config() -> dict:
    config = load_config()
    config["tracking"]["redetect_every"] = 1
    config["tracking"]["max_misses"] = 1
    config["tracking"]["reid"]["min_similarity"] = 0.6
    return config


def test_reappearing_face_gets_its_old_id_back() -> None:
    tracker = MultiFaceTracker(_reid_config(), tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    tracker.step(red, 0, [BBox(40, 40, 48, 48)])
    assert [track.track_id for track in tracker.tracks] == [1]

    empty = np.full_like(red, 30)
    tracker.step(empty, 1, [])  # le visage disparaît : la piste est perdue
    assert tracker.tracks == []

    tracker.step(red, 2, [BBox(40, 40, 48, 48)])
    assert [track.track_id for track in tracker.tracks] == [1]
    assert tracker.revived == 1
    assert tracker.ids_created == 1


def test_different_face_gets_a_new_id() -> None:
    tracker = MultiFaceTracker(_reid_config(), tracker_name="kcf")
    tracker.step(_patch_frame((0, 0, 220)), 0, [BBox(40, 40, 48, 48)])
    empty = np.full((160, 220, 3), 30, dtype=np.uint8)
    tracker.step(empty, 1, [])
    tracker.step(_patch_frame((220, 0, 0)), 2, [BBox(40, 40, 48, 48)])
    assert [track.track_id for track in tracker.tracks] == [2]
    assert tracker.revived == 0


def test_reid_can_be_disabled() -> None:
    config = _reid_config()
    config["tracking"]["reid"]["enabled"] = False
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    tracker.step(red, 0, [BBox(40, 40, 48, 48)])
    tracker.step(np.full_like(red, 30), 1, [])
    tracker.step(red, 2, [BBox(40, 40, 48, 48)])
    assert [track.track_id for track in tracker.tracks] == [2]


# -- détection adaptative ----------------------------------------------------


def test_adaptive_redetection_when_nothing_is_tracked() -> None:
    config = load_config()
    config["tracking"]["redetect_every"] = 15
    config["tracking"]["min_redetect_gap"] = 3
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    empty = np.full((160, 220, 3), 30, dtype=np.uint8)
    assert tracker.should_detect(0)
    tracker.step(empty, 0, [])
    assert not tracker.should_detect(1)  # trop tôt
    assert tracker.should_detect(3)  # aucun visage suivi : on redétecte


def test_fixed_period_when_adaptive_is_off() -> None:
    config = load_config()
    config["tracking"]["redetect_every"] = 15
    config["tracking"]["adaptive_redetect"] = False
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    tracker.step(np.full((160, 220, 3), 30, dtype=np.uint8), 0, [])
    assert not tracker.should_detect(3)
    assert tracker.should_detect(15)


# -- comptage ----------------------------------------------------------------


def test_count_people_ignores_short_tracks() -> None:
    long_track = Track(track_id=1, bbox=BBox(0, 0, 10, 10))
    short_track = Track(track_id=2, bbox=BBox(0, 0, 10, 10))
    for frame in range(6):
        long_track.append_center(frame)
    short_track.append_center(0)
    assert count_people([long_track, short_track], min_frames=5) == 1
    assert count_people([long_track, short_track], min_frames=1) == 2


# -- YuNet -------------------------------------------------------------------


def test_yunet_detects_the_sample_face() -> None:
    cv2 = pytest.importorskip("cv2")
    from src.detection import create_detector
    from src.utils import resolve_path

    config = load_config()
    sample = resolve_path(config["paths"]["sample_image"])
    if not sample.is_file():
        pytest.skip("Image d'exemple absente (data/samples/lena.jpg).")
    try:
        detector = create_detector("yunet", config)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Modele YuNet indisponible hors ligne : {exc}")
    image = cv2.imread(str(sample))
    boxes = detector.detect(image)
    assert len(boxes) >= 1
    assert all(0.0 <= box.confidence <= 1.0 for box in boxes)
    # Les candidats gardés pour le diagnostic ne sont jamais rendus comme visages.
    threshold = config["detection"]["yunet"]["score_threshold"]
    assert all(box.confidence >= threshold for box in boxes)
    dark = (image * 0.12).astype(image.dtype)
    dark_boxes = detector.detect(dark)
    assert all(box.confidence >= threshold for box in dark_boxes)
    if detector.best_rejected is not None:
        assert detector.best_rejected < threshold



# -- recalage d'un cadre qui a glissé ---------------------------------------


def _drift(tracker: MultiFaceTracker, frame: np.ndarray) -> None:
    """Fait glisser le tracker de la piste 1 à côté du visage (IoU ≈ 0,1)."""
    drifted = BBox(70, 62, 48, 48)
    tracker._init_handler(1, drifted, frame)
    tracker.tracks[0].bbox = drifted


def test_drifted_track_keeps_its_id_instead_of_a_new_one() -> None:
    tracker = MultiFaceTracker(_reid_config(), tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    face = BBox(40, 40, 48, 48)
    tracker.step(red, 0, [face])
    _drift(tracker, red)
    tracker.step(red, 1, [face])
    assert [track.track_id for track in tracker.tracks] == [1]
    assert tracker.ids_created == 1
    assert tracker.tracks[0].bbox == face


def test_without_rescue_a_drifted_track_gets_a_new_id() -> None:
    config = _reid_config()
    config["tracking"]["rescue"]["enabled"] = False
    # Comme sur la webcam : la piste qui a glissé n'est pas encore déclarée
    # perdue, donc la ré-identification ne peut pas intervenir.
    config["tracking"]["max_misses"] = 8
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    face = BBox(40, 40, 48, 48)
    tracker.step(red, 0, [face])
    _drift(tracker, red)
    tracker.step(red, 1, [face])
    assert tracker.ids_created == 2


def test_rescue_refuses_a_different_looking_face() -> None:
    tracker = MultiFaceTracker(_reid_config(), tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    tracker.step(red, 0, [BBox(40, 40, 48, 48)])
    _drift(tracker, red)
    blue = _patch_frame((220, 0, 0))
    tracker.step(blue, 1, [BBox(40, 40, 48, 48)])
    assert tracker.ids_created == 2


# -- empreinte SFace -----------------------------------------------------------


def test_sface_recognizes_a_face_under_other_lighting() -> None:
    """La couleur change avec l'éclairage, l'empreinte du visage beaucoup moins."""
    cv2 = pytest.importorskip("cv2")
    from src.detection import create_detector
    from src.utils import resolve_path

    config = load_config()
    sample = resolve_path(config["paths"]["sample_image"])
    model = resolve_path(config["paths"]["sface_model"])
    if not sample.is_file() or not model.is_file():
        pytest.skip("Image d'exemple ou modele SFace absent (python main.py --download-models).")
    from src.face_embedding import FaceEmbedder

    detector = create_detector("yunet", config)
    embedder = FaceEmbedder(config)
    image = cv2.imread(str(sample))
    # Même visage sous une lumière bleutée et plus sombre.
    other_light = np.clip(image * np.array([1.3, 0.8, 0.5]) * 0.7, 0, 255).astype(np.uint8)
    face = max(detector.detect(image), key=lambda box: box.confidence)
    face_other = max(detector.detect(other_light), key=lambda box: box.confidence)
    assert face.landmarks is not None and len(face.landmarks) == 10

    sface = embedder.similarity(embedder.embed(image, face), embedder.embed(other_light, face_other))
    colors = appearance_similarity(
        appearance_histogram(image, face), appearance_histogram(other_light, face_other)
    )
    assert sface is not None and sface > config["tracking"]["reid"]["embedding"]["min_similarity"]
    assert colors < config["tracking"]["reid"]["min_similarity"]
    # Un visage sans ses cinq points n'a pas d'empreinte (Haar, SSD).
    assert embedder.embed(image, BBox(face.x, face.y, face.w, face.h)) is None
