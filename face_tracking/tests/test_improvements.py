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
    # Ces tests font vivre une piste une seule image : sans cela, elle serait
    # écartée comme fragment (voir test_short_lived_track_is_a_fragment).
    config["tracking"]["reid"]["late_window"] = 0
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
    long_track = Track(track_id=1, bbox=BBox(0, 0, 10, 10), person_id=1)
    short_track = Track(track_id=2, bbox=BBox(0, 0, 10, 10), person_id=2)
    fragment = Track(track_id=3, bbox=BBox(0, 0, 10, 10))  # sans numéro de personne
    for frame in range(6):
        long_track.append_center(frame)
        fragment.append_center(frame)
    short_track.append_center(0)
    assert count_people([long_track, short_track, fragment], min_frames=5) == 1
    assert count_people([long_track, short_track, fragment], min_frames=1) == 2


def test_person_numbers_have_no_gaps() -> None:
    """Les fragments ne consomment pas de numéro : 1, 2… sans trou."""
    config = load_config()
    config["tracking"]["reid"]["late_window"] = 3
    config["tracking"]["redetect_every"] = 1
    config["tracking"]["max_misses"] = 1
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    empty = np.full_like(red, 30)
    tracker.step(red, 0, [BBox(40, 40, 48, 48)])  # fragment : disparaît aussitôt
    tracker.step(empty, 1, [])
    blue = _patch_frame((220, 0, 0), left=120)
    for index in range(2, 9):  # une vraie personne, vue assez longtemps
        tracker.step(blue, index, [BBox(120, 40, 48, 48)])
    labels = [track.label for track in tracker.tracks]
    assert labels == ["1"]
    assert tracker.ids_created == 1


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


# -- trackers sur image réduite ------------------------------------------------


def test_tracking_on_a_reduced_copy_gives_boxes_in_full_resolution() -> None:
    """Sur une grande image, le tracker tourne en réduit mais rend des boîtes pleine taille."""
    config = _reid_config()
    config["tracking"]["max_track_width"] = 160
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    frame = np.full((480, 640, 3), 30, dtype=np.uint8)
    patch = _patch_frame((0, 0, 220))[40:88, 40:88]
    frame[200:296, 300:396] = np.kron(patch, np.ones((2, 2, 1), dtype=np.uint8))
    face = BBox(300, 200, 96, 96)
    tracker.step(frame, 0, [face])
    tracker.step(frame, 1, None)  # propagation par le tracker seul
    box = tracker.tracks[0].bbox
    assert tracker._scale == pytest.approx(0.25)
    assert abs(box.x - 300) < 12 and abs(box.y - 200) < 12
    assert 70 < box.w < 120 and 70 < box.h < 120


# -- image sombre ---------------------------------------------------------------


def test_dark_frame_is_brightened_and_normal_frame_untouched() -> None:
    from src.preprocessing import Preprocessor

    config = load_config()
    config["preprocessing"]["auto_brighten"] = True
    preprocessor = Preprocessor(config)
    normal = _patch_frame((0, 0, 220))
    normal[:] = np.clip(normal.astype(np.int16) + 80, 0, 255).astype(np.uint8)
    assert np.array_equal(preprocessor.apply(normal), normal)
    dark = (normal * 0.05).astype(np.uint8)
    brightened = preprocessor.apply(dark)
    assert brightened.mean() > 4 * dark.mean()


def test_yunet_finds_a_very_dark_face_once_brightened() -> None:
    cv2 = pytest.importorskip("cv2")
    from src.detection import create_detector
    from src.preprocessing import Preprocessor
    from src.utils import resolve_path

    config = load_config()
    sample = resolve_path(config["paths"]["sample_image"])
    if not sample.is_file():
        pytest.skip("Image d'exemple absente.")
    try:
        detector = create_detector("yunet", config)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Modele YuNet indisponible : {exc}")
    dark = (cv2.imread(str(sample)) * 0.03).astype(np.uint8)
    assert detector.detect(dark) == []
    config["preprocessing"]["auto_brighten"] = True
    assert len(detector.detect(Preprocessor(config).apply(dark))) == 1


# -- croisement de deux visages différents -------------------------------------


@pytest.mark.parametrize("turn_back", [False, True])
def test_two_different_faces_crossing_keep_their_ids(turn_back: bool) -> None:
    """Deux vrais visages se croisent (et repartent) : aucun échange de numéro."""
    cv2 = pytest.importorskip("cv2")
    from src.crossing import count_swaps, crop_face, make_crossing
    from src.detection import create_detector
    from src.utils import resolve_path

    config = load_config()
    samples = resolve_path(config["paths"]["sample_image"]).parent
    paths = [samples / "lena.jpg", samples / "messi5.jpg"]
    if not all(path.is_file() for path in paths):
        pytest.skip("Images publiques absentes (lena.jpg, messi5.jpg d'OpenCV).")
    try:
        detector = create_detector("yunet", config)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Modele YuNet indisponible : {exc}")
    faces = []
    for path in paths:
        image = cv2.imread(str(path))
        faces.append(crop_face(image, max(detector.detect(image), key=lambda box: box.confidence)))
    frames, truth = make_crossing(faces[0], faces[1], frames=100, turn_back=turn_back)
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    for index, frame in enumerate(frames):
        detections = detector.detect(frame) if tracker.should_detect(index) else None
        tracker.step(frame, index, detections)
    report = count_swaps(list(tracker.archived) + list(tracker.tracks), truth)
    assert report["swaps"] == 0
    assert len(report["ids_per_face"]["A"]) == 1
    assert len(report["ids_per_face"]["B"]) == 1



# -- pistes à l'essai et fragments ---------------------------------------------


def test_short_lived_track_is_a_fragment_and_not_counted() -> None:
    """Une piste disparue pendant son essai n'est ni comptée ni gardée en mémoire."""
    config = _reid_config()
    config["tracking"]["reid"]["late_window"] = 10
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    tracker.step(red, 0, [BBox(40, 40, 48, 48)])
    assert tracker.tracks[0].tentative  # affiché « ID ? »
    tracker.step(np.full_like(red, 30), 1, [])  # disparaît aussitôt
    assert tracker.tracks == []
    assert tracker.archived[0].confirmed is False
    assert tracker.ids_created == 0
    assert count_people(tracker.archived, 1) == 0


def test_track_that_survives_its_trial_is_confirmed() -> None:
    config = _reid_config()
    config["tracking"]["reid"]["late_window"] = 3
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    for index in range(6):
        tracker.step(red, index, [BBox(40, 40, 48, 48)])
    track = tracker.tracks[0]
    assert not track.tentative and track.confirmed
    assert count_people(tracker.tracks, 1) == 1


def test_track_still_on_trial_is_not_counted_yet() -> None:
    config = _reid_config()
    config["tracking"]["reid"]["late_window"] = 10
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    red = _patch_frame((0, 0, 220))
    for index in range(3):
        tracker.step(red, index, [BBox(40, 40, 48, 48)])
    assert tracker.tracks[0].tentative
    assert count_people(tracker.tracks, 1) == 0


# -- Recollage des personnes -------------------------------------------------


class _DotEmbedder:
    """Faux modèle d'empreinte : cosinus = produit scalaire."""

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))


def _piece(track_id: int, person: int, frames: range) -> Track:
    track = Track(track_id=track_id, bbox=BBox(0, 0, 10, 10), person_id=person)
    for frame in frames:
        track.append_center(frame)
    return track


def _stitch_tracker() -> MultiFaceTracker:
    tracker = MultiFaceTracker(load_config(), tracker_name="kcf")
    tracker._embedder = _DotEmbedder()
    tracker.stitch_enabled = True
    return tracker


def test_stitch_gives_back_the_old_number_without_gaps() -> None:
    """La personne 2 qui revient (numéro 3) reprend le 2 ; la 4 devient 3."""
    face_a, face_b, face_c = np.eye(3)
    tracker = _stitch_tracker()
    tracker.archived = [_piece(1, 2, range(0, 50))]  # personne 2, partie
    tracker.tracks = [
        _piece(2, 1, range(0, 200)),  # personne 1, toujours là
        _piece(3, 3, range(100, 200)),  # la personne 2 revient : numéro 3
        _piece(4, 4, range(150, 200)),  # une autre personne
    ]
    tracker._embeddings = {1: [face_b], 2: [face_a], 3: [face_b], 4: [face_c]}
    tracker._next_person = 5
    tracker._stitch(3)
    assert {t.track_id: t.person_id for t in [*tracker.tracks, *tracker.archived]} == {
        1: 2,
        2: 1,
        3: 2,
        4: 3,
    }
    assert tracker.ids_created == 3


def test_stitch_never_joins_people_seen_together() -> None:
    """Même empreinte, mais visibles en même temps : deux personnes."""
    face = np.array([1.0, 0.0])
    tracker = _stitch_tracker()
    tracker.archived = [_piece(1, 1, range(0, 100))]
    tracker.tracks = [_piece(2, 2, range(50, 150))]
    tracker._embeddings = {1: [face], 2: [face]}
    tracker._next_person = 3
    tracker._stitch(2)
    assert tracker.tracks[0].person_id == 2
    assert tracker.ids_created == 2


# -- Petits visages ----------------------------------------------------------


def test_no_embedding_for_tiny_faces() -> None:
    """Un visage de 24 px (fond d'une salle) n'a pas d'empreinte SFace."""
    tracker = MultiFaceTracker(load_config(), tracker_name="kcf")
    tiny = BBox(10, 10, 24, 24, landmarks=(0.0,) * 10)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    assert tracker._embed(frame, tiny) is None


def test_min_face_option_ignores_far_faces() -> None:
    """--min-face 100 : les visages de la démo (72 px) ne sont ni suivis ni comptés."""
    from src.inference import run_inference

    config = load_config()
    config["detection"]["min_face_width"] = 100
    result = run_inference(
        config,
        source="synthetic",
        detector_name="haar",
        save=False,
        display=False,
        max_frames=20,
    )
    assert result.people_count == 0


def test_identity_guard_cuts_a_track_that_jumped_to_another_face() -> None:
    """Le cadre de la personne 1 glisse sur un autre visage : piste coupée."""
    face_a, face_b = np.eye(2)
    tracker = _stitch_tracker()
    track = _piece(1, 1, range(0, 50))
    tracker.tracks = [track]
    tracker._embeddings = {1: [face_a, face_a, face_a]}
    good = BBox(10, 10, 80, 80, confidence=0.95)
    tracker._add_embedding(1, face_b, good)
    assert track.misses == 0  # un seul conflit : on attend confirmation
    tracker._add_embedding(1, face_b, good)
    assert track.misses == tracker.max_misses
    assert len(tracker._embeddings[1]) == 3  # galerie non polluée
    assert tracker.identity_splits == 1


def test_identity_guard_ignores_one_odd_view() -> None:
    """Un conflit isolé suivi d'une bonne empreinte ne coupe rien."""
    face_a, face_b = np.eye(2)
    tracker = _stitch_tracker()
    track = _piece(1, 1, range(0, 50))
    tracker.tracks = [track]
    tracker._embeddings = {1: [face_a, face_a, face_a]}
    good = BBox(10, 10, 80, 80, confidence=0.95)
    tracker._add_embedding(1, face_b, good)
    tracker._add_embedding(1, face_a, good)
    tracker._add_embedding(1, face_b, good)
    assert track.misses == 0
    assert tracker.identity_splits == 0


# -- Photo seule -------------------------------------------------------------


def test_single_photo_counts_every_face(tmp_path) -> None:
    """Une photo de deux personnes donne 2, sans période d'essai à attendre."""
    cv2 = pytest.importorskip("cv2")
    from src.detection import create_detector
    from src.inference import run_inference
    from src.utils import resolve_path

    config = load_config()
    sample = resolve_path(config["paths"]["sample_image"])
    if not sample.is_file():
        pytest.skip("Image d'exemple absente (data/samples/lena.jpg).")
    try:
        create_detector("yunet", config)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Modele YuNet indisponible hors ligne : {exc}")
    face = cv2.imread(str(sample))
    second = cv2.resize(cv2.flip(face, 1), None, fx=0.8, fy=0.8)
    canvas = np.full((face.shape[0], face.shape[1] + second.shape[1] + 40, 3), 200, np.uint8)
    canvas[:, : face.shape[1]] = face
    canvas[60 : 60 + second.shape[0], face.shape[1] + 40 :] = second
    photo = tmp_path / "deux.jpg"
    cv2.imwrite(str(photo), canvas)
    config["paths"]["outputs_dir"] = str(tmp_path / "out")
    for source in (photo, tmp_path):  # une photo seule, puis un dossier de photos
        result = run_inference(
            config, source=str(source), detector_name="yunet", save=True, display=False
        )
        assert result.people_count == 2
