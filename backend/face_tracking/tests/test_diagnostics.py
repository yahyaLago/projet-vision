"""Tests du diagnostic des images sans visage."""

import numpy as np

from src.diagnostics import MissDiagnosis

CONFIG = {"inference": {"diagnose_after": 3}}


def _feed(diagnosis: MissDiagnosis, frame: np.ndarray, rejected: float | None = None):
    message = None
    for index in range(3):
        message = diagnosis.observe(frame, [], index, best_rejected=rejected)
    return message


def _textured(level: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    noise = rng.integers(-60, 60, size=(120, 160, 3))
    return np.clip(level + noise, 0, 255).astype(np.uint8)


def test_dark_image_is_diagnosed() -> None:
    diagnosis = MissDiagnosis(CONFIG, threshold=0.6)
    message = _feed(diagnosis, np.full((120, 160, 3), 15, dtype=np.uint8))
    assert message is not None and "sombre" in message
    assert diagnosis.causes == {"sombre": 1}


def test_overexposed_image_is_diagnosed() -> None:
    diagnosis = MissDiagnosis(CONFIG)
    message = _feed(diagnosis, np.full((120, 160, 3), 245, dtype=np.uint8))
    assert "surexposee" in message


def test_face_seen_but_below_threshold_gives_advice() -> None:
    diagnosis = MissDiagnosis(CONFIG, threshold=0.6)
    message = _feed(diagnosis, _textured(128), rejected=0.48)
    assert "pas assez sur" in message
    assert "0.48" in message
    assert "score_threshold: 0.43" in message


def test_no_candidate_on_a_normal_image() -> None:
    diagnosis = MissDiagnosis(CONFIG, threshold=0.6)
    message = _feed(diagnosis, _textured(128))
    assert "aucun candidat" in message


def test_flat_image_is_diagnosed() -> None:
    diagnosis = MissDiagnosis(CONFIG)
    message = _feed(diagnosis, np.full((120, 160, 3), 128, dtype=np.uint8))
    assert "contraste" in message


def test_a_detection_resets_the_streak_and_summary_counts() -> None:
    diagnosis = MissDiagnosis(CONFIG)
    frame = _textured(128)
    diagnosis.observe(frame, [], 0)
    diagnosis.observe(frame, [], 1)
    diagnosis.observe(frame, ["visage"], 2)
    assert diagnosis.observe(frame, [], 3) is None  # la série repart de zéro
    assert diagnosis.reports == []
    assert diagnosis.summary() == "Detections sans visage : 3/4 (75%)."


def test_diagnosis_can_be_disabled() -> None:
    diagnosis = MissDiagnosis({"inference": {"diagnose_after": 0}})
    assert _feed(diagnosis, np.full((120, 160, 3), 15, dtype=np.uint8)) is None
