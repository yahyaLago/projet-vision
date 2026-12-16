"""Tests du suivi sur une cible texturée qui se déplace."""

import numpy as np

from src.tracking import MultiFaceTracker, create_opencv_tracker
from src.utils import BBox, load_config


def _moving_frames(count: int = 12) -> list[np.ndarray]:
    frames = []
    for index in range(count):
        canvas = np.full((160, 220, 3), 30, dtype=np.uint8)
        left = 20 + index * 8
        patch = np.zeros((48, 48, 3), dtype=np.uint8)
        patch[:, ::6] = (240, 220, 80)
        patch[::6, :] = (40, 80, 240)
        canvas[40:88, left : left + 48] = patch
        frames.append(canvas)
    return frames


def test_tracker_factory_exposes_kcf_and_csrt() -> None:
    assert create_opencv_tracker("kcf") is not None
    assert create_opencv_tracker("csrt") is not None


def test_duplicate_track_is_removed_on_redetection() -> None:
    config = load_config()
    config["tracking"]["redetect_every"] = 1
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    frame = _moving_frames(1)[0]
    tracker.step(frame, 0, [BBox(20, 40, 48, 48, 1.0), BBox(24, 42, 48, 48, 1.0)])
    assert len(tracker.tracks) == 2
    active = tracker.step(frame, 1, [BBox(20, 40, 48, 48, 1.0)])
    assert len(active) == 1


def test_single_target_keeps_one_id() -> None:
    config = load_config()
    config["tracking"]["redetect_every"] = 4
    config["tracking"]["max_misses"] = 5
    tracker = MultiFaceTracker(config, tracker_name="kcf")
    frames = _moving_frames()
    identities: set[int] = set()
    for index, frame in enumerate(frames):
        left = 20 + index * 8
        detection = (
            [BBox(float(left), 40, 48, 48, 1.0)]
            if tracker.should_detect(index)
            else None
        )
        active = tracker.step(frame, index, detection)
        assert active, "la piste ne doit pas etre perdue sur une cible contrastee"
        identities.update(track.track_id for track in active)
    assert identities == {1}
    assert len(active[-1].trajectory) >= 1
