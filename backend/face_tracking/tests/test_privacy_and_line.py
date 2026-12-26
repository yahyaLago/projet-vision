"""Floutage des visages et ligne de comptage des entrées / sorties."""

import numpy as np

from src import privacy
from src.line_counter import ENTRY, EXIT, LineCounter
from src.utils import Track


def _track(track_id: int, person_id: int | None) -> Track:
    track = Track.__new__(Track)
    track.track_id = track_id
    track.person_id = person_id
    track.trajectory = []
    return track


def _walk(counter: LineCounter, track: Track, xs: list[float], y: float = 240.0) -> None:
    for frame, x_pos in enumerate(xs):
        track.trajectory.append((frame, x_pos, y))
        counter.update([track], frame)


SETTINGS = {"enabled": True, "orientation": "vertical", "position": 0.5, "margin": 0.03}


def test_left_to_right_is_an_entry_and_back_is_an_exit() -> None:
    counter = LineCounter(SETTINGS, 640, 480)
    person = _track(1, person_id=1)
    _walk(counter, person, [100, 200, 300, 400, 500, 400, 300, 200])
    assert [p.direction for p in counter.confirmed()] == [ENTRY, EXIT]
    assert counter.counts() == (1, 1)


def test_jitter_on_the_line_is_not_counted() -> None:
    counter = LineCounter(SETTINGS, 640, 480)
    person = _track(1, person_id=1)
    # 320 ± 10 px : reste dans la bande d'hystérésis (± 19 px).
    _walk(counter, person, [100, 315, 325, 312, 330, 318, 326])
    assert counter.counts() == (0, 0)


def test_unconfirmed_track_does_not_count_until_numbered() -> None:
    counter = LineCounter(SETTINGS, 640, 480)
    fragment = _track(2, person_id=None)
    _walk(counter, fragment, [100, 500])
    assert counter.counts() == (0, 0)
    fragment.person_id = 3  # la piste devient une personne : son passage compte
    assert counter.counts() == (1, 0)
    assert counter.confirmed()[0].person_id == 3


def test_entry_direction_and_horizontal_line() -> None:
    settings = {**SETTINGS, "orientation": "horizontal", "entry_direction": "bottom_to_top"}
    counter = LineCounter(settings, 640, 480)
    person = _track(1, person_id=1)
    for frame, y_pos in enumerate([400, 300, 100]):  # monte : entrée
        person.trajectory.append((frame, 320.0, y_pos))
        counter.update([person], frame)
    assert counter.counts() == (1, 0)


def test_counter_csv_and_drawing(tmp_path) -> None:
    counter = LineCounter(SETTINGS, 640, 480)
    _walk(counter, _track(1, person_id=1), [100, 500])
    path = counter.save(tmp_path / "p.csv", {1: 0.04})
    assert path.read_text(encoding="utf-8").splitlines() == [
        "person_id,track_id,frame,time_s,sens",
        "1,1,1,0.04,entree",
    ]
    canvas = np.zeros((480, 640, 3), np.uint8)
    counter.draw(canvas)
    assert canvas[:, 320].any()  # la ligne est dessinée


def test_blur_hides_the_face_but_not_the_rest() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    result = privacy.blur_faces(image, [(60, 60, 80, 80)])
    face, outside = result[70:130, 70:130], result[:40, :40]
    assert np.array_equal(outside, image[:40, :40])  # hors visage : intact
    assert face.std() < image[70:130, 70:130].std() * 0.8  # visage : détails perdus
    assert not np.array_equal(face, image[70:130, 70:130])


def test_blur_handles_boxes_at_the_border() -> None:
    image = np.full((100, 100, 3), 128, np.uint8)
    result = privacy.blur_faces(image, [(-20, -20, 50, 50), (90, 90, 40, 40), (10, 10, 0, 0)])
    assert result.shape == image.shape
