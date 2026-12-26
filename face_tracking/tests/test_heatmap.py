"""Zones chaudes : la zone où une personne reste le plus chauffe le plus."""

import numpy as np

from src import heatmap
from src.utils import Track


def _track(person_id: int | None, positions: list[tuple[int, int]], size: int = 60) -> Track:
    track = Track.__new__(Track)
    track.person_id = person_id
    track.observations = [
        (index, x_pos - size // 2, y_pos - size // 2, size, size)
        for index, (x_pos, y_pos) in enumerate(positions)
    ]
    return track


def test_longest_stay_is_hottest_zone() -> None:
    # 640 × 480 : la personne 1 reste 40 images en haut à gauche,
    # la personne 2 passe 10 images en bas à droite.
    tracks = [_track(1, [(100, 80)] * 40), _track(2, [(560, 420)] * 10)]
    zone_list = heatmap.zones(tracks, 640, 480)
    assert zone_list[0].name == "haut gauche"
    assert abs(zone_list[0].share - 0.8) < 1e-6
    assert zone_list[1].name == "bas droite"
    assert zone_list[1].people == 1
    assert abs(sum(zone.share for zone in zone_list) - 1.0) < 1e-6


def test_fragments_do_not_heat() -> None:
    tracks = [_track(None, [(320, 240)] * 50)]
    assert np.all(heatmap.presence_map(tracks, 640, 480) == 0)
    assert all(zone.share == 0 for zone in heatmap.zones(tracks, 640, 480))


def test_map_peaks_where_people_stay(tmp_path) -> None:
    tracks = [_track(1, [(100, 80)] * 40), _track(2, [(560, 420)] * 10)]
    heat = heatmap.presence_map(tracks, 640, 480)
    assert heat.shape == (480, 640)
    assert heat[80, 100] > heat[420, 560] > heat[240, 320]
    background = np.full((480, 640, 3), 128, np.uint8)
    zone_list = heatmap.save(background, tracks, tmp_path / "h.png", tmp_path / "z.csv")
    assert (tmp_path / "h.png").is_file()
    lines = (tmp_path / "z.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "zone,part_du_temps,personnes"
    assert lines[1].startswith("haut gauche,0.8000,1")
    assert len(zone_list) == 9


def test_zone_names() -> None:
    assert heatmap.zone_name(1, 1) == "centre"
    assert heatmap.zone_name(0, 2) == "haut droite"
    assert heatmap.zone_name(2, 0) == "bas gauche"
