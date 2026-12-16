"""Tests de l'association hongroise entre pistes et détections."""

import pytest

from src.tracking import associate_tracks
from src.utils import BBox


def test_perfect_match() -> None:
    matches, free_tracks, free_dets = associate_tracks(
        [BBox(0, 0, 10, 10), BBox(40, 0, 10, 10)],
        [BBox(1, 1, 10, 10), BBox(41, 0, 10, 10)],
        0.3,
    )
    assert matches == [(0, 0), (1, 1)]
    assert free_tracks == []
    assert free_dets == []


def test_crossed_assignment_is_optimal() -> None:
    matches, _free_tracks, _free_dets = associate_tracks(
        [BBox(0, 0, 10, 10), BBox(100, 0, 10, 10)],
        [BBox(100, 0, 10, 10), BBox(0, 0, 10, 10)],
        0.5,
    )
    assert (0, 1) in matches
    assert (1, 0) in matches


def test_low_overlap_is_rejected() -> None:
    matches, free_tracks, free_dets = associate_tracks(
        [BBox(0, 0, 10, 10)],
        [BBox(8, 8, 10, 10)],
        0.5,
    )
    assert matches == []
    assert free_tracks == [0]
    assert free_dets == [0]


def test_empty_sides() -> None:
    matches, free_tracks, free_dets = associate_tracks([], [BBox(0, 0, 4, 4)], 0.5)
    assert matches == []
    assert free_tracks == []
    assert free_dets == [0]


def test_threshold_must_be_valid() -> None:
    with pytest.raises(ValueError):
        associate_tracks([], [], 1.5)
