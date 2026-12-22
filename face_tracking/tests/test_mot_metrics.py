"""Tests des mesures MOTA / IDF1 sur des cas calculés à la main."""

from src.mot_metrics import evaluate_mot
from src.utils import BBox

A = BBox(0, 0, 10, 10)
B = BBox(50, 50, 10, 10)


def _frames(n: int, items: list[tuple[str, BBox]]) -> dict:
    return {i: list(items) for i in range(n)}


def test_perfect_tracking() -> None:
    gt = _frames(10, [("alice", A), ("bob", B)])
    pred = _frames(10, [("1", A), ("2", B)])
    result = evaluate_mot(gt, pred)
    assert result.mota == 1.0
    assert result.idf1 == 1.0
    assert result.id_switches == 0


def test_one_person_two_numbers() -> None:
    """Alice reçoit le n°1 puis le n°3 à mi-parcours : IDF1 = 0,5."""
    gt = _frames(10, [("alice", A)])
    pred = {i: [("1" if i < 5 else "3", A)] for i in range(10)}
    result = evaluate_mot(gt, pred)
    assert result.id_switches == 1
    assert result.idf1 == 0.5
    assert result.mota == 0.9


def test_missed_and_false_boxes() -> None:
    gt = _frames(4, [("alice", A)])
    pred = {0: [("1", A)], 1: [("1", A), ("2", B)], 2: [], 3: [("1", A)]}
    result = evaluate_mot(gt, pred)
    assert result.false_negatives == 1
    assert result.false_positives == 1
    assert result.mota == 0.5
