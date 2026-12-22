"""Mesures standard du suivi multi-objets : MOTA, IDF1, changements d'ID.

Les deux mesures de référence du suivi multi-objets (benchmark MOTChallenge) :

* **MOTA** (Bernardin et Stiefelhagen, 2008) = 1 - (manqués + fausses
  alertes + changements d'ID) / objets réels. Elle mesure surtout la
  détection.
* **IDF1** (Ristani et al., 2016) : part des boîtes attribuées à la **bonne
  identité sur toute la vidéo**. Chaque identité réelle est appariée à un
  seul numéro prédit (appariement global hongrois) ; une personne qui reçoit
  deux numéros, ou deux personnes sous un même numéro, font baisser l'IDF1.
  C'est la mesure qui correspond à « chacun garde son numéro ».

Implémentation sans dépendance (``scipy`` seulement), vérifiée par des tests
sur des cas calculés à la main.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.utils import BBox, iou


@dataclass
class MotResult:
    """Résultat d'une évaluation MOT."""

    mota: float
    idf1: float
    id_switches: int
    false_negatives: int
    false_positives: int
    gt_boxes: int
    gt_ids: int
    pred_ids: int

    def as_row(self) -> dict[str, float | int]:
        """Ligne CSV."""
        return {
            "MOTA": round(self.mota, 3),
            "IDF1": round(self.idf1, 3),
            "changements_id": self.id_switches,
            "manques": self.false_negatives,
            "fausses_alertes": self.false_positives,
            "boites_reelles": self.gt_boxes,
            "personnes_reelles": self.gt_ids,
            "numeros_predits": self.pred_ids,
        }


def evaluate_mot(
    ground_truth: dict[int, list[tuple[str, BBox]]],
    predictions: dict[int, list[tuple[str, BBox]]],
    iou_threshold: float = 0.5,
) -> MotResult:
    """Compare des pistes prédites à la vérité terrain.

    Args:
        ground_truth: ``{image: [(identité réelle, boîte), ...]}``.
        predictions: ``{image: [(numéro prédit, boîte), ...]}``.
        iou_threshold: Recouvrement minimal pour apparier deux boîtes.

    Returns:
        MOTA, IDF1 et le détail des erreurs.
    """
    frames = sorted(set(ground_truth) | set(predictions))
    fn = fp = switches = 0
    gt_total = pred_total = 0
    last_match: dict[str, str] = {}
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    gt_ids: set[str] = set()
    pred_ids: set[str] = set()
    for frame in frames:
        gts = ground_truth.get(frame, [])
        preds = predictions.get(frame, [])
        gt_total += len(gts)
        pred_total += len(preds)
        gt_ids.update(identity for identity, _ in gts)
        pred_ids.update(label for label, _ in preds)
        matches: list[tuple[int, int]] = []
        if gts and preds:
            cost = np.ones((len(gts), len(preds)))
            for i, (_, gbox) in enumerate(gts):
                for j, (_, pbox) in enumerate(preds):
                    overlap = iou(gbox, pbox)
                    if overlap >= iou_threshold:
                        cost[i, j] = 1.0 - overlap
            rows, cols = linear_sum_assignment(cost)
            matches = [(i, j) for i, j in zip(rows, cols, strict=True) if cost[i, j] < 1.0]
        fn += len(gts) - len(matches)
        fp += len(preds) - len(matches)
        for i, j in matches:
            identity, label = gts[i][0], preds[j][0]
            pair_counts[(identity, label)] += 1
            if identity in last_match and last_match[identity] != label:
                switches += 1
            last_match[identity] = label
    mota = 1.0 - (fn + fp + switches) / gt_total if gt_total else 0.0
    idf1 = _idf1(pair_counts, gt_total, pred_total)
    return MotResult(
        mota=mota,
        idf1=idf1,
        id_switches=switches,
        false_negatives=fn,
        false_positives=fp,
        gt_boxes=gt_total,
        gt_ids=len(gt_ids),
        pred_ids=len(pred_ids),
    )


def _idf1(pair_counts: dict[tuple[str, str], int], gt_total: int, pred_total: int) -> float:
    """IDF1 : appariement global identité réelle <-> numéro prédit."""
    if gt_total + pred_total == 0:
        return 0.0
    if not pair_counts:
        return 0.0
    gts = sorted({g for g, _ in pair_counts})
    preds = sorted({p for _, p in pair_counts})
    weights = np.zeros((len(gts), len(preds)))
    for (g, p), count in pair_counts.items():
        weights[gts.index(g), preds.index(p)] = count
    rows, cols = linear_sum_assignment(-weights)
    idtp = float(weights[rows, cols].sum())
    return 2.0 * idtp / (gt_total + pred_total)
