"""Ligne de comptage : entrées et sorties à la porte du magasin.

Une ligne virtuelle coupe l'image (verticale ou horizontale, à une position
réglable). Quand le centre d'un visage la franchit, c'est un **passage** :
une entrée dans un sens, une sortie dans l'autre.

Deux précautions évitent les faux passages :

- **Hystérésis** : un visage doit s'éloigner de la ligne d'au moins
  ``margin`` (part de la largeur ou de la hauteur) pour changer de côté. Un
  visage qui tremble sur la ligne ne compte pas dix passages.
- **Personnes confirmées seulement** : un passage fait pendant la période
  d'essai est retenu, puis gardé seulement si la piste reçoit un numéro de
  personne. Les fausses détections ne comptent donc pas.

Réglages (``counting_line`` dans config.yaml) : ``enabled``, ``orientation``
(``vertical`` ou ``horizontal``), ``position`` (0 à 1), ``entry_direction``
(``left_to_right``, ``right_to_left``, ``top_to_bottom``, ``bottom_to_top``)
et ``margin``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.utils import Track

ENTRY, EXIT = "entree", "sortie"


@dataclass
class Passage:
    """Un franchissement de la ligne."""

    track_id: int
    frame: int
    direction: str  # ENTRY ou EXIT
    person_id: int | None = None


class LineCounter:
    """Compte les passages image après image."""

    def __init__(self, settings: dict, width: int, height: int) -> None:
        self.vertical = str(settings.get("orientation", "vertical")) == "vertical"
        size = width if self.vertical else height
        self.width, self.height = width, height
        self.line = float(settings.get("position", 0.5)) * size
        self.margin = float(settings.get("margin", 0.03)) * size
        default = "left_to_right" if self.vertical else "top_to_bottom"
        entry = str(settings.get("entry_direction", default))
        # +1 : la coordonnée augmente (gauche → droite, haut → bas).
        self.entry_sign = 1 if entry in ("left_to_right", "top_to_bottom") else -1
        self.side: dict[int, int] = {}  # piste -> -1 (avant la ligne) ou +1 (après)
        self.passages: list[Passage] = []
        self.tracks: dict[int, Track] = {}

    def update(self, tracks: list[Track], frame: int) -> None:
        """Regarde la dernière position de chaque piste."""
        for track in tracks:
            if not track.trajectory:
                continue
            self.tracks[track.track_id] = track
            _index, cx, cy = track.trajectory[-1]
            value = cx if self.vertical else cy
            if value > self.line + self.margin:
                side = 1
            elif value < self.line - self.margin:
                side = -1
            else:
                continue  # dans la bande d'hystérésis : pas de décision
            previous = self.side.get(track.track_id)
            self.side[track.track_id] = side
            if previous is not None and previous != side:
                direction = ENTRY if side - previous == 2 * self.entry_sign else EXIT
                self.passages.append(Passage(track.track_id, frame, direction))

    def confirmed(self) -> list[Passage]:
        """Passages des pistes devenues des personnes (numéro attribué)."""
        result = []
        for passage in self.passages:
            track = self.tracks.get(passage.track_id)
            if track is not None and track.person_id is not None:
                passage.person_id = int(track.person_id)
                result.append(passage)
        return result

    def counts(self) -> tuple[int, int]:
        """(entrées, sorties) des personnes confirmées."""
        confirmed = self.confirmed()
        return (
            sum(1 for passage in confirmed if passage.direction == ENTRY),
            sum(1 for passage in confirmed if passage.direction == EXIT),
        )

    def draw(self, canvas: np.ndarray) -> None:
        """Ligne en pointillés cyan et compteurs, sur l'image (sur place)."""
        color, dash = (238, 211, 34), 14
        if self.vertical:
            x_line = int(self.line)
            for start in range(0, canvas.shape[0], dash * 2):
                cv2.line(canvas, (x_line, start), (x_line, start + dash), color, 2, cv2.LINE_AA)
            anchor = (min(x_line + 8, canvas.shape[1] - 170), canvas.shape[0] - 14)
        else:
            y_line = int(self.line)
            for start in range(0, canvas.shape[1], dash * 2):
                cv2.line(canvas, (start, y_line), (start + dash, y_line), color, 2, cv2.LINE_AA)
            anchor = (8, max(18, y_line - 8))
        entries, exits = self.counts()
        text = f"Entrees {entries}  Sorties {exits}"
        cv2.putText(canvas, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    def save(self, path: Path, frame_times: dict[int, float]) -> Path:
        """CSV : une ligne par passage confirmé."""
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["person_id", "track_id", "frame", "time_s", "sens"])
            for passage in self.confirmed():
                time_s = frame_times.get(passage.frame)
                writer.writerow([
                    passage.person_id,
                    passage.track_id,
                    passage.frame,
                    "" if time_s is None else f"{time_s:.2f}",
                    passage.direction,
                ])
        return path
