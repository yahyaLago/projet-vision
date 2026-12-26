"""Zones chaudes : où les clients restent le plus longtemps devant la caméra.

Chaque observation d'un visage numéroté (une image où il est vu) dépose une
petite tache de chaleur à la position de son centre, de la taille du visage.
Plus une personne reste longtemps au même endroit, plus la zone chauffe. La
carte est posée sur une image de la scène, en couleurs (noir → jaune).

L'image est aussi découpée en 3 × 3 zones (haut gauche … bas droite) : pour
chacune, la part du temps de présence et le nombre de personnes passées.
Un commerçant y lit directement l'emplacement le plus regardé de son rayon.

Seules les personnes numérotées comptent : les fragments en période d'essai
(fausses détections) ne chauffent rien.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.utils import Track

ROWS = ("haut", "milieu", "bas")
COLUMNS = ("gauche", "centre", "droite")
GRID = 3
SCALE = 4  # la carte est calculée 4 fois plus petite : rapide, et lissée


@dataclass
class Zone:
    """Une case de la grille 3 × 3."""

    name: str
    row: int
    column: int
    share: float  # part du temps de présence, entre 0 et 1
    people: int  # personnes distinctes passées dans la zone


def zone_name(row: int, column: int) -> str:
    """« haut gauche », « milieu centre » → « centre », « bas droite »."""
    if row == 1 and column == 1:
        return "centre"
    return f"{ROWS[row]} {COLUMNS[column]}"


def _counted(tracks: list[Track]) -> list[Track]:
    return [track for track in tracks if track.person_id is not None and track.observations]


def presence_map(tracks: list[Track], width: int, height: int) -> np.ndarray:
    """Carte de présence en flottants (taille de l'image), maximum 1.

    Une observation ajoute une gaussienne centrée sur le visage, d'écart
    type la moitié de sa largeur : un visage proche couvre plus de surface.
    """
    small_w, small_h = max(1, width // SCALE), max(1, height // SCALE)
    heat = np.zeros((small_h, small_w), np.float32)
    for track in _counted(tracks):
        for _frame, x_pos, y_pos, box_w, box_h in track.observations:
            cx = int((x_pos + box_w / 2) / SCALE)
            cy = int((y_pos + box_h / 2) / SCALE)
            if 0 <= cx < small_w and 0 <= cy < small_h:
                heat[cy, cx] += 1.0
    if heat.max() <= 0:
        return np.zeros((height, width), np.float32)
    faces = [box_w for track in _counted(tracks) for *_rest, box_w, _h in track.observations]
    sigma = max(2.0, float(np.median(faces)) / SCALE / 2)
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=sigma, sigmaY=sigma)
    heat /= heat.max()
    return cv2.resize(heat, (width, height), interpolation=cv2.INTER_LINEAR)


def zones(tracks: list[Track], width: int, height: int) -> list[Zone]:
    """Les 9 zones, de la plus fréquentée à la moins fréquentée."""
    seen = np.zeros((GRID, GRID), np.float64)
    visitors: dict[tuple[int, int], set[int]] = {}
    for track in _counted(tracks):
        for _frame, x_pos, y_pos, box_w, box_h in track.observations:
            column = min(GRID - 1, max(0, int((x_pos + box_w / 2) / max(width, 1) * GRID)))
            row = min(GRID - 1, max(0, int((y_pos + box_h / 2) / max(height, 1) * GRID)))
            seen[row, column] += 1
            visitors.setdefault((row, column), set()).add(int(track.person_id))
    total = seen.sum()
    result = [
        Zone(
            name=zone_name(row, column),
            row=row,
            column=column,
            share=float(seen[row, column] / total) if total else 0.0,
            people=len(visitors.get((row, column), set())),
        )
        for row in range(GRID)
        for column in range(GRID)
    ]
    return sorted(result, key=lambda zone: (-zone.share, zone.row, zone.column))


def render(background: np.ndarray, heat: np.ndarray, zone_list: list[Zone]) -> np.ndarray:
    """Carte posée sur la scène en gris, grille 3 × 3 et pourcentages."""
    scene = background if background.ndim == 3 else cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    canvas = (gray * 0.55).astype(np.uint8)
    colors = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = np.clip(heat * 1.4, 0, 0.85)[..., None]
    canvas = (canvas * (1 - alpha) + colors * alpha).astype(np.uint8)

    height, width = canvas.shape[:2]
    for index in range(1, GRID):
        x_line = width * index // GRID
        y_line = height * index // GRID
        cv2.line(canvas, (x_line, 0), (x_line, height), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.line(canvas, (0, y_line), (width, y_line), (200, 200, 200), 1, cv2.LINE_AA)
    font_scale = max(0.45, min(width, height) / 900)
    for zone in zone_list:
        if zone.share <= 0:
            continue
        text = f"{zone.share * 100:.0f} %"
        x_text = width * zone.column // GRID + 8
        y_text = height * zone.row // GRID + int(28 * font_scale / 0.6)
        cv2.putText(canvas, text, (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save(
    background: np.ndarray, tracks: list[Track], image_path: Path, csv_path: Path
) -> list[Zone]:
    """Écrit la carte (PNG) et le tableau des zones (CSV) ; renvoie les zones."""
    height, width = background.shape[:2]
    zone_list = zones(tracks, width, height)
    heat = presence_map(tracks, width, height)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), render(background, heat, zone_list))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["zone", "part_du_temps", "personnes"])
        for zone in zone_list:
            writer.writerow([zone.name, f"{zone.share:.4f}", zone.people])
    return zone_list
