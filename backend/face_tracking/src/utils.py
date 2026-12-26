"""Outils transverses : configuration, journalisation, géométrie des boîtes.

Ce module ne dépend d'aucune autre couche du pipeline. Il définit les
structures ``BBox`` et ``Track`` partagées par la détection, le suivi et
l'évaluation.

Example:
    >>> from src.utils import BBox, iou
    >>> a = BBox(0, 0, 10, 10)
    >>> b = BBox(0, 0, 10, 10)
    >>> iou(a, b)
    1.0
"""

from __future__ import annotations

import logging
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger(__name__)


def project_root() -> Path:
    """Retourne la racine du projet ``face_tracking``.

    Returns:
        Chemin absolu du dossier qui contient ``config/`` et ``src/``.
    """
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge le fichier YAML de configuration.

    Args:
        path: Chemin du YAML. Si absent, ``config/config.yaml`` est utilisé.

    Returns:
        Dictionnaire de configuration.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si le YAML est vide ou n'est pas un mapping.
    """
    config_path = Path(path) if path else project_root() / "config" / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration introuvable : {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration invalide (mapping attendu) : {config_path}")
    return loaded


def setup_logging(config: dict[str, Any]) -> None:
    """Configure le journal racine à partir de la section ``logging``.

    Args:
        config: Configuration complète du projet.

    Raises:
        KeyError: Si la section ``logging`` est absente.
    """
    level_name = str(config["logging"]["level"]).upper()
    level = getattr(logging, level_name, logging.INFO)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            LOGGER.debug("Impossible de forcer l'encodage UTF-8 de la console.")
    logging.basicConfig(
        level=level,
        format=str(config["logging"]["format"]),
        force=True,
    )


def download_file(url: str, destination: Path, timeout: int = 120) -> Path:
    """Télécharge un fichier si besoin, avec un User-Agent explicite.

    Args:
        url: Adresse HTTP(S).
        destination: Chemin local. Le dossier parent est créé.
        timeout: Délai réseau en secondes.

    Returns:
        Chemin local du fichier, déjà présent ou juste téléchargé.

    Raises:
        OSError: Si le téléchargement ou l'écriture échoue.
        urllib.error.URLError: Si le serveur est injoignable.
    """
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Telechargement de %s", url)
    request = urllib.request.Request(
        url, headers={"User-Agent": "face-tracking-academic/1.0"}
    )
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(
            request, timeout=timeout
        ) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    LOGGER.info(
        "Fichier enregistre : %s (%d octets)", destination, destination.stat().st_size
    )
    return destination


def resolve_path(relative: str | Path) -> Path:
    """Résout un chemin relatif à la racine du projet.

    Args:
        relative: Chemin relatif ou déjà absolu.

    Returns:
        Chemin absolu.
    """
    path = Path(relative)
    if path.is_absolute():
        return path
    return project_root() / path


def ensure_dir(path: str | Path) -> Path:
    """Crée un dossier s'il n'existe pas.

    Args:
        path: Dossier à créer, relatif à la racine ou absolu.

    Returns:
        Chemin absolu du dossier.
    """
    folder = resolve_path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@dataclass
class BBox:
    """Boîte englobante axis-aligned en pixels.

    Attributes:
        x: Coin supérieur gauche, abscisse.
        y: Coin supérieur gauche, ordonnée.
        w: Largeur en pixels.
        h: Hauteur en pixels.
        confidence: Score de confiance dans [0, 1].
        label: Nom de la classe détectée.
        landmarks: Cinq points du visage (yeux, nez, coins de la bouche) en
            ``(x1, y1, …, x5, y5)``, fournis par YuNet ; ``None`` sinon. Ils
            servent à aligner le visage pour l'empreinte SFace. Ignorés dans
            les comparaisons de boîtes.
    """

    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0
    label: str = "face"
    landmarks: tuple[float, ...] | None = field(default=None, compare=False, repr=False)

    @property
    def center(self) -> tuple[float, float]:
        """Centre géométrique ``(cx, cy)``."""
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> float:
        """Aire en pixels carrés. Une boîte dégénérée a une aire nulle."""
        return max(0.0, self.w) * max(0.0, self.h)

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        """Convertit la boîte en entiers ``(x, y, w, h)`` pour OpenCV.

        Returns:
            Tuple d'entiers. La largeur et la hauteur valent au moins 0.
        """
        return (
            int(round(self.x)),
            int(round(self.y)),
            max(0, int(round(self.w))),
            max(0, int(round(self.h))),
        )

    def clamp(self, width: int, height: int) -> BBox:
        """Ramène la boîte à l'intérieur d'une image.

        Args:
            width: Largeur de l'image en pixels.
            height: Hauteur de l'image en pixels.

        Returns:
            Nouvelle boîte bornée. L'originale n'est pas modifiée.

        Raises:
            ValueError: Si les dimensions de l'image ne sont pas positives.
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"Dimensions d'image invalides : {width}x{height}")
        x1 = min(max(self.x, 0.0), float(width - 1))
        y1 = min(max(self.y, 0.0), float(height - 1))
        x2 = min(max(self.x + self.w, 0.0), float(width))
        y2 = min(max(self.y + self.h, 0.0), float(height))
        return BBox(
            x=x1,
            y=y1,
            w=max(0.0, x2 - x1),
            h=max(0.0, y2 - y1),
            confidence=self.confidence,
            label=self.label,
            landmarks=self.landmarks,
        )


@dataclass
class Track:
    """Piste d'un visage : identité stable et historique du centre.

    Attributes:
        track_id: Identifiant unique croissant.
        bbox: Dernière boîte estimée.
        misses: Échecs consécutifs (mise à jour ou association).
        hits: Nombre de détections associées à cette piste.
        trajectory: Liste ``(frame, cx, cy)``.
        alive: Faux lorsque la piste a été abandonnée.
        confirmed: Faux pour un fragment : une piste « à l'essai » disparue
            avant d'être confirmée (mauvaise image d'un visage déjà suivi).
            Elle n'est pas comptée comme une personne.
        tentative: Vrai pendant la période d'essai : l'affichage montre
            « ? » au lieu d'un numéro qui pourrait encore changer.
        person_id: Numéro de **personne** affiché (1, 2, 3… sans trou),
            attribué seulement quand la piste est confirmée. ``track_id``
            reste un numéro interne, consommé aussi par les fragments.
    """

    track_id: int
    bbox: BBox
    misses: int = 0
    hits: int = 1
    trajectory: list[tuple[int, float, float]] = field(default_factory=list)
    observations: list[tuple[int, float, float, float, float]] = field(
        default_factory=list
    )
    alive: bool = True
    confirmed: bool = True
    tentative: bool = False
    person_id: int | None = None

    @property
    def label(self) -> str:
        """Texte affiché : le numéro de personne, ou ``?`` pendant l'essai."""
        return "?" if self.person_id is None else str(self.person_id)

    def append_center(self, frame_index: int) -> None:
        """Ajoute le centre et la boîte courants.

        Args:
            frame_index: Indice de la frame dans la séquence.

        ``trajectory`` stocke ``(frame, cx, cy)``. ``observations`` stocke
        ``(frame, x, y, w, h)`` pour l'export CSV fidèle à chaque frame.
        """
        cx, cy = self.bbox.center
        self.trajectory.append((frame_index, cx, cy))
        self.observations.append(
            (frame_index, self.bbox.x, self.bbox.y, self.bbox.w, self.bbox.h)
        )


def iou(first: BBox, second: BBox) -> float:
    """Calcule l'intersection sur l'union de deux boîtes.

    Args:
        first: Première boîte.
        second: Seconde boîte.

    Returns:
        IoU dans [0, 1]. Vaut 0 si l'union est nulle.

    Example:
        >>> iou(BBox(0, 0, 10, 10), BBox(10, 10, 10, 10))
        0.0
    """
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.w, second.x + second.w)
    bottom = min(first.y + first.h, second.y + second.h)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = first.area + second.area - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


def mean_iou(pairs: list[tuple[BBox, BBox]]) -> float:
    """Moyenne des IoU d'une liste de paires appariées.

    Args:
        pairs: Couples (prédiction, vérité terrain).

    Returns:
        IoU moyen, ou 0.0 si la liste est vide.
    """
    if not pairs:
        return 0.0
    return float(sum(iou(pred, gt) for pred, gt in pairs) / len(pairs))
