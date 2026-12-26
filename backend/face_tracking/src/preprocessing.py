"""Prétraitement des frames : gris, égalisation d'histogramme et CLAHE.

Chaque étape est indépendante et commandée par ``config.yaml``. Le module
sait aussi exporter la comparaison avant/après et les histogrammes, pour
le rapport et le notebook.

Example:
    >>> import numpy as np
    >>> from src.preprocessing import Preprocessor
    >>> cfg = {"preprocessing": {"enabled": True, "grayscale": True,
    ...     "equalize_hist": True, "clahe": False, "clahe_clip_limit": 2.0,
    ...     "clahe_tile_grid": 8, "hist_bins": 256}}
    >>> image = np.full((16, 16, 3), 20, dtype=np.uint8)
    >>> out = Preprocessor(cfg).apply(image)
    >>> out.ndim
    2
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class PreprocessSettings:
    """Réglages de prétraitement lus depuis la configuration.

    Attributes:
        enabled: Si faux, ``apply`` renvoie l'image telle quelle.
        grayscale: Conversion BGR vers niveaux de gris.
        equalize_hist: ``cv2.equalizeHist`` sur la luminance.
        clahe: Égalisation adaptative limitée en contraste.
        clahe_clip_limit: Seuil de contraste CLAHE.
        clahe_tile_grid: Taille de la grille CLAHE (carrée).
        hist_bins: Nombre de bins des histogrammes exportés.
        auto_brighten: Éclaircit (correction gamma) une image **sombre**.
        dark_threshold: Luminosité moyenne (0-255) sous laquelle l'image est
            jugée sombre.
        brighten_target: Luminosité moyenne visée après correction.
    """

    enabled: bool
    grayscale: bool
    equalize_hist: bool
    clahe: bool
    clahe_clip_limit: float
    clahe_tile_grid: int
    hist_bins: int
    auto_brighten: bool = False
    dark_threshold: float = 60.0
    brighten_target: float = 40.0

    @classmethod
    def from_config(cls, config: dict) -> PreprocessSettings:
        """Construit les réglages depuis la section ``preprocessing``.

        Args:
            config: Configuration complète.

        Returns:
            Instance peuplée.

        Raises:
            KeyError: Si une clé obligatoire manque.
        """
        section = config["preprocessing"]
        return cls(
            enabled=bool(section["enabled"]),
            grayscale=bool(section["grayscale"]),
            equalize_hist=bool(section["equalize_hist"]),
            clahe=bool(section["clahe"]),
            clahe_clip_limit=float(section["clahe_clip_limit"]),
            clahe_tile_grid=int(section["clahe_tile_grid"]),
            hist_bins=int(section["hist_bins"]),
            auto_brighten=bool(section.get("auto_brighten", False)),
            dark_threshold=float(section.get("dark_threshold", 60)),
            brighten_target=float(section.get("brighten_target", 40)),
        )


class Preprocessor:
    """Applique le prétraitement configurable à une frame BGR.

    L'ordre est fixe : niveaux de gris (ou luminance Y si l'image reste en
    couleur), puis ``equalizeHist``, puis CLAHE. Désactiver une étape ne
    change pas l'ordre des autres.
    """

    def __init__(self, config: dict) -> None:
        """Initialise le préprocesseur.

        Args:
            config: Configuration complète du projet.
        """
        self.settings = PreprocessSettings.from_config(config)
        self._gamma_cache: tuple[float, np.ndarray] | None = None
        tile = self.settings.clahe_tile_grid
        self._clahe = cv2.createCLAHE(
            clipLimit=self.settings.clahe_clip_limit,
            tileGridSize=(tile, tile),
        )

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Prétraite une frame.

        Args:
            frame: Image BGR ou déjà en niveaux de gris, ``uint8``.

        Returns:
            Image prétraitée. Elle est en niveaux de gris si l'option
            ``grayscale`` est active, sinon en BGR.

        Raises:
            ValueError: Si la frame est vide ou n'est pas un tableau ``uint8``.
        """
        self._validate(frame)
        if not self.settings.enabled:
            return frame.copy()
        if self.settings.auto_brighten:
            frame = self.brighten_if_dark(frame)

        if self.settings.grayscale:
            gray = self._to_gray(frame)
            return self._enhance_gray(gray)

        if frame.ndim == 2:
            enhanced = self._enhance_gray(frame)
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        if not self.settings.equalize_hist and not self.settings.clahe:
            return frame.copy()

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = self._enhance_gray(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def brighten_if_dark(self, frame: np.ndarray) -> np.ndarray:
        """Éclaircit une image sombre par correction gamma ; sinon, la rend telle quelle.

        Mesuré : sans correction, YuNet ne détecte plus un visage sous ~5 %
        de la luminosité normale ; avec, il le détecte jusqu'à ~2 %. Une
        correction **douce** (luminosité visée 40/255) est la meilleure ; une
        correction forte (110) amplifie le bruit et fait chuter YuNet. Un
        simple gain créait de fausses détections.
        L'égalisation d'histogramme, elle, dégrade YuNet (voir le README).
        """
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        if mean >= self.settings.dark_threshold:
            return frame
        level = max(mean, 1.0) / 255.0
        gamma = math.log(self.settings.brighten_target / 255.0) / math.log(level)
        if self._gamma_cache is None or abs(self._gamma_cache[0] - gamma) > 0.02:
            table = np.power(np.arange(256) / 255.0, gamma) * 255.0
            self._gamma_cache = (gamma, np.clip(table, 0, 255).astype(np.uint8))
        return cv2.LUT(frame, self._gamma_cache[1])

    def histogram(self, image: np.ndarray) -> np.ndarray:
        """Calcule l'histogramme d'une image gris ou BGR.

        Args:
            image: Image ``uint8``.

        Returns:
            Histogramme de forme ``(bins,)`` en gris, ou ``(bins, 3)`` en BGR.

        Raises:
            ValueError: Si l'image est vide.
        """
        self._validate(image)
        bins = self.settings.hist_bins
        if image.ndim == 2:
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            return hist.reshape(-1)
        channels = [
            cv2.calcHist([image], [channel], None, [bins], [0, 256]).reshape(-1)
            for channel in range(image.shape[2])
        ]
        return np.stack(channels, axis=1)

    def save_comparison(
        self,
        before: np.ndarray,
        after: np.ndarray,
        destination: str | Path,
    ) -> Path:
        """Enregistre la frame avant/après et les deux histogrammes.

        Args:
            before: Image d'origine.
            after: Image prétraitée.
            destination: Chemin PNG de sortie.

        Returns:
            Chemin du fichier écrit.

        Raises:
            ValueError: Si une des images est vide.
        """
        self._validate(before)
        self._validate(after)
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)

        figure, axes = plt.subplots(2, 2, figsize=(10, 7))
        self._show(axes[0, 0], before, "Avant")
        self._show(axes[0, 1], after, "Apres")
        self._plot_hist(axes[1, 0], self.histogram(before), "Histogramme avant")
        self._plot_hist(axes[1, 1], self.histogram(after), "Histogramme apres")
        figure.tight_layout()
        figure.savefig(output, dpi=120)
        plt.close(figure)
        LOGGER.info("Comparaison de pretraitement enregistree : %s", output)
        return output

    def _enhance_gray(self, gray: np.ndarray) -> np.ndarray:
        """Égalise une image à un canal selon les drapeaux actifs."""
        enhanced = gray
        if self.settings.equalize_hist:
            enhanced = cv2.equalizeHist(enhanced)
        if self.settings.clahe:
            enhanced = self._clahe.apply(enhanced)
        return enhanced

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        """Convertit BGR en gris, ou renvoie la copie si déjà gris."""
        if frame.ndim == 2:
            return frame.copy()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _validate(frame: np.ndarray) -> None:
        """Vérifie qu'une frame est exploitable.

        Raises:
            ValueError: Frame absente, vide, ou de type inattendu.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Frame vide ou absente.")
        if frame.dtype != np.uint8:
            raise ValueError(f"Frame uint8 attendue, recu {frame.dtype}.")

    @staticmethod
    def _show(axis: plt.Axes, image: np.ndarray, title: str) -> None:
        """Affiche une image gris ou BGR sur un axe matplotlib."""
        if image.ndim == 2:
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(title)
        axis.axis("off")

    @staticmethod
    def _plot_hist(axis: plt.Axes, histogram: np.ndarray, title: str) -> None:
        """Trace un histogramme gris ou les trois canaux BGR."""
        if histogram.ndim == 1:
            axis.plot(histogram, color="black")
        else:
            for channel, color in enumerate(("blue", "green", "red")):
                axis.plot(histogram[:, channel], color=color)
        axis.set_title(title)
        axis.set_xlim(0, histogram.shape[0] - 1)
