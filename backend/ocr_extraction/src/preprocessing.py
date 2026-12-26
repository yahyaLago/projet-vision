"""Prétraitement : PDF vers images, débruitage, binarisation, redressement.

Example:
    >>> import numpy as np
    >>> from src.preprocessing import Preprocessor
    >>> from src.utils import load_config
    >>> image = np.full((40, 80), 255, dtype=np.uint8)
    >>> out = Preprocessor(load_config()).apply(image)
    >>> out.ndim
    2
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import ensure_poppler

LOGGER = logging.getLogger(__name__)


class Preprocessor:
    """Enchaîne les étapes activées dans ``preprocessing``."""

    def __init__(self, config: dict) -> None:
        """Stocke la configuration.

        Args:
            config: Configuration complète.
        """
        self.config = config
        self.settings = config["preprocessing"]

    def apply(
        self, image: np.ndarray, factor: float | None = None, sharpen: bool = False
    ) -> np.ndarray:
        """Prétraite une page.

        Args:
            image: Image BGR ou gris.
            factor: Facteur d'agrandissement imposé à une petite image (relecture
                avec un autre réglage). ``None`` : facteur calculé.
            sharpen: Renforce les contours (masque flou) avant l'OCR.

        Returns:
            Image ``uint8`` à un canal, binarisée si l'option est active.

        Raises:
            ValueError: Si l'image est vide.
        """
        self._validate(image)
        current = self.upscale_small(image, factor)
        if self.settings["grayscale"] or current.ndim == 3:
            current = self._gray(current)
        if self.settings["denoise"]:
            current = self._denoise(current)
        if sharpen:
            blurred = cv2.GaussianBlur(current, (0, 0), 3)
            current = cv2.addWeighted(current, 1.8, blurred, -0.8, 0)
        if self.settings["deskew"]:
            current, _angle = self.deskew(current)
        if self.settings["binarize"]:
            current = self.binarize(current)
        return current

    def is_small(self, image: np.ndarray) -> bool:
        """Vrai si l'image est assez petite pour être agrandie avant l'OCR."""
        below = int(self.settings.get("upscale_below_pixels", 0) or 0)
        return below > 0 and image.shape[0] * image.shape[1] < below

    def upscale_small(self, image: np.ndarray, factor: float | None = None) -> np.ndarray:
        """Agrandit une image trop petite pour que l'OCR lise ses lettres."""
        if not self.is_small(image):
            return image
        below = int(self.settings.get("upscale_below_pixels", 0) or 0)
        pixels = image.shape[0] * image.shape[1]
        if factor is None:
            target = float(self.settings.get("upscale_target_pixels", below * 4))
            factor = min(4.0, (target / pixels) ** 0.5)
        if factor <= 1.0:
            return image
        LOGGER.info(
            "Petite image (%sx%s) agrandie x%.1f pour l'OCR.",
            image.shape[1],
            image.shape[0],
            factor,
        )
        return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)

    def pdf_to_images(self, path: str | Path) -> list[np.ndarray]:
        """Convertit chaque page PDF en image BGR.

        Args:
            path: Fichier PDF.

        Returns:
            Une image par page, à la résolution ``dpi`` de la configuration.

        Raises:
            FileNotFoundError: Si le PDF n'existe pas.
            RuntimeError: Si Poppler n'est pas installé.
            ValueError: Si le PDF ne contient aucune page.
        """
        pdf_path = Path(path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF introuvable : {pdf_path}")
        poppler = ensure_poppler(self.config)
        try:
            from pdf2image import convert_from_path
        except ImportError as exc:
            raise RuntimeError("Le paquet pdf2image n'est pas installe.") from exc
        pages = convert_from_path(
            str(pdf_path),
            dpi=int(self.settings["dpi"]),
            poppler_path=poppler,
        )
        if not pages:
            raise ValueError(f"PDF sans page : {pdf_path}")
        images = [cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR) for page in pages]
        LOGGER.info("%s page(s) extraites de %s", len(images), pdf_path.name)
        return images

    def binarize(self, gray: np.ndarray) -> np.ndarray:
        """Binarise par Otsu ou par seuillage adaptatif.

        Args:
            gray: Image à un canal.

        Returns:
            Image binaire ``uint8``.

        Raises:
            ValueError: Si la méthode configurée est inconnue.
        """
        method = str(self.settings["binarize_method"]).lower()
        if method == "otsu":
            _threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary
        if method == "adaptive":
            block = int(self.settings["adaptive_block_size"])
            if block % 2 == 0:
                block += 1
            return cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block,
                int(self.settings["adaptive_c"]),
            )
        raise ValueError(f"Methode de binarisation inconnue : {method}")

    def deskew(self, gray: np.ndarray) -> tuple[np.ndarray, float]:
        """Estime l'inclinaison et redresse l'image si l'angle est plausible.

        L'angle vient de ``cv2.minAreaRect`` sur les pixels d'encre. Il est
        ignoré au-delà de ``max_deskew_degrees`` pour ne pas coucher une page
        déjà droite dont le rectangle minimal est ambigu.

        Args:
            gray: Image à un canal.

        Returns:
            Couple (image redressée, angle appliqué en degrés).
        """
        angle = self.estimate_skew(gray)
        limit = float(self.settings["max_deskew_degrees"])
        if abs(angle) < 0.3 or abs(angle) > limit:
            return gray, 0.0
        height, width = gray.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        LOGGER.debug("Deskew de %.2f degres.", angle)
        return rotated, angle

    def estimate_skew(self, gray: np.ndarray) -> float:
        """Estime l'angle d'inclinaison du texte, en degrés.

        Args:
            gray: Image à un canal.

        Returns:
            Angle à appliquer avec ``warpAffine``. 0 si l'encre est insuffisante.
        """
        edges = cv2.Canny(
            gray,
            int(self.settings["canny_low"]),
            int(self.settings["canny_high"]),
        )
        lines = cv2.HoughLines(edges, 1, np.pi / 180.0, int(self.settings["hough_threshold"]))
        if lines is not None and len(lines) >= 3:
            skews: list[float] = []
            limit = float(self.settings["max_deskew_degrees"])
            for line in lines[:50]:
                theta = float(line[0][1])
                skew = (theta * 180.0 / np.pi) - 90.0
                if abs(skew) <= limit:
                    skews.append(skew)
            if len(skews) >= 3:
                return float(np.median(np.asarray(skews, dtype=np.float64)))
        ink = (
            gray
            if float(gray.mean()) < 127
            else cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        )
        coords = np.column_stack(np.where(ink > 0))
        if len(coords) < int(self.settings["min_deskew_points"]):
            return 0.0
        angle = float(cv2.minAreaRect(coords)[-1])
        if angle < -45.0:
            angle = 90.0 + angle
        if abs(angle) > float(self.settings["max_deskew_degrees"]):
            return 0.0
        return angle

    def save_comparison(
        self, before: np.ndarray, after: np.ndarray, destination: str | Path
    ) -> Path:
        """Enregistre la page avant et après prétraitement.

        Args:
            before: Image d'origine.
            after: Image prétraitée.
            destination: Chemin PNG.

        Returns:
            Chemin écrit.

        Raises:
            ValueError: Si une image est vide.
        """
        self._validate(before)
        self._validate(after)
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        self._show(axes[0], before, "Avant")
        self._show(axes[1], after, "Apres")
        figure.tight_layout()
        figure.savefig(output, dpi=120)
        plt.close(figure)
        return output

    def _denoise(self, gray: np.ndarray) -> np.ndarray:
        """Flou gaussien léger. Le noyau vient de la configuration."""
        kernel = int(self.settings["denoise_kernel"])
        if kernel % 2 == 0:
            kernel += 1
        if kernel < 3:
            return gray
        return cv2.GaussianBlur(gray, (kernel, kernel), 0)

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        """Convertit en niveaux de gris si besoin."""
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _validate(image: np.ndarray) -> None:
        """Refuse une image vide.

        Raises:
            ValueError: Image absente ou sans pixel.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Image vide.")

    @staticmethod
    def _show(axis: plt.Axes, image: np.ndarray, title: str) -> None:
        """Affiche une page en gris."""
        shown = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        axis.imshow(shown, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title)
        axis.axis("off")
