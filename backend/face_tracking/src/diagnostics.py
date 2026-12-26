"""Diagnostic des images sans visage : *pourquoi* rien n'est détecté.

Lors d'un test réel à la webcam, aucun visage n'a été détecté pendant
environ 50 secondes, sans que le programme dise pourquoi. Ce module
observe chaque détection vide et, après une série, écrit la cause la plus
probable dans le journal, avec un conseil :

====================================  =======================================
Indice mesuré                         Cause probable
====================================  =======================================
luminosité moyenne < ``dark``         image trop sombre
luminosité moyenne > ``bright``       image surexposée ou contre-jour
écart-type des gris < ``flat``        image sans contraste (flou, brouillard)
YuNet voit un candidat sous le seuil  visage vu mais pas assez sûr (profil,
                                      flou, contre-jour) : seuil trop strict ?
sinon                                 personne dans le champ, ou visage trop
                                      près, trop loin ou coupé
====================================  =======================================

Exemple:
    >>> diagnosis = MissDiagnosis({"inference": {"diagnose_after": 2}})
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class _Window:
    """Mesures accumulées sur une série de détections vides."""

    brightness: list[float] = field(default_factory=list)
    contrast: list[float] = field(default_factory=list)
    rejected: list[float] = field(default_factory=list)

    def clear(self) -> None:
        self.brightness.clear()
        self.contrast.clear()
        self.rejected.clear()


class MissDiagnosis:
    """Explique les séries de détections vides.

    Args:
        config: Configuration complète. Clés lues dans ``inference`` :
            ``diagnose_after`` (détections vides consécutives avant un
            diagnostic, 0 pour désactiver), ``diagnose_dark``,
            ``diagnose_bright`` et ``diagnose_flat``.
        threshold: Seuil de score du détecteur, cité dans le conseil.
    """

    def __init__(self, config: dict, threshold: float | None = None) -> None:
        section = config.get("inference", {})
        self.after = int(section.get("diagnose_after", 30))
        self.dark = float(section.get("diagnose_dark", 50))
        self.bright = float(section.get("diagnose_bright", 210))
        self.flat = float(section.get("diagnose_flat", 20))
        self.threshold = threshold
        self.detections = 0
        self.empty = 0
        self.reports: list[str] = []
        self.causes: dict[str, int] = {}
        self._streak = 0
        self._window = _Window()

    def observe(
        self,
        frame: np.ndarray,
        detections: list,
        frame_index: int,
        best_rejected: float | None = None,
    ) -> str | None:
        """Enregistre une détection ; renvoie un diagnostic après une série vide.

        Args:
            frame: Image vue par le détecteur.
            detections: Visages trouvés sur cette image.
            frame_index: Indice de l'image, cité dans le message.
            best_rejected: Meilleur score refusé par le détecteur, s'il le fournit.

        Returns:
            Le message de diagnostic, ou ``None``.
        """
        self.detections += 1
        if detections:
            self._streak = 0
            self._window.clear()
            return None
        self.empty += 1
        self._streak += 1
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._window.brightness.append(float(gray.mean()))
        self._window.contrast.append(float(gray.std()))
        if best_rejected is not None:
            self._window.rejected.append(best_rejected)
        if self.after <= 0 or self._streak % self.after != 0:
            return None
        cause, message = self._explain()
        self.causes[cause] = self.causes.get(cause, 0) + 1
        text = f"Aucun visage depuis {self._streak} detections (image {frame_index}) : {message}"
        self.reports.append(text)
        LOGGER.warning(text)
        self._window.clear()
        return text

    def _explain(self) -> tuple[str, str]:
        """Cause la plus probable d'après la série en cours."""
        window = self._window
        brightness = float(np.median(window.brightness))
        contrast = float(np.median(window.contrast))
        seen = len(window.rejected) / max(len(window.brightness), 1)
        if brightness < self.dark:
            return "sombre", (
                f"image trop sombre (luminosite {brightness:.0f}/255). Eclairez le "
                "visage. (N'activez pas l'egalisation d'histogramme avec YuNet : "
                "elle fait chuter sa detection, voir le README.)"
            )
        if brightness > self.bright:
            return "surexposee", (
                f"image surexposee (luminosite {brightness:.0f}/255) : contre-jour ou "
                "lumiere directe. Tournez-vous vers la lumiere."
            )
        if seen >= 0.3 and window.rejected:
            best = max(window.rejected)
            advice = (
                f" Essayez detection.yunet.score_threshold: {max(best - 0.05, 0.3):.2f}."
                if self.threshold
                else ""
            )
            limit = f" < seuil {self.threshold:.2f}" if self.threshold else ""
            return "pas_assez_sur", (
                f"un visage est vu dans {seen:.0%} des images, mais pas assez sur "
                f"(meilleur score {best:.2f}{limit}) : profil, flou ou contre-jour.{advice}"
            )
        if contrast < self.flat:
            return "sans_contraste", (
                f"image sans contraste (ecart-type {contrast:.0f}) : camera masquee, "
                "floue ou dans le brouillard."
            )
        return "aucun_candidat", (
            "aucun candidat. Personne dans le champ, ou visage trop pres, trop loin "
            "ou coupe par le bord de l'image."
        )

    def summary(self) -> str | None:
        """Bilan de fin : part des détections vides et causes rencontrées."""
        if not self.detections or not self.empty:
            return None
        share = self.empty / self.detections
        causes = ", ".join(f"{name} x{count}" for name, count in sorted(self.causes.items()))
        return (
            f"Detections sans visage : {self.empty}/{self.detections} ({share:.0%})"
            + (f". Causes diagnostiquees : {causes}." if causes else ".")
        )
