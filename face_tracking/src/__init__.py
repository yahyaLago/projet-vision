"""Pipeline académique de détection et de suivi de visages en vidéo.

Le paquet expose les quatre phases du sujet : prétraitement, détection,
suivi multi-visages et inférence des trajectoires, plus l'évaluation.
"""

from src.utils import BBox, Track

__all__ = ["BBox", "Track"]
__version__ = "1.0.0"
