"""Classifieur de lignes : TF-IDF caractères et indices de position.

Les étiquettes sont ``company``, ``date``, ``address``, ``total`` et
``other``. Le modèle est une régression logistique, sauvegardée avec joblib.

Example:
    >>> from src.line_classifier import LineExample, train_classifier
    >>> from src.utils import load_config
    >>> examples = [
    ...     LineExample("ACME CORPORATION", "company", 0.0),
    ...     LineExample("12/03/2024", "date", 0.2),
    ...     LineExample("12 RUE DE LA PAIX 75002 PARIS", "address", 0.4),
    ...     LineExample("TOTAL 12.50", "total", 0.8),
    ...     LineExample("MERCI DE VOTRE VISITE", "other", 0.9),
    ... ] * 8
    >>> model = train_classifier(examples, load_config())
    >>> model.predict_text("TOTAL 9.00", 0.8)[0]
    'total'
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.utils import OcrLine, resolve_path

LOGGER = logging.getLogger(__name__)

LABELS = ("company", "date", "address", "total", "other")


@dataclass(frozen=True)
class LineExample:
    """Ligne étiquetée pour l'entraînement.

    Attributes:
        text: Contenu de la ligne.
        label: Une des cinq classes.
        position: Position verticale relative, entre 0 et 1.
    """

    text: str
    label: str
    position: float


@dataclass
class LinePrediction:
    """Décision du classifieur pour une ligne.

    Attributes:
        label: Classe retenue.
        confidence: Probabilité de cette classe.
        probabilities: Distribution complète.
    """

    label: str
    confidence: float
    probabilities: dict[str, float]


class LineClassifier:
    """TF-IDF de caractères, traits de forme, régression logistique."""

    def __init__(self, config: dict) -> None:
        """Prépare les hyperparamètres, sans entraîner.

        Args:
            config: Configuration complète.
        """
        section = config["classifier"]
        self.config = config
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(int(section["ngram_min"]), int(section["ngram_max"])),
            max_features=int(section["max_features"]),
            lowercase=True,
        )
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=float(section["c_regularization"]),
            max_iter=int(section["max_iter"]),
            class_weight="balanced",
        )
        self._fitted = False

    def fit(self, examples: list[LineExample]) -> LineClassifier:
        """Entraîne le vectoriseur, le scaler et le classifieur.

        Args:
            examples: Lignes étiquetées. Toutes les classes n'ont pas besoin
                d'être présentes, mais il en faut au moins deux.

        Returns:
            ``self``, pour chaîner les appels.

        Raises:
            ValueError: S'il n'y a pas assez d'exemples ou une seule classe.
        """
        if len(examples) < 10:
            raise ValueError("Au moins 10 lignes etiquetees sont necessaires.")
        labels = [example.label for example in examples]
        if len(set(labels)) < 2:
            raise ValueError("Le classifieur a besoin d'au moins deux classes.")
        unknown = set(labels) - set(LABELS)
        if unknown:
            raise ValueError(f"Etiquettes inconnues : {sorted(unknown)}")
        matrix = self._matrix(
            [example.text for example in examples],
            [example.position for example in examples],
            fit=True,
        )
        self.model.fit(matrix, labels)
        self._fitted = True
        LOGGER.info("Classifieur entraine sur %s lignes.", len(examples))
        return self

    def predict(self, lines: list[OcrLine]) -> list[LinePrediction]:
        """Étiquette chaque ligne d'un document.

        Args:
            lines: Lignes OCR.

        Returns:
            Une prédiction par ligne, dans le même ordre.

        Raises:
            RuntimeError: Si le modèle n'a pas été entraîné ou chargé.
        """
        if not lines:
            return []
        self._check_fitted()
        positions = _positions(lines)
        matrix = self._matrix([line.text for line in lines], positions, fit=False)
        probabilities = self.model.predict_proba(matrix)
        class_names = list(self.model.classes_)
        predictions: list[LinePrediction] = []
        for row in probabilities:
            mapping = {
                name: float(score) for name, score in zip(class_names, row, strict=True)
            }
            label = max(mapping, key=mapping.get)
            predictions.append(
                LinePrediction(
                    label=label, confidence=mapping[label], probabilities=mapping
                )
            )
        return predictions

    def predict_text(self, text: str, position: float) -> tuple[str, float]:
        """Classe une ligne isolée. Utile pour les tests et le notebook.

        Args:
            text: Contenu.
            position: Position relative.

        Returns:
            Couple (étiquette, probabilité).
        """
        line = OcrLine(text=text, confidence=100.0, y=int(position * 1000), h=10)
        prediction = self.predict([line])[0]
        return prediction.label, prediction.confidence

    def save(self, path: str | Path | None = None) -> Path:
        """Sauvegarde les composants sérialisables.

        Args:
            path: Destination. Défaut : ``paths.classifier_path``.

        Returns:
            Chemin écrit.

        Raises:
            RuntimeError: Si le modèle n'est pas entraîné.
        """
        self._check_fitted()
        destination = resolve_path(path or self.config["paths"]["classifier_path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": self.vectorizer, "scaler": self.scaler, "model": self.model},
            destination,
        )
        LOGGER.info("Modele enregistre : %s", destination)
        return destination

    @classmethod
    def load(cls, config: dict, path: str | Path | None = None) -> LineClassifier:
        """Recharge un modèle joblib.

        Args:
            config: Configuration complète.
            path: Fichier alternatif.

        Returns:
            Classifieur prêt à prédire.

        Raises:
            FileNotFoundError: Si le fichier n'existe pas.
        """
        source = resolve_path(path or config["paths"]["classifier_path"])
        if not source.is_file():
            raise FileNotFoundError(f"Modele introuvable : {source}")
        payload = joblib.load(source)
        classifier = cls(config)
        classifier.vectorizer = payload["vectorizer"]
        classifier.scaler = payload["scaler"]
        classifier.model = payload["model"]
        classifier._fitted = True
        return classifier

    def _matrix(
        self, texts: list[str], positions: list[float], fit: bool
    ) -> csr_matrix:
        """Concatène le TF-IDF et les traits numériques normalisés."""
        if fit:
            text_matrix = self.vectorizer.fit_transform(texts)
            numeric = self.scaler.fit_transform(self._numeric(texts, positions))
        else:
            text_matrix = self.vectorizer.transform(texts)
            numeric = self.scaler.transform(self._numeric(texts, positions))
        return hstack([text_matrix, csr_matrix(numeric)]).tocsr()

    @staticmethod
    def _numeric(texts: list[str], positions: list[float]) -> np.ndarray:
        """Traits de position et de format, indépendants du lexique TF-IDF."""
        rows = []
        for text, position in zip(texts, positions, strict=True):
            letters = [char for char in text if char.isalpha()]
            digits = sum(char.isdigit() for char in text)
            upper = (
                sum(char.isupper() for char in letters) / len(letters)
                if letters
                else 0.0
            )
            rows.append(
                [
                    float(position),
                    upper,
                    digits / max(len(text), 1),
                    1.0 if re.search(r"\d+[.,]\d{2}", text) else 0.0,
                    min(len(text), 120) / 120.0,
                    float(len(text.split())),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def _check_fitted(self) -> None:
        """Lève une erreur claire si ``fit`` n'a pas été appelé.

        Raises:
            RuntimeError: Modèle non entraîné.
        """
        if not self._fitted:
            raise RuntimeError("Le classifieur de lignes n'est pas entraine.")


def train_classifier(examples: list[LineExample], config: dict) -> LineClassifier:
    """Entraîne et retourne un classifieur.

    Args:
        examples: Corpus étiqueté.
        config: Configuration complète.

    Returns:
        Modèle entraîné, non sauvegardé.
    """
    return LineClassifier(config).fit(examples)


def _positions(lines: list[OcrLine]) -> list[float]:
    """Position verticale relative. Sans coordonnées, l'indice de ligne suffit."""
    if not lines:
        return []
    if any(line.y for line in lines):
        bottom = max(line.y + line.h for line in lines) or 1
        return [line.y / bottom for line in lines]
    last = max(len(lines) - 1, 1)
    return [index / last for index in range(len(lines))]
