"""Réglages communs des tests de l'interface."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def separate_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chaque test écrit dans sa propre base : le vrai historique n'est jamais touché."""
    monkeypatch.setenv("PROJET_VISION_DB", str(tmp_path / "historique.sqlite"))
    import history

    monkeypatch.setattr(history, "DEMO_PATH", tmp_path / "demo.sqlite")
