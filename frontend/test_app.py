"""Tests de fumée de l'interface web : chaque page se charge sans erreur."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).with_name("streamlit_app.py")

PAGE_SCRIPT = """
import sys
sys.path.insert(0, {folder!r})
import streamlit_app
streamlit_app.{function}()
"""


def test_home_page_loads_without_error() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    html = " ".join(block.value for block in app.markdown)
    assert "Analyser un magasin" in html


@pytest.mark.parametrize(
    ("function", "title"),
    [
        ("face_page", "Clients : comptage et suivi"),
        ("ocr_page", "Tickets : lecture automatique"),
        ("store_page", "Bilan du point de vente"),
        ("results_page", "Résultats mesurés"),
    ],
)
def test_each_page_loads_without_error(function: str, title: str) -> None:
    script = PAGE_SCRIPT.format(folder=str(APP.parent), function=function)
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    assert title in " ".join(block.value for block in app.markdown)


def test_demo_analysis_shows_dashboard() -> None:
    """Clic réel sur « Lancer l'analyse » (démonstration) : tableau de bord sans erreur."""
    pytest.importorskip("cv2")
    face_models = APP.parents[1] / "backend" / "face_tracking" / "models"
    if not (face_models / "face_detection_yunet_2023mar.onnx").is_file():
        pytest.skip("Modèles absents (python main.py --download-models).")
    script = PAGE_SCRIPT.format(folder=str(APP.parent), function="face_page")
    app = AppTest.from_string(script, default_timeout=300).run()
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert not app.error, [block.value for block in app.error]
    html = " ".join(block.value for block in app.markdown)
    assert "Tableau de bord" in html
    assert "Personnes distinctes" in html


def test_store_example_shows_conversion() -> None:
    """Clic réel sur l'exemple du bilan : 12 tickets lus, conversion et panier moyen."""
    import shutil

    windows = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
    if shutil.which("tesseract") is None and not windows.is_file():
        pytest.skip("Tesseract absent.")
    script = PAGE_SCRIPT.format(folder=str(APP.parent), function="store_page")
    app = AppTest.from_string(script, default_timeout=900).run()
    next(button for button in app.button if "Exemple" in button.label).click().run()
    assert not app.exception, app.exception
    html = " ".join(block.value for block in app.markdown)
    assert "Taux de conversion" in html
    assert "40%" in html  # 12 tickets pour 30 clients
    assert "Panier moyen" in html


def test_one_click_demo_fills_the_store_page() -> None:
    """Clic réel sur « Démo en un clic » : vidéo + tickets + historique, puis le bilan."""
    import shutil

    pytest.importorskip("cv2")
    face_models = APP.parents[1] / "backend" / "face_tracking" / "models"
    windows = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
    if not (face_models / "face_detection_yunet_2023mar.onnx").is_file():
        pytest.skip("Modèles absents (python main.py --download-models).")
    if shutil.which("tesseract") is None and not windows.is_file():
        pytest.skip("Tesseract absent.")
    app = AppTest.from_file(str(APP), default_timeout=900).run()
    next(button for button in app.button if "Démo" in button.label).click().run()
    assert not app.exception, app.exception
    assert app.session_state["demo"] is True
    assert len(app.session_state["tickets"]) == 12
    entries, exits = app.session_state["passages"]
    assert entries >= 1 and exits >= 1  # la personne B sort puis revient
    script = PAGE_SCRIPT.format(folder=str(APP.parent), function="store_page")
    store = AppTest.from_string(script, default_timeout=120)
    for key in ("demo", "tickets", "clients", "passages", "demo_gif"):
        store.session_state[key] = app.session_state[key]
    store.run()
    assert not store.exception, store.exception
    html = " ".join(block.value for block in store.markdown)
    assert "Historique du point de vente" in html
    assert "Heure de pointe" in html
    assert "40%" in html  # 12 tickets pour 30 clients
