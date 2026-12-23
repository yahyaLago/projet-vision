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
        ("results_page", "Résultats mesurés"),
    ],
)
def test_each_page_loads_without_error(function: str, title: str) -> None:
    script = PAGE_SCRIPT.format(folder=str(APP.parent), function=function)
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    assert title in " ".join(block.value for block in app.markdown)
