"""Test de fumée de l'interface web : elle se charge sans erreur."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).with_name("streamlit_app.py")


def test_app_loads_without_error() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 2
