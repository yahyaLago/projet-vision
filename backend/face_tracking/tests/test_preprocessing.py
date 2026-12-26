"""Tests du prétraitement et de ses gardes."""

from pathlib import Path

import numpy as np
import pytest

from src.preprocessing import Preprocessor


def _config(**flags: bool) -> dict:
    base = {
        "enabled": True,
        "grayscale": False,
        "equalize_hist": False,
        "clahe": False,
        "clahe_clip_limit": 2.0,
        "clahe_tile_grid": 8,
        "hist_bins": 256,
    }
    base.update(flags)
    return {"preprocessing": base}


def test_empty_frame_raises() -> None:
    processor = Preprocessor(_config())
    with pytest.raises(ValueError):
        processor.apply(np.array([], dtype=np.uint8))


def test_grayscale_and_equalize_changes_low_contrast() -> None:
    image = np.full((32, 32, 3), 12, dtype=np.uint8)
    image[8:24, 8:24] = 28
    processor = Preprocessor(_config(grayscale=True, equalize_hist=True))
    output = processor.apply(image)
    assert output.ndim == 2
    assert output.dtype == np.uint8
    assert int(output.max()) > int(image.max())


def test_clahe_runs_on_color() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, :20] = 30
    image[:, 20:] = 180
    output = Preprocessor(_config(clahe=True)).apply(image)
    assert output.shape == image.shape
    assert not np.array_equal(output, image)


def test_disabled_is_identity() -> None:
    image = np.full((16, 16, 3), 40, dtype=np.uint8)
    output = Preprocessor(_config(enabled=False, equalize_hist=True)).apply(image)
    assert np.array_equal(output, image)


def test_comparison_figure(tmp_path: Path) -> None:
    image = np.full((24, 24, 3), 15, dtype=np.uint8)
    image[4:18, 4:18] = 50
    processor = Preprocessor(_config(grayscale=True, equalize_hist=True))
    destination = processor.save_comparison(
        image, processor.apply(image), tmp_path / "cmp.png"
    )
    assert destination.is_file()
    assert destination.stat().st_size > 0
