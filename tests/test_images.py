import numpy as np
import pytest

from intrinsic_decomp import images


def test_every_image_has_license_and_source():
    assert len(images.NATURAL_IMAGES) >= 3
    for info in images.NATURAL_IMAGES.values():
        assert info.license in ("CC0-1.0", "Public domain")
        assert info.author and info.source_url.startswith("http")


@pytest.mark.parametrize("name", list(images.NATURAL_IMAGES))
def test_load_returns_float_rgb(name):
    img = images.load(name)
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.float64
    assert img.min() >= 0 and img.max() <= 1
    assert img.shape[:2] == images.NATURAL_IMAGES[name].shape


def test_unknown_image_raises():
    with pytest.raises(KeyError):
        images.load("tomato")


def test_sources_file_lists_every_image():
    text = (images.REPO_ROOT / "data" / "SOURCES.md").read_text(encoding="utf8")
    for name in images.NATURAL_IMAGES:
        assert name in text
