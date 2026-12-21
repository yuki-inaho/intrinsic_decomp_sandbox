import numpy as np
import pytest

from intrinsic_decomp import datasets


def test_four_cgintrinsics_samples_are_shipped():
    samples = datasets.cgintrinsics_samples()
    assert len(samples) == 4
    assert len({s.scene for s in samples}) == 4


@pytest.mark.parametrize("index", range(4))
def test_sample_arrays(index):
    s = datasets.cgintrinsics_samples()[index]
    assert s.image.shape == (480, 640, 3) and s.reflectance.shape == (480, 640, 3)
    assert s.mask.shape == (480, 640) and s.mask.dtype == bool
    for a in (s.image, s.reflectance):
        assert a.dtype == np.float64 and a.min() >= 0 and a.max() <= 1


def test_attribution_is_present():
    text = (datasets.CGINTRINSICS_DIR / "ATTRIBUTION.txt").read_text(encoding="utf8")
    assert "Creative Commons Attribution 4.0" in text and "Li" in text


def test_missing_directory_is_an_explicit_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch-dataset"):
        datasets.cgintrinsics_samples(tmp_path)
