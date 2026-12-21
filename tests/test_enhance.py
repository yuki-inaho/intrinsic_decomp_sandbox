import numpy as np
from conftest import make_test_image

import intrinsic_decomp as ifu
from intrinsic_decomp import enhance


def test_low_light_enhancement_brightens():
    dark = make_test_image(32, 40, 5) * 0.25
    res = ifu.decompose(dark, backend="go-parallel")
    out = enhance.low_light(dark, res.shading)
    assert out.shape == dark.shape and out.min() >= 0 and out.max() <= 1
    assert out.mean() > 1.5 * dark.mean()


def test_gamma_one_returns_reflectance():
    # gamma = 1 leaves S unchanged, so the output is the reflectance I / S
    img = make_test_image(16, 16, 6) * 0.5
    s = np.maximum(img.max(axis=2), 0.2)
    np.testing.assert_allclose(
        enhance.low_light(img, s, gamma=1.0, sigma=0.0), img / s[..., None], atol=1e-12
    )
