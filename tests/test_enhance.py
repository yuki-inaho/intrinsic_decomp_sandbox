from types import SimpleNamespace

import numpy as np
import pytest

import intrinsic_decomp as idc
from intrinsic_decomp import enhance, metrics, synthetic


def _true_decomposition(h=96, w=256):
    x = np.arange(w)
    light = 0.05 * 8.0 ** (x / (w - 1))
    refl = np.where((x // 2) % 2 == 0, 0.45, 0.9)
    return SimpleNamespace(
        reflectance=np.tile(refl[None, :, None], (h, 1, 3)), shading=np.tile(light[None, :], (h, 1))
    )


def test_relight_of_the_true_decomposition_keeps_the_stripes_and_compresses_light():
    dec = _true_decomposition()
    out = enhance.relight(dec, gamma=2.2)
    np.testing.assert_allclose(out, dec.reflectance * dec.shading[..., None] ** (1 / 2.2), atol=1e-15)
    ill, stripes = metrics.lowlight_stripe_metrics(out)
    assert 2.0 <= stripes <= 2.1  # texture kept (the light gradient inside a stripe pair adds a little)
    gg_ill, gg_stripes = metrics.lowlight_stripe_metrics(enhance.global_gamma(synthetic.lowlight_stripes()))
    assert ill == pytest.approx(gg_ill, rel=1e-9)  # same illumination compression as a global gamma
    assert gg_stripes == pytest.approx(2.0 ** (1 / 2.2), rel=0.02)  # ... which also compresses the texture


def test_gamma_one_reproduces_the_input_and_output_is_clipped():
    dec = SimpleNamespace(reflectance=np.full((2, 2, 3), 2.0), shading=np.full((2, 2), 0.25))
    np.testing.assert_array_equal(enhance.relight(dec, gamma=1.0), np.full((2, 2, 3), 0.5))
    dec.shading = np.ones((2, 2))
    assert enhance.relight(dec).max() == 1.0


def test_invalid_gamma():
    with pytest.raises(ValueError):
        enhance.relight(_true_decomposition(), gamma=0)
    with pytest.raises(ValueError):
        enhance.global_gamma(np.zeros((2, 2, 3)), gamma=-1)


@pytest.mark.parametrize("method", ["fu2019", "star2020", "jiep2017"])
def test_every_method_brightens_a_dark_image(method):
    from conftest import make_test_image

    dark = synthetic.darken(make_test_image(32, 40, 5))
    out = enhance.relight(idc.decompose(dark, method, backend="auto"))
    assert out.mean() > 1.5 * dark.mean() and out.max() <= 1.0


def test_darken():
    img = np.full((2, 2, 3), 0.8)
    np.testing.assert_allclose(synthetic.darken(img, scale=0.25, gamma=1.5), 0.2**1.5)
