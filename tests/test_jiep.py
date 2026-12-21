"""JieP (Cai et al., ICCV 2017), NumPy reference."""

import numpy as np
import pytest

import intrinsic_decomp as idc
from intrinsic_decomp import ops, synthetic


@pytest.fixture(scope="module")
def dark_image():
    rng = np.random.default_rng(7)
    h, w = 40, 56
    yy, xx = np.mgrid[0:h, 0:w]
    albedo = np.where(((xx // 7 + yy // 9) % 2)[..., None] == 0, [0.8, 0.5, 0.3], [0.3, 0.4, 0.7])
    light = 0.04 + 0.3 * (xx / w) ** 2 + 0.02 * rng.uniform(size=(h, w))
    return np.clip(albedo * light[..., None], 0, 1)


def test_defaults_are_the_papers():
    p = idc.Jiep2017Params()
    assert (p.alpha, p.beta, p.lam, p.eps, p.max_iter) == (1e-3, 1e-4, 0.25, 1e-2, 20)


BAD = [{"lam": -1.0}, {"eps_w": 0.0}, {"max_iter": 0}, {"cg_max_iter": 2.5}, {"sigma": 0.0}]


@pytest.mark.parametrize("kw", BAD)
def test_invalid_params(kw):
    with pytest.raises(ValueError):
        idc.Jiep2017Params(**kw).validate()


def test_output_shapes_ranges_and_history(dark_image):
    res = idc.decompose(dark_image, "jiep2017", backend="numpy")
    h, w, _ = dark_image.shape
    assert res.reflectance.shape == (h, w, 3) and res.shading.shape == (h, w)
    assert np.isfinite(res.reflectance).all() and (res.shading > 0).all()
    assert 1 <= res.iterations <= 20 and len(res.history["rel_r"]) == res.iterations


def test_reconstructs_the_value_channel(dark_image):
    res = idc.decompose(dark_image, "jiep2017", backend="numpy")
    v = ops.value_channel(dark_image)
    assert np.abs(ops.value_channel(res.reflectance) * res.shading - v).mean() < 0.05 * v.mean()


def test_large_lambda_pulls_illumination_to_the_bright_channel(dark_image):
    b = ops.max3(ops.value_channel(dark_image))
    weak = idc.decompose(dark_image, "jiep2017", params=idc.Jiep2017Params(lam=0.01), backend="numpy")
    strong = idc.decompose(dark_image, "jiep2017", params=idc.Jiep2017Params(lam=100.0), backend="numpy")
    assert np.abs(strong.shading - b).mean() < np.abs(weak.shading - b).mean()
    assert np.abs(strong.shading - b).mean() < 0.05 * b.mean()


def test_stripes_test_runs():
    res = idc.decompose(synthetic.lowlight_stripes(16, 64), "jiep2017", backend="numpy")
    assert np.isfinite(res.shading).all()
