"""STAR (Xu et al., TIP 2020), NumPy reference."""

import numpy as np
import pytest

import intrinsic_decomp as idc
from intrinsic_decomp import ops, synthetic


@pytest.fixture(scope="module")
def dark_image():
    rng = np.random.default_rng(5)
    h, w = 40, 56
    yy, xx = np.mgrid[0:h, 0:w]
    albedo = np.where(((xx // 7 + yy // 9) % 2)[..., None] == 0, [0.8, 0.5, 0.3], [0.3, 0.4, 0.7])
    light = 0.04 + 0.3 * (xx / w) ** 2 + 0.02 * rng.uniform(size=(h, w))
    return np.clip(albedo * light[..., None], 0, 1)


def test_defaults_are_the_papers():
    p = idc.Star2020Params()
    assert (p.alpha, p.beta, p.gamma_s, p.gamma_t, p.eps, p.inner_iter, p.outer_iter) == (
        1e-3,
        1e-4,
        1.5,
        0.5,
        1e-2,
        20,
        4,
    )


BAD = [
    {"alpha": -1.0},
    {"gamma_s": 0.0},
    {"eps_w": 0.0},
    {"inner_iter": 0},
    {"outer_iter": 1.5},
    {"cg_tol": 0.0},
]


@pytest.mark.parametrize("kw", BAD)
def test_invalid_params(kw):
    with pytest.raises(ValueError):
        idc.Star2020Params(**kw).validate()


def test_output_shapes_ranges_and_history(dark_image):
    res = idc.decompose(dark_image, "star2020", backend="numpy")
    h, w, _ = dark_image.shape
    assert res.reflectance.shape == (h, w, 3) and res.shading.shape == (h, w)
    assert np.isfinite(res.reflectance).all() and (res.shading > 0).all()
    assert 1 <= res.iterations <= 80 and len(res.history["rel_l"]) == res.iterations


def test_reconstructs_the_value_channel(dark_image):
    res = idc.decompose(dark_image, "star2020", backend="numpy")
    v = ops.value_channel(dark_image)
    r_v = ops.value_channel(res.reflectance)  # = R_v · V/(V+σ)
    assert np.abs(r_v * res.shading - v).mean() < 0.05 * v.mean()


def test_illumination_is_smoother_than_the_input(dark_image):
    res = idc.decompose(dark_image, "star2020", backend="numpy")
    v = ops.value_channel(dark_image)

    def energy(u):
        return float(np.sum(ops.dx(u) ** 2 + ops.dy(u) ** 2) / np.sum(u**2))

    assert energy(res.shading) < energy(v)


def test_rgb_reflectance_keeps_hue(dark_image):
    res = idc.decompose(dark_image, "star2020", backend="numpy")
    ratio = res.reflectance / (dark_image + 1e-12)
    # the same factor scales R, G and B of a pixel (only V is replaced)
    assert np.allclose(ratio[..., 0], ratio[..., 2], rtol=1e-6)


def test_stripes_test_runs():
    img = synthetic.lowlight_stripes(16, 64)
    res = idc.decompose(img, "star2020", backend="numpy")
    assert np.isfinite(res.shading).all()
