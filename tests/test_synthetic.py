import numpy as np
import pytest

from intrinsic_decomp import baselines, synthetic


@pytest.mark.parametrize("kind", synthetic.KINDS)
def test_scene_is_deterministic_and_consistent(kind):
    a = synthetic.make_scene(3, kind, size=(64, 80))
    b = synthetic.make_scene(3, kind, size=(64, 80))
    np.testing.assert_array_equal(a.image, b.image)
    np.testing.assert_allclose(a.image, a.reflectance * a.shading[..., None], atol=1e-15)
    assert a.image.min() >= 0 and a.image.max() <= 1
    assert a.reflectance.shape == (64, 80, 3) and a.shading.shape == (64, 80)


@pytest.mark.parametrize("kind", synthetic.KINDS)
def test_reflectance_piecewise_constant_and_shading_smooth(kind):
    sc = synthetic.make_scene(5, kind, size=(96, 96))
    n_colors = len(np.unique(sc.reflectance.reshape(-1, 3), axis=0))
    assert 2 <= n_colors <= 40
    grad = np.abs(np.diff(sc.shading, axis=1)).mean() + np.abs(np.diff(sc.shading, axis=0)).mean()
    assert grad < 0.05


def test_default_scene_set_is_fixed():
    scenes = synthetic.evaluation_scenes()
    assert len(scenes) == 12
    assert [s.kind for s in scenes[:2]] == ["patches", "stripes_text"]
    assert scenes[0].image.shape == (256, 256, 3)


def test_overexposure_clips_more_with_exposure():
    sc = synthetic.make_scene(1, "patches", size=(64, 64))
    fracs = [synthetic.overexpose(sc.image, e)[1] for e in synthetic.EXPOSURES]
    assert fracs[0] == 0.0
    assert all(f2 >= f1 for f1, f2 in zip(fracs, fracs[1:], strict=False)) and fracs[-1] > 0.05
    img, _ = synthetic.overexpose(sc.image, 2.0)
    assert img.max() <= 1.0


def test_highlights_saturate_some_pixels():
    sc = synthetic.make_scene(2, "patches", size=(64, 64))
    img, frac = synthetic.add_highlights(sc, strength=1.5)
    assert 0 < frac < 0.5 and img.max() <= 1.0


def test_baselines_satisfy_shading_bound():
    sc = synthetic.make_scene(4, "stripes_text", size=(32, 32))
    for fn in (baselines.constant_shading, baselines.luminance_shading):
        r, s = fn(sc.image)
        assert np.all(s >= sc.image.max(axis=2) - 1e-12)
        np.testing.assert_allclose(r * s[..., None], sc.image, atol=1e-12)
