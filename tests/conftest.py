import numpy as np
import pytest


def make_test_image(h: int, w: int, seed: int) -> np.ndarray:
    """Smooth shading × Voronoi albedo, values in [0, 1] (mirrors go/decomp testImage)."""
    rng = np.random.default_rng(seed)
    albedo = np.array([[0.8, 0.3, 0.2], [0.2, 0.6, 0.3], [0.3, 0.3, 0.9], [0.9, 0.9, 0.8]])
    centers = rng.uniform(size=(4, 2)) * [w, h]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx[..., None] - centers[:, 0], yy[..., None] - centers[:, 1])
    label = d.argmin(axis=-1)
    shading = 0.35 + 0.6 * (0.5 + 0.5 * np.sin(xx / 9) * np.cos(yy / 13))
    return albedo[label] * shading[..., None]


@pytest.fixture
def small_images():
    return [make_test_image(40, 60, 11), make_test_image(37, 53, 12), make_test_image(48, 80, 13)]
