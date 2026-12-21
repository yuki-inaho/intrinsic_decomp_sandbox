"""Every Go backend must reproduce the NumPy reference of its method (the papers' equations)."""

import numpy as np
import pytest
from conftest import make_test_image

import intrinsic_decomp as idc

# (method, backend): tolerance on mean |ΔR| and mean |ΔS|
TOL = {
    ("fu2019", "go-naive"): 1e-6,
    ("fu2019", "go-parallel"): 1e-6,
    ("fu2019", "go-soa64"): 1e-6,
    ("fu2019", "go-soa32"): 2e-3,
    ("fu2019", "go-avx2"): 2e-3,
    ("fu2019", "go-avx512"): 2e-3,
    ("star2020", "go"): 1e-6,
    ("jiep2017", "go"): 1e-6,
}
# Retinex methods are run on darker versions of the test images (their use case).
SCALE = {"fu2019": 1.0, "star2020": 0.3, "jiep2017": 0.3}


@pytest.fixture(scope="module")
def references():
    imgs = [make_test_image(40, 60, 11), make_test_image(37, 53, 12), make_test_image(48, 80, 13)]
    cache = {}

    def get(method):
        if method not in cache:
            ims = [np.ascontiguousarray(img * SCALE[method]) for img in imgs]
            cache[method] = [(img, idc.decompose(img, method, backend="numpy")) for img in ims]
        return cache[method]

    return get


@pytest.mark.parametrize(("method", "backend"), list(TOL))
def test_backend_matches_numpy_reference(method, backend, references):
    if backend not in idc.available_backends(method):
        pytest.skip(f"{backend} is not available on this CPU")
    for img, ref in references(method):
        got = idc.decompose(img, method, backend=backend, workers=3)
        dr = np.mean(np.abs(got.reflectance - ref.reflectance))
        ds = np.mean(np.abs(got.shading - ref.shading))
        tol = TOL[(method, backend)]
        assert dr <= tol and ds <= tol, (img.shape, dr, ds)
        assert got.converged == ref.converged
        if tol < 1e-3:
            assert got.iterations == ref.iterations


def test_every_go_backend_is_covered():
    for method in idc.method_names():
        for b in idc.backends(method)[1:]:
            assert (method, b) in TOL, (method, b)
