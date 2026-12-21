"""Every Go backend must reproduce the NumPy reference (the paper's equations)."""

import numpy as np
import pytest

import intrinsic_decomp as ifu

TOL = {
    "go-naive": 1e-6,
    "go-parallel": 1e-6,
    "go-soa64": 1e-6,
    "go-soa32": 2e-3,
    "go-avx2": 2e-3,
    "go-avx512": 2e-3,
}


@pytest.fixture(scope="module")
def references(request):
    from conftest import make_test_image

    imgs = [make_test_image(40, 60, 11), make_test_image(37, 53, 12), make_test_image(48, 80, 13)]
    return [(img, ifu.decompose(img, backend="numpy")) for img in imgs]


@pytest.mark.parametrize("backend", list(TOL))
def test_backend_matches_numpy_reference(backend, references):
    if backend not in ifu.available_backends():
        pytest.skip(f"{backend} is not available on this CPU")
    for img, ref in references:
        got = ifu.decompose(img, backend=backend, workers=3)
        dr = np.mean(np.abs(got.reflectance - ref.reflectance))
        ds = np.mean(np.abs(got.shading - ref.shading))
        assert dr <= TOL[backend] and ds <= TOL[backend], (img.shape, dr, ds)
        assert got.converged == ref.converged
        if TOL[backend] < 1e-3:
            assert got.iterations == ref.iterations
