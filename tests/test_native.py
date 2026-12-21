import numpy as np
import pytest
from conftest import make_test_image

import intrinsic_decomp as ifu
from intrinsic_decomp import _native
from intrinsic_decomp.errors import BackendUnavailableError, NativeError


def test_library_loads_and_reports_version():
    assert _native.version() == ifu.__version__


def test_available_backends_include_portable_ones():
    names = ifu.available_backends()
    for b in ("numpy", "go-naive", "go-parallel", "go-soa64", "go-soa32"):
        assert b in names
    assert set(names) <= set(ifu.BACKENDS)


def test_unknown_backend_raises():
    with pytest.raises(BackendUnavailableError):
        ifu.decompose(make_test_image(8, 8, 1), backend="go-quantum")


def test_unavailable_backend_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(_native, "backend_unavailable_reason", lambda name: "CPU lacks AVX-512F")
    with pytest.raises(BackendUnavailableError, match="AVX-512F"):
        _native.decompose_native(make_test_image(8, 8, 1), ifu.Params(), "go-avx512", 1)


def test_auto_reports_the_backend_it_used():
    res = ifu.decompose(make_test_image(16, 16, 2), backend="auto")
    assert res.backend in ifu.api.AUTO_ORDER


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((8, 8)),
        np.zeros((8, 8, 4)),
        np.full((8, 8, 3), 1.5),
        np.full((8, 8, 3), np.nan),
        np.zeros((1, 8, 3)),
        np.zeros((8, 8, 3), dtype=np.int32),
    ],
)
def test_invalid_images_raise(bad):
    with pytest.raises(ValueError):
        ifu.decompose(bad, backend="go-naive")


def test_uint8_input_is_scaled():
    img = (make_test_image(12, 12, 3) * 255).astype(np.uint8)
    a = ifu.decompose(img, backend="go-naive")
    b = ifu.decompose(img.astype(np.float64) / 255, backend="go-naive")
    np.testing.assert_array_equal(a.shading, b.shading)


def test_go_core_reports_invalid_params():
    img = np.ascontiguousarray(make_test_image(8, 8, 1))
    bad = ifu.Params.__new__(ifu.Params)
    object.__setattr__(bad, "__dict__", {**ifu.Params().__dict__, "sigma": -1.0})
    with pytest.raises(NativeError, match="Sigma"):
        _native.decompose_native(img, bad, "go-naive", 1)


def test_result_fields():
    res = ifu.decompose(make_test_image(20, 24, 4), backend="go-parallel", workers=2)
    assert res.reflectance.shape == (20, 24, 3) and res.shading.shape == (20, 24)
    assert res.iterations == len(res.eps_r) == len(res.eps_s)
    assert res.workers == 2 and res.elapsed_s > 0
    assert res.reconstruction.shape == (20, 24, 3)
