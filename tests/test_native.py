import numpy as np
import pytest
from conftest import make_test_image

import intrinsic_decomp as idc
from intrinsic_decomp import _native
from intrinsic_decomp.errors import BackendUnavailableError, NativeError


def test_library_loads_and_reports_version():
    assert _native.version() == idc.__version__


def test_go_core_declares_the_same_methods_and_layout_as_python():
    assert set(_native.method_names()) == set(idc.method_names())
    for name in idc.method_names():
        m = idc.get_method(name)
        n_params, hist = _native.method_info(name)
        assert n_params == len(m.native_params(m.params_type())), name
        assert hist == m.history_names, name


def test_available_backends_include_portable_ones():
    names = idc.available_backends("fu2019")
    for b in ("numpy", "go-naive", "go-parallel", "go-soa64", "go-soa32"):
        assert b in names
    assert set(names) <= set(idc.backends("fu2019"))


def test_unknown_backend_raises():
    with pytest.raises(BackendUnavailableError):
        idc.decompose(make_test_image(8, 8, 1), backend="go-quantum")


def test_unavailable_backend_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(_native, "backend_unavailable_reason", lambda method, name: "CPU lacks AVX-512F")
    m = idc.get_method("fu2019")
    p = idc.Fu2019Params()
    with pytest.raises(BackendUnavailableError, match="AVX-512F"):
        _native.decompose(
            "fu2019", make_test_image(8, 8, 1), m.native_params(p), "go-avx512", 1, m.history_names, 10
        )


def test_auto_reports_the_backend_it_used():
    res = idc.decompose(make_test_image(16, 16, 2), backend="auto")
    assert res.backend in idc.get_method("fu2019").auto_order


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
        idc.decompose(bad, backend="go-naive")


def test_uint8_input_is_scaled():
    img = (make_test_image(12, 12, 3) * 255).astype(np.uint8)
    a = idc.decompose(img, backend="go-naive")
    b = idc.decompose(img.astype(np.float64) / 255, backend="go-naive")
    np.testing.assert_array_equal(a.shading, b.shading)


def test_go_core_reports_invalid_params():
    img = np.ascontiguousarray(make_test_image(8, 8, 1))
    m = idc.get_method("fu2019")
    pv = m.native_params(idc.Fu2019Params())
    pv[8] = -1.0  # sigma, bypassing the Python validation
    with pytest.raises(NativeError, match="Sigma"):
        _native.decompose("fu2019", img, pv, "go-naive", 1, m.history_names, 100)
    with pytest.raises(NativeError, match="takes 11 params"):
        _native.decompose("fu2019", img, pv[:5], "go-naive", 1, m.history_names, 100)


def test_result_fields():
    res = idc.decompose(make_test_image(20, 24, 4), backend="go-parallel", workers=2)
    assert res.reflectance.shape == (20, 24, 3) and res.shading.shape == (20, 24)
    assert res.method == "fu2019" and res.backend == "go-parallel"
    assert res.iterations == len(res.history["eps_r"]) == len(res.history["eps_s"])
    assert res.workers == 2 and res.elapsed_s > 0
    assert res.reconstruction.shape == (20, 24, 3)
