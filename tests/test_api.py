"""The method-agnostic API: registry, parameter types, no silent fallback."""

import numpy as np
import pytest
from conftest import make_test_image

import intrinsic_decomp as idc
from intrinsic_decomp import registry
from intrinsic_decomp.core import Method


def test_methods_are_registered():
    assert idc.method_names()[0] == "fu2019"
    for name in idc.method_names():
        m = idc.get_method(name)
        assert isinstance(m, Method) and m.name == name
        assert m.params_type().validate() is not None


def test_unknown_method_raises_with_known_names():
    with pytest.raises(idc.UnknownMethodError, match="fu2019"):
        idc.decompose(make_test_image(8, 8, 1), "nope2030")
    with pytest.raises(ValueError):  # UnknownMethodError is a ValueError
        idc.get_method("nope2030")


def test_duplicate_registration_is_an_error():
    with pytest.raises(ValueError, match="already registered"):
        registry.register(idc.get_method("fu2019"))


def test_params_of_another_type_are_rejected():
    class Other:
        def validate(self):
            return self

    with pytest.raises(TypeError, match="Fu2019Params"):
        idc.decompose(make_test_image(8, 8, 1), "fu2019", params=Other(), backend="numpy")


def test_invalid_params_raise_before_running():
    with pytest.raises(ValueError, match="max_iter"):
        idc.decompose(make_test_image(8, 8, 1), params=idc.Fu2019Params(max_iter=0), backend="numpy")


def test_unknown_backend_names_the_choices():
    with pytest.raises(idc.BackendUnavailableError, match="go-avx2"):
        idc.decompose(make_test_image(8, 8, 1), "fu2019", backend="go-quantum")


def test_numpy_backend_reports_one_worker_and_method():
    res = idc.decompose(make_test_image(10, 12, 2), "fu2019", backend="numpy", workers=8)
    assert res.workers == 1 and res.method == "fu2019" and res.backend == "numpy"
    assert isinstance(res.params, idc.Fu2019Params)
    assert set(res.history) == set(idc.get_method("fu2019").history_names)
    assert np.isfinite(res.reflectance).all()
