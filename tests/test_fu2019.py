import numpy as np
import pytest
from conftest import make_test_image

from intrinsic_decomp import Fu2019Params
from intrinsic_decomp.methods import fu2019 as ref


def test_default_params_match_paper():
    p = Fu2019Params()
    assert (p.lambda_r, p.lambda_s, p.lambda_a, p.s_bar) == (0.001, 0.01, 0.06, 0.5)
    assert (p.mu0, p.mu_factor, p.eps_r, p.eps_s, p.sigma, p.sparsity) == (1.0, 2.0, 1e-3, 1e-3, 1e-4, "l0")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lambda_r": -1.0},
        {"lambda_s": float("nan")},
        {"mu0": 0.0},
        {"mu_factor": 0.5},
        {"sigma": 0.0},
        {"max_iter": 0},
        {"eps_r": -1e-3},
        {"sparsity": "l3"},
    ],
)
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        Fu2019Params(**kwargs).validate()


def test_gradient_adjoint():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 9, 14))
    assert np.isclose(np.sum(ref.grad_x(a) * b), np.sum(a * ref.grad_x_t(b)))
    assert np.isclose(np.sum(ref.grad_y(a) * b), np.sum(a * ref.grad_y_t(b)))


def test_laplacian_eigen_diagonalises_gradient_energy():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(12, 17))
    direct = ref.grad_x_t(ref.grad_x(a)) + ref.grad_y_t(ref.grad_y(a))
    via_fft = np.fft.ifft2(np.fft.fft2(a) * ref.laplacian_eigen(12, 17)).real
    np.testing.assert_allclose(direct, via_fft, atol=1e-12)


def test_shading_bounds_image():
    img = make_test_image(24, 32, 3)
    r, s, info = ref.decompose_reference(img, Fu2019Params())
    assert r.shape == img.shape and s.shape == img.shape[:2]
    assert np.all(s >= img.max(axis=2) - 1e-12)
    assert info["iterations"] == len(info["eps_r"]) == len(info["eps_s"]) >= 1


def test_flat_image_gives_constant_layers():
    img = np.broadcast_to(np.array([0.4, 0.2, 0.1]), (16, 20, 3)).copy()
    r, s, _ = ref.decompose_reference(img, Fu2019Params())
    assert np.ptp(s) < 1e-9 and np.ptp(r.reshape(-1, 3), axis=0).max() < 1e-9


def test_lambda_r_zero_gives_ratio_image():
    img = make_test_image(20, 30, 4)
    # one iteration from S0 = 1: R1 = I / (S0 + sigma) exactly when the sparsity term is off
    r, _, _ = ref.decompose_reference(img, Fu2019Params(lambda_r=0.0, max_iter=1))
    np.testing.assert_allclose(r, img / (1.0 + 1e-4), rtol=1e-12)


def test_converges_on_test_image():
    img = make_test_image(40, 60, 11)
    _, _, info = ref.decompose_reference(img, Fu2019Params())
    assert info["converged"] and info["iterations"] < 100


@pytest.mark.parametrize("sparsity", ["l0", "l1", "l2"])
def test_sparsity_variants_are_finite(sparsity):
    img = make_test_image(16, 24, 7)
    r, s, _ = ref.decompose_reference(img, Fu2019Params(sparsity=sparsity))
    assert np.all(np.isfinite(r)) and np.all(np.isfinite(s))
