"""Shared NumPy operators (mirrors go/imgops)."""

import numpy as np
import pytest

from intrinsic_decomp import ops


def _rand(shape, seed, lo=0.0, hi=1.0):
    return np.random.default_rng(seed).uniform(lo, hi, shape)


def test_gradient_adjoints_and_neumann_boundary():
    x, y = _rand((7, 9), 1, -1, 1), _rand((7, 9), 2, -1, 1)
    assert np.vdot(ops.dx(x), y) == pytest.approx(np.vdot(x, ops.dx_t(y)), abs=1e-12)
    assert np.vdot(ops.dy(x), y) == pytest.approx(np.vdot(x, ops.dy_t(y)), abs=1e-12)
    assert np.all(ops.dx(x)[:, -1] == 0) and np.all(ops.dy(x)[-1] == 0)
    np.testing.assert_array_equal(ops.dx(x)[:, 0], x[:, 1] - x[:, 0])


def test_box3_and_max3_with_replicated_edges():
    u = np.arange(1, 13, dtype=float).reshape(3, 4)
    assert ops.box3(u)[0, 0] == pytest.approx(24 / 9)
    assert ops.box3(u)[1, 1] == pytest.approx((1 + 2 + 3 + 5 + 6 + 7 + 9 + 10 + 11) / 9)
    assert ops.max3(u)[0, 0] == 6 and ops.max3(u)[1, 1] == 11


def test_value_channel():
    img = np.array([[[0.1, 0.5, 0.2], [0.9, 0.3, 0.4]]])
    np.testing.assert_array_equal(ops.value_channel(img), [[0.5, 0.9]])


def _dense(a, wx, wy):
    h, w = a.shape
    m = np.zeros((h * w, h * w))
    for k in range(h * w):
        e = np.zeros(h * w)
        e[k] = 1
        m[:, k] = ops.weighted_laplacian(a, wx, wy, e.reshape(h, w)).ravel()
    return m


def test_weighted_laplacian_is_symmetric_with_matching_diagonal():
    a, wx, wy = _rand((5, 6), 3, 0.01, 1), _rand((5, 6), 4, 0, 2), _rand((5, 6), 5, 0, 2)
    m = _dense(a, wx, wy)
    np.testing.assert_allclose(m, m.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(m), ops.weighted_laplacian_diag(a, wx, wy).ravel(), atol=1e-14)


def test_pcg_matches_dense_solve():
    a, wx, wy, b = (_rand((8, 8), s, lo, hi) for s, lo, hi in ((6, 0.01, 1), (7, 0, 2), (8, 0, 2), (9, 0, 1)))
    want = np.linalg.solve(_dense(a, wx, wy), b.ravel()).reshape(8, 8)
    x, it = ops.pcg(a, wx, wy, b, np.zeros_like(b), tol=1e-12, max_iter=2000)
    assert 0 < it < 2000
    np.testing.assert_allclose(x, want, atol=1e-9)


def test_pcg_zero_rhs_returns_zero():
    x, it = ops.pcg(np.ones((4, 4)), np.ones((4, 4)), np.ones((4, 4)), np.zeros((4, 4)), np.ones((4, 4)))
    assert it == 0 and not x.any()


def test_rel_change():
    assert ops.rel_change(np.array([2.0]), np.array([1.0])) == 1.0
    assert ops.rel_change(np.array([2.0]), np.array([0.0])) == 2.0
