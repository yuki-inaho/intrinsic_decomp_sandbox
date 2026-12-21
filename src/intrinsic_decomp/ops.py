"""Image operators shared by the Retinex-type methods (NumPy, mirrors go/imgops).

Forward differences use Neumann boundaries (the last column of ``dx`` and the last row
of ``dy`` are zero). ``pcg`` solves the weighted screened Laplacian system

    A x = a⊙x + Dxᵀ(wx⊙Dx x) + Dyᵀ(wy⊙Dy x) = b

with a Jacobi preconditioner and the same stopping rule as the Go solver.
"""

from __future__ import annotations

import numpy as np


def dx(u: np.ndarray) -> np.ndarray:
    d = np.zeros_like(u)
    d[:, :-1] = u[:, 1:] - u[:, :-1]
    return d


def dy(u: np.ndarray) -> np.ndarray:
    d = np.zeros_like(u)
    d[:-1] = u[1:] - u[:-1]
    return d


def dx_t(p: np.ndarray) -> np.ndarray:
    """Adjoint of :func:`dx`."""
    o = np.zeros_like(p)
    o[:, :-1] -= p[:, :-1]
    o[:, 1:] += p[:, :-1]
    return o


def dy_t(p: np.ndarray) -> np.ndarray:
    """Adjoint of :func:`dy`."""
    o = np.zeros_like(p)
    o[:-1] -= p[:-1]
    o[1:] += p[:-1]
    return o


def _neighbourhood(u: np.ndarray) -> list[np.ndarray]:
    q = np.pad(u, 1, mode="edge")
    h, w = u.shape
    return [q[i : i + h, j : j + w] for i in range(3) for j in range(3)]


def box3(u: np.ndarray) -> np.ndarray:
    """3×3 mean with replicated edges."""
    return np.sum(_neighbourhood(u), axis=0) / 9.0


def max3(u: np.ndarray) -> np.ndarray:
    """3×3 maximum with replicated edges."""
    return np.max(_neighbourhood(u), axis=0)


def value_channel(image: np.ndarray) -> np.ndarray:
    """V of HSV: the maximum over R, G, B."""
    return image.max(axis=2)


def weighted_laplacian(a: np.ndarray, wx: np.ndarray, wy: np.ndarray, x: np.ndarray) -> np.ndarray:
    return a * x + dx_t(wx * dx(x)) + dy_t(wy * dy(x))


def weighted_laplacian_diag(a: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    d = a.copy()
    d[:, :-1] += wx[:, :-1]
    d[:, 1:] += wx[:, :-1]
    d[:-1] += wy[:-1]
    d[1:] += wy[:-1]
    return d


def pcg(
    a: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    b: np.ndarray,
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 2000,
) -> tuple[np.ndarray, int]:
    """Jacobi-preconditioned conjugate gradients from ``x0``.

    Stops when ||b - A x|| ≤ tol·||b|| or after ``max_iter`` iterations; returns
    ``(x, iterations)``. For b = 0 it returns zeros and 0.
    """
    bb = float(np.vdot(b, b))
    if bb == 0:
        return np.zeros_like(b), 0
    stop = tol * tol * bb
    inv_d = 1.0 / weighted_laplacian_diag(a, wx, wy)
    x = x0.copy()
    r = b - weighted_laplacian(a, wx, wy, x)
    z = r * inv_d
    p = z.copy()
    rz = float(np.vdot(r, z))
    rr = float(np.vdot(r, r))
    k = 0
    while k < max_iter and rr > stop:
        ap = weighted_laplacian(a, wx, wy, p)
        alpha = rz / float(np.vdot(p, ap))
        x += alpha * p
        r -= alpha * ap
        z = r * inv_d
        rz_new = float(np.vdot(r, z))
        rr = float(np.vdot(r, r))
        p = z + (rz_new / rz) * p
        rz = rz_new
        k += 1
    return x, k


def rel_change(new: np.ndarray, old: np.ndarray) -> float:
    """||new - old|| / ||old|| (or ||new - old|| when old is all zero), as in the Go core."""
    den = float(np.linalg.norm(old))
    num = float(np.linalg.norm(new - old))
    return num / den if den > 0 else num
