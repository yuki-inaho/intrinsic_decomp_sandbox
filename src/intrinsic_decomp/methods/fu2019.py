"""Fu, Zhang and Xiao, "Towards High-Quality Intrinsic Images in the Wild" (ICME 2019).

An RGB image I is split into RGB reflectance R and grey shading S (I = R × S, I ≤ S) with an
L0 reflectance-gradient sparsity prior, a smooth-shading prior and an absolute-scale prior,
solved by ADMM with FFT sub-problems (paper Eqs. 2-14). The NumPy code below follows the
equations one to one and is the ``"numpy"`` backend; the Go package go/methods/fu2019 has
six faster backends (goroutines, SoA batched FFT, float32, AVX2/FMA, AVX-512).
See docs/algorithm.md for the equations and how ambiguous points are read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..core import Method, ParamsBase, RawResult
from ..ops import rel_change

SPARSITY_CODES = {"l0": 0, "l1": 1, "l2": 2}


@dataclass(frozen=True)
class Fu2019Params(ParamsBase):
    """Parameters of the decomposition. Defaults are the paper's values (§3.4).

    ``max_iter`` is a safety cap that the paper does not have; when it is reached the
    result reports ``converged=False``. ``sparsity`` selects the reflectance-gradient
    penalty: ``"l0"`` (the paper's method), or ``"l1"`` / ``"l2"`` for the paper's
    ablation (Table 1).
    """

    lambda_r: float = 0.001
    lambda_s: float = 0.01
    lambda_a: float = 0.06
    s_bar: float = 0.5
    mu0: float = 1.0
    mu_factor: float = 2.0
    eps_r: float = 1e-3
    eps_s: float = 1e-3
    sigma: float = 1e-4
    max_iter: int = 100
    sparsity: str = "l0"

    def validate(self) -> Fu2019Params:
        self._nonneg("lambda_r", "lambda_s", "lambda_a", "s_bar", "eps_r", "eps_s")
        self._positive("mu0", "sigma")
        self._require(self.mu_factor >= 1, f"mu_factor must be >= 1, got {self.mu_factor}")
        self._int_at_least("max_iter", 1)
        self._require(
            self.sparsity in SPARSITY_CODES,
            f"sparsity must be one of {sorted(SPARSITY_CODES)}, got {self.sparsity!r}",
        )
        return self


# --- periodic forward differences and their adjoints -------------------------------


def grad_x(a: np.ndarray) -> np.ndarray:
    """(∇x a)[y, x] = a[y, x+1] - a[y, x] with periodic wrap (axis 1)."""
    return np.roll(a, -1, axis=1) - a


def grad_y(a: np.ndarray) -> np.ndarray:
    """(∇y a)[y, x] = a[y+1, x] - a[y, x] with periodic wrap (axis 0)."""
    return np.roll(a, -1, axis=0) - a


def grad_x_t(v: np.ndarray) -> np.ndarray:
    """Adjoint of grad_x: (∇xᵀ v)[y, x] = v[y, x-1] - v[y, x]."""
    return np.roll(v, 1, axis=1) - v


def grad_y_t(v: np.ndarray) -> np.ndarray:
    """Adjoint of grad_y: (∇yᵀ v)[y, x] = v[y-1, x] - v[y, x]."""
    return np.roll(v, 1, axis=0) - v


def laplacian_eigen(h: int, w: int) -> np.ndarray:
    """L(u, v) = |F(∇y)|² + |F(∇x)|² on the full H×W frequency grid."""
    ey = 2 - 2 * np.cos(2 * np.pi * np.arange(h) / h)
    ex = 2 - 2 * np.cos(2 * np.pi * np.arange(w) / w)
    return ey[:, None] + ex[None, :]


def _laplacian_eigen_rfft(h: int, w: int) -> np.ndarray:
    return laplacian_eigen(h, w)[:, : w // 2 + 1]


def _screened_solve(f: np.ndarray, a: float, b: float, lap: np.ndarray, zero_dc: bool) -> np.ndarray:
    """Solve (a + b·L) x = f per channel on the periodic grid (rfft2 over axes 0, 1)."""
    spec = np.fft.rfft2(f, axes=(0, 1))
    denom = a + b * lap
    if zero_dc:
        denom = denom.copy()
        denom[0, 0] = np.inf
    if f.ndim == 3:
        denom = denom[..., None]
    return np.fft.irfft2(spec / denom, s=f.shape[:2], axes=(0, 1))


def _g_step(y_x: np.ndarray, y_y: np.ndarray, mu: float, sparsity: str) -> tuple[np.ndarray, np.ndarray]:
    """Proximal step of the sparsity term on Y = ∇R + X (Eq. 8-9)."""
    if sparsity == "l0":
        energy = np.sum(y_x**2 + y_y**2, axis=2, keepdims=True)  # per pixel: channels × directions
        keep = energy > 1.0 / mu
        return y_x * keep, y_y * keep
    if sparsity == "l1":
        t = 1.0 / (2.0 * mu)
        return (
            np.sign(y_x) * np.maximum(np.abs(y_x) - t, 0.0),
            np.sign(y_y) * np.maximum(np.abs(y_y) - t, 0.0),
        )
    shrink = mu / (1.0 + mu)  # l2
    return shrink * y_x, shrink * y_y


def decompose_reference(image: np.ndarray, params: Fu2019Params) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decompose an H×W×3 float image in [0, 1] into reflectance R (H×W×3) and shading S (H×W).

    Returns ``(R, S, info)`` with ``info = {iterations, converged, eps_r, eps_s}``.
    """
    p = params.validate()
    img = np.asarray(image, dtype=np.float64)
    h, w, _ = img.shape
    lap = _laplacian_eigen_rfft(h, w)
    max_i = img.max(axis=2)

    r = img.copy()  # R0 = I
    s = np.ones((h, w))  # S0 = 1
    x_x = np.zeros_like(img)
    x_y = np.zeros_like(img)
    mu = p.mu0
    eps_r_hist: list[float] = []
    eps_s_hist: list[float] = []
    converged = False
    iterations = 0
    for k in range(1, p.max_iter + 1):
        iterations = k
        # Subproblem 1 (Eq. 8-9): G from Y = ∇R + X
        g_x, g_y = _g_step(grad_x(r) + x_x, grad_y(r) + x_y, mu, p.sparsity)

        # Subproblem 2 (Eq. 10-11), evaluated as mean(R) = mean(f) and
        # R - mean = F⁻¹[F(f/c + d) / (1/c + L)] without the (0, 0) term (exactly Eq. 11).
        r_old = r
        f = img / (s + p.sigma)[..., None]
        c = p.lambda_r * mu
        if c == 0:
            r = f
        else:
            d = grad_x_t(g_x - x_x) + grad_y_t(g_y - x_y)
            r = _screened_solve(f / c + d, 1.0 / c, 1.0, lap, zero_dc=True) + f.mean(axis=(0, 1))

        # Eq. 12 and the μ schedule
        x_x = x_x + grad_x(r) - g_x
        x_y = x_y + grad_y(r) - g_y
        mu *= p.mu_factor

        # Subproblem 3 (Eq. 13-14) and the I ≤ S correction
        s_old = s
        rhs = p.lambda_a * p.s_bar + np.mean(img / (r + p.sigma), axis=2)
        s = _screened_solve(rhs, 1.0 + p.lambda_a, p.lambda_s, lap, zero_dc=False)
        s = np.maximum(s, max_i)

        eps_r = rel_change(r, r_old)
        eps_s = rel_change(s, s_old)
        eps_r_hist.append(eps_r)
        eps_s_hist.append(eps_s)
        if eps_r <= p.eps_r and eps_s <= p.eps_s:
            converged = True
            break
    info = {
        "iterations": iterations,
        "converged": converged,
        "eps_r": np.array(eps_r_hist),
        "eps_s": np.array(eps_s_hist),
    }
    return r, s, info


class Fu2019(Method):
    name: ClassVar[str] = "fu2019"
    params_type: ClassVar[type] = Fu2019Params
    history_names: ClassVar[tuple[str, ...]] = ("eps_r", "eps_s")
    auto_order: ClassVar[tuple[str, ...]] = ("go-avx512", "go-avx2", "go-soa32")
    summary: ClassVar[str] = (
        "Fu et al. ICME 2019: L0 reflectance sparsity + ADMM/FFT, grey shading with I <= S"
    )

    def reference(self, image: np.ndarray, params: Fu2019Params) -> RawResult:
        r, s, info = decompose_reference(image, params)
        return RawResult(
            r, s, info["iterations"], info["converged"], {"eps_r": info["eps_r"], "eps_s": info["eps_s"]}
        )

    def native_params(self, p: Fu2019Params) -> list[float]:
        # Order of go/methods/fu2019/method.go
        return [p.lambda_r, p.lambda_s, p.lambda_a, p.s_bar, p.mu0, p.mu_factor, p.eps_r, p.eps_s, p.sigma,
                float(p.max_iter), float(SPARSITY_CODES[p.sparsity])]  # fmt: skip

    def max_history(self, p: Fu2019Params) -> int:
        return int(p.max_iter)
