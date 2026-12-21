"""JieP: A Joint Intrinsic-Extrinsic Prior Model for Retinex (Cai, Xu, Guo, Jia, Hu, Tao,
ICCV 2017), implemented from the paper's equations.

The HSV value channel O = V = max_c I is split into illumination L and reflectance R:

    E = ||L⊙R − O||² + α E_s(L) + β E_t(R) + λ ||L − B||²
    E_s(L) = Σ_d Σ |∇_d L| / (|box3(∇_d L)| + ε_w)     shape prior (local variation deviation)
    E_t(R) = ||∇R||₁                                     texture prior
    B = max3(V)                                          bright-channel illumination prior

Both priors are made quadratic by iteratively re-weighted least squares:
u_d = 1 / ((|∇_d L| + ε_w)(|box3(∇_d L)| + ε_w)) and v_d = 1 / (|∇_d R| + ε_w), then

    L = (diag(R²) + α Σ D_dᵀ U_d D_d + λ)⁻¹ (R⊙O + λB)   (Eq. 12)
    R = (diag(L²) + β Σ D_dᵀ V_d D_d)⁻¹ (L⊙O)            (Eq. 13)

with L₀ = O, R₀ = 1, at most ``max_iter`` iterations, stopped when either relative change
is ≤ ε. The weight u_d is a reconstruction (the paper's formula was not legible in the
copy read) and ε_w is not given in the paper (0.01 here); see docs/algorithm.md. The
official MATLAB code was not copied. The Go version is go/methods/jiep2017.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .. import ops
from ..core import Method, ParamsBase, RawResult
from ._retinex import alternate, rgb_result


@dataclass(frozen=True)
class Jiep2017Params(ParamsBase):
    """Defaults are the paper's (§5) except ε_w, σ and the PCG settings (not in the paper)."""

    alpha: float = 0.001  # shape prior weight
    beta: float = 0.0001  # texture prior weight
    lam: float = 0.25  # illumination (bright channel) prior weight λ
    eps: float = 0.01  # stopping tolerance
    eps_w: float = 0.01  # small constant in the IRLS weights
    sigma: float = 1e-4  # guard of the divisions and floor of L
    cg_tol: float = 1e-6  # PCG relative residual
    max_iter: int = 20  # K
    cg_max_iter: int = 2000

    def validate(self) -> Jiep2017Params:
        self._nonneg("alpha", "beta", "lam", "eps")
        self._positive("eps_w", "sigma", "cg_tol")
        self._int_at_least("max_iter", 1)
        self._int_at_least("cg_max_iter", 1)
        return self


def _shape_weight(g: np.ndarray, eps_w: float) -> np.ndarray:
    return 1.0 / ((np.abs(g) + eps_w) * (np.abs(ops.box3(g)) + eps_w))


def decompose_reference(image: np.ndarray, p: Jiep2017Params) -> RawResult:
    v = ops.value_channel(image)
    b = ops.max3(v)
    hist: list[tuple[float, float]] = []

    def step(ill, r):
        ux = p.alpha * _shape_weight(ops.dx(ill), p.eps_w)
        uy = p.alpha * _shape_weight(ops.dy(ill), p.eps_w)
        ill, _ = ops.pcg(r * r + p.lam, ux, uy, r * v + p.lam * b, ill, p.cg_tol, int(p.cg_max_iter))
        ill = np.maximum(ill, p.sigma)
        vx = p.beta / (np.abs(ops.dx(r)) + p.eps_w)
        vy = p.beta / (np.abs(ops.dy(r)) + p.eps_w)
        r, _ = ops.pcg(ill * ill, vx, vy, ill * v, r, p.cg_tol, int(p.cg_max_iter))
        return ill, r

    ill, r, converged = alternate(v.copy(), np.ones_like(v), step, int(p.max_iter), p.eps, hist)
    return rgb_result(image, v, ill, r, p.sigma, len(hist), converged, hist)


class Jiep2017(Method):
    name: ClassVar[str] = "jiep2017"
    params_type: ClassVar[type] = Jiep2017Params
    history_names: ClassVar[tuple[str, ...]] = ("rel_l", "rel_r")
    auto_order: ClassVar[tuple[str, ...]] = ("go",)
    summary: ClassVar[str] = "JieP, Cai et al. ICCV 2017: shape, texture, bright-channel priors (HSV value)"

    def reference(self, image: np.ndarray, params: Jiep2017Params) -> RawResult:
        return decompose_reference(image, params)

    def native_params(self, p: Jiep2017Params) -> list[float]:
        # Order of go/methods/jiep2017/jiep.go
        return [p.alpha, p.beta, p.lam, p.eps, p.eps_w, p.sigma, p.cg_tol,
                float(p.max_iter), float(p.cg_max_iter)]  # fmt: skip

    def max_history(self, p: Jiep2017Params) -> int:
        return int(p.max_iter)
