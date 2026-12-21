"""STAR: A Structure and Texture Aware Retinex Model (Xu, Hou, Zhang, Zhou, Liu, Shao,
IEEE TIP 2020, arXiv:1906.06690), implemented from the paper's equations.

The HSV value channel O = V = max_c I is split into illumination L and reflectance R:

    min ||O − L⊙R||² + α||S₀⊙∇L||² + β||T₀⊙∇R||²                         (Eq. 10)
    S₀ = 1 / (|box3(∇L)|^γs + ε_w),  T₀ = 1 / (|box3(∇R)|^γt + ε_w)       (Eq. 9, per direction)
    L = (diag(R²) + α Gᵀdiag(S₀²)G)⁻¹ (R⊙O)                               (Eq. 13)
    R = (diag(L²) + β Gᵀdiag(T₀²)G)⁻¹ (L⊙O)                               (Eq. 16)

with L₀ = R₀ = O^0.5, the weight maps rebuilt ``outer_iter`` times (Algorithm 2) and at
most ``inner_iter`` alternating updates in between, stopped when either relative change is
≤ ε. G is the forward difference with Neumann boundaries. Linear systems are solved by
PCG (ops.pcg). ε_w is not given in the paper (0.01 here, docs/algorithm.md). The official
MATLAB code was not copied. The Go version is go/methods/star2020.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .. import ops
from ..core import Method, ParamsBase, RawResult
from ._retinex import alternate, rgb_result


@dataclass(frozen=True)
class Star2020Params(ParamsBase):
    """Defaults are the paper's (§IV-A) except ε_w, σ and the PCG settings (not in the paper)."""

    alpha: float = 0.001  # illumination (structure) weight
    beta: float = 0.0001  # reflectance (texture) weight
    gamma_s: float = 1.5  # structure exponent, > 1
    gamma_t: float = 0.5  # texture exponent, < 1
    eps: float = 0.01  # stopping tolerance of the inner loop
    eps_w: float = 0.01  # small constant in the weight maps
    sigma: float = 1e-4  # guard of the divisions and floor of L
    cg_tol: float = 1e-6  # PCG relative residual
    inner_iter: int = 20  # K
    outer_iter: int = 4  # L (weight-map updates)
    cg_max_iter: int = 2000

    def validate(self) -> Star2020Params:
        self._nonneg("alpha", "beta", "eps")
        self._positive("gamma_s", "gamma_t", "eps_w", "sigma", "cg_tol")
        self._int_at_least("inner_iter", 1)
        self._int_at_least("outer_iter", 1)
        self._int_at_least("cg_max_iter", 1)
        return self


def _maps(u: np.ndarray, gamma: float, eps_w: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponentiated mean local variation (Eq. 9): 1 / (|box3(∇u)|^γ + ε_w), per direction."""
    return (
        1.0 / (np.abs(ops.box3(ops.dx(u))) ** gamma + eps_w),
        1.0 / (np.abs(ops.box3(ops.dy(u))) ** gamma + eps_w),
    )


def decompose_reference(image: np.ndarray, p: Star2020Params) -> RawResult:
    v = ops.value_channel(image)
    ill = np.sqrt(v)
    r = np.sqrt(v)
    hist: list[tuple[float, float]] = []
    converged = False
    for _ in range(int(p.outer_iter)):
        sx, sy = _maps(ill, p.gamma_s, p.eps_w)
        tx, ty = _maps(r, p.gamma_t, p.eps_w)
        wlx, wly = p.alpha * sx**2, p.alpha * sy**2
        wrx, wry = p.beta * tx**2, p.beta * ty**2

        def step(ill, r, wlx=wlx, wly=wly, wrx=wrx, wry=wry):
            ill, _ = ops.pcg(r * r, wlx, wly, r * v, ill, p.cg_tol, int(p.cg_max_iter))
            ill = np.maximum(ill, p.sigma)
            r, _ = ops.pcg(ill * ill, wrx, wry, ill * v, r, p.cg_tol, int(p.cg_max_iter))
            return ill, r

        ill, r, converged = alternate(ill, r, step, int(p.inner_iter), p.eps, hist)
    return rgb_result(image, v, ill, r, p.sigma, len(hist), converged, hist)


class Star2020(Method):
    name: ClassVar[str] = "star2020"
    params_type: ClassVar[type] = Star2020Params
    history_names: ClassVar[tuple[str, ...]] = ("rel_l", "rel_r")
    auto_order: ClassVar[tuple[str, ...]] = ("go",)
    summary: ClassVar[str] = "STAR, Xu et al. TIP 2020: structure/texture-aware Retinex (HSV value)"

    def reference(self, image: np.ndarray, params: Star2020Params) -> RawResult:
        return decompose_reference(image, params)

    def native_params(self, p: Star2020Params) -> list[float]:
        # Order of go/methods/star2020/star.go
        return [p.alpha, p.beta, p.gamma_s, p.gamma_t, p.eps, p.eps_w, p.sigma, p.cg_tol,
                float(p.inner_iter), float(p.outer_iter), float(p.cg_max_iter)]  # fmt: skip

    def max_history(self, p: Star2020Params) -> int:
        return int(p.inner_iter) * int(p.outer_iter)
