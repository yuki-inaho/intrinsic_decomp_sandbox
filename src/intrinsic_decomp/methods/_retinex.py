"""Parts shared by the Retinex-type methods that decompose the HSV value channel
(star2020, jiep2017): the alternating-update bookkeeping and the RGB output."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core import RawResult
from ..ops import rel_change


def rgb_result(
    image: np.ndarray,
    v: np.ndarray,
    illumination: np.ndarray,
    reflectance_v: np.ndarray,
    sigma: float,
    iterations: int,
    converged: bool,
    hist: list[tuple[float, float]],
) -> RawResult:
    """R_rgb = I ⊙ R_v / (V + σ) (HSV: only V is replaced, hue and saturation kept), S = L."""
    r_rgb = image * (reflectance_v / (v + sigma))[..., None]
    h = np.asarray(hist, dtype=np.float64).reshape(-1, 2)
    return RawResult(r_rgb, illumination, iterations, converged, {"rel_l": h[:, 0], "rel_r": h[:, 1]})


def alternate(
    ill: np.ndarray,
    r: np.ndarray,
    step: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    max_iter: int,
    eps: float,
    hist: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run (L, R) ← step(L, R) until rel_L ≤ eps or rel_R ≤ eps (both papers stop on
    either) or max_iter; append (rel_L, rel_R) per iteration. Returns L, R, stopped-by-eps."""
    for _ in range(max_iter):
        ill_new, r_new = step(ill, r)
        rl, rr = rel_change(ill_new, ill), rel_change(r_new, r)
        hist.append((rl, rr))
        ill, r = ill_new, r_new
        if rl <= eps or rr <= eps:
            return ill, r, True
    return ill, r, False
