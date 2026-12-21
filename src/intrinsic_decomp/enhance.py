"""Low-light enhancement by intrinsic decomposition (paper §4.3, after LIME [17]).

Given the estimated shading S (illumination), apply a gamma correction S' = S^(1/γ) with
γ = 2.2 and return R' = I / S' as the enhanced image.
"""

from __future__ import annotations

import numpy as np


def low_light(image: np.ndarray, shading: np.ndarray, gamma: float = 2.2, sigma: float = 1e-4) -> np.ndarray:
    """Enhanced image I / S^(1/γ), clipped to [0, 1]. ``sigma`` guards the division."""
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    s_new = np.power(np.clip(shading, 0.0, None), 1.0 / gamma)
    # With I ≤ S and S ≤ 1, I / S^(1/γ) ≤ S^(1 - 1/γ) ≤ 1; the clip only guards S > 1 inputs.
    return np.clip(image / (s_new[..., None] + sigma), 0.0, 1.0)
