"""Low-light enhancement from any decomposition (method-agnostic).

Given reflectance R and shading/illumination S of any method, the illumination is
compressed by a gamma curve and recombined (JieP §5, STAR, LIME):

    E = R ⊙ S^(1/γ),  γ = 2.2

For star2020 and jiep2017, whose R is I ⊙ R_v / V, this is the usual HSV procedure
(replace V by R_v · L^(1/γ), keep hue and saturation). For fu2019 the paper's §4.3 writes
I / S^(1/γ) = R ⊙ S^(1 − 1/γ), a slightly different exponent; the same formula is used for
all methods here so that they can be compared. ``global_gamma`` is the control without any
decomposition: it brightens shadows but also flattens texture.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class HasReflectanceShading(Protocol):
    reflectance: np.ndarray  # H×W×3
    shading: np.ndarray  # H×W


def relight(decomposition: HasReflectanceShading, gamma: float = 2.2) -> np.ndarray:
    """R ⊙ S^(1/γ), clipped to [0, 1] (R of a Retinex method may exceed 1)."""
    if not gamma > 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    s = np.clip(decomposition.shading, 0.0, None) ** (1.0 / gamma)
    return np.clip(decomposition.reflectance * s[..., None], 0.0, 1.0)


def global_gamma(image: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Control: I^(1/γ) on every channel, no decomposition."""
    if not gamma > 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    return np.clip(image, 0.0, 1.0) ** (1.0 / gamma)
