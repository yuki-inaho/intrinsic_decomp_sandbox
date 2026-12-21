"""Trivial decompositions used as baselines (workdoc §2.4). Both satisfy I ≤ S."""

from __future__ import annotations

import numpy as np

LUMA = np.array([0.299, 0.587, 0.114])


def constant_shading(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B1: S is one constant (the image maximum, so that I ≤ S), R = I / S."""
    s = np.full(image.shape[:2], max(float(image.max()), 1e-6))
    return image / s[..., None], s


def luminance_shading(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B2: S = max(luma, max_c I) per pixel (Rec. 601 luma), R = I / S."""
    s = np.maximum(image @ LUMA, image.max(axis=2))
    s = np.maximum(s, 1e-6)
    return image / s[..., None], s
