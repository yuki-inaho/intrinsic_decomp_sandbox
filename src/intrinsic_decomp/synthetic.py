"""Synthetic scenes with ground truth: piecewise-constant reflectance × smooth Lambertian
shading (white light), plus over-exposure (clipping) and specular highlights for the
blown-out-highlight experiments. All randomness comes from numpy.random.default_rng(seed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("patches", "stripes_text")
#: Exposure factors of the over-exposure experiment (workdoc §2.4).
EXPOSURES = (1.0, 1.5, 2.0, 3.0)


@dataclass
class Scene:
    image: np.ndarray  # H×W×3, = reflectance × shading, in [0, 1]
    reflectance: np.ndarray  # H×W×3
    shading: np.ndarray  # H×W
    normals: np.ndarray  # H×W×3 unit normals of the height field
    light: np.ndarray  # unit light direction
    seed: int
    kind: str


def _palette(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(0.15, 0.95, size=(n, 3))


def _patches(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    n = 12
    pal = _palette(rng, n)
    centers = rng.uniform(size=(n, 2)) * [w, h]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx[..., None] - centers[:, 0], yy[..., None] - centers[:, 1])
    return pal[d.argmin(axis=-1)]


def _stripes_text(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    pal = _palette(rng, 6)
    r = np.empty((h, w, 3))
    period = int(rng.integers(max(w // 10, 4), max(w // 5, 6)))
    xx = np.arange(w)
    r[:] = np.where(((xx // period) % 2 == 0)[None, :, None], pal[0], pal[1])
    # a few solid panels
    for k in range(2, 4):
        y0, x0 = int(rng.integers(0, h * 2 // 3)), int(rng.integers(0, w * 2 // 3))
        r[y0 : y0 + h // 4, x0 : x0 + w // 4] = pal[k]
    # "text": rows of small dark/light bars inside a label
    y0, x0 = h // 8, w // 8
    lh, lw = max(h // 4, 8), max(w * 3 // 4, 8)
    r[y0 : y0 + lh, x0 : x0 + lw] = pal[4]
    bar_h, bar_w = max(lh // 6, 1), max(lw // 30, 1)
    for row in range(3):
        yb = y0 + bar_h + row * 2 * bar_h
        xb = x0 + bar_w
        while xb + bar_w < x0 + lw - bar_w:
            width = bar_w * int(rng.integers(1, 4))
            if rng.uniform() < 0.7:
                r[yb : yb + bar_h, xb : min(xb + width, x0 + lw - bar_w)] = pal[5]
            xb += width + bar_w
    return r


def _height_field(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    z = np.zeros((h, w))
    for _ in range(6):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        sig = rng.uniform(0.12, 0.3) * min(h, w)
        amp = rng.uniform(-1, 1) * sig * 0.9
        z += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig**2))
    z += 0.08 * min(h, w) * np.sin(2 * np.pi * xx / w * rng.uniform(0.5, 1.5) + rng.uniform(0, 6))
    return z


def make_scene(seed: int, kind: str, size: tuple[int, int] = (256, 256), ambient: float = 0.15) -> Scene:
    """Ground-truth scene. ``kind`` is one of :data:`KINDS`; ``size`` is (H, W)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    h, w = size
    rng = np.random.default_rng(seed)
    refl = _patches(rng, h, w) if kind == "patches" else _stripes_text(rng, h, w)
    z = _height_field(rng, h, w)
    gy, gx = np.gradient(z)
    n = np.stack([-gx, -gy, np.ones_like(z)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    az, el = rng.uniform(0, 2 * np.pi), rng.uniform(np.deg2rad(35), np.deg2rad(65))
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    shading = ambient + (1 - ambient) * np.clip(n @ light, 0, 1)
    image = refl * shading[..., None]
    return Scene(image=image, reflectance=refl, shading=shading, normals=n, light=light, seed=seed, kind=kind)


def evaluation_scenes(size: tuple[int, int] = (256, 256)) -> list[Scene]:
    """The fixed evaluation set of workdoc §2.4: seeds 0..11, kinds alternating."""
    return [make_scene(seed, KINDS[seed % 2], size) for seed in range(12)]


def overexpose(image: np.ndarray, exposure: float) -> tuple[np.ndarray, float]:
    """Scale by ``exposure`` and clip to [0, 1]. Returns the image and the fraction of
    pixels with at least one clipped channel."""
    scaled = image * exposure
    clipped = np.any(scaled > 1.0, axis=-1)
    return np.clip(scaled, 0.0, 1.0), float(clipped.mean())


def add_highlights(scene: Scene, strength: float = 1.0, shininess: float = 300.0) -> tuple[np.ndarray, float]:
    """Add a white Blinn-Phong specular term (viewer along +z) and clip to [0, 1].
    Returns the image and the fraction of pixels with a clipped channel."""
    half = scene.light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    spec = strength * np.clip(scene.normals @ half, 0, 1) ** shininess
    raw = scene.image + spec[..., None]
    clipped = np.any(raw > 1.0, axis=-1)
    return np.clip(raw, 0.0, 1.0), float(clipped.mean())


def lowlight_stripes(h: int = 96, w: int = 256) -> np.ndarray:
    """Low-light test signal (workdoc §2.2): grey illumination 0.05·8^(x/(W−1)) (ratio 8 from
    left to right) times vertical reflectance stripes 2 px wide alternating 0.45 / 0.9
    (ratio 2). Returns the H×W×3 image R·L."""
    x = np.arange(w)
    light = 0.05 * 8.0 ** (x / (w - 1))
    refl = np.where((x // 2) % 2 == 0, 0.45, 0.9)
    return np.tile((refl * light)[None, :, None], (h, 1, 3))


def darken(image: np.ndarray, scale: float = 0.25, gamma: float = 1.5) -> np.ndarray:
    """Simulated low-light version of an image in [0, 1]: (scale · I)^gamma (workdoc §2.2)."""
    return np.clip(scale * np.asarray(image, dtype=np.float64), 0.0, 1.0) ** gamma
