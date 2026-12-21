"""Free-licensed natural photographs for examples.

The pictures are not copied into this repository: they ship inside the scikit-image
wheel (``skimage.data``), and the licence of each is stated in that function's docstring
(scikit-image 0.26). Only CC0 and public-domain pictures are listed here. See
data/SOURCES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ImageInfo:
    loader: str  # name of the skimage.data function
    shape: tuple[int, int]
    license: str
    author: str
    source_url: str
    note: str


NATURAL_IMAGES: dict[str, ImageInfo] = {
    "coffee": ImageInfo(
        "coffee",
        (400, 600),
        "CC0-1.0",
        "Rachel Michetti (courtesy of Pikolo Espresso Bar)",
        "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee",
        "Cup on a wooden table: smooth porcelain, wood texture, soft shadows.",
    ),
    "chelsea": ImageInfo(
        "chelsea",
        (300, 451),
        "CC0-1.0",
        "Stefan van der Walt",
        "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea",
        "Cat: fur texture and fine edges.",
    ),
    "astronaut": ImageInfo(
        "astronaut",
        (512, 512),
        "Public domain",
        "NASA (NASA Great Images database)",
        "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut",
        "Portrait with a flag and suit: saturated colours and bright fabric.",
    ),
    "rocket": ImageInfo(
        "rocket",
        (427, 640),
        "Public domain",
        "SpaceX (SpaceX Photos on Flickr)",
        "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket",
        "Launch photo: bright sky and exhaust with near-saturated pixels (a real blown-out case).",
    ),
}


def load(name: str) -> np.ndarray:
    """Load a listed picture as float64 H×W×3 in [0, 1]. Needs scikit-image (extra 'examples')."""
    if name not in NATURAL_IMAGES:
        raise KeyError(f"unknown image {name!r}; choose one of {sorted(NATURAL_IMAGES)}")
    try:
        import skimage.data
    except ImportError as e:  # explicit: no other image source is used
        raise ImportError("intrinsic_decomp.images needs scikit-image: install the 'examples' extra") from e
    img = getattr(skimage.data, NATURAL_IMAGES[name].loader)()
    return np.ascontiguousarray(img[..., :3], dtype=np.float64) / 255.0
