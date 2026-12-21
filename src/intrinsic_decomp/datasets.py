"""Example images from the CGIntrinsics dataset with ground-truth reflectance.

CGIntrinsics: Zhengqi Li and Noah Snavely, ECCV 2018, Creative Commons Attribution 4.0
International (https://research.cs.cornell.edu/cgintrinsics). Four image / albedo / mask
triples were fetched into data/cgintrinsics by scripts/fetch_dataset_samples.py; see
data/cgintrinsics/ATTRIBUTION.txt and data/SOURCES.md for the selection rule.

The stored 8-bit values are used as they are: the ratio image / albedo is closest to grey
in that encoding (checked on these four samples), i.e. I ≈ R × S holds there.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .images import REPO_ROOT

CGINTRINSICS_DIR = REPO_ROOT / "data" / "cgintrinsics"


@dataclass
class DatasetSample:
    scene: str
    frame: str
    image: np.ndarray  # H×W×3 in [0, 1]
    reflectance: np.ndarray  # ground-truth albedo, H×W×3 in [0, 1]
    mask: np.ndarray  # H×W bool, valid pixels


def _read(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path))


def cgintrinsics_samples(root: Path | None = None) -> list[DatasetSample]:
    """Load every ``*_mlt.png`` under ``root`` (default data/cgintrinsics) with its albedo and mask."""
    base = Path(root) if root is not None else CGINTRINSICS_DIR
    files = sorted(base.glob("intrinsics_final/images/*/*_mlt.png"))
    if not files:
        raise FileNotFoundError(f"no CGIntrinsics samples under {base}; fetch them with `just fetch-dataset`")
    out = []
    for f in files:
        stem = f.with_suffix("")
        out.append(
            DatasetSample(
                scene=f.parent.name,
                frame=stem.name,
                image=_read(f)[..., :3].astype(np.float64) / 255.0,
                reflectance=_read(Path(f"{stem}_albedo.png"))[..., :3].astype(np.float64) / 255.0,
                mask=_read(Path(f"{stem}_mask.png")) > 0,
            )
        )
    return out
