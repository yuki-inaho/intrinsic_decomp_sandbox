"""Abstractions shared by every decomposition method.

A method splits an RGB image I in [0, 1] into RGB reflectance R and grey shading
(illumination) S with I ≈ R × S. Each method is one module in :mod:`intrinsic_decomp.methods`
that subclasses :class:`Method`; :mod:`intrinsic_decomp.api` and the Go core only depend on
this abstraction (docs/architecture.md).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import numpy as np


@dataclass(frozen=True)
class RawResult:
    """What a method's NumPy reference returns (the Go core returns the same fields)."""

    reflectance: np.ndarray  # H×W×3
    shading: np.ndarray  # H×W
    iterations: int
    converged: bool
    history: dict[str, np.ndarray]  # one array per name in Method.history_names


@dataclass
class Decomposition:
    """Result of :func:`intrinsic_decomp.decompose`."""

    reflectance: np.ndarray  # H×W×3
    shading: np.ndarray  # H×W
    method: str
    backend: str
    workers: int
    iterations: int
    converged: bool
    history: dict[str, np.ndarray]
    elapsed_s: float
    params: Any

    @property
    def reconstruction(self) -> np.ndarray:
        """R × S, to compare with the input."""
        return self.reflectance * self.shading[..., None]


class ParamsBase:
    """Mixin for the frozen parameter dataclasses of the methods (validation helpers)."""

    def as_dict(self) -> dict:
        return asdict(self)  # type: ignore[call-overload]

    def _require(self, ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(message)

    def _nonneg(self, *names: str) -> None:
        for n in names:
            v = getattr(self, n)
            self._require(math.isfinite(v) and v >= 0, f"{n} must be finite and >= 0, got {v}")

    def _positive(self, *names: str) -> None:
        for n in names:
            v = getattr(self, n)
            self._require(math.isfinite(v) and v > 0, f"{n} must be finite and > 0, got {v}")

    def _int_at_least(self, name: str, lo: int) -> None:
        v = getattr(self, name)
        self._require(int(v) == v and v >= lo, f"{name} must be an integer >= {lo}, got {v}")


class Method(ABC):
    """One decomposition method. Subclasses set the class attributes and the three hooks."""

    name: ClassVar[str]  # identifier shared with the Go core, e.g. "fu2019"
    params_type: ClassVar[type]  # frozen dataclass with validate() -> self
    history_names: ClassVar[tuple[str, ...]]  # columns of Decomposition.history
    auto_order: ClassVar[tuple[str, ...]]  # backends tried by backend="auto", fastest first
    summary: ClassVar[str] = ""

    @abstractmethod
    def reference(self, image: np.ndarray, params: Any) -> RawResult:
        """NumPy reference implementation (the "numpy" backend and the test oracle)."""

    @abstractmethod
    def native_params(self, params: Any) -> list[float]:
        """The params vector in the order documented by the Go package of the method."""

    @abstractmethod
    def max_history(self, params: Any) -> int:
        """Upper bound on recorded iterations (sizes the history buffer of the Go call)."""

    def check_params(self, params: Any | None) -> Any:
        """Default params if None; TypeError for another method's params; then validate()."""
        if params is None:
            params = self.params_type()
        if not isinstance(params, self.params_type):
            raise TypeError(f"{self.name} takes {self.params_type.__name__}, got {type(params).__name__}")
        return params.validate()


def as_float_image(image: np.ndarray) -> np.ndarray:
    """Validate an H×W×3 image and return it as C-contiguous float64 in [0, 1].

    uint8 input is divided by 255. Float input must already be in [0, 1]; it is not clipped.
    """
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"image must be H×W×3, got shape {a.shape}")
    if a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f"image must be at least 2×2, got {a.shape[:2]}")
    if a.dtype == np.uint8:
        a = a.astype(np.float64) / 255.0
    elif np.issubdtype(a.dtype, np.floating):
        a = a.astype(np.float64)
    else:
        raise ValueError(f"image dtype must be uint8 or floating, got {a.dtype}")
    if not np.all(np.isfinite(a)):
        raise ValueError("image contains NaN or Inf")
    if a.min() < 0 or a.max() > 1:
        raise ValueError(f"float image values must be in [0, 1], got [{a.min()}, {a.max()}]")
    return np.ascontiguousarray(a)
