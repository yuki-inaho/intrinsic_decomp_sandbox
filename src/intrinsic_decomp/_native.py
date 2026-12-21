"""ctypes binding of the Go shared library (built by `just build-go` or the hatch hook).

The binding is method-agnostic: a method is called by name with its params vector
(see go/capi/main.go and :class:`intrinsic_decomp.core.Method.native_params`).
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from .core import RawResult
from .errors import BackendUnavailableError, NativeError, NativeLibraryNotFoundError

LIB_PATH = Path(__file__).with_name("_lib") / "libintrinsicdecomp.so"

_dbl_p = ctypes.POINTER(ctypes.c_double)
_int_p = ctypes.POINTER(ctypes.c_int)
_str = ctypes.c_char_p


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """Load the shared library once; raise NativeLibraryNotFoundError if it is not built."""
    if not LIB_PATH.exists():
        raise NativeLibraryNotFoundError(
            f"{LIB_PATH} does not exist. Build the Go core with `just build-go` "
            "(or reinstall the package with `uv sync`, which runs the Go build hook)."
        )
    lib = ctypes.CDLL(str(LIB_PATH))
    for fn in ("idc_version", "idc_last_error", "idc_method_names"):
        getattr(lib, fn).restype = _str
    for fn in ("idc_backends", "idc_history_names"):
        getattr(lib, fn).argtypes = [_str]
        getattr(lib, fn).restype = _str
    lib.idc_method_info.argtypes = [_str, _int_p, _int_p]
    lib.idc_method_info.restype = ctypes.c_int
    lib.idc_backend_available.argtypes = [_str, _str]
    lib.idc_backend_available.restype = ctypes.c_int
    lib.idc_decompose.argtypes = [_str, _str, ctypes.c_int, _dbl_p, ctypes.c_int, ctypes.c_int, _dbl_p,
                                  ctypes.c_int, _dbl_p, _dbl_p, _dbl_p, ctypes.c_int, _int_p]  # fmt: skip
    lib.idc_decompose.restype = ctypes.c_int
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    msg = lib.idc_last_error()
    return msg.decode() if msg else "unknown error"


def _split(s: bytes | None, lib: ctypes.CDLL) -> tuple[str, ...]:
    if s is None:
        raise NativeError(_last_error(lib))
    return tuple(x for x in s.decode().split(",") if x)


def version() -> str:
    return library().idc_version().decode()


def method_names() -> tuple[str, ...]:
    """Methods compiled into the Go core."""
    lib = library()
    return _split(lib.idc_method_names(), lib)


def backends(method: str) -> tuple[str, ...]:
    """Go backends of a method, available on this CPU or not."""
    lib = library()
    return _split(lib.idc_backends(method.encode()), lib)


def method_info(method: str) -> tuple[int, tuple[str, ...]]:
    """(length of the params vector, history column names) as the Go core declares them."""
    lib = library()
    n_params, n_hist = ctypes.c_int(), ctypes.c_int()
    if lib.idc_method_info(method.encode(), ctypes.byref(n_params), ctypes.byref(n_hist)) != 0:
        raise NativeError(_last_error(lib))
    names = _split(lib.idc_history_names(method.encode()), lib)
    assert len(names) == n_hist.value
    return n_params.value, names


def backend_unavailable_reason(method: str, backend: str) -> str | None:
    """None if the Go backend can run on this CPU, else the reason it cannot."""
    lib = library()
    if lib.idc_backend_available(method.encode(), backend.encode()) == 0:
        return None
    return _last_error(lib)


def _ptr(a: np.ndarray, ctype=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def decompose(
    method: str,
    img: np.ndarray,
    params: list[float],
    backend: str,
    workers: int,
    history_names: tuple[str, ...],
    history_cap: int,
) -> tuple[RawResult, int]:
    """Run a Go backend of ``method``. img must be C-contiguous float64 H×W×3 in [0, 1].

    Returns the result and the number of goroutines used.
    """
    reason = backend_unavailable_reason(method, backend)
    if reason is not None:
        raise BackendUnavailableError(reason)
    lib = library()
    h, w, _ = img.shape
    pv = np.ascontiguousarray(params, dtype=np.float64)
    r = np.empty((h, w, 3), dtype=np.float64)
    s = np.empty((h, w), dtype=np.float64)
    hist = np.zeros((len(history_names), max(history_cap, 1)), dtype=np.float64)
    info = np.zeros(3, dtype=np.int32)
    rc = lib.idc_decompose(
        method.encode(), backend.encode(), int(workers), _ptr(img), h, w, _ptr(pv), pv.size,
        _ptr(r), _ptr(s), _ptr(hist), hist.shape[1], _ptr(info, ctypes.c_int),
    )  # fmt: skip
    if rc != 0:
        raise NativeError(_last_error(lib))
    it = int(info[0])
    n = min(it, hist.shape[1])
    history = {name: hist[i, :n].copy() for i, name in enumerate(history_names)}
    return RawResult(r, s, it, bool(info[1]), history), int(info[2])
