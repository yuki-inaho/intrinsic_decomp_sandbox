"""ctypes binding of the Go shared library (built by `just build-go` or the hatch hook)."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._params import SPARSITY_CODES, Params
from .errors import BackendUnavailableError, NativeError, NativeLibraryNotFoundError

LIB_PATH = Path(__file__).with_name("_lib") / "libintrinsicdecomp.so"
GO_BACKENDS = ("go-naive", "go-parallel", "go-soa64", "go-soa32", "go-avx2", "go-avx512")

_dbl_p = ctypes.POINTER(ctypes.c_double)
_int_p = ctypes.POINTER(ctypes.c_int)


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """Load the shared library once; raise NativeLibraryNotFoundError if it is not built."""
    if not LIB_PATH.exists():
        raise NativeLibraryNotFoundError(
            f"{LIB_PATH} does not exist. Build the Go core with `just build-go` "
            "(or reinstall the package with `uv sync`, which runs the Go build hook)."
        )
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.idc_version.restype = ctypes.c_char_p
    lib.idc_last_error.restype = ctypes.c_char_p
    lib.idc_backend_available.argtypes = [ctypes.c_char_p]
    lib.idc_backend_available.restype = ctypes.c_int
    lib.idc_decompose.argtypes = [
        _dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        _dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        _dbl_p,
        _dbl_p,
        _dbl_p,
        _dbl_p,
        _int_p,
    ]
    lib.idc_decompose.restype = ctypes.c_int
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    msg = lib.idc_last_error()
    return msg.decode() if msg else "unknown error"


def version() -> str:
    return library().idc_version().decode()


def backend_unavailable_reason(name: str) -> str | None:
    """None if the Go backend can run on this CPU, else the reason it cannot."""
    lib = library()
    if lib.idc_backend_available(name.encode()) == 0:
        return None
    return _last_error(lib)


def _ptr(a: np.ndarray, ctype=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def decompose_native(
    img: np.ndarray, params: Params, backend: str, workers: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run a Go backend. img must be a C-contiguous float64 H×W×3 array in [0, 1]."""
    lib = library()
    if backend not in GO_BACKENDS:
        raise BackendUnavailableError(f"unknown Go backend {backend!r}; expected one of {GO_BACKENDS}")
    reason = backend_unavailable_reason(backend)
    if reason is not None:
        raise BackendUnavailableError(reason)
    h, w, _ = img.shape
    pv = np.array(
        [
            params.lambda_r,
            params.lambda_s,
            params.lambda_a,
            params.s_bar,
            params.mu0,
            params.mu_factor,
            params.eps_r,
            params.eps_s,
            params.sigma,
        ],
        dtype=np.float64,
    )
    r = np.empty((h, w, 3), dtype=np.float64)
    s = np.empty((h, w), dtype=np.float64)
    eps_r = np.zeros(params.max_iter, dtype=np.float64)
    eps_s = np.zeros(params.max_iter, dtype=np.float64)
    info = np.zeros(3, dtype=np.int32)
    rc = lib.idc_decompose(
        _ptr(img),
        h,
        w,
        _ptr(pv),
        params.max_iter,
        SPARSITY_CODES[params.sparsity],
        backend.encode(),
        workers,
        _ptr(r),
        _ptr(s),
        _ptr(eps_r),
        _ptr(eps_s),
        _ptr(info, ctypes.c_int),
    )
    if rc != 0:
        raise NativeError(_last_error(lib))
    it = int(info[0])
    return (
        r,
        s,
        {
            "iterations": it,
            "converged": bool(info[1]),
            "eps_r": eps_r[:it],
            "eps_s": eps_s[:it],
            "workers": int(info[2]),
        },
    )
