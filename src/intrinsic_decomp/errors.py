"""Exceptions of intrinsic_decomp. There is no silent fallback between methods or backends."""


class IntrinsicDecompError(Exception):
    """Base class."""


class NativeLibraryNotFoundError(IntrinsicDecompError, ImportError):
    """The Go shared library has not been built."""


class UnknownMethodError(IntrinsicDecompError, ValueError):
    """No method is registered under the requested name."""


class BackendUnavailableError(IntrinsicDecompError, RuntimeError):
    """The requested backend cannot run here (unknown name, or a CPU feature is missing)."""


class NativeError(IntrinsicDecompError, RuntimeError):
    """The Go core reported an error."""
