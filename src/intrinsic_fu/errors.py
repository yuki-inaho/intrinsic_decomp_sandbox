"""Exceptions of intrinsic_fu. There is no silent fallback between backends."""


class IntrinsicFuError(Exception):
    """Base class."""


class NativeLibraryNotFoundError(IntrinsicFuError, ImportError):
    """The Go shared library has not been built."""


class BackendUnavailableError(IntrinsicFuError, RuntimeError):
    """The requested backend cannot run here (unknown name, or a CPU feature is missing)."""


class NativeError(IntrinsicFuError, RuntimeError):
    """The Go core reported an error."""
