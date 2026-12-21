"""Name → method registry. Methods register themselves in :mod:`intrinsic_decomp.methods`."""

from __future__ import annotations

from .core import Method
from .errors import UnknownMethodError

_METHODS: dict[str, Method] = {}


def register(method: Method) -> Method:
    """Add a method; a second method with the same name is an error."""
    if method.name in _METHODS:
        raise ValueError(f"method {method.name!r} is already registered")
    _METHODS[method.name] = method
    return method


def get_method(name: str) -> Method:
    """The registered method called ``name``; UnknownMethodError lists the known names."""
    try:
        return _METHODS[name]
    except KeyError:
        raise UnknownMethodError(f"unknown method {name!r}; known: {', '.join(_METHODS)}") from None


def method_names() -> list[str]:
    """Registered methods in registration order."""
    return list(_METHODS)
