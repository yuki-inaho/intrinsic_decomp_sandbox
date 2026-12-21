"""The decomposition methods. Registering a method is one line here (docs/architecture.md)."""

from ..registry import register
from .fu2019 import Fu2019, Fu2019Params

register(Fu2019())

__all__ = ["Fu2019Params"]
