"""The decomposition methods. Registering a method is one line here (docs/architecture.md)."""

from ..registry import register
from .fu2019 import Fu2019, Fu2019Params
from .jiep2017 import Jiep2017, Jiep2017Params
from .star2020 import Star2020, Star2020Params

register(Fu2019())
register(Star2020())
register(Jiep2017())

__all__ = ["Fu2019Params", "Jiep2017Params", "Star2020Params"]
