"""Model and solver parameters (names follow the paper, Fu et al. ICME 2019, §3.4)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

SPARSITY_CODES = {"l0": 0, "l1": 1, "l2": 2}


@dataclass(frozen=True)
class Params:
    """Parameters of the decomposition. Defaults are the paper's values.

    ``max_iter`` is a safety cap that the paper does not have; when it is reached the
    result reports ``converged=False``. ``sparsity`` selects the reflectance-gradient
    penalty: ``"l0"`` (the paper's method), or ``"l1"`` / ``"l2"`` for the paper's
    ablation (Table 1).
    """

    lambda_r: float = 0.001
    lambda_s: float = 0.01
    lambda_a: float = 0.06
    s_bar: float = 0.5
    mu0: float = 1.0
    mu_factor: float = 2.0
    eps_r: float = 1e-3
    eps_s: float = 1e-3
    sigma: float = 1e-4
    max_iter: int = 100
    sparsity: str = "l0"

    def validate(self) -> Params:
        for name in ("lambda_r", "lambda_s", "lambda_a", "s_bar", "eps_r", "eps_s"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {v}")
        if not math.isfinite(self.mu0) or self.mu0 <= 0:
            raise ValueError(f"mu0 must be > 0, got {self.mu0}")
        if not math.isfinite(self.mu_factor) or self.mu_factor < 1:
            raise ValueError(f"mu_factor must be >= 1, got {self.mu_factor}")
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if int(self.max_iter) != self.max_iter or self.max_iter < 1:
            raise ValueError(f"max_iter must be an integer >= 1, got {self.max_iter}")
        if self.sparsity not in SPARSITY_CODES:
            raise ValueError(f"sparsity must be one of {sorted(SPARSITY_CODES)}, got {self.sparsity!r}")
        return self

    def as_dict(self) -> dict:
        return asdict(self)
