"""Runtime configuration, all with safe offline defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    currency: str = "PKR"
    train_size: int = 4000
    seed: int = 42
    ridge_lambda: float = 1.0
    # Asking rent within +/- this fraction of the estimate is "fair".
    fair_band: float = 0.10

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            currency=os.environ.get("RENTLENS_CURRENCY", "PKR"),
            train_size=int(os.environ.get("RENTLENS_TRAIN_SIZE", "4000")),
            seed=int(os.environ.get("RENTLENS_SEED", "42")),
            ridge_lambda=float(os.environ.get("RENTLENS_RIDGE_LAMBDA", "1.0")),
            fair_band=float(os.environ.get("RENTLENS_FAIR_BAND", "0.10")),
        )
