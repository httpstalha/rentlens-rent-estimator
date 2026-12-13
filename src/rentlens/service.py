"""RentEstimator service: train once, estimate with explanations."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass

from rentlens.config import Settings
from rentlens.data import CITY_PROFILES, Listing, generate_listings
from rentlens.features import encode, feature_names, validate
from rentlens.model import RidgeRegressor

__all__ = ["Estimate", "Listing", "RentEstimator", "city_summaries"]

_FRIENDLY = {
    "log_area_sqft": "property size",
    "bedrooms": "bedrooms",
    "bathrooms": "bathrooms",
    "floor": "floor",
    "age_years": "building age",
    "distance_center_km": "distance from city centre",
    "furnished": "furnished",
    "parking": "parking",
    "lift": "lift",
    "generator_backup": "generator backup",
    "gas_available": "gas connection",
    "high_floor_no_lift": "high floor without lift",
    "sqft_per_bedroom": "space per bedroom",
}


def _friendly(name: str) -> str:
    if name in _FRIENDLY:
        return _FRIENDLY[name]
    kind, _, value = name.partition("=")
    return {"city": f"city ({value})", "tier": f"area tier ({value})",
            "type": f"property type ({value})"}.get(kind, name)


@dataclass(frozen=True)
class Factor:
    name: str
    effect_pct: float  # approx % effect on rent vs an average listing


@dataclass(frozen=True)
class Estimate:
    estimated_rent: int
    range_low: int
    range_high: int
    rent_per_sqft: float
    currency: str
    verdict: str | None  # underpriced | fair | overpriced | None
    asking_rent: int | None
    asking_vs_estimate_pct: float | None
    negotiation_target: int | None
    top_factors: list[Factor]

    def to_dict(self) -> dict:
        return asdict(self)


class RentEstimator:
    """Trains a log-rent ridge model on the synthetic market data."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        rows = generate_listings(self.settings.train_size, self.settings.seed)
        x = [encode(listing) for listing, _ in rows]
        y = [math.log(rent) for _, rent in rows]
        self.model = RidgeRegressor(self.settings.ridge_lambda).fit(x, y)
        self.names = feature_names()
        self._city_median: dict[str, float] = {}
        for city in CITY_PROFILES:
            rents = [rent for listing, rent in rows if listing.city == city]
            self._city_median[city] = statistics.median(rents)

    def estimate(self, listing: Listing, asking_rent: float | None = None) -> Estimate:
        validate(listing)
        vec = encode(listing)
        log_rent = self.model.predict(vec)
        # Bias correction for log-normal target: E[rent] = exp(mu + sigma^2/2)
        sigma = self.model.residual_std
        estimate = math.exp(log_rent + sigma * sigma / 2)
        # ~80% prediction interval from residual spread in log space.
        low = math.exp(log_rent - 1.28 * sigma)
        high = math.exp(log_rent + 1.28 * sigma)

        verdict = None
        pct = None
        target = None
        if asking_rent is not None:
            if asking_rent <= 0:
                raise ValueError("asking_rent must be positive")
            pct = round((asking_rent / estimate - 1.0) * 100, 1)
            band = self.settings.fair_band
            if asking_rent < estimate * (1 - band):
                verdict = "underpriced"
            elif asking_rent > estimate * (1 + band):
                verdict = "overpriced"
            else:
                verdict = "fair"
            # Offer slightly below the fair estimate, rounded to nearest 500.
            target = int(round(estimate * 0.97 / 500.0) * 500)

        contribs = self.model.contributions(vec)
        # Skip inactive one-hot features: "not in a budget area" is not a
        # useful explanation; the active city/tier/type already say it.
        pairs = [(n, c) for n, c, v in zip(self.names, contribs, vec)
                 if "=" not in n or v == 1.0]
        ranked = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)
        factors = [
            Factor(name=_friendly(name), effect_pct=round((math.exp(c) - 1) * 100, 1))
            for name, c in ranked[:5]
        ]
        return Estimate(
            estimated_rent=int(round(estimate / 100.0) * 100),
            range_low=int(round(low / 100.0) * 100),
            range_high=int(round(high / 100.0) * 100),
            rent_per_sqft=round(estimate / listing.area_sqft, 1),
            currency=self.settings.currency,
            verdict=verdict,
            asking_rent=int(asking_rent) if asking_rent is not None else None,
            asking_vs_estimate_pct=pct,
            negotiation_target=target,
            top_factors=factors,
        )

    def city_median_rent(self, city: str) -> float:
        if city not in self._city_median:
            raise ValueError(f"unsupported city {city!r}")
        return self._city_median[city]


def city_summaries(estimator: RentEstimator) -> list[dict]:
    """Per-city profile for the /cities endpoint and the UI."""
    out = []
    for city, profile in CITY_PROFILES.items():
        out.append(
            {
                "city": city,
                "base_rent_reference": profile["base_rent"],
                "median_listing_rent": int(estimator.city_median_rent(city)),
                "areas": profile["areas"],
            }
        )
    return sorted(out, key=lambda d: d["base_rent_reference"], reverse=True)
