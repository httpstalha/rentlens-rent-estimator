"""Feature encoding and input validation for a Listing."""

from __future__ import annotations

import math

from rentlens.data import CITY_PROFILES, PROPERTY_TYPES, Listing

CITIES = sorted(CITY_PROFILES)
TIERS = ("premium", "mid", "budget")


class ListingError(ValueError):
    """Raised when a listing is outside the supported market model."""


def validate(listing: Listing) -> None:
    if listing.city not in CITY_PROFILES:
        raise ListingError(
            f"unsupported city {listing.city!r}; supported: {', '.join(CITIES)}"
        )
    if listing.area_tier not in TIERS:
        raise ListingError(f"area_tier must be one of {TIERS}, got {listing.area_tier!r}")
    if listing.property_type not in PROPERTY_TYPES:
        raise ListingError(
            f"property_type must be one of {PROPERTY_TYPES}, got {listing.property_type!r}"
        )
    if not 200 <= listing.area_sqft <= 20000:
        raise ListingError("area_sqft must be between 200 and 20000")
    if not 1 <= listing.bedrooms <= 10:
        raise ListingError("bedrooms must be between 1 and 10")
    if not 1 <= listing.bathrooms <= 10:
        raise ListingError("bathrooms must be between 1 and 10")
    if not 0 <= listing.floor <= 40:
        raise ListingError("floor must be between 0 and 40")
    if not 0 <= listing.age_years <= 80:
        raise ListingError("age_years must be between 0 and 80")
    if not 0 <= listing.distance_center_km <= 60:
        raise ListingError("distance_center_km must be between 0 and 60")


def feature_names() -> list[str]:
    names = [
        "log_area_sqft", "bedrooms", "bathrooms", "floor", "age_years",
        "distance_center_km", "furnished", "parking", "lift",
        "generator_backup", "gas_available", "high_floor_no_lift",
        "sqft_per_bedroom",
    ]
    names += [f"city={c}" for c in CITIES]
    names += [f"tier={t}" for t in TIERS]
    names += [f"type={t}" for t in PROPERTY_TYPES]
    return names


def encode(listing: Listing) -> list[float]:
    """Encode a validated listing as a fixed-length numeric vector."""
    validate(listing)
    high_floor_no_lift = (
        1.0
        if listing.property_type == "apartment" and listing.floor >= 4 and not listing.lift
        else 0.0
    )
    vec = [
        math.log(listing.area_sqft),
        float(listing.bedrooms),
        float(listing.bathrooms),
        float(listing.floor),
        float(listing.age_years),
        float(listing.distance_center_km),
        1.0 if listing.furnished else 0.0,
        1.0 if listing.parking else 0.0,
        1.0 if listing.lift else 0.0,
        1.0 if listing.generator_backup else 0.0,
        1.0 if listing.gas_available else 0.0,
        high_floor_no_lift,
        listing.area_sqft / listing.bedrooms / 1000.0,
    ]
    vec += [1.0 if listing.city == c else 0.0 for c in CITIES]
    vec += [1.0 if listing.area_tier == t else 0.0 for t in TIERS]
    vec += [1.0 if listing.property_type == t else 0.0 for t in PROPERTY_TYPES]
    return vec
