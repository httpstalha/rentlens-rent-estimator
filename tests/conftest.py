import pytest

from rentlens.data import Listing
from rentlens.service import RentEstimator


@pytest.fixture(scope="session")
def estimator() -> RentEstimator:
    return RentEstimator()


@pytest.fixture()
def lahore_flat() -> Listing:
    return Listing(
        city="Lahore", area_tier="mid", property_type="apartment",
        area_sqft=1100, bedrooms=3, bathrooms=2, floor=2, age_years=6,
        parking=True, lift=True, distance_center_km=8,
    )
