import pytest

from rentlens.data import CITY_PROFILES, Listing, area_tier_for, generate_listings, true_rent
from rentlens.features import ListingError, encode, feature_names, validate

BASE = dict(city="Lahore", area_tier="mid", property_type="apartment",
            area_sqft=1000, bedrooms=2, bathrooms=2)


def test_eight_cities_supported():
    assert len(CITY_PROFILES) == 8
    assert "Bahawalpur" in CITY_PROFILES


@pytest.mark.parametrize("city,area,tier", [
    ("Lahore", "DHA", "premium"), ("Lahore", "johar town", "mid"),
    ("Karachi", "Orangi", "budget"), ("Islamabad", "F-7", "premium"),
    ("Bahawalpur", "Satellite Town", "mid"),
])
def test_area_tier_lookup(city, area, tier):
    assert area_tier_for(city, area) == tier


def test_area_tier_unknown():
    assert area_tier_for("Lahore", "Nowhere") is None
    assert area_tier_for("Quetta", "DHA") is None


def test_generator_is_deterministic():
    assert generate_listings(50, seed=1) == generate_listings(50, seed=1)
    assert generate_listings(50, seed=1) != generate_listings(50, seed=2)


def test_generated_rents_positive_and_plausible():
    rows = generate_listings(500, seed=3)
    assert all(3_000 < rent < 600_000 for _, rent in rows)


def test_true_rent_premium_beats_budget():
    premium = Listing(**{**BASE, "area_tier": "premium"})
    budget = Listing(**{**BASE, "area_tier": "budget"})
    assert true_rent(premium) > true_rent(budget) * 2


def test_true_rent_furnished_and_generator_premiums():
    plain = Listing(**BASE)
    loaded = Listing(**BASE, furnished=True, generator_backup=True)
    assert true_rent(loaded) > true_rent(plain) * 1.3


def test_encode_length_matches_names():
    assert len(encode(Listing(**BASE))) == len(feature_names())


def test_encode_one_hot_city():
    vec = encode(Listing(**BASE))
    names = feature_names()
    assert vec[names.index("city=Lahore")] == 1.0
    assert vec[names.index("city=Karachi")] == 0.0
    assert vec[names.index("tier=mid")] == 1.0


@pytest.mark.parametrize("override", [
    {"city": "Quetta"}, {"area_tier": "luxury"}, {"property_type": "villa"},
    {"area_sqft": 100}, {"area_sqft": 50000}, {"bedrooms": 0}, {"bedrooms": 11},
    {"bathrooms": 0}, {"floor": -1}, {"floor": 41}, {"age_years": -1},
    {"distance_center_km": 100},
])
def test_validate_rejects_bad_listings(override):
    with pytest.raises(ListingError):
        validate(Listing(**{**BASE, **override}))


def test_validate_accepts_base():
    validate(Listing(**BASE))
