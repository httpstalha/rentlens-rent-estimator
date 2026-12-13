"""Broader behavioural coverage: monotonicity, bands, config, encoding."""

from dataclasses import replace

import pytest

from rentlens.config import Settings
from rentlens.data import CITY_PROFILES, Listing
from rentlens.features import encode, feature_names

BASE = Listing(city="Lahore", area_tier="mid", property_type="apartment",
               area_sqft=1100, bedrooms=3, bathrooms=2, floor=2, age_years=6,
               parking=True, lift=True, distance_center_km=8)


@pytest.mark.parametrize("city", sorted(CITY_PROFILES))
def test_every_city_estimates(estimator, city):
    est = estimator.estimate(replace(BASE, city=city))
    assert est.estimated_rent > 0
    assert est.range_low < est.range_high


@pytest.mark.parametrize("tier", ["premium", "mid", "budget"])
@pytest.mark.parametrize("ptype", ["apartment", "house", "portion"])
def test_every_tier_and_type(estimator, tier, ptype):
    assert estimator.estimate(
        replace(BASE, area_tier=tier, property_type=ptype)).estimated_rent > 0


def test_house_beats_portion(estimator):
    house = estimator.estimate(replace(BASE, property_type="house")).estimated_rent
    portion = estimator.estimate(replace(BASE, property_type="portion")).estimated_rent
    assert house > portion


@pytest.mark.parametrize("sqft", [500, 800, 1100, 1600, 2400, 3600])
def test_rent_rises_with_size(estimator, sqft):
    smaller = estimator.estimate(replace(BASE, area_sqft=sqft)).estimated_rent
    bigger = estimator.estimate(replace(BASE, area_sqft=sqft + 400)).estimated_rent
    assert bigger > smaller


@pytest.mark.parametrize("amenity", ["furnished", "parking", "generator_backup"])
def test_amenities_raise_estimate(estimator, amenity):
    without = estimator.estimate(replace(BASE, **{amenity: False})).estimated_rent
    with_it = estimator.estimate(replace(BASE, **{amenity: True})).estimated_rent
    assert with_it > without


def test_no_gas_lowers_estimate(estimator):
    with_gas = estimator.estimate(BASE).estimated_rent
    without = estimator.estimate(replace(BASE, gas_available=False)).estimated_rent
    assert without < with_gas


def test_high_floor_no_lift_penalty(estimator):
    with_lift = estimator.estimate(replace(BASE, floor=6, lift=True)).estimated_rent
    without = estimator.estimate(replace(BASE, floor=6, lift=False)).estimated_rent
    assert without < with_lift


@pytest.mark.parametrize("mult,verdict", [
    (0.85, "underpriced"), (0.95, "fair"), (1.09, "fair"), (1.15, "overpriced"),
])
def test_verdict_band_edges(estimator, mult, verdict):
    fair = estimator.estimate(BASE).estimated_rent
    assert estimator.estimate(BASE, asking_rent=fair * mult).verdict == verdict


def test_top_factors_have_no_inactive_one_hot(estimator):
    names = [f.name for f in estimator.estimate(BASE).top_factors]
    assert not any("budget" in n or "premium" in n for n in names)


def test_encode_all_cities_one_hot_sum():
    names = feature_names()
    for city in CITY_PROFILES:
        vec = encode(replace(BASE, city=city))
        total = sum(vec[names.index(f"city={c}")] for c in CITY_PROFILES)
        assert total == 1.0


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("RENTLENS_FAIR_BAND", "0.05")
    monkeypatch.setenv("RENTLENS_TRAIN_SIZE", "500")
    settings = Settings.from_env()
    assert settings.fair_band == 0.05
    assert settings.train_size == 500
    assert settings.currency == "PKR"


def test_custom_fair_band_changes_verdict():
    from rentlens.service import RentEstimator

    strict = RentEstimator(Settings(train_size=800, fair_band=0.02))
    fair = strict.estimate(BASE).estimated_rent
    assert strict.estimate(BASE, asking_rent=fair * 1.05).verdict == "overpriced"
