from dataclasses import replace

import pytest

from rentlens.data import Listing
from rentlens.service import city_summaries


def test_estimate_shape(estimator, lahore_flat):
    est = estimator.estimate(lahore_flat)
    assert 20_000 < est.estimated_rent < 150_000
    assert est.range_low < est.estimated_rent < est.range_high
    assert est.rent_per_sqft > 0
    assert est.currency == "PKR"
    assert est.verdict is None
    assert len(est.top_factors) == 5


def test_bigger_property_costs_more(estimator, lahore_flat):
    small = estimator.estimate(replace(lahore_flat, area_sqft=600)).estimated_rent
    big = estimator.estimate(replace(lahore_flat, area_sqft=2200)).estimated_rent
    assert big > small * 1.4


def test_premium_area_costs_more(estimator, lahore_flat):
    mid = estimator.estimate(lahore_flat).estimated_rent
    premium = estimator.estimate(replace(lahore_flat, area_tier="premium")).estimated_rent
    budget = estimator.estimate(replace(lahore_flat, area_tier="budget")).estimated_rent
    assert premium > mid > budget


def test_islamabad_beats_bahawalpur(estimator, lahore_flat):
    isb = estimator.estimate(replace(lahore_flat, city="Islamabad")).estimated_rent
    bwp = estimator.estimate(replace(lahore_flat, city="Bahawalpur")).estimated_rent
    assert isb > bwp * 1.8


def test_furnished_and_generator_raise_estimate(estimator, lahore_flat):
    plain = estimator.estimate(lahore_flat).estimated_rent
    loaded = estimator.estimate(
        replace(lahore_flat, furnished=True, generator_backup=True)
    ).estimated_rent
    assert loaded > plain * 1.15


def test_older_and_farther_is_cheaper(estimator, lahore_flat):
    near_new = estimator.estimate(
        replace(lahore_flat, age_years=1, distance_center_km=2)).estimated_rent
    far_old = estimator.estimate(
        replace(lahore_flat, age_years=25, distance_center_km=20)).estimated_rent
    assert far_old < near_new


@pytest.mark.parametrize("multiplier,verdict", [
    (0.7, "underpriced"), (1.0, "fair"), (1.05, "fair"), (1.4, "overpriced"),
])
def test_verdicts(estimator, lahore_flat, multiplier, verdict):
    fair = estimator.estimate(lahore_flat).estimated_rent
    est = estimator.estimate(lahore_flat, asking_rent=fair * multiplier)
    assert est.verdict == verdict
    assert est.negotiation_target is not None
    assert est.negotiation_target % 500 == 0


def test_asking_pct_sign(estimator, lahore_flat):
    fair = estimator.estimate(lahore_flat).estimated_rent
    est = estimator.estimate(lahore_flat, asking_rent=fair * 1.2)
    assert est.asking_vs_estimate_pct == pytest.approx(20.0, abs=1.0)


def test_bad_asking_rent_rejected(estimator, lahore_flat):
    with pytest.raises(ValueError):
        estimator.estimate(lahore_flat, asking_rent=0)


def test_unknown_city_rejected(estimator, lahore_flat):
    with pytest.raises(ValueError):
        estimator.estimate(replace(lahore_flat, city="Quetta"))
    with pytest.raises(ValueError):
        estimator.city_median_rent("Quetta")


def test_city_summaries_sorted_and_complete(estimator):
    rows = city_summaries(estimator)
    assert len(rows) == 8
    assert rows[0]["city"] == "Islamabad"
    assert all(row["median_listing_rent"] > 0 for row in rows)
    assert all(set(row["areas"]) == {"premium", "mid", "budget"} for row in rows)


def test_estimate_is_deterministic(estimator, lahore_flat):
    assert estimator.estimate(lahore_flat) == estimator.estimate(lahore_flat)


def test_to_dict_roundtrip(estimator, lahore_flat):
    data = estimator.estimate(lahore_flat, asking_rent=60000).to_dict()
    assert data["verdict"] in {"underpriced", "fair", "overpriced"}
    assert isinstance(data["top_factors"][0]["name"], str)
