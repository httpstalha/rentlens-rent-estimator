"""City/area profiles and a deterministic synthetic listings generator.

Real listing data for Pakistani rentals is scattered across portals
with no open dataset, so RentLens ships a transparent generative
model of the market: each city has a base rent level, each named area
a tier multiplier (premium / mid / budget), and amenities such as
generator backup during load-shedding carry a premium. The generator
is seeded, so training and evaluation are fully reproducible, and the
same feature pipeline accepts real listings unchanged.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# Base monthly rent (PKR) for a reference 1,000 sq ft, 2-bed, unfurnished
# mid-tier apartment in each city, plus named areas by tier.
CITY_PROFILES: dict[str, dict] = {
    "Islamabad": {
        "base_rent": 65000,
        "areas": {"premium": ["F-7", "F-6", "E-7"], "mid": ["G-11", "I-8", "F-11"],
                  "budget": ["G-15", "I-10", "Bhara Kahu"]},
    },
    "Karachi": {
        "base_rent": 55000,
        "areas": {"premium": ["DHA", "Clifton", "PECHS"], "mid": ["Gulshan-e-Iqbal", "North Nazimabad", "Bahadurabad"],
                  "budget": ["Orangi", "Korangi", "Surjani Town"]},
    },
    "Lahore": {
        "base_rent": 50000,
        "areas": {"premium": ["DHA", "Gulberg", "Cantt"], "mid": ["Johar Town", "Model Town", "Wapda Town"],
                  "budget": ["Shahdara", "Baghbanpura", "Green Town"]},
    },
    "Rawalpindi": {
        "base_rent": 42000,
        "areas": {"premium": ["Bahria Town", "DHA", "Cantt"], "mid": ["Satellite Town", "Chaklala", "PWD"],
                  "budget": ["Adiala Road", "Dhoke Hassu", "Gulzar-e-Quaid"]},
    },
    "Faisalabad": {
        "base_rent": 32000,
        "areas": {"premium": ["Madina Town", "Peoples Colony"], "mid": ["Ghulam Muhammad Abad", "Samanabad"],
                  "budget": ["Millat Town", "Jhang Road"]},
    },
    "Multan": {
        "base_rent": 30000,
        "areas": {"premium": ["Cantt", "Gulgasht"], "mid": ["Shah Rukn-e-Alam", "Wapda Town"],
                  "budget": ["Mumtazabad", "Suraj Miani"]},
    },
    "Peshawar": {
        "base_rent": 32000,
        "areas": {"premium": ["Hayatabad", "University Town"], "mid": ["Gulbahar", "Cantt"],
                  "budget": ["Ring Road", "Charsadda Road"]},
    },
    "Bahawalpur": {
        "base_rent": 24000,
        "areas": {"premium": ["Model Town A", "Cantt"], "mid": ["Satellite Town", "Shadab Colony"],
                  "budget": ["Hasilpur Road", "Ahmadpur Road"]},
    },
}

TIER_MULTIPLIER = {"premium": 1.65, "mid": 1.0, "budget": 0.62}
PROPERTY_TYPES = ("apartment", "house", "portion")
TYPE_MULTIPLIER = {"apartment": 1.0, "house": 1.18, "portion": 0.78}


@dataclass(frozen=True)
class Listing:
    city: str
    area_tier: str  # premium | mid | budget
    property_type: str  # apartment | house | portion
    area_sqft: float
    bedrooms: int
    bathrooms: int
    floor: int = 0
    age_years: float = 5.0
    furnished: bool = False
    parking: bool = False
    lift: bool = False
    generator_backup: bool = False
    gas_available: bool = True
    distance_center_km: float = 5.0


def area_tier_for(city: str, area_name: str) -> str | None:
    """Look up the tier of a named area, case-insensitively."""
    profile = CITY_PROFILES.get(city)
    if profile is None:
        return None
    wanted = area_name.strip().lower()
    for tier, names in profile["areas"].items():
        if any(name.lower() == wanted for name in names):
            return tier
    return None


def true_rent(listing: Listing) -> float:
    """Noise-free rent from the generative market model (PKR/month)."""
    base = CITY_PROFILES[listing.city]["base_rent"]
    rent = base * TIER_MULTIPLIER[listing.area_tier] * TYPE_MULTIPLIER[listing.property_type]
    rent *= (listing.area_sqft / 1000.0) ** 0.82
    rent *= 1.0 + 0.07 * max(0, listing.bedrooms - 2)
    rent *= 1.0 + 0.04 * max(0, listing.bathrooms - 1)
    rent *= 1.0 - 0.006 * min(listing.age_years, 30.0)
    rent *= 1.0 - 0.012 * min(listing.distance_center_km, 25.0)
    if listing.furnished:
        rent *= 1.28
    if listing.parking:
        rent *= 1.05
    if listing.lift and listing.floor >= 2:
        rent *= 1.04
    if listing.generator_backup:
        rent *= 1.09
    if not listing.gas_available:
        rent *= 0.94
    if listing.property_type == "apartment" and listing.floor >= 4 and not listing.lift:
        rent *= 0.92
    return rent


def generate_listings(n: int = 4000, seed: int = 42) -> list[tuple[Listing, float]]:
    """Generate ``n`` (listing, observed_rent) pairs, deterministically."""
    rng = random.Random(seed)
    cities = list(CITY_PROFILES)
    rows: list[tuple[Listing, float]] = []
    for _ in range(n):
        city = rng.choice(cities)
        tier = rng.choices(["premium", "mid", "budget"], weights=[0.25, 0.45, 0.30])[0]
        ptype = rng.choices(PROPERTY_TYPES, weights=[0.45, 0.35, 0.20])[0]
        bedrooms = rng.choices([1, 2, 3, 4, 5], weights=[0.12, 0.34, 0.32, 0.16, 0.06])[0]
        area_sqft = max(350.0, rng.gauss(420 * bedrooms + 250, 180))
        listing = Listing(
            city=city,
            area_tier=tier,
            property_type=ptype,
            area_sqft=round(area_sqft),
            bedrooms=bedrooms,
            bathrooms=max(1, min(bedrooms + 1, rng.choice([1, 2, 2, 3, 4]))),
            floor=rng.choice([0, 0, 1, 2, 3, 4, 5, 6, 8]) if ptype == "apartment" else rng.choice([0, 1]),
            age_years=round(rng.uniform(0, 28), 1),
            furnished=rng.random() < 0.22,
            parking=rng.random() < 0.55,
            lift=rng.random() < 0.35,
            generator_backup=rng.random() < 0.30,
            gas_available=rng.random() < 0.80,
            distance_center_km=round(rng.uniform(0.5, 22), 1),
        )
        noise = math.exp(rng.gauss(0, 0.09))  # ~9% lognormal market noise
        rows.append((listing, round(true_rent(listing) * noise)))
    return rows
