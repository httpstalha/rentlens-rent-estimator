"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ListingIn(BaseModel):
    city: str = Field(examples=["Lahore"])
    area_tier: str = Field(examples=["mid"], description="premium | mid | budget")
    property_type: str = Field(examples=["apartment"], description="apartment | house | portion")
    area_sqft: float = Field(gt=0, examples=[1100])
    bedrooms: int = Field(ge=1, le=10, examples=[3])
    bathrooms: int = Field(ge=1, le=10, examples=[2])
    floor: int = Field(default=0, ge=0, le=40)
    age_years: float = Field(default=5.0, ge=0, le=80)
    furnished: bool = False
    parking: bool = False
    lift: bool = False
    generator_backup: bool = False
    gas_available: bool = True
    distance_center_km: float = Field(default=5.0, ge=0, le=60)
    asking_rent: float | None = Field(default=None, gt=0, examples=[60000])


class BatchIn(BaseModel):
    listings: list[ListingIn] = Field(min_length=1, max_length=100)


class FactorOut(BaseModel):
    name: str
    effect_pct: float


class EstimateOut(BaseModel):
    estimated_rent: int
    range_low: int
    range_high: int
    rent_per_sqft: float
    currency: str
    verdict: str | None
    asking_rent: int | None
    asking_vs_estimate_pct: float | None
    negotiation_target: int | None
    top_factors: list[FactorOut]
