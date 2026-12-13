"""FastAPI app: /health, /cities, /estimate, /estimate/batch."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from rentlens import __version__
from rentlens.data import Listing
from rentlens.features import ListingError
from rentlens.schemas import BatchIn, EstimateOut, ListingIn
from rentlens.service import RentEstimator, city_summaries

app = FastAPI(
    title="RentLens — Fair Rent Estimator",
    version=__version__,
    description="Estimate a fair monthly rent for Pakistani cities and judge an asking rent.",
)
_estimator = RentEstimator()


def _to_listing(payload: ListingIn) -> Listing:
    data = payload.model_dump(exclude={"asking_rent"})
    return Listing(**data)


def _estimate(payload: ListingIn) -> dict:
    try:
        return _estimator.estimate(_to_listing(payload), payload.asking_rent).to_dict()
    except (ListingError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/cities")
def cities() -> list[dict]:
    return city_summaries(_estimator)


@app.post("/estimate", response_model=EstimateOut)
def estimate(payload: ListingIn) -> dict:
    return _estimate(payload)


@app.post("/estimate/batch", response_model=list[EstimateOut])
def estimate_batch(payload: BatchIn) -> list[dict]:
    return [_estimate(item) for item in payload.listings]
