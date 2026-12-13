# RentLens — Fair Rent Estimator for Pakistani Cities

[![CI](https://github.com/httpstalha/rentlens-rent-estimator/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/rentlens-rent-estimator/actions/workflows/ci.yml)

Tenants in Pakistan negotiate rent almost blind: the same 3-bed flat
is quoted at PKR 55,000 in one street and PKR 85,000 in the next, and
the asking price mostly reflects the landlord's optimism, not the
property. RentLens estimates a **fair monthly rent** from the city,
area tier, size and amenities, explains *which factors* move the
number, and judges an asking rent as **underpriced / fair /
overpriced** with a concrete negotiation target.

The core is a ridge-regression model written in pure Python
(standard library only — no numpy/scikit-learn), trained on a
transparent, seeded model of the rental market across 8 cities.
Served three ways: FastAPI REST API, Streamlit UI, and a CLI.

## Table of Contents

- [The Problem](#the-problem)
- [Features](#features)
- [How It Works](#how-it-works)
- [Quickstart](#quickstart)
- [API](#api)
- [CLI](#cli)
- [Dataset](#dataset)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Author](#author)
- [License](#license)

## The Problem

Rental listings on portals and in Facebook/WhatsApp groups carry no
reference price. A tenant moving to a new city cannot tell whether
PKR 75,000 for a 3-bed in Johar Town is normal or a 25% markup, and a
landlord pricing too high sits on a vacant property for months.
Amenities that matter locally — generator backup during
load-shedding, a working gas connection, a lift for a 6th-floor flat —
are rarely priced consistently. RentLens turns those factors into one
explained number a tenant can negotiate with.

## Features

- **Fair-rent estimate** with a likely range (~80% prediction
  interval) and rent per sq ft.
- **Asking-rent verdict**: underpriced / fair / overpriced against a
  configurable ±10% fair band, plus the exact % difference.
- **Negotiation target**: a rounded offer price slightly below the
  fair estimate.
- **Explanations**: top 5 factors (city, area tier, size, furnished,
  generator backup, …) with their approximate % effect vs an average
  listing.
- **8 cities** — Islamabad, Karachi, Lahore, Rawalpindi, Faisalabad,
  Multan, Peshawar, Bahawalpur — each with named premium / mid /
  budget areas (DHA, Gulberg, Johar Town, Satellite Town, …); pass a
  named area and the tier is looked up for you.
- **Local amenities priced in**: furnished, parking, lift,
  generator backup, gas availability, high-floor-without-lift penalty.
- **Three interfaces**: FastAPI (`/estimate`, `/estimate/batch`,
  `/cities`, `/health`), Streamlit UI, and a CLI.
- **Zero heavy dependencies in the core**: ridge regression via the
  normal equations and Gaussian elimination, standardised features,
  log-rent target with bias correction.

## How It Works

1. **Market model** (`data.py`): each city has a base rent for a
   reference 1,000 sq ft mid-tier apartment; area tier, property type
   (apartment / house / portion), size, rooms, age, distance from the
   centre and amenities scale it multiplicatively, with ~9% lognormal
   noise to mimic real asking-price scatter. The generator is seeded,
   so training data is identical on every run.
2. **Features** (`features.py`): log area, rooms, floor, age,
   distance, amenity flags, sq ft per bedroom, and one-hot city /
   tier / type — 27 features, validated with clear error messages.
3. **Model** (`model.py`): ridge regression on standardised features
   predicting log rent; solved exactly with Gaussian elimination.
   Standardisation makes coefficients comparable, so per-feature
   contributions double as the explanation.
4. **Service** (`service.py`): converts the log prediction back with
   the log-normal bias correction, builds the prediction interval
   from residual spread, applies the verdict band, and ranks the
   explanation factors.

## Quickstart

```bash
git clone https://github.com/httpstalha/rentlens-rent-estimator.git
cd rentlens-rent-estimator
pip install -r requirements.txt

# CLI
PYTHONPATH=src python -m rentlens.cli estimate \
  --city Lahore --area "Johar Town" --sqft 1100 --bedrooms 3 \
  --bathrooms 2 --floor 2 --parking --lift --asking-rent 75000

# API
PYTHONPATH=src uvicorn rentlens.api:app --port 8000

# UI
streamlit run app.py

# Tests + evaluation
python -m pytest -q
python eval/run_eval.py
```

Example output:

```text
Estimated fair rent: PKR 59,300/month
Likely range:        PKR 52,500 – 66,300
Rent per sq ft:      PKR 53.9
Asking rent:         PKR 75,000 (+26.6% vs estimate) -> OVERPRICED
Negotiation target:  PKR 57,500
Top factors vs an average listing:
  city (Lahore): +24.6%
  property size: -10.6%
  distance from city centre: +8.9%
  building age: +6.3%
  furnished: -5.4%
```

Docker:

```bash
docker compose up --build   # API on :8000, UI on :8501
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status and version |
| `GET /cities` | Supported cities, median rents, named areas by tier |
| `POST /estimate` | Estimate one property (optional `asking_rent`) |
| `POST /estimate/batch` | Estimate up to 100 properties |

```bash
curl -X POST localhost:8000/estimate -H 'Content-Type: application/json' -d '{
  "city": "Lahore", "area_tier": "mid", "property_type": "apartment",
  "area_sqft": 1100, "bedrooms": 3, "bathrooms": 2, "asking_rent": 75000
}'
```

Invalid input (unknown city, out-of-range size, …) returns `422` with
a plain-language reason.

## CLI

```bash
rentlens estimate --city Karachi --area DHA --sqft 1500 --bedrooms 3 \
  --furnished --generator-backup --asking-rent 180000 [--json]
rentlens cities     # supported cities, median rents and areas
rentlens evaluate   # hold-out metrics on unseen synthetic listings
```

## Dataset

There is no open, structured dataset of Pakistani rental listings, so
RentLens ships a transparent generative model of the market instead
of pretending scraped asking prices are ground truth. The generator
(`src/rentlens/data.py`) is seeded and documented; `data/sample_listings.csv`
holds 200 sample rows (regenerate with `scripts/generate_data.py`,
sanity-check with `scripts/check_data.py`). The feature pipeline
accepts real listings unchanged — swap the generator for collected
data and retrain.

## Evaluation

Hold-out evaluation trains on 4,000 listings and tests on 1,000
unseen listings from a different seed (`python eval/run_eval.py`):

| Metric | Value |
|---|---|
| R² | 0.977 |
| MAPE | 7.1% |
| Median APE | 6.0% |
| MAE | PKR 4,006 |
| RMSE | PKR 6,093 |

These numbers measure how well the model recovers the generative
market model under ~9% asking-price noise — they are **not** a claim
of accuracy against real portal listings (see Limitations).

## Project Structure

```text
rentlens-rent-estimator/
├── app.py                     # Streamlit UI
├── data/sample_listings.csv   # 200 sample listings
├── eval/run_eval.py           # hold-out evaluation (CI gate)
├── scripts/                   # dataset generation + checks
├── src/rentlens/
│   ├── api.py                 # FastAPI app
│   ├── cli.py                 # estimate / cities / evaluate
│   ├── config.py              # env-based settings
│   ├── data.py                # city profiles + market generator
│   ├── features.py            # validation + feature encoding
│   ├── metrics.py             # MAE / RMSE / R² / MAPE
│   ├── model.py               # pure-Python ridge regression
│   ├── schemas.py             # API request/response models
│   └── service.py             # estimator, verdicts, explanations
├── tests/                     # 103 tests
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Configuration

All optional, safe defaults, no API keys (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `RENTLENS_CURRENCY` | `PKR` | Currency label in responses |
| `RENTLENS_TRAIN_SIZE` | `4000` | Synthetic listings used for training |
| `RENTLENS_SEED` | `42` | Training-data seed |
| `RENTLENS_RIDGE_LAMBDA` | `1.0` | Ridge regularisation strength |
| `RENTLENS_FAIR_BAND` | `0.10` | ± fraction counted as a fair asking rent |

## Limitations

- Training data is a documented synthetic market model, not scraped
  portal listings; absolute PKR values are plausible, not surveyed.
  Retrain on real collected listings before using for real money
  decisions.
- Only 8 cities and three area tiers; micro-location (street-level)
  effects are not modelled.
- No seasonality, no furnished-inventory detail, no maintenance /
  society charges.
- The verdict band is a negotiation heuristic, not a valuation
  standard.

## Roadmap

- Train on collected real listings with per-area (not just tier)
  effects.
- Rent-trend tracking per city/area over time.
- Deposit + advance + maintenance total-cost-of-renting view.
- Urdu/Roman-Urdu explanation strings for the UI.

## Author

**Muhammad Talha Mazhar** — building AI & automation projects with
Python. GitHub: [@httpstalha](https://github.com/httpstalha)

## License

MIT — see [LICENSE](LICENSE).
