import json

import pytest
from fastapi.testclient import TestClient

from rentlens.api import app
from rentlens.cli import evaluate, main

client = TestClient(app)
PAYLOAD = {
    "city": "Lahore", "area_tier": "mid", "property_type": "apartment",
    "area_sqft": 1100, "bedrooms": 3, "bathrooms": 2, "asking_rent": 90000,
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_cities():
    resp = client.get("/cities")
    assert resp.status_code == 200
    assert len(resp.json()) == 8


def test_estimate_endpoint():
    resp = client.post("/estimate", json=PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["estimated_rent"] > 0
    assert body["verdict"] in {"underpriced", "fair", "overpriced"}
    assert len(body["top_factors"]) == 5


def test_estimate_without_asking_rent():
    payload = {k: v for k, v in PAYLOAD.items() if k != "asking_rent"}
    body = client.post("/estimate", json=payload).json()
    assert body["verdict"] is None


def test_estimate_unknown_city_422():
    resp = client.post("/estimate", json={**PAYLOAD, "city": "Quetta"})
    assert resp.status_code == 422


def test_estimate_invalid_sqft_422():
    resp = client.post("/estimate", json={**PAYLOAD, "area_sqft": -5})
    assert resp.status_code == 422


def test_batch_endpoint():
    resp = client.post("/estimate/batch", json={"listings": [PAYLOAD, PAYLOAD]})
    assert resp.status_code == 200
    assert len(resp.json()) == 2


def test_cli_estimate_json(capsys):
    code = main(["estimate", "--city", "Karachi", "--area", "DHA", "--sqft", "1500",
                 "--bedrooms", "3", "--asking-rent", "180000", "--json"])
    assert code == 0
    body = json.loads(capsys.readouterr().out)
    assert body["estimated_rent"] > 0
    assert body["verdict"] in {"underpriced", "fair", "overpriced"}


def test_cli_estimate_text(capsys):
    code = main(["estimate", "--city", "Bahawalpur", "--sqft", "900", "--bedrooms", "2"])
    assert code == 0
    assert "Estimated fair rent" in capsys.readouterr().out


def test_cli_unknown_city_returns_2(capsys):
    code = main(["estimate", "--city", "Quetta", "--sqft", "900", "--bedrooms", "2"])
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_cli_cities(capsys):
    assert main(["cities"]) == 0
    out = capsys.readouterr().out
    assert "Islamabad" in out and "Bahawalpur" in out


def test_evaluate_quality():
    result = evaluate()
    assert result["r2"] > 0.90
    assert result["mape_pct"] < 12
    assert result["test_size"] == 1000


def test_cli_evaluate_json(capsys):
    assert main(["evaluate", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["r2"] > 0.9
