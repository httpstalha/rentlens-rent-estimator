"""Sanity-check data/sample_listings.csv (columns, ranges, city coverage)."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rentlens.data import CITY_PROFILES  # noqa: E402


def main() -> int:
    path = Path(__file__).resolve().parent.parent / "data" / "sample_listings.csv"
    rows = list(csv.DictReader(path.open()))
    assert rows, "sample_listings.csv is empty"
    cities = {row["city"] for row in rows}
    assert cities <= set(CITY_PROFILES), f"unknown cities: {cities - set(CITY_PROFILES)}"
    rents = [float(row["monthly_rent_pkr"]) for row in rows]
    assert all(3_000 < rent < 600_000 for rent in rents)
    print(f"ok: {len(rows)} rows, {len(cities)} cities, "
          f"rent {min(rents):,.0f}–{max(rents):,.0f} PKR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
