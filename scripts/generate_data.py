"""Regenerate data/sample_listings.csv from the seeded generator."""

import csv
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rentlens.data import generate_listings  # noqa: E402


def main() -> int:
    rows = generate_listings(200, seed=123)
    out = Path(__file__).resolve().parent.parent / "data" / "sample_listings.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*asdict(rows[0][0]), "monthly_rent_pkr"])
        writer.writeheader()
        for listing, rent in rows:
            writer.writerow({**asdict(listing), "monthly_rent_pkr": int(rent)})
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
